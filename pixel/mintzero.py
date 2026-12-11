"""MintZero-style Packed Multi-Session LoRA & Async Host-Offloaded Overlay Trainer for HyperPixel.

Adapts the core MintZero principles (arXiv:2612.15016) to Any-GPU HyperPixel:
  1. Frozen Shared Backbone + Per-Session Low-Rank Adapters:
     Packs heterogeneous-length sequences from S concurrent sessions/skills into a single
     [B, T, 3] forward/backward pass across the multi-scale HyperPixel spine
     (local_blocks, fine_blocks, mid_block, coarse_blocks) using batched per-session
     projections (torch.bmm).
  2. Async Host-CPU Offloaded Optimizer:
     Streams compact adapter gradients to host CPU memory and runs AdamW updates on a
     background CPU worker thread while preserving strict per-session step ordering—keeping
     0 bytes of optimizer state on GPU VRAM (critical for 8GB RX 590 DirectML & 16GB T4).
  3. Direct Tsuki Interop:
     Exports trained per-session adapters directly as compact BF16/FP16 overlays compatible
     with merge_overlay(), unmerge_overlay(), stack_overlays(), and TsukiOverlayStore.

100% pure PyTorch — zero CUDA/Triton kernels.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import time
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tsuki import (
    DreamEpisode,
    TsukiConfig,
    TsukiOverlayStore,
    _batch_episodes,
    _episode_to_pixels,
    _iter_target_linears,
    compute_episode_loss_batched,
)


@dataclass
class SessionTask:
    """A single concurrent training session/skill with its own episodes."""
    session_id: str
    episodes: list[DreamEpisode]


@dataclass
class MultiSessionConfig:
    """Configuration for packed multi-session LoRA training with async CPU offload."""
    rank: int = 8
    alpha: float = 8.0
    lr: float = 1e-2
    weight_decay: float = 0.0
    grad_clip_norm: float = 1.0
    max_seq_pixels: int = 128
    max_packed_batch: int = 8        # max concurrent sessions per packed forward/backward
    target_preset: str = "all_spine" # "all_spine" | "coarse_only" | "custom"
    target_modules: tuple[str, ...] = ("w3",)
    overlay_dtype: str = "bfloat16"  # "bfloat16" | "float16"
    num_loops: Optional[int] = None
    async_cpu_offload: bool = True   # True -> AdamW states & steps run on host CPU thread
    seed: int = 42


@dataclass
class MultiSessionReport:
    """Summary metrics from a MultiSessionOverlayTrainer.train() run."""
    num_sessions: int
    steps: int
    session_losses_before: dict[str, float]
    session_losses_after: dict[str, float]
    adapter_bytes_per_session: int
    host_optimizer_bytes: int
    device_optimizer_bytes: int
    elapsed_s: float
    versions: dict[str, str]


class MultiSessionOverlayTrainer:
    """Trains S concurrent low-rank overlays over a frozen HyperPixel backbone in packed passes."""

    def __init__(
        self,
        model: nn.Module,
        sessions: list[SessionTask],
        cfg: Optional[MultiSessionConfig] = None,
    ):
        if not sessions:
            raise ValueError("At least one SessionTask is required.")
        seen_ids: set[str] = set()
        for s in sessions:
            if not s.episodes:
                raise ValueError(f"Session {s.session_id!r} must have at least one DreamEpisode.")
            if s.session_id in seen_ids:
                raise ValueError(f"Duplicate session_id {s.session_id!r}.")
            seen_ids.add(s.session_id)

        self.model = model
        self.sessions = sessions
        self.cfg = cfg or MultiSessionConfig()
        self.device = next(model.parameters()).device
        self.scale = float(self.cfg.alpha) / max(1, int(self.cfg.rank))

        tsuki_cfg = TsukiConfig(
            target_preset=self.cfg.target_preset,
            target_modules=self.cfg.target_modules,
            max_seq_pixels=self.cfg.max_seq_pixels,
            num_loops=self.cfg.num_loops,
        )
        self.targets = _iter_target_linears(self.model, tsuki_cfg)

        # Device-side adapter weights (used during packed forward/backward)
        self.dev_adapters: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []
        # Host-side master weights + AdamW state (when async_cpu_offload=True)
        self.cpu_adapters: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []
        self.optimizers: list[torch.optim.AdamW] = []

        gen = torch.Generator(device="cpu").manual_seed(self.cfg.seed)
        for _ in range(len(self.sessions)):
            dev_d: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            cpu_d: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            opt_params: list[torch.Tensor] = []

            for name, mod in self.targets:
                r = min(self.cfg.rank, mod.out_features, mod.in_features)
                a_init = torch.zeros((mod.out_features, r), dtype=torch.float32)
                b_init = torch.randn((r, mod.in_features), generator=gen, dtype=torch.float32) * 0.02

                a_dev = a_init.to(device=self.device).detach().requires_grad_(True)
                b_dev = b_init.to(device=self.device).detach().requires_grad_(True)
                dev_d[name] = (a_dev, b_dev)

                if self.cfg.async_cpu_offload:
                    a_cpu = a_init.clone().detach().requires_grad_(True)
                    b_cpu = b_init.clone().detach().requires_grad_(True)
                    cpu_d[name] = (a_cpu, b_cpu)
                    opt_params.extend([a_cpu, b_cpu])
                else:
                    opt_params.extend([a_dev, b_dev])

            self.dev_adapters.append(dev_d)
            if self.cfg.async_cpu_offload:
                self.cpu_adapters.append(cpu_d)
            self.optimizers.append(
                torch.optim.AdamW(
                    opt_params,
                    lr=self.cfg.lr,
                    weight_decay=self.cfg.weight_decay,
                )
            )

    def _adapter_bytes_per_session(self) -> int:
        if not self.dev_adapters:
            return 0
        return sum((a.numel() + b.numel()) * a.element_size() for a, b in self.dev_adapters[0].values())

    def _pack_step_batch(
        self,
        session_indices: list[int],
        step: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pack one episode per session in `session_indices` into a padded [B, T, 3] batch + mask."""
        arrs: list[torch.Tensor] = []
        plens: list[int] = []
        tlens: list[int] = []
        advs: list[float] = []

        for s_idx in session_indices:
            eps = self.sessions[s_idx].episodes
            ep = eps[step % len(eps)]
            px, plen = _episode_to_pixels(ep, self.cfg.max_seq_pixels, self.device)
            arrs.append(px[0])
            plens.append(plen)
            tlens.append(px.size(1) * 3)
            advs.append(float(ep.advantage))

        max_t = max(a.size(0) for a in arrs)
        bsz = len(arrs)
        packed_px = torch.zeros((bsz, max_t, 3), dtype=torch.float32, device=self.device)
        mask = torch.zeros((bsz, max_t * 3 - 1), dtype=torch.float32, device=self.device)
        for j, (a, plen, tlen, adv) in enumerate(zip(arrs, plens, tlens, advs)):
            packed_px[j, : a.size(0)] = a
            start = max(0, min(plen - 1, tlen - 2))
            end = tlen - 1
            mask[j, start:end] = adv
        return packed_px, mask

    def _evaluate_sessions(self, hooks_state: dict) -> dict[str, float]:
        losses: dict[str, float] = {}
        with torch.no_grad():
            for s_idx, sess in enumerate(self.sessions):
                hooks_state["batch_sessions"] = [s_idx]
                ep_batches = _batch_episodes(sess.episodes, self.cfg.max_seq_pixels, 1, self.device)
                losses[sess.session_id] = compute_episode_loss_batched(
                    self.model, ep_batches, num_loops=self.cfg.num_loops
                )
        return losses

    def _cpu_optimizer_step(
        self,
        s_idx: int,
        grads: list[tuple[Optional[torch.Tensor], Optional[torch.Tensor]]],
    ) -> None:
        """Runs on background CPU thread: applies clipped AdamW step to host master weights."""
        cpu_d = self.cpu_adapters[s_idx]
        params: list[torch.Tensor] = []
        for (a_cpu, b_cpu), (g_a, g_b) in zip(cpu_d.values(), grads):
            a_cpu.grad = g_a if g_a is not None else torch.zeros_like(a_cpu)
            b_cpu.grad = g_b if g_b is not None else torch.zeros_like(b_cpu)
            params.extend([a_cpu, b_cpu])
        if self.cfg.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(params, self.cfg.grad_clip_norm)
        self.optimizers[s_idx].step()
        self.optimizers[s_idx].zero_grad(set_to_none=True)

    def _sync_session_to_device(self, s_idx: int, pending: dict[int, Future]) -> None:
        """Ensure session s_idx's previous async CPU step finished, then sync updated weights to device."""
        fut = pending.pop(s_idx, None)
        if fut is not None:
            fut.result()
            if self.cfg.async_cpu_offload:
                with torch.no_grad():
                    for (a_dev, b_dev), (a_cpu, b_cpu) in zip(
                        self.dev_adapters[s_idx].values(),
                        self.cpu_adapters[s_idx].values(),
                    ):
                        a_dev.copy_(a_cpu)
                        b_dev.copy_(b_cpu)

    def train(
        self,
        steps: int = 8,
        stores: Optional[dict[str, TsukiOverlayStore]] = None,
    ) -> tuple[dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]], MultiSessionReport]:
        """Run `steps` packed multi-session training steps and return (overlays_by_session, report)."""
        t0 = time.perf_counter()
        if steps < 1:
            raise ValueError("steps must be >= 1.")

        was_training = self.model.training
        self.model.eval()
        orig_req_grad = {n: p.requires_grad for n, p in self.model.named_parameters()}
        for p in self.model.parameters():
            p.requires_grad_(False)

        hooks_state: dict[str, list[int]] = {"batch_sessions": []}
        scale = self.scale

        def _make_hook(layer_name: str):
            def _fwd(_mod, inp, out):
                s_list = hooks_state["batch_sessions"]
                if not s_list:
                    return out
                x = inp[0]
                bsz = x.size(0)
                if bsz != len(s_list):
                    raise RuntimeError(
                        f"Packed batch mismatch on {layer_name}: x.size(0)={bsz} vs sessions={len(s_list)}"
                    )
                x3 = x.float().reshape(bsz, -1, x.shape[-1])
                a_stk = torch.stack([self.dev_adapters[s][layer_name][0] for s in s_list], dim=0)
                b_stk = torch.stack([self.dev_adapters[s][layer_name][1] for s in s_list], dim=0)
                xb = torch.bmm(x3, b_stk.transpose(1, 2))
                delta = (torch.bmm(xb, a_stk.transpose(1, 2)) * scale).reshape_as(out)
                return out + delta.to(out.dtype)
            return _fwd

        hooks = [mod.register_forward_hook(_make_hook(name)) for name, mod in self.targets]
        pending: dict[int, Future] = {}
        executor = ThreadPoolExecutor(max_workers=1) if self.cfg.async_cpu_offload else None

        try:
            losses_before = self._evaluate_sessions(hooks_state)

            chunk_sz = max(1, int(self.cfg.max_packed_batch))
            num_sessions = len(self.sessions)

            for step in range(steps):
                for start in range(0, num_sessions, chunk_sz):
                    batch_s = list(range(start, min(num_sessions, start + chunk_sz)))
                    for s_idx in batch_s:
                        self._sync_session_to_device(s_idx, pending)

                    hooks_state["batch_sessions"] = batch_s
                    px, mask = self._pack_step_batch(batch_s, step)
                    out = self.model(pixel_values=px, num_loops=self.cfg.num_loops)
                    logits = out.logits.float().reshape(len(batch_s), -1, 256)[:, :-1]
                    tgt = (px * 255.0).round().clamp(0, 255).long().reshape(len(batch_s), -1)[:, 1:]
                    per_b = F.cross_entropy(logits.reshape(-1, 256), tgt.reshape(-1), reduction="none").view_as(mask)
                    denom = mask.abs().sum(dim=1).clamp_min(1e-8)
                    per_s_loss = (per_b * mask).sum(dim=1) / denom
                    per_s_loss.sum().backward()

                    if self.cfg.async_cpu_offload and executor is not None:
                        for s_idx in batch_s:
                            grads: list[tuple[Optional[torch.Tensor], Optional[torch.Tensor]]] = []
                            for a_dev, b_dev in self.dev_adapters[s_idx].values():
                                g_a = a_dev.grad.detach().to("cpu", copy=True) if a_dev.grad is not None else None
                                g_b = b_dev.grad.detach().to("cpu", copy=True) if b_dev.grad is not None else None
                                a_dev.grad = None
                                b_dev.grad = None
                                grads.append((g_a, g_b))
                            pending[s_idx] = executor.submit(self._cpu_optimizer_step, s_idx, grads)
                    else:
                        for s_idx in batch_s:
                            params = [t for pair in self.dev_adapters[s_idx].values() for t in pair]
                            if self.cfg.grad_clip_norm > 0:
                                torch.nn.utils.clip_grad_norm_(params, self.cfg.grad_clip_norm)
                            self.optimizers[s_idx].step()
                            self.optimizers[s_idx].zero_grad(set_to_none=True)

            # Drain all pending async CPU optimizer steps before final evaluation & export
            for s_idx in list(pending.keys()):
                self._sync_session_to_device(s_idx, pending)

            losses_after = self._evaluate_sessions(hooks_state)
            overlays = self.export_overlays()

            versions: dict[str, str] = {}
            if stores:
                for sess in self.sessions:
                    st = stores.get(sess.session_id)
                    if st is not None:
                        versions[sess.session_id] = st.save(
                            overlays[sess.session_id],
                            report_meta={
                                "session_id": sess.session_id,
                                "steps": steps,
                                "loss_before": losses_before[sess.session_id],
                                "loss_after": losses_after[sess.session_id],
                                "rank": self.cfg.rank,
                                "target_preset": self.cfg.target_preset,
                                "async_cpu_offload": self.cfg.async_cpu_offload,
                            },
                        )

            per_sess_bytes = self._adapter_bytes_per_session()
            total_opt_bytes = per_sess_bytes * 2 * num_sessions  # AdamW exp_avg + exp_avg_sq
            report = MultiSessionReport(
                num_sessions=num_sessions,
                steps=steps,
                session_losses_before=losses_before,
                session_losses_after=losses_after,
                adapter_bytes_per_session=per_sess_bytes,
                host_optimizer_bytes=total_opt_bytes if self.cfg.async_cpu_offload else 0,
                device_optimizer_bytes=0 if self.cfg.async_cpu_offload else total_opt_bytes,
                elapsed_s=time.perf_counter() - t0,
                versions=versions,
            )
            return overlays, report
        finally:
            if executor is not None:
                executor.shutdown(wait=True)
            for h in hooks:
                h.remove()
            for n, p in self.model.named_parameters():
                p.requires_grad_(orig_req_grad[n])
            if was_training:
                self.model.train()

    def export_overlays(self) -> dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]]:
        """Export per-session adapters as compact BF16/FP16 overlays compatible with merge_overlay()."""
        storage_dtype = torch.bfloat16 if self.cfg.overlay_dtype == "bfloat16" else torch.float16
        out: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
        src_list = self.cpu_adapters if self.cfg.async_cpu_offload else self.dev_adapters
        with torch.no_grad():
            for sess, ad in zip(self.sessions, src_list):
                ov: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
                for name, (a_mat, b_mat) in ad.items():
                    ov[name] = (
                        (a_mat.detach().cpu().float() * self.scale).to(storage_dtype).contiguous(),
                        b_mat.detach().cpu().to(storage_dtype).contiguous(),
                    )
                out[sess.session_id] = ov
        return out
