"""Pure-PyTorch O(1)-VRAM continual RL & self-distillation engine (Tsuki-style) for HyperPixel.

Implements:
  1. Multi-Scale HyperPixel Spine Targeting ("all_spine" across L1 local_blocks, L2 fine/mid_blocks,
     and L3 coarse_blocks — or "coarse_only" for L3 reasoning-only updates).
  2. Canary Null-Space Basis (Q_l): projects updates orthogonal to top general-knowledge
     activation directions so continual overnight updates preserve base capabilities.
  3. Method-B Batched Chunk-Local Token-Local VJP + Closed-Form Woodbury / Ridge Solve:
     streams waking-log episodes or RL rollouts in fixed micro-batches without storing O(T^2)
     cross-token attention backward graphs or Adam momentum/variance buffers.
     Accumulates only fixed-size sufficient statistics G_l in R^{k x k} and R_l in R^{d_out x k}
     (O(1) memory in dataset token count N), then solves (G_l + lambda I) C_l^T = R_l^T.
  4. Eckart-Young SVD rank compression into tiny BF16/FP16 low-rank overlays (A_l, B_l).
  5. Adaptive Bracketed Canary KL Ray Line Search + Eval Gate: expands upward when KL << max_kl
     and shrinks downward when KL > max_kl, guaranteeing KL(p_base || p_new) <= max_kl
     and target loss improvement before promoting an overlay.
  6. Zero-overhead in-place merge, atomic rollback, and multi-night rank-capped stacking.

100% pure PyTorch — zero CUDA/Triton kernels (Any-GPU: DirectML RX 590, CUDA T4, MPS, CPU).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoding import encode_text


@dataclass
class DreamEpisode:
    """A single waking-log interaction or RL rollout episode."""
    prompt: str
    response: str
    advantage: float = 1.0  # >0 reinforces response, <0 suppresses (e.g. failed tool / loop)
    kind: str = "correction"  # correction | tool_success | tool_recovery | rl_rollout


@dataclass
class TsukiConfig:
    """Configuration for a Tsuki O(1)-VRAM overnight dream pass."""
    nullspace_dim: int = 64          # k: dimension of Canary null-space basis Q_l
    canary_protect_rank: int = 32    # top-r Canary principal directions to orthogonalize against
    overlay_rank: int = 16           # SVD rank per target linear layer
    ridge_lambda: float = 1.0        # Woodbury/Ridge damping (G + lambda I)
    max_rel_step: float = 0.25       # base trust-region ray radius relative to ||W_l||_F
    max_canary_kl: float = 0.02      # hard KL budget (nats/byte) on Canary texts
    max_expand_steps: int = 8        # upward doubling steps when KL << max_canary_kl
    max_shrink_steps: int = 8        # downward halving steps when KL > max_canary_kl
    batch_size: int = 8              # fixed micro-batch size for O(1) batched streaming
    max_seq_pixels: int = 128        # max pixels per episode chunk (384 bytes)
    target_preset: str = "all_spine"  # "all_spine" (L1+L2+L3) | "coarse_only" (L3) | "custom"
    target_modules: tuple[str, ...] = ("w3",)  # used when target_preset in ("coarse_only", "custom")
    overlay_dtype: str = "bfloat16"  # compact storage dtype ("bfloat16" or "float16")
    num_loops: Optional[int] = None  # override HyperPixel-Loop count during dream
    max_stacked_rank: int = 64       # cap when stacking multiple nights (0 = uncapped)


@dataclass
class DreamReport:
    promoted: bool
    reason: str
    alpha: float
    canary_kl: float
    target_loss_before: float
    target_loss_after: float
    num_episodes: int
    total_response_bytes: int
    num_targets: int
    accumulator_bytes: int
    overlay_bytes: int
    elapsed_s: float
    version: Optional[str] = None


def _text_to_pixels(text: str, max_pixels: int, device: torch.device) -> torch.Tensor:
    """Encode UTF-8 text into [1, T, 3] RGB float tensor in [0, 1]."""
    px = encode_text(text)
    if px.size(0) > max_pixels:
        px = px[:max_pixels]
    if px.size(0) < 2:
        pad = torch.zeros((2 - px.size(0), 3), dtype=px.dtype)
        px = torch.cat([px, pad], dim=0)
    return px.unsqueeze(0).to(device=device)


def _episode_to_pixels(ep: DreamEpisode, max_pixels: int, device: torch.device) -> tuple[torch.Tensor, int]:
    """Encode prompt + response into [1, T, 3] and return (pixels, prompt_byte_len)."""
    p_bytes = ep.prompt.encode("utf-8", errors="ignore")
    r_bytes = ep.response.encode("utf-8", errors="ignore")
    full = p_bytes + r_bytes
    max_bytes = max_pixels * 3
    if len(full) > max_bytes:
        keep_r = min(len(r_bytes), max_bytes - min(len(p_bytes), max_bytes // 3))
        keep_p = max_bytes - keep_r
        p_slice = p_bytes[-keep_p:] if keep_p > 0 else b""
        r_slice = r_bytes[:keep_r]
        full = p_slice + r_slice
        prompt_len = len(p_slice)
    else:
        prompt_len = len(p_bytes)
    pad = (-len(full)) % 3
    if pad:
        full = full + (b"\x00" * pad)
    arr = torch.tensor(list(full), dtype=torch.float32, device=device).view(1, -1, 3) / 255.0
    if arr.size(1) < 2:
        arr = F.pad(arr, (0, 0, 0, 2 - arr.size(1)))
    return arr, prompt_len


def _batch_texts(texts: list[str], max_pixels: int, batch_size: int, device: torch.device) -> list[tuple[torch.Tensor, list[int]]]:
    """Pack texts into fixed-size padded [B, T, 3] micro-batches with valid byte lengths."""
    batches: list[tuple[torch.Tensor, list[int]]] = []
    bs = max(1, int(batch_size))
    for i in range(0, len(texts), bs):
        chunk = texts[i : i + bs]
        arrs = [_text_to_pixels(t, max_pixels, device)[0] for t in chunk]
        max_t = max(a.size(0) for a in arrs)
        lengths = [a.size(0) * 3 for a in arrs]
        px = torch.zeros((len(arrs), max_t, 3), dtype=torch.float32, device=device)
        for j, a in enumerate(arrs):
            px[j, :a.size(0)] = a
        batches.append((px, lengths))
    return batches


def _batch_episodes(episodes: list[DreamEpisode], max_pixels: int, batch_size: int, device: torch.device) -> list[tuple[torch.Tensor, torch.Tensor, int]]:
    """Pack episodes into fixed-size padded [B, T, 3] micro-batches with advantage response masks."""
    batches: list[tuple[torch.Tensor, torch.Tensor, int]] = []
    bs = max(1, int(batch_size))
    for i in range(0, len(episodes), bs):
        chunk = episodes[i : i + bs]
        arrs, plens, tlens = [], [], []
        for ep in chunk:
            a, plen = _episode_to_pixels(ep, max_pixels, device)
            arrs.append(a[0])
            plens.append(plen)
            tlens.append(a.size(1) * 3)
        max_t = max(a.size(0) for a in arrs)
        px = torch.zeros((len(arrs), max_t, 3), dtype=torch.float32, device=device)
        mask = torch.zeros((len(arrs), max_t * 3 - 1), dtype=torch.float32, device=device)
        resp_bytes = 0
        for j, (a, plen, tlen) in enumerate(zip(arrs, plens, tlens)):
            px[j, :a.size(0)] = a
            start = max(0, min(plen - 1, tlen - 2))
            end = tlen - 1
            mask[j, start:end] = float(chunk[j].advantage)
            resp_bytes += max(0, end - start)
        batches.append((px, mask, resp_bytes))
    return batches


def _iter_target_linears(model: nn.Module, cfg: TsukiConfig) -> list[tuple[str, nn.Linear]]:
    """Return ordered list of (qualified_name, nn.Linear) according to cfg.target_preset."""
    targets: list[tuple[str, nn.Linear]] = []
    if cfg.target_preset == "all_spine":
        if hasattr(model, "local_blocks"):
            for idx, blk in enumerate(model.local_blocks):
                if isinstance(getattr(blk, "pw_out", None), nn.Linear):
                    targets.append((f"local_blocks.{idx}.pw_out", blk.pw_out))
        if hasattr(model, "fine_blocks"):
            for idx, blk in enumerate(model.fine_blocks):
                if isinstance(getattr(blk, "w3", None), nn.Linear):
                    targets.append((f"fine_blocks.{idx}.w3", blk.w3))
        if hasattr(model, "mid_block") and isinstance(getattr(model.mid_block, "w3", None), nn.Linear):
            targets.append(("mid_block.w3", model.mid_block.w3))
        if hasattr(model, "coarse_blocks"):
            for idx, blk in enumerate(model.coarse_blocks):
                if isinstance(getattr(blk, "w3", None), nn.Linear):
                    targets.append((f"coarse_blocks.{idx}.w3", blk.w3))
                elif getattr(blk, "moe", None) is not None:
                    if isinstance(getattr(blk.moe, "shared_w3", None), nn.Linear):
                        targets.append((f"coarse_blocks.{idx}.moe.shared_w3", blk.moe.shared_w3))
                    if isinstance(getattr(blk.moe, "latent_out", None), nn.Linear):
                        targets.append((f"coarse_blocks.{idx}.moe.latent_out", blk.moe.latent_out))
    else:
        if not hasattr(model, "coarse_blocks"):
            raise ValueError("TsukiDreamer requires a HyperPixel model with coarse_blocks.")
        for idx, blk in enumerate(model.coarse_blocks):
            for attr in cfg.target_modules:
                mod = getattr(blk, attr, None)
                if isinstance(mod, nn.Linear):
                    targets.append((f"coarse_blocks.{idx}.{attr}", mod))
                elif attr == "w3" and getattr(blk, "moe", None) is not None:
                    if isinstance(getattr(blk.moe, "shared_w3", None), nn.Linear):
                        targets.append((f"coarse_blocks.{idx}.moe.shared_w3", blk.moe.shared_w3))
                    if isinstance(getattr(blk.moe, "latent_out", None), nn.Linear):
                        targets.append((f"coarse_blocks.{idx}.moe.latent_out", blk.moe.latent_out))

    if not targets:
        raise ValueError(f"No matching target linear modules found for preset={cfg.target_preset!r}.")
    return targets


@torch.no_grad()
def build_canary_nullspace(
    model: nn.Module,
    canary_texts: list[str],
    cfg: TsukiConfig,
    device: torch.device,
    canary_batches: Optional[list[tuple[torch.Tensor, list[int]]]] = None,
) -> tuple[dict[str, torch.Tensor], list[torch.Tensor]]:
    """Phase 0: Build per-layer Canary null-space basis Q_l AND baseline Canary logprobs in one pass."""
    was_training = model.training
    model.eval()
    targets = _iter_target_linears(model, cfg)
    batches = canary_batches if canary_batches is not None else _batch_texts(canary_texts, cfg.max_seq_pixels, cfg.batch_size, device)
    act_cov: dict[str, torch.Tensor] = {}
    hooks = []

    def _make_hook(name: str):
        def _hook(_mod, inputs):
            x = inputs[0].detach().float().reshape(-1, inputs[0].shape[-1])
            cov = x.t() @ x
            if name not in act_cov:
                act_cov[name] = cov.cpu()
            else:
                act_cov[name].add_(cov.cpu())
        return _hook

    for name, mod in targets:
        hooks.append(mod.register_forward_pre_hook(_make_hook(name)))

    base_lps: list[torch.Tensor] = []
    try:
        for px, _lengths in batches:
            logits = model(pixel_values=px, num_loops=cfg.num_loops).logits
            lp = F.log_softmax(logits.float(), dim=-1).reshape(px.size(0), -1, 256)
            base_lps.append(lp)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    bases: dict[str, torch.Tensor] = {}
    for name, mod in targets:
        d_in = mod.in_features
        k = min(cfg.nullspace_dim, d_in)
        cov = act_cov.get(name)
        if cov is None or cov.abs().max().item() == 0.0:
            g = torch.Generator(device="cpu").manual_seed(abs(hash(name)) % (2**31))
            q, _ = torch.linalg.qr(torch.randn(d_in, k, generator=g))
            bases[name] = q.to(device=device, dtype=torch.float32)
            continue

        cov = 0.5 * (cov + cov.t())
        _, evecs = torch.linalg.eigh(cov)
        protect = min(cfg.canary_protect_rank, max(0, d_in - k))
        avail = d_in - protect
        q_cols = evecs[:, :min(k, avail)].contiguous()
        bases[name] = q_cols.to(device=device, dtype=torch.float32)

    return bases, base_lps


@torch.no_grad()
def compute_canary_kl_batched(
    model: nn.Module,
    canary_batches: list[tuple[torch.Tensor, list[int]]],
    base_logprobs: list[torch.Tensor],
    num_loops: Optional[int] = None,
) -> float:
    """Exact mean KL(p_base || p_current) in nats/byte across batched Canary sequences."""
    total_kl = 0.0
    total_bytes = 0
    for (px, lengths), lp_base in zip(canary_batches, base_logprobs):
        logits = model(pixel_values=px, num_loops=num_loops).logits
        lp_cur = F.log_softmax(logits.float(), dim=-1).reshape(px.size(0), -1, 256)
        for i, L in enumerate(lengths):
            p_base = lp_base[i, :L].exp()
            kl = (p_base * (lp_base[i, :L] - lp_cur[i, :L])).sum(dim=-1)
            total_kl += kl.sum().item()
            total_bytes += L
    return max(0.0, total_kl / max(1, total_bytes))


@torch.no_grad()
def compute_episode_loss_batched(
    model: nn.Module,
    ep_batches: list[tuple[torch.Tensor, torch.Tensor, int]],
    num_loops: Optional[int] = None,
) -> float:
    """Mean advantage-weighted next-byte NLL across batched episode responses."""
    total_loss = 0.0
    total_weight = 0.0
    for px, mask, _ in ep_batches:
        logits = model(pixel_values=px, num_loops=num_loops).logits.float().reshape(px.size(0), -1, 256)[:, :-1]
        tgt = (px * 255.0).round().clamp(0, 255).long().reshape(px.size(0), -1)[:, 1:]
        per_b = F.cross_entropy(logits.reshape(-1, 256), tgt.reshape(-1), reduction="none").view_as(mask)
        total_loss += (per_b * mask).sum().item()
        total_weight += mask.abs().sum().item()
    return total_loss / max(1e-8, total_weight)


@torch.no_grad()
def compute_episode_loss(
    model: nn.Module,
    episodes: list[DreamEpisode],
    cfg: TsukiConfig,
    device: torch.device,
) -> float:
    """Convenience wrapper for evaluating episode loss."""
    batches = _batch_episodes(episodes, cfg.max_seq_pixels, cfg.batch_size, device)
    return compute_episode_loss_batched(model, batches, num_loops=cfg.num_loops)


def merge_overlay(model: nn.Module, overlay: dict[str, tuple[torch.Tensor, torch.Tensor]], scale: float = 1.0) -> None:
    """Merge low-rank BF16/FP16 overlay (A_l, B_l) directly into model weights in-place (0% serving overhead)."""
    if scale == 0.0:
        return
    named = dict(model.named_modules())
    with torch.no_grad():
        for name, (a_mat, b_mat) in overlay.items():
            mod = named.get(name)
            if mod is None or not isinstance(mod, nn.Linear):
                continue
            delta = (a_mat.to(mod.weight.device, dtype=torch.float32) @ b_mat.to(mod.weight.device, dtype=torch.float32)) * float(scale)
            mod.weight.data.add_(delta.to(mod.weight.dtype))


def unmerge_overlay(model: nn.Module, overlay: dict[str, tuple[torch.Tensor, torch.Tensor]], scale: float = 1.0) -> None:
    """Atomically revert a merged overlay in-place."""
    merge_overlay(model, overlay, scale=-float(scale))


def compress_delta_svd(
    delta_w: torch.Tensor,
    rank: int,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Eckart-Young optimal rank-r factorization delta_w ~ A @ B."""
    d_out, d_in = delta_w.shape
    r = min(rank, d_out, d_in)
    u, s, vh = torch.linalg.svd(delta_w.float(), full_matrices=False)
    u_r = u[:, :r]
    s_r = s[:r].sqrt()
    vh_r = vh[:r, :]
    a_mat = (u_r * s_r.unsqueeze(0)).to(dtype=dtype).contiguous()
    b_mat = (s_r.unsqueeze(1) * vh_r).to(dtype=dtype).contiguous()
    return a_mat, b_mat


def stack_overlays(
    overlays: list[dict[str, tuple[torch.Tensor, torch.Tensor]]],
    max_rank: int = 64,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Combine multiple nightly overlays into one, optionally SVD-compressing to max_rank."""
    if not overlays:
        return {}
    keys = list(overlays[0].keys())
    stacked: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for k in keys:
        a_list, b_list = [], []
        for ov in overlays:
            if k in ov:
                a_list.append(ov[k][0].float())
                b_list.append(ov[k][1].float())
        if not a_list:
            continue
        a_cat = torch.cat(a_list, dim=1)
        b_cat = torch.cat(b_list, dim=0)
        if max_rank > 0 and a_cat.size(1) > max_rank:
            stacked[k] = compress_delta_svd(a_cat @ b_cat, max_rank, dtype=dtype)
        else:
            stacked[k] = (a_cat.to(dtype=dtype).contiguous(), b_cat.to(dtype=dtype).contiguous())
    return stacked


class TsukiDreamer:
    """O(1)-VRAM continual RL & self-distillation engine for HyperPixel."""

    def __init__(self, model: nn.Module, cfg: Optional[TsukiConfig] = None):
        self.model = model
        self.cfg = cfg or TsukiConfig()
        self.device = next(model.parameters()).device

    def dream(
        self,
        episodes: list[DreamEpisode],
        canary_texts: list[str],
        store: Optional["TsukiOverlayStore"] = None,
    ) -> tuple[Optional[dict[str, tuple[torch.Tensor, torch.Tensor]]], DreamReport]:
        """Run a complete 4-stage Tsuki overnight dream pass and return (overlay, report)."""
        t0 = time.time()
        if not episodes:
            raise ValueError("At least one DreamEpisode is required.")
        if not canary_texts:
            raise ValueError("At least one canary_text is required to protect general capabilities.")

        was_training = self.model.training
        self.model.eval()
        orig_req_grad = {n: p.requires_grad for n, p in self.model.named_parameters()}
        for p in self.model.parameters():
            p.requires_grad_(False)

        targets = _iter_target_linears(self.model, self.cfg)
        storage_dtype = torch.bfloat16 if self.cfg.overlay_dtype == "bfloat16" else torch.float16

        try:
            # Pack into O(1)-VRAM fixed micro-batches
            canary_batches = _batch_texts(canary_texts, self.cfg.max_seq_pixels, self.cfg.batch_size, self.device)
            ep_batches = _batch_episodes(episodes, self.cfg.max_seq_pixels, self.cfg.batch_size, self.device)

            # --- Phase 0: Canary null-space basis Q_l & baseline Canary logprobs (single pass!) ---
            q_bases, base_canary_lp = build_canary_nullspace(
                self.model, canary_texts, self.cfg, self.device, canary_batches=canary_batches
            )

            # --- Phase 1 & 2: O(1)-VRAM Sufficient Statistics Accumulation (G_l, R_l) ---
            g_acc: dict[str, torch.Tensor] = {}
            r_acc: dict[str, torch.Tensor] = {}
            for name, mod in targets:
                k = q_bases[name].size(1)
                g_acc[name] = torch.zeros((k, k), device=self.device, dtype=torch.float32)
                r_acc[name] = torch.zeros((mod.out_features, k), device=self.device, dtype=torch.float32)

            total_resp_bytes = 0
            total_loss_num = 0.0
            total_loss_den = 0.0
            hooks = []

            def _make_fwd_hook(name: str):
                def _fwd(_mod, inputs, output):
                    x_det = inputs[0].detach().float().reshape(-1, inputs[0].shape[-1])
                    if output.requires_grad:
                        def _bwd_tensor(grad):
                            gy = grad.detach().float().reshape(-1, grad.shape[-1])
                            z = x_det @ q_bases[name]
                            g_acc[name].add_(z.t() @ z)
                            r_acc[name].add_((-gy).t() @ z)
                        output.register_hook(_bwd_tensor)
                return _fwd

            for name, mod in targets:
                mod.weight.requires_grad_(True)
                hooks.append(mod.register_forward_hook(_make_fwd_hook(name)))

            # Method-B Token-Local VJP: cut O(T^2) cross-token attention backward
            attn_hooks = []
            if hasattr(self.model, "coarse_blocks"):
                for blk in self.model.coarse_blocks:
                    attn_hooks.append(blk.proj.register_forward_hook(lambda _m, _i, o: o.detach()))

            try:
                for px, mask, r_bytes in ep_batches:
                    total_resp_bytes += r_bytes
                    out = self.model(pixel_values=px, num_loops=self.cfg.num_loops)
                    logits = out.logits.float().reshape(px.size(0), -1, 256)[:, :-1]
                    tgt = (px * 255.0).round().clamp(0, 255).long().reshape(px.size(0), -1)[:, 1:]
                    per_b = F.cross_entropy(logits.reshape(-1, 256), tgt.reshape(-1), reduction="none").view_as(mask)
                    w_sum = max(1e-8, mask.abs().sum().item())
                    loss_sum = (per_b * mask).sum()
                    total_loss_num += loss_sum.item()
                    total_loss_den += w_sum
                    (loss_sum / w_sum).backward()

                    for _, mod in targets:
                        mod.weight.grad = None
            finally:
                for h in hooks + attn_hooks:
                    h.remove()
                for _, mod in targets:
                    mod.weight.requires_grad_(False)
                    mod.weight.grad = None

            target_loss_before = total_loss_num / max(1e-8, total_loss_den)

            # --- Phase 3: Closed-Form Woodbury / Ridge Solve + Trust-Region Normalization + SVD ---
            raw_overlay: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            acc_bytes = 0
            ov_bytes = 0
            for name, mod in targets:
                g_mat = g_acc[name]
                r_mat = r_acc[name]
                q_mat = q_bases[name]
                acc_bytes += (g_mat.numel() + r_mat.numel() + q_mat.numel()) * 4

                k = g_mat.size(0)
                trace_scale = max(1e-6, g_mat.diagonal().mean().item())
                lam = float(self.cfg.ridge_lambda) * trace_scale
                lhs = g_mat + lam * torch.eye(k, device=self.device, dtype=torch.float32)
                c_t = torch.linalg.solve(lhs, r_mat.t())
                delta_w = c_t.t() @ q_mat.t()

                dw_norm = delta_w.norm().item()
                if dw_norm > 1e-12:
                    w_norm = max(1e-6, mod.weight.detach().float().norm().item())
                    delta_w = delta_w * (float(self.cfg.max_rel_step) * w_norm / dw_norm)

                a_mat, b_mat = compress_delta_svd(delta_w, self.cfg.overlay_rank, dtype=storage_dtype)
                raw_overlay[name] = (a_mat.cpu(), b_mat.cpu())
                ov_bytes += (a_mat.numel() + b_mat.numel()) * a_mat.element_size()

            # --- Phase 4: Adaptive Bracketed Canary KL Ray Line Search + Eval Gate ---
            best_alpha = 0.0
            best_kl = 0.0
            best_loss = target_loss_before

            def _probe(alpha_val: float) -> tuple[float, float]:
                merge_overlay(self.model, raw_overlay, scale=alpha_val)
                kl_v = compute_canary_kl_batched(self.model, canary_batches, base_canary_lp, num_loops=self.cfg.num_loops)
                tl_v = compute_episode_loss_batched(self.model, ep_batches, num_loops=self.cfg.num_loops)
                unmerge_overlay(self.model, raw_overlay, scale=alpha_val)
                return kl_v, tl_v

            a = 1.0
            kl, tl = _probe(a)
            if kl <= self.cfg.max_canary_kl and tl < best_loss:
                best_alpha, best_kl, best_loss = a, kl, tl
                # Bracket upward while safely inside Canary KL budget and loss keeps dropping
                for _ in range(self.cfg.max_expand_steps):
                    a_next = a * 2.0
                    kl_n, tl_n = _probe(a_next)
                    if kl_n <= self.cfg.max_canary_kl and tl_n < best_loss:
                        best_alpha, best_kl, best_loss = a_next, kl_n, tl_n
                        a = a_next
                    else:
                        # One midpoint refinement between best_alpha and a_next
                        a_mid = 0.5 * (best_alpha + a_next)
                        kl_m, tl_m = _probe(a_mid)
                        if kl_m <= self.cfg.max_canary_kl and tl_m < best_loss:
                            best_alpha, best_kl, best_loss = a_mid, kl_m, tl_m
                        break
            else:
                # Shrink downward until inside Canary KL budget with improved target loss
                for _ in range(self.cfg.max_shrink_steps):
                    a *= 0.5
                    kl, tl = _probe(a)
                    if kl <= self.cfg.max_canary_kl and tl < best_loss:
                        best_alpha, best_kl, best_loss = a, kl, tl
                        break

            elapsed = time.time() - t0
            if best_alpha <= 0.0:
                report = DreamReport(
                    promoted=False,
                    reason=f"Rejected by eval gate (no alpha met KL <= {self.cfg.max_canary_kl} with lower target loss)",
                    alpha=0.0,
                    canary_kl=0.0,
                    target_loss_before=target_loss_before,
                    target_loss_after=target_loss_before,
                    num_episodes=len(episodes),
                    total_response_bytes=total_resp_bytes,
                    num_targets=len(targets),
                    accumulator_bytes=acc_bytes,
                    overlay_bytes=ov_bytes,
                    elapsed_s=elapsed,
                )
                return None, report

            final_overlay = {
                name: ((a_m * float(best_alpha)).to(storage_dtype), b_m)
                for name, (a_m, b_m) in raw_overlay.items()
            }

            version = None
            if store is not None:
                version = store.save(final_overlay, report_meta={
                    "alpha": best_alpha,
                    "canary_kl": best_kl,
                    "target_loss_before": target_loss_before,
                    "target_loss_after": best_loss,
                    "num_episodes": len(episodes),
                    "total_response_bytes": total_resp_bytes,
                    "overlay_rank": self.cfg.overlay_rank,
                    "target_preset": self.cfg.target_preset,
                })

            report = DreamReport(
                promoted=True,
                reason="Promoted: target loss improved within Canary KL budget",
                alpha=best_alpha,
                canary_kl=best_kl,
                target_loss_before=target_loss_before,
                target_loss_after=best_loss,
                num_episodes=len(episodes),
                total_response_bytes=total_resp_bytes,
                num_targets=len(targets),
                accumulator_bytes=acc_bytes,
                overlay_bytes=ov_bytes,
                elapsed_s=elapsed,
                version=version,
            )
            return final_overlay, report
        finally:
            for n, p in self.model.named_parameters():
                p.requires_grad_(orig_req_grad[n])
            if was_training:
                self.model.train()


class TsukiOverlayStore:
    """Versioned on-disk overlay store with 14-gen rotation, stacking, and rollback."""

    def __init__(self, root_dir: str | Path, max_generations: int = 14):
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_generations = max_generations
        self.manifest_path = self.root / "manifest.json"

    def _load_manifest(self) -> dict:
        if self.manifest_path.exists():
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return {"active": None, "history": []}

    def _save_manifest(self, data: dict) -> None:
        self.manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def save(self, overlay: dict[str, tuple[torch.Tensor, torch.Tensor]], report_meta: dict) -> str:
        manifest = self._load_manifest()
        ver = f"night_{len(manifest['history']) + 1:04d}_{int(time.time())}"
        ov_path = self.root / f"{ver}.pt"
        torch.save({"overlay": overlay, "meta": report_meta, "version": ver}, ov_path)
        manifest["history"].append({"version": ver, "path": str(ov_path), "meta": report_meta})
        manifest["active"] = ver
        while len(manifest["history"]) > self.max_generations:
            old = manifest["history"].pop(0)
            old_p = Path(old["path"])
            if old_p.exists():
                old_p.unlink()
        self._save_manifest(manifest)
        return ver

    def load(self, version: Optional[str] = None) -> tuple[str, dict[str, tuple[torch.Tensor, torch.Tensor]], dict]:
        manifest = self._load_manifest()
        target_ver = version or manifest.get("active")
        if not target_ver:
            raise FileNotFoundError("No active Tsuki overlay in store.")
        for entry in manifest["history"]:
            if entry["version"] == target_ver:
                payload = torch.load(entry["path"], map_location="cpu", weights_only=False)
                return target_ver, payload["overlay"], payload.get("meta", {})
        raise FileNotFoundError(f"Overlay version '{target_ver}' not found.")

    def rollback(self) -> Optional[str]:
        """Point active pointer back to the previous generation (returns new active version or None)."""
        manifest = self._load_manifest()
        if not manifest["history"]:
            return None
        cur = manifest.get("active")
        versions = [e["version"] for e in manifest["history"]]
        if cur in versions:
            idx = versions.index(cur)
            new_active = versions[idx - 1] if idx > 0 else None
        else:
            new_active = versions[-1]
        manifest["active"] = new_active
        self._save_manifest(manifest)
        return new_active
