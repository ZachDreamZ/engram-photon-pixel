"""HyperPixel-v4 Architecture Breakthroughs (100% Pure PyTorch).

Implements four 2025-2026 research breakthroughs as modular, zero-overhead hooks
for HyperPixelBlock and PixelForCausalLM:
  1. Ouro Multi-Loop Latent Reasoning Supervision (ByteDance Seed, arXiv:2510.25741):
     Learned geometric survival exit gate across every recurrent pass with exit-weighted
     state mixing, uniform-prior KL regularization, and iterative refinement alignment.
  2. Canon Layers (Allen-Zhu, NeurIPS 2025, arXiv:2512.17351):
     Zero-initialized horizontal causal depthwise Conv1d (k=4) before attention and FFN/MoE.
  3. Qwen Gated Attention (Qiu et al., NeurIPS 2025, arXiv:2505.06708):
     Head-specific sigmoid gate applied to SDPA output before O-projection, mitigating
     attention sinks and improving 200k-254k long-context extrapolation.
  4. Value Residual Learning (ResFormer / SATFormer, arXiv:2605.03953):
     Per-KV-head learned residual mixing of layer-0 value vectors V1 into deeper layers.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_INSTALLED = False


class CanonLayer(nn.Module):
    """Horizontal causal depthwise Conv1d residual mixing (zero-initialized identity)."""

    def __init__(self, dim: int, kernel_size: int = 4):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.conv = nn.Conv1d(dim, dim, kernel_size=self.kernel_size, groups=dim, bias=True)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)
        self._cache = None

    def forward(
        self,
        x: torch.Tensor,
        use_cache: bool = False,
        reset_cache: bool = False,
        commit_cache: bool = True,
    ) -> torch.Tensor:
        xt = x.transpose(1, 2)
        k_pad = self.kernel_size - 1
        if use_cache:
            if reset_cache or self._cache is None or self._cache.size(0) != x.size(0) or self._cache.device != x.device:
                buf = torch.zeros((x.size(0), x.size(2), k_pad), device=x.device, dtype=x.dtype)
            else:
                buf = self._cache.to(dtype=x.dtype)
            cat = torch.cat([buf, xt], dim=2)
            y = self.conv(cat).transpose(1, 2)
            if commit_cache:
                self._cache = cat[:, :, -k_pad:].detach()
            return x + y
        y = self.conv(F.pad(xt, (k_pad, 0))).transpose(1, 2)
        return x + y


def _attach_v4_to_block(blk: nn.Module, config, is_first_layer: bool) -> None:
    h = config.hidden_size
    blk.is_first_layer = bool(is_first_layer)
    blk.gated_attn = bool(getattr(config, "gated_attn", False))
    blk.value_residual = bool(getattr(config, "value_residual", False))
    blk.canon_layers = bool(getattr(config, "canon_layers", False))
    blk._v4_ctx = {}

    if blk.gated_attn:
        blk.attn_gate = nn.Linear(h, blk.num_heads, bias=True)
        nn.init.zeros_(blk.attn_gate.weight)
        nn.init.constant_(blk.attn_gate.bias, 1.0)

    if blk.value_residual and blk.produce_kv and not blk.is_first_layer:
        blk.v_res_gate = nn.Parameter(torch.full((1, 1, blk.num_kv_heads, blk.head_dim // blk.head_dim), -2.0))
    else:
        blk.v_res_gate = None

    if blk.canon_layers:
        blk.canon_a = CanonLayer(h, kernel_size=4)
        blk.canon_c = CanonLayer(h, kernel_size=4)

    if not (blk.gated_attn or blk.value_residual or blk.canon_layers):
        return

    # Hook n1 for Canon-A (pre) and capturing h for Gated Attention (post)
    if blk.canon_layers:
        def _pre_n1(_mod, args):
            x = args[0]
            ctx = blk._v4_ctx
            x2 = blk.canon_a(
                x,
                use_cache=ctx.get("use_cache", False),
                reset_cache=ctx.get("reset_cache", False),
                commit_cache=ctx.get("commit_cache", True),
            )
            return (x2,) + args[1:]
        blk.n1.register_forward_pre_hook(_pre_n1)

    if blk.gated_attn:
        def _post_n1(_mod, _args, out):
            blk._v4_ctx["h_attn"] = out
            return out
        blk.n1.register_forward_hook(_post_n1)

        def _pre_proj(_mod, args):
            y = args[0]
            h_attn = blk._v4_ctx.pop("h_attn", None)
            if h_attn is not None:
                b, t, c = y.shape
                g = torch.sigmoid(blk.attn_gate(h_attn)).view(b, t, blk.num_heads, 1).to(y.dtype)
                y = (y.view(b, t, blk.num_heads, blk.head_dim) * g).view(b, t, c)
            return (y,) + args[1:]
        blk.proj.register_forward_pre_hook(_pre_proj)

    if blk.canon_layers:
        def _pre_n2(_mod, args):
            x = args[0]
            ctx = blk._v4_ctx
            x2 = blk.canon_c(
                x,
                use_cache=ctx.get("use_cache", False),
                reset_cache=ctx.get("reset_cache", False),
                commit_cache=ctx.get("commit_cache", True),
            )
            return (x2,) + args[1:]
        blk.n2.register_forward_pre_hook(_pre_n2)

    if blk.value_residual and blk.produce_kv:
        def _post_wkv(_mod, _args, out):
            k_new, v_new = out.chunk(2, dim=-1)
            if blk.is_first_layer:
                blk._v4_ctx["v1_out"] = v_new
                return out
            v1 = blk._v4_ctx.get("v1_in", None)
            if v1 is not None and blk.v_res_gate is not None:
                b, t, _ = v_new.shape
                v_4d = v_new.view(b, t, blk.num_kv_heads, blk.head_dim)
                v1_4d = v1.view(b, t, blk.num_kv_heads, blk.head_dim).to(v_new.dtype)
                lam = torch.sigmoid(blk.v_res_gate).to(v_new.dtype)
                v_new = ((1.0 - lam) * v_4d + lam * v1_4d).view(b, t, -1)
                return torch.cat([k_new, v_new], dim=-1)
            return out
        blk.wkv.register_forward_hook(_post_wkv)


def install_v4_hooks() -> None:
    """Install HyperPixel-v4 hooks onto HyperPixelBlock and PixelForCausalLM (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True

    from . import modeling_pixel as mp

    _orig_block_fwd = mp.HyperPixelBlock.forward
    _orig_model_init = mp.PixelForCausalLM.__init__
    _orig_run_coarse_once = mp.PixelForCausalLM._run_coarse_once
    _orig_run_coarse = mp.PixelForCausalLM._run_coarse
    _orig_collect_ponder = mp.PixelForCausalLM._collect_ponder_aux_loss

    def _v4_block_forward(self, x, shared_kv=None, past_kv=None, kv_quant="none", commit_kv=True, pos_offset=None):
        if hasattr(self, "_v4_ctx"):
            self._v4_ctx["use_cache"] = (pos_offset is not None) or (past_kv is not None)
            self._v4_ctx["reset_cache"] = (pos_offset == 0 and past_kv is None)
            self._v4_ctx["commit_cache"] = bool(commit_kv)
        return _orig_block_fwd(self, x, shared_kv=shared_kv, past_kv=past_kv, kv_quant=kv_quant, commit_kv=commit_kv, pos_offset=pos_offset)

    def _v4_model_init(self, config):
        _orig_model_init(self, config)
        self.value_residual = bool(getattr(config, "value_residual", False))
        self.ouro_loop_loss = bool(getattr(config, "ouro_loop_loss", False))
        self.ouro_kl_weight = float(getattr(config, "ouro_kl_weight", 0.02))
        self._last_ouro_loss = None
        if hasattr(self, "coarse_blocks"):
            for i, blk in enumerate(self.coarse_blocks):
                _attach_v4_to_block(blk, config, is_first_layer=(i == 0))
            if self.ouro_loop_loss and getattr(self, "coarse_loops", 1) > 1:
                self.ouro_exit_head = nn.Linear(config.hidden_size, 1, bias=True)
                nn.init.zeros_(self.ouro_exit_head.weight)
                nn.init.constant_(self.ouro_exit_head.bias, -0.5)

    def _v4_run_coarse_once(self, c, past_kvs=None, kv_quant="none", commit_kv=True, pos_offset=None):
        if not getattr(self, "value_residual", False):
            return _orig_run_coarse_once(self, c, past_kvs=past_kvs, kv_quant=kv_quant, commit_kv=commit_kv, pos_offset=pos_offset)
        # Thread V1 from coarse_blocks[0] to deeper blocks cleanly (compatible with gradient checkpointing)
        from torch.utils.checkpoint import checkpoint
        shared_kv = None
        new_kvs = [] if (commit_kv and (past_kvs is not None or not self.training)) else None
        streams = c.unsqueeze(2).expand(-1, -1, 4, -1).contiguous() if self.coarse_mhc else None
        hist = [c] if self.coarse_attn_res else None
        dflash_hiddens = [] if getattr(self, "dflash_enabled", False) else None
        v1 = None
        for idx, blk in enumerate(self.coarse_blocks):
            p_kv = None if past_kvs is None else past_kvs[idx]
            if self.coarse_mhc:
                mixed, x_in = self.coarse_mhc_layers[idx].mix_in(streams)
            else:
                x_in = c
            if hasattr(blk, "_v4_ctx"):
                blk._v4_ctx["v1_in"] = v1
            if self.gradient_checkpointing and self.training and past_kvs is None and pos_offset is None:
                if blk.produce_kv:
                    if v1 is not None and idx > 0:
                        def _ckpt_fn(_x, _v1, _b=blk):
                            _b._v4_ctx["v1_in"] = _v1
                            return _b(_x)
                        y, shared_kv = checkpoint(_ckpt_fn, x_in, v1, use_reentrant=False)
                    else:
                        y, shared_kv = checkpoint(blk, x_in, use_reentrant=False)
                else:
                    y, shared_kv = checkpoint(blk, x_in, shared_kv, use_reentrant=False)
            else:
                y, shared_kv = blk(x_in, shared_kv=shared_kv, past_kv=p_kv, kv_quant=kv_quant, commit_kv=commit_kv, pos_offset=pos_offset)
            if idx == 0 and hasattr(blk, "_v4_ctx"):
                v1 = blk._v4_ctx.get("v1_out", None)
            if self.coarse_mhc:
                streams = self.coarse_mhc_layers[idx].mix_out(mixed, y - x_in)
                c = streams.mean(dim=2)
            else:
                c = y
            if self.coarse_attn_res:
                hist.append(c)
                c = self.coarse_attn_res_layers[idx](hist)
            if dflash_hiddens is not None:
                dflash_hiddens.append(c.detach())
            if new_kvs is not None:
                new_kvs.append(shared_kv if blk.produce_kv else None)
        if dflash_hiddens is not None:
            self._last_coarse_hiddens = dflash_hiddens
        return c, new_kvs

    def _v4_run_coarse(self, c, past_kvs=None, kv_quant="none", num_loops=None, pos_offset=None):
        k_loops = getattr(self, "coarse_loops", 1) if num_loops is None else int(num_loops)
        use_ouro = bool(getattr(self, "ouro_loop_loss", False)) and hasattr(self, "ouro_exit_head") and k_loops > 1
        self._last_ouro_loss = None
        if not use_ouro:
            return _orig_run_coarse(self, c, past_kvs=past_kvs, kv_quant=kv_quant, num_loops=num_loops, pos_offset=pos_offset)

        has_elr = hasattr(self, "loop_step_embed")
        ngpt = getattr(self, "ngpt_coarse", False)
        last_loop_kv = getattr(self, "last_loop_kv", True)
        self._last_ponder_loss = None
        self._last_mean_loops = float(k_loops)

        u_in = mp._fp32_normalize(c) if ngpt else c
        state = u_in
        max_l = getattr(self, "coarse_max_loops", max(4, k_loops))
        budget_emb = self.loop_budget_embed.weight[min(k_loops, max_l)].view(1, 1, -1) if has_elr else None
        per_loop_kvs = [] if (not last_loop_kv and (past_kvs is not None or not self.training)) else None
        final_kvs = None
        ouro_states = []
        ouro_hazards = []

        for loop_i in range(k_loops):
            if has_elr:
                step_emb = self.loop_step_embed.weight[min(loop_i, max_l)].view(1, 1, -1)
                if loop_i == 0:
                    state = u_in + step_emb + budget_emb
                else:
                    delta = torch.sigmoid(self.loop_gate) * self.loop_alpha * (state - u_in)
                    state = u_in + delta + step_emb + budget_emb
            if ngpt:
                state = mp._fp32_normalize(state)

            if last_loop_kv:
                loop_past = past_kvs
                commit = (loop_i == k_loops - 1)
            else:
                loop_past = None if past_kvs is None else past_kvs[loop_i]
                commit = True

            prev_state = state
            pred_state, l_kvs = self._run_coarse_once(
                state, past_kvs=loop_past, kv_quant=kv_quant, commit_kv=commit, pos_offset=pos_offset
            )
            if getattr(self, "loop_rectified", False) and k_loops > 1:
                gamma = 1.0 / max(1, k_loops - loop_i)
                state = (1.0 - gamma) * prev_state + gamma * pred_state
            else:
                state = pred_state
            if last_loop_kv:
                if commit:
                    final_kvs = l_kvs
            elif per_loop_kvs is not None:
                per_loop_kvs.append(l_kvs)

            ouro_states.append(state)
            ouro_hazards.append(torch.sigmoid(self.ouro_exit_head(state.float())))

        surv = torch.ones_like(ouro_hazards[0])
        probs = []
        for r_i, hz in enumerate(ouro_hazards):
            if r_i == len(ouro_hazards) - 1:
                p_r = surv
            else:
                p_r = hz * surv
                surv = (surv * (1.0 - hz)).clamp_min(1e-6)
            probs.append(p_r)
        p_stack = torch.cat(probs, dim=-1).clamp_min(1e-6)
        p_stack = p_stack / p_stack.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        state_stack = torch.stack([s.float() for s in ouro_states], dim=-2)
        state = (p_stack.unsqueeze(-1) * state_stack).sum(dim=-2).to(state.dtype)

        if self.training:
            r_cnt = float(len(ouro_states))
            kl_unif = (p_stack * (p_stack.log() + math.log(r_cnt))).sum(dim=-1).mean()
            target_n = F.normalize(ouro_states[-1].detach().float(), dim=-1)
            refine_loss = 0.0
            for r_i in range(len(ouro_states) - 1):
                cur_n = F.normalize(ouro_states[r_i].float(), dim=-1)
                refine_loss = refine_loss + (p_stack[..., r_i] * (1.0 - (cur_n * target_n).sum(dim=-1))).mean()
            self._last_ouro_loss = self.ouro_kl_weight * kl_unif + 0.05 * refine_loss

        out_kvs = final_kvs if last_loop_kv else per_loop_kvs
        return self.coarse_norm(state), out_kvs

    def _v4_collect_ponder(self):
        pl = _orig_collect_ponder(self)
        ol = getattr(self, "_last_ouro_loss", None) if (getattr(self, "ouro_loop_loss", False) and self.training) else None
        self._last_ouro_loss = None
        if pl is not None and ol is not None:
            return pl + ol
        return pl if pl is not None else ol

    mp.HyperPixelBlock.forward = _v4_block_forward
    mp.PixelForCausalLM.__init__ = _v4_model_init
    mp.PixelForCausalLM._run_coarse_once = _v4_run_coarse_once
    mp.PixelForCausalLM._run_coarse = _v4_run_coarse
    mp.PixelForCausalLM._collect_ponder_aux_loss = _v4_collect_ponder
