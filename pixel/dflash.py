"""DFlash-2 Parallel Block-Diffusion Speculative Drafter for HyperPixel.

Implements DFlash (arXiv:2602.06036) + DFlash-2 (dynamic neighbor conv + Top-k
selector lattice):
  - Fuses hidden states from up to 5 target coarse layers as KV context
  - Runs a lightweight 2-layer block-diffusion drafter with causal depthwise Conv1d
    to propose an entire block of K future bytes/tokens in 1 parallel forward pass
  - Supports both training (`compute_loss`) and parallel drafting (`draft_block`)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modeling_pixel import RMSNorm, apply_rope


class _DFlashBlock(nn.Module):
    """Lightweight block-diffusion layer with short dynamic neighbor conv + cross-KV."""

    def __init__(self, dim: int, num_heads: int, eps: float = 1e-5):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.n_conv = RMSNorm(dim, eps=eps)
        self.dw_conv = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.n_self = RMSNorm(dim, eps=eps)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.o_self = nn.Linear(dim, dim, bias=False)
        self.n_cross = RMSNorm(dim, eps=eps)
        self.q_cross = nn.Linear(dim, dim, bias=False)
        self.kv_cross = nn.Linear(dim, 2 * dim, bias=False)
        self.o_cross = nn.Linear(dim, dim, bias=False)
        self.n_ff = RMSNorm(dim, eps=eps)
        self.w12 = nn.Linear(dim, 2 * (dim * 2), bias=False)
        self.w3 = nn.Linear(dim * 2, dim, bias=False)

    def forward(self, x: torch.Tensor, ctx_kv: torch.Tensor) -> torch.Tensor:
        b, k, d = x.shape
        # DFlash-2 dynamic neighbor conv (bidirectional within draft block)
        x = x + self.dw_conv(self.n_conv(x).transpose(1, 2)).transpose(1, 2)

        # Bidirectional self-attention within masked draft block
        h = self.n_self(x)
        q, k_t, v_t = self.qkv(h).chunk(3, dim=-1)
        q = apply_rope(q.view(b, k, self.num_heads, self.head_dim).transpose(1, 2))
        k_t = apply_rope(k_t.view(b, k, self.num_heads, self.head_dim).transpose(1, 2))
        v_t = v_t.view(b, k, self.num_heads, self.head_dim).transpose(1, 2)
        sa = F.scaled_dot_product_attention(q, k_t, v_t, is_causal=False)
        x = x + self.o_self(sa.transpose(1, 2).reshape(b, k, d))

        # Cross-attention to fused target hidden states (KV-injection)
        m = ctx_kv.size(1)
        qc = self.q_cross(self.n_cross(x)).view(b, k, self.num_heads, self.head_dim).transpose(1, 2)
        kc, vc = self.kv_cross(ctx_kv).chunk(2, dim=-1)
        kc = kc.view(b, m, self.num_heads, self.head_dim).transpose(1, 2)
        vc = vc.view(b, m, self.num_heads, self.head_dim).transpose(1, 2)
        ca = F.scaled_dot_product_attention(qc, kc, vc, is_causal=False)
        x = x + self.o_cross(ca.transpose(1, 2).reshape(b, k, d))

        u, vg = self.w12(self.n_ff(x)).chunk(2, dim=-1)
        return x + self.w3(u * F.silu(vg))


class DFlash2Drafter(nn.Module):
    """Parallel Block-Diffusion Speculative Drafter conditioned on fused target layers."""

    def __init__(
        self,
        target_dim: int,
        draft_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        num_fused_layers: int = 5,
        block_size: int = 8,
        vocab_size: int = 256,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.block_size = block_size
        self.vocab_size = vocab_size
        self.num_fused_layers = num_fused_layers

        self.ctx_proj = nn.Linear(target_dim * num_fused_layers, draft_dim, bias=False)
        self.ctx_norm = RMSNorm(draft_dim, eps=eps)
        self.tok_embed = nn.Embedding(vocab_size + 1, draft_dim)  # +1 for [MASK] token
        self.mask_id = vocab_size
        self.pos_embed = nn.Embedding(block_size, draft_dim)
        self.blocks = nn.ModuleList([_DFlashBlock(draft_dim, num_heads, eps=eps) for _ in range(num_layers)])
        self.out_norm = RMSNorm(draft_dim, eps=eps)
        self.lm_head = nn.Linear(draft_dim, vocab_size, bias=False)

    def fuse_target_features(self, layer_hiddens: list[torch.Tensor]) -> torch.Tensor:
        """Fuse up to `num_fused_layers` [B, M, D_target] tensors into [B, M, D_draft]."""
        if len(layer_hiddens) < self.num_fused_layers:
            pad = [layer_hiddens[-1]] * (self.num_fused_layers - len(layer_hiddens))
            sel = list(layer_hiddens) + pad
        else:
            step = max(1, len(layer_hiddens) // self.num_fused_layers)
            sel = layer_hiddens[::step][: self.num_fused_layers]
        return self.ctx_norm(self.ctx_proj(torch.cat(sel, dim=-1)))

    def forward_block(self, block_tokens: torch.Tensor, fused_ctx: torch.Tensor) -> torch.Tensor:
        """Predict logits [B, K, vocab_size] for a masked/partially-clean block in 1 pass."""
        b, k = block_tokens.shape
        pos = torch.arange(k, device=block_tokens.device)
        x = self.tok_embed(block_tokens) + self.pos_embed(pos).unsqueeze(0)
        for blk in self.blocks:
            x = blk(x, fused_ctx)
        return self.lm_head(self.out_norm(x))

    def compute_loss(self, layer_hiddens: list[torch.Tensor], target_bytes: torch.Tensor, mask_prob: float = 0.65) -> torch.Tensor:
        """Masked block-diffusion training objective on target byte blocks [B, K]."""
        fused_ctx = self.fuse_target_features(layer_hiddens)
        b, k = target_bytes.shape
        mask = torch.rand((b, k), device=target_bytes.device) < mask_prob
        mask[:, 0] = False  # anchor token 0 is clean
        noisy = torch.where(mask, torch.full_like(target_bytes, self.mask_id), target_bytes)
        logits = self.forward_block(noisy, fused_ctx)
        return F.cross_entropy(logits[mask].float(), target_bytes[mask].long()) if mask.any() else logits.sum() * 0.0

    @torch.no_grad()
    def draft_block(self, layer_hiddens: list[torch.Tensor], anchor_byte: torch.Tensor, top_k: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
        """Draft [B, block_size-1] future bytes + Top-k candidate lattice [B, block_size-1, top_k] in 1 pass."""
        fused_ctx = self.fuse_target_features(layer_hiddens)
        b = anchor_byte.size(0)
        inp = torch.full((b, self.block_size), self.mask_id, device=anchor_byte.device, dtype=torch.long)
        inp[:, 0] = anchor_byte.long()
        logits = self.forward_block(inp, fused_ctx)[:, 1:, :]  # [B, K-1, V]
        top_vals = logits.topk(min(top_k, self.vocab_size), dim=-1).indices
        return top_vals[..., 0], top_vals
