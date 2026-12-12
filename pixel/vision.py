"""Pure-PyTorch Multimodal Vision Stem & Connector for HyperPixel-MM (Text + Image).

Implements 2025-2026 published VLM architecture components without external dependencies:
  - 2D Rotary Position Embeddings (2D-RoPE) + RMSNorm + SwiGLU ViT blocks (Qwen2.5-VL, arXiv:2502.13923)
  - Multi-layer intermediate+final ViT feature fusion + 2x2 spatial attention pooling
    + SwiGLU connector with <im_start>/<im_end> boundary tokens (Jina-VLM, arXiv:2512.04032)
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .modeling_pixel import RMSNorm


_ROPE_2D_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def apply_2d_rope(x: torch.Tensor, grid_h: int, grid_w: int, theta: float = 10000.0) -> torch.Tensor:
    """Apply 2D Rotary Position Embeddings to [B, H, N, D] where N = grid_h * grid_w."""
    _, _, n, head_dim = x.shape
    if n != grid_h * grid_w:
        raise ValueError(f"Token count {n} does not match grid {grid_h}x{grid_w}")
    if head_dim % 4 != 0:
        raise ValueError(f"2D-RoPE requires head_dim divisible by 4, got {head_dim}")

    quarter = head_dim // 4
    key = (grid_h, grid_w, head_dim, float(theta), str(x.device), x.dtype)
    cached = _ROPE_2D_CACHE.get(key)
    if cached is None:
        freqs = 1.0 / (theta ** (torch.arange(0, quarter, device=x.device, dtype=torch.float32) / quarter))
        ys = torch.arange(grid_h, device=x.device, dtype=torch.float32)
        xs = torch.arange(grid_w, device=x.device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        ang_y = torch.outer(gy.reshape(-1), freqs)
        ang_x = torch.outer(gx.reshape(-1), freqs)
        angles = torch.cat([ang_y, ang_x], dim=-1)  # [N, head_dim // 2]
        cos_t = angles.cos()[None, None].to(x.dtype)
        sin_t = angles.sin()[None, None].to(x.dtype)
        if len(_ROPE_2D_CACHE) > 32:
            _ROPE_2D_CACHE.clear()
        _ROPE_2D_CACHE[key] = (cos_t, sin_t)
    else:
        cos_t, sin_t = cached

    half = head_dim // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos_t - x2 * sin_t, x1 * sin_t + x2 * cos_t], dim=-1)


class VisionBlock(nn.Module):
    """Qwen2.5-VL-style ViT block: RMSNorm + 2D-RoPE Bidirectional SDPA + SwiGLU."""

    def __init__(self, dim: int, num_heads: int, intermediate_size: int, eps: float = 1e-5):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"vision_hidden_size ({dim}) must divide by vision_num_heads ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.n1 = RMSNorm(dim, eps=eps)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.n2 = RMSNorm(dim, eps=eps)
        self.w12 = nn.Linear(dim, 2 * intermediate_size, bias=False)
        self.w3 = nn.Linear(intermediate_size, dim, bias=False)

    def forward(self, x: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        b, n, d = x.shape
        h_in = self.n1(x)
        q, k, v = self.qkv(h_in).chunk(3, dim=-1)
        q = q.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        if self.head_dim % 4 == 0:
            q = apply_2d_rope(q, grid_h, grid_w)
            k = apply_2d_rope(k, grid_h, grid_w)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.o_proj(attn.transpose(1, 2).reshape(b, n, d))
        u, v_ff = self.w12(self.n2(x)).chunk(2, dim=-1)
        return x + self.w3(u * F.silu(v_ff))


class VisionPatchEncoder(nn.Module):
    """Pure-PyTorch 2D-RoPE ViT patch stem returning mid + final layer representations."""

    def __init__(
        self,
        hidden_size: int = 384,
        num_layers: int = 6,
        num_heads: int = 6,
        intermediate_size: int = 1024,
        patch_size: int = 14,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.patch_size = patch_size
        self.patch_embed = nn.Conv2d(3, hidden_size, kernel_size=patch_size, stride=patch_size, bias=False)
        self.blocks = nn.ModuleList([
            VisionBlock(hidden_size, num_heads, intermediate_size, eps=eps)
            for _ in range(num_layers)
        ])
        self.norm_mid = RMSNorm(hidden_size, eps=eps)
        self.norm_last = RMSNorm(hidden_size, eps=eps)
        self.mid_idx = max(0, (num_layers - 1) // 2)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        """Encode [B, 3, H, W] -> ([B, N, 2*d_vis], grid_h, grid_w)."""
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"Expected images [B, 3, H, W], got {tuple(images.shape)}")
        # Normalize uint8 [0..255] or float [0..1] into [-1, 1] safely
        x_img = images.float()
        if x_img.numel() > 0 and x_img.max() > 1.5:
            x_img = x_img / 127.5 - 1.0
        else:
            x_img = x_img * 2.0 - 1.0
        x_img = x_img.to(self.patch_embed.weight.dtype)

        feats = self.patch_embed(x_img)  # [B, d_vis, Gh, Gw]
        b, d, gh, gw = feats.shape
        tokens = feats.flatten(2).transpose(1, 2)  # [B, Gh*Gw, d_vis]

        h_mid = tokens
        for idx, blk in enumerate(self.blocks):
            tokens = blk(tokens, gh, gw)
            if idx == self.mid_idx:
                h_mid = tokens

        h_concat = torch.cat([self.norm_mid(h_mid), self.norm_last(tokens)], dim=-1)
        return h_concat, gh, gw


class VisionLanguageConnector(nn.Module):
    """Jina-VLM-style 2x2 neighborhood attention pooling + SwiGLU projection + boundary tokens."""

    def __init__(self, d_vis: int, d_lm: int, pool_size: int = 2, eps: float = 1e-5):
        super().__init__()
        self.d_vis = d_vis
        self.d_in = 2 * d_vis
        self.d_lm = d_lm
        self.pool_size = pool_size

        self.q_proj = nn.Linear(self.d_in, d_vis, bias=False)
        self.k_proj = nn.Linear(self.d_in, d_vis, bias=False)
        self.v_proj = nn.Linear(self.d_in, self.d_in, bias=False)
        self.o_proj = nn.Linear(self.d_in, d_vis, bias=False)
        self.pool_norm = RMSNorm(d_vis, eps=eps)

        # SwiGLU projection into LM coarse hidden_size
        swiglu_dim = max(d_lm, int(d_lm * 2))
        self.w12 = nn.Linear(d_vis, 2 * swiglu_dim, bias=False)
        self.w3 = nn.Linear(swiglu_dim, d_lm, bias=False)
        self.out_norm = RMSNorm(d_lm, eps=eps)

        # Learnable <im_start>, <im_end>, and multi-view 3D index embeddings (zero-init for 2D compat)
        self.im_start = nn.Parameter(torch.zeros(1, 1, d_lm))
        self.im_end = nn.Parameter(torch.zeros(1, 1, d_lm))
        self.view_embed = nn.Parameter(torch.zeros(16, d_lm))
        self.temporal_embed = nn.Parameter(torch.zeros(64, d_lm))
        nn.init.normal_(self.im_start, std=0.02)
        nn.init.normal_(self.im_end, std=0.02)

    def forward(self, h_concat: torch.Tensor, grid_h: int, grid_w: int, num_views: int = 1, is_video: bool = False) -> torch.Tensor:
        """Pool [B, Gh*Gw, 2*d_vis] -> [B, N_pooled + 2, d_lm] with <im_start>/<im_end>."""
        b, _, d2 = h_concat.shape
        p = self.pool_size
        x = h_concat.view(b, grid_h, grid_w, d2)

        # Pad grid if not divisible by pool_size
        pad_h = (p - grid_h % p) % p
        pad_w = (p - grid_w % p) % p
        if pad_h or pad_w:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
        gh_p, gw_p = x.shape[1] // p, x.shape[2] // p

        # [B, gh_p, gw_p, p*p, 2*d_vis]
        patches = (
            x.view(b, gh_p, p, gw_p, p, d2)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(b, gh_p * gw_p, p * p, d2)
        )
        queries = patches.mean(dim=2, keepdim=True)  # [B, M, 1, 2*d_vis]

        q = self.q_proj(queries)                     # [B, M, 1, d_vis]
        k = self.k_proj(patches)                     # [B, M, p*p, d_vis]
        v = self.v_proj(patches)                     # [B, M, p*p, 2*d_vis]

        scale = 1.0 / math.sqrt(self.d_vis)
        attn = torch.softmax((q @ k.transpose(-2, -1)).float() * scale, dim=-1).to(v.dtype)
        pooled = self.pool_norm(self.o_proj((attn @ v).squeeze(2)))  # [B, M, d_vis]

        u, v_gate = self.w12(pooled).chunk(2, dim=-1)
        vis_tokens = self.out_norm(self.w3(u * F.silu(v_gate)))  # [B*V, M, d_lm]
        if num_views > 1 and b % num_views == 0:
            bsz = b // num_views
            table = self.temporal_embed if is_video else self.view_embed
            if num_views <= table.size(0):
                idx_emb = table[:num_views]
            else:
                idx_emb = F.interpolate(
                    table.t().unsqueeze(0), size=num_views, mode="linear", align_corners=True
                ).squeeze(0).t()
            v_emb = idx_emb.view(1, num_views, 1, self.d_lm).to(vis_tokens.dtype)
            vis_tokens = (vis_tokens.view(bsz, num_views, -1, self.d_lm) + v_emb).view(b, -1, self.d_lm)

        return torch.cat([
            self.im_start.expand(b, 1, -1),
            vis_tokens,
            self.im_end.expand(b, 1, -1),
        ], dim=1)


class _AdaLNBlock(nn.Module):
    """Lightweight AdaLN-conditioned DiT/Patch block for PixelImageFlowHead."""

    def __init__(self, dim: int, num_heads: int, eps: float = 1e-5):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.n1 = RMSNorm(dim, eps=eps)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.n2 = RMSNorm(dim, eps=eps)
        self.w12 = nn.Linear(dim, 2 * (dim * 2), bias=False)
        self.w3 = nn.Linear(dim * 2, dim, bias=False)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 4 * dim, bias=True))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
        b, n, d = x.shape
        shift1, scale1, shift2, scale2 = self.ada(cond).unsqueeze(1).chunk(4, dim=-1)
        h1 = self.n1(x) * (1.0 + scale1) + shift1
        q, k, v = self.qkv(h1).chunk(3, dim=-1)
        q = q.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        if self.head_dim % 4 == 0:
            q = apply_2d_rope(q, gh, gw)
            k = apply_2d_rope(k, gh, gw)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.o_proj(attn.transpose(1, 2).reshape(b, n, d))
        h2 = self.n2(x) * (1.0 + scale2) + shift2
        u, vg = self.w12(h2).chunk(2, dim=-1)
        return x + self.w3(u * F.silu(vg))


class PixelImageFlowHead(nn.Module):
    """Pure-PyTorch Rectified Flow-Matching pixel generator (JiT / PixelFlow style).

    Generates RGB images [B, 3, H, W] in 8-16 Euler steps conditioned on a single
    coarse LM hidden state [B, d_lm], consuming 0 context tokens during generation.
    """

    def __init__(
        self,
        d_lm: int,
        image_size: int = 64,
        patch_size: int = 8,
        dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        eps: float = 1e-5,
    ):
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(f"image_size ({image_size}) must divide by patch_size ({patch_size})")
        self.image_size = image_size
        self.patch_size = patch_size
        self.grid = image_size // patch_size
        patch_dim = 3 * patch_size * patch_size

        self.cond_proj = nn.Linear(d_lm, dim, bias=False)
        self.t_embed = nn.Sequential(nn.Linear(64, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.patch_in = nn.Linear(patch_dim, dim, bias=False)
        self.blocks = nn.ModuleList([_AdaLNBlock(dim, num_heads, eps=eps) for _ in range(num_layers)])
        self.out_norm = RMSNorm(dim, eps=eps)
        self.patch_out = nn.Linear(dim, patch_dim, bias=True)
        nn.init.zeros_(self.patch_out.weight)
        nn.init.zeros_(self.patch_out.bias)

    @staticmethod
    def _timestep_sinusoid(t: torch.Tensor, dim: int = 64) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        ang = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([ang.sin(), ang.cos()], dim=-1)

    def _patchify(self, img: torch.Tensor) -> torch.Tensor:
        b, c, h, w = img.shape
        p = self.patch_size
        gh, gw = h // p, w // p
        return img.view(b, c, gh, p, gw, p).permute(0, 2, 4, 1, 3, 5).reshape(b, gh * gw, c * p * p)

    def _unpatchify(self, tokens: torch.Tensor) -> torch.Tensor:
        b = tokens.size(0)
        p, g = self.patch_size, self.grid
        return tokens.view(b, g, g, 3, p, p).permute(0, 3, 1, 4, 2, 5).reshape(b, 3, g * p, g * p)

    def forward_velocity(self, x_t: torch.Tensor, t: torch.Tensor, cond_lm: torch.Tensor) -> torch.Tensor:
        c = self.cond_proj(cond_lm) + self.t_embed(self._timestep_sinusoid(t).to(cond_lm.dtype))
        tok = self.patch_in(self._patchify(x_t))
        for blk in self.blocks:
            tok = blk(tok, c, self.grid, self.grid)
        return self._unpatchify(self.patch_out(self.out_norm(tok)))

    def compute_loss(self, target_images: torch.Tensor, cond_lm: torch.Tensor) -> torch.Tensor:
        if target_images.shape[-2:] != (self.image_size, self.image_size):
            target_images = F.interpolate(target_images.float(), size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        x1 = target_images.float() / 127.5 - 1.0 if target_images.max() > 1.5 else target_images.float() * 2.0 - 1.0
        x1 = x1.to(cond_lm.dtype)
        x0 = torch.randn_like(x1)
        t = torch.rand(x1.size(0), device=x1.device, dtype=x1.dtype)
        t_view = t.view(-1, 1, 1, 1)
        x_t = (1.0 - t_view) * x0 + t_view * x1
        v_target = x1 - x0
        v_pred = self.forward_velocity(x_t, t, cond_lm)
        return F.mse_loss(v_pred.float(), v_target.float())

    @torch.no_grad()
    def sample(self, cond_lm: torch.Tensor, steps: int = 12) -> torch.Tensor:
        b = cond_lm.size(0)
        x = torch.randn((b, 3, self.image_size, self.image_size), device=cond_lm.device, dtype=cond_lm.dtype)
        dt = 1.0 / max(1, steps)
        for i in range(steps):
            t = torch.full((b,), i * dt, device=cond_lm.device, dtype=cond_lm.dtype)
            x = x + dt * self.forward_velocity(x, t, cond_lm)
        return ((x.float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)


class _AudioBlock(nn.Module):
    """Bidirectional Transformer block for 16 kHz PCM16 audio patches."""

    def __init__(self, hidden_size: int, num_heads: int, eps: float = 1e-5):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.n1 = RMSNorm(hidden_size, eps=eps)
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.n2 = RMSNorm(hidden_size, eps=eps)
        ffn = max(hidden_size * 2, int(hidden_size * 8 / 3))
        self.w12 = nn.Linear(hidden_size, 2 * ffn, bias=False)
        self.w3 = nn.Linear(ffn, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        h1 = self.n1(x)
        q, k, v = self.qkv(h1).chunk(3, dim=-1)
        q = q.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.o_proj(attn.transpose(1, 2).reshape(b, n, d))
        u, vg = self.w12(self.n2(x)).chunk(2, dim=-1)
        return x + self.w3(u * F.silu(vg))


class AudioPatchEncoder(nn.Module):
    """Pure-PyTorch 16 kHz mono PCM16 / float32 audio encoder for HyperPixel-Omni.

    Packs raw waveform [B, N_samples] into fixed-duration patches (default 320 samples = 20 ms
    at 16 kHz), runs bidirectional attention, projects to d_lm, and wraps with <aud_start>/<aud_end>.
    """

    def __init__(
        self,
        d_lm: int,
        patch_samples: int = 320,
        hidden_size: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        max_patches: int = 1024,
        eps: float = 1e-5,
    ):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(f"audio hidden_size ({hidden_size}) must divide by num_heads ({num_heads})")
        self.patch_samples = int(patch_samples)
        self.hidden_size = int(hidden_size)
        self.d_lm = int(d_lm)
        self.max_patches = int(max_patches)

        self.patch_proj = nn.Linear(self.patch_samples, self.hidden_size, bias=False)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.max_patches, self.hidden_size))
        nn.init.normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList([_AudioBlock(self.hidden_size, num_heads, eps=eps) for _ in range(num_layers)])
        self.enc_norm = RMSNorm(self.hidden_size, eps=eps)

        swiglu_dim = max(d_lm, int(d_lm * 2))
        self.w12 = nn.Linear(self.hidden_size, 2 * swiglu_dim, bias=False)
        self.w3 = nn.Linear(swiglu_dim, d_lm, bias=False)
        self.out_norm = RMSNorm(d_lm, eps=eps)

        self.aud_start = nn.Parameter(torch.zeros(1, 1, d_lm))
        self.aud_end = nn.Parameter(torch.zeros(1, 1, d_lm))
        nn.init.normal_(self.aud_start, std=0.02)
        nn.init.normal_(self.aud_end, std=0.02)

    def _normalize_waveform(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        elif waveform.ndim == 3:
            waveform = waveform.mean(dim=1) if waveform.size(1) > 1 else waveform.squeeze(1)
        if waveform.ndim != 2:
            raise ValueError(f"Expected audio [B, N] or [B, C, N], got {tuple(waveform.shape)}")
        if waveform.dtype in (torch.int16, torch.int32, torch.int64):
            x = waveform.float() / 32768.0
        elif waveform.dtype == torch.uint8:
            x = (waveform.float() - 128.0) / 128.0
        else:
            x = waveform.float()
            if x.numel() > 0 and x.abs().max() > 1.5:
                x = x / 32768.0
        return x.clamp(-1.0, 1.0)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        x = self._normalize_waveform(waveform).to(self.patch_proj.weight.dtype)
        b, n_samp = x.shape
        p = self.patch_samples
        pad = (p - (n_samp % p)) % p
        if pad:
            x = F.pad(x, (0, pad))
        n_patches = max(1, x.size(1) // p)
        if n_patches > self.max_patches:
            x = x[:, : self.max_patches * p]
            n_patches = self.max_patches
        patches = x.view(b, n_patches, p)
        h = self.patch_proj(patches) + self.pos_embed[:, :n_patches, :].to(patches.dtype)
        for blk in self.blocks:
            h = blk(h)
        h = self.enc_norm(h)
        u, vg = self.w12(h).chunk(2, dim=-1)
        aud_tokens = self.out_norm(self.w3(u * F.silu(vg)))
        return torch.cat([
            self.aud_start.expand(b, 1, -1),
            aud_tokens,
            self.aud_end.expand(b, 1, -1),
        ], dim=1)
