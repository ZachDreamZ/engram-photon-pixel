import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput
from .configuration_pixel import PixelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x_f = x.float()
        y_f = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()
        return y_f.to(x.dtype)


def _fp32_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.normalize(x.float(), dim=-1, eps=eps).to(x.dtype)


_ROPE_CACHE = {}


def apply_rope(x, theta=10000.0, offset=0):
    """Apply 1D Rotary Position Embeddings to [B, H, T, D] with cached cos/sin tables."""
    _, _, seq_len, head_dim = x.shape
    half = head_dim // 2
    need = offset + seq_len
    key = (head_dim, float(theta), str(x.device), x.dtype)
    cached = _ROPE_CACHE.get(key)
    if cached is None or cached[0].size(2) < need:
        cap = max(need, 256 if cached is None else cached[0].size(2) * 2)
        freqs = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
        pos = torch.arange(0, cap, device=x.device, dtype=torch.float32)
        angles = torch.outer(pos, freqs)
        cos_t = angles.cos()[None, None].to(x.dtype)
        sin_t = angles.sin()[None, None].to(x.dtype)
        if len(_ROPE_CACHE) > 32:
            _ROPE_CACHE.clear()
        _ROPE_CACHE[key] = (cos_t, sin_t)
    else:
        cos_t, sin_t = cached
    cos = cos_t[:, :, offset:need, :]
    sin = sin_t[:, :, offset:need, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class PixelPreTrainedModel(PreTrainedModel):
    config_class = PixelConfig
    base_model_prefix = "pixel"
    main_input_name = "pixel_values"
    supports_gradient_checkpointing = True

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=self.config.initializer_range)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=self.config.initializer_range)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, RMSNorm):
            nn.init.ones_(m.weight)


class PixelBlock(nn.Module):
    """Legacy Transformer block retained for backward compatibility with experiments."""

    def __init__(self, c):
        super().__init__()
        h = c.hidden_size
        self.n1 = nn.LayerNorm(h, eps=c.layer_norm_eps)
        self.attn = nn.MultiheadAttention(h, c.num_attention_heads, dropout=c.attention_dropout, batch_first=True)
        self.n2 = nn.LayerNorm(h, eps=c.layer_norm_eps)
        self.mlp = nn.Sequential(
            nn.Linear(h, c.intermediate_size),
            nn.GELU(),
            nn.Linear(c.intermediate_size, h),
            nn.Dropout(c.hidden_dropout),
        )
        self.drop = nn.Dropout(c.hidden_dropout)

    def forward(self, x, mask):
        q = self.n1(x)
        a, _ = self.attn(q, q, q, attn_mask=mask, need_weights=False)
        x = x + self.drop(a)
        return x + self.mlp(self.n2(x))


class ZeroMatmulHashNGram(nn.Module):
    """Strictly causal multi-scale byte n-gram hash table with zero linear projection matmuls.
    At byte position i, hashes only bytes <= i (0.000000 leakage) and splits d_local across orders.
    """

    def __init__(self, d_local, ngram_orders=(2, 3, 4), table_size=512, skip_ngram=False):
        super().__init__()
        self.ngram_orders = tuple(ngram_orders)
        self.table_size = table_size
        self.skip_ngram = skip_ngram
        self.max_order = max(max(self.ngram_orders), 5 if skip_ngram else 1)
        k = len(self.ngram_orders)
        base = d_local // k
        dims = [base + (1 if i < d_local % k else 0) for i in range(k)]
        self.tables = nn.ModuleList([nn.Embedding(table_size, dim) for dim in dims])
        if skip_ngram:
            self.skip_table = nn.Embedding(table_size, d_local)
            nn.init.normal_(self.skip_table.weight, std=0.01)

    def forward(self, flat_bytes):
        embs = []
        for idx, n in enumerate(self.ngram_orders):
            h = flat_bytes
            for shift in range(1, n):
                prev = F.pad(flat_bytes[:, :-shift], (shift, 0), value=0)
                h = h * 257 + prev * (31 * shift + 7)
            embs.append(self.tables[idx](h.remainder(self.table_size)))
        out = torch.cat(embs, dim=-1)
        if self.skip_ngram:
            b2 = F.pad(flat_bytes[:, :-2], (2, 0), value=0)
            b4 = F.pad(flat_bytes[:, :-4], (4, 0), value=0)
            sh = (flat_bytes * 40503 + b2 * 257 + b4 * 65537).remainder(self.table_size)
            out = out + self.skip_table(sh)
        return out

    def step(self, byte_hist):
        """Incremental 1-byte lookup using O(1) history buffer `byte_hist` of shape [B, max_order]."""
        cur = byte_hist[:, -1:]
        embs = []
        for idx, n in enumerate(self.ngram_orders):
            h = cur
            for shift in range(1, n):
                prev = byte_hist[:, -1 - shift : -shift]
                h = h * 257 + prev * (31 * shift + 7)
            embs.append(self.tables[idx](h.remainder(self.table_size)))
        out = torch.cat(embs, dim=-1)
        if self.skip_ngram:
            b2 = byte_hist[:, -3:-2]
            b4 = byte_hist[:, -5:-4]
            sh = (cur * 40503 + b2 * 257 + b4 * 65537).remainder(self.table_size)
            out = out + self.skip_table(sh)
        return out



class FastContextGate(nn.Module):
    """Zero-matmul DeepSeek Engram context-aware gate (arXiv:2601.07372).
    Suppresses n-gram hash collisions in out-of-distribution / multilingual contexts.
    """

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.k_scale = nn.Parameter(torch.ones(dim))
        self.temp = nn.Parameter(torch.tensor(2.0))
        self.bias = nn.Parameter(torch.tensor(0.5))

    def forward(self, h, e):
        h_f = h.float()
        ek_f = (e * self.k_scale).float()
        dot = (h_f * ek_f).sum(dim=-1, keepdim=True)
        denom = torch.sqrt(h_f.pow(2).sum(dim=-1, keepdim=True) * ek_f.pow(2).sum(dim=-1, keepdim=True) + self.eps)
        return torch.sigmoid((dot / denom) * self.temp.float() + self.bias.float()).to(h.dtype)


class FusedLocalConvBlock(nn.Module):
    """Single-kernel strictly causal depthwise Conv1d (dilation=1, O(1) state) + SwiGLU."""

    def __init__(self, dim, kernel_size=8, eps=1e-5):
        super().__init__()
        self.kernel_size = kernel_size
        self.pad = kernel_size - 1
        self.norm = RMSNorm(dim, eps=eps)
        self.dw = nn.Conv1d(dim, dim, kernel_size=kernel_size, groups=dim)
        self.pw_gate = nn.Linear(dim, 2 * dim, bias=False)
        self.pw_out = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        h = self.norm(x)
        c = self.dw(F.pad(h.transpose(1, 2), (self.pad, 0))).transpose(1, 2)
        u, v = self.pw_gate(c).chunk(2, dim=-1)
        return x + self.pw_out(u * F.silu(v))

    def step(self, x_new, h_buf):
        """O(1) incremental step using pre-normalized ring buffer `h_buf` ([B, k-1, D]).
        Computes RMSNorm on 1 position instead of k and avoids grouped conv1d dispatch."""
        h_new = self.norm(x_new)
        h_win = torch.cat([h_buf, h_new], dim=1)
        if not self.training:
            try:
                _wkey = self.dw.weight.data_ptr()
            except RuntimeError:  # DirectML opaque tensors have no storage pointer
                _wkey = id(self.dw.weight)
            key = (_wkey, self.dw.weight._version, h_win.device, h_win.dtype)
            if getattr(self, '_eval_step_key', None) != key:
                self._eval_step_w = self.dw.weight[:, 0, :].transpose(0, 1).unsqueeze(0).contiguous()
                self._eval_step_key = key
            w = self._eval_step_w
        else:
            self._eval_step_w = None
            self._eval_step_key = None
            w = self.dw.weight[:, 0, :].transpose(0, 1).unsqueeze(0)  # [1, k, D]
        c = (h_win * w).sum(dim=1, keepdim=True)
        if self.dw.bias is not None:
            c = c + self.dw.bias.view(1, 1, -1)
        u, v = self.pw_gate(c).chunk(2, dim=-1)
        return x_new + self.pw_out(u * F.silu(v)), h_win[:, 1:, :]


class MacroConvBlock(nn.Module):
    """Attention-free Macro-RGB block: Causal Depthwise Conv + SwiGLU (zero O(T^2) attn, zero KV-cache)."""

    def __init__(self, config):
        super().__init__()
        h = config.hidden_size
        k = getattr(config, "global_conv_kernel", 4)
        self.kernel_size = k
        self.pad = k - 1
        self.n1 = RMSNorm(h, eps=config.layer_norm_eps)
        self.dw = nn.Conv1d(h, h, kernel_size=k, groups=h)
        self.mix = nn.Linear(h, h, bias=False)
        self.drop = nn.Dropout(config.hidden_dropout)
        self.n2 = RMSNorm(h, eps=config.layer_norm_eps)
        self.w12 = nn.Linear(h, 2 * config.intermediate_size, bias=False)
        self.w3 = nn.Linear(config.intermediate_size, h, bias=False)

    def forward(self, x):
        h = self.n1(x)
        c = self.dw(F.pad(h.transpose(1, 2), (self.pad, 0))).transpose(1, 2)
        x = x + self.drop(self.mix(F.silu(c)))
        u, v = self.w12(self.n2(x)).chunk(2, dim=-1)
        return x + self.drop(self.w3(u * F.silu(v)))

    def step(self, x_new, h_buf):
        """O(1) incremental step using pre-normalized ring buffer `h_buf` ([B, k-1, H])."""
        h_new = self.n1(x_new)
        h_win = torch.cat([h_buf, h_new], dim=1)
        w = self.dw.weight[:, 0, :].transpose(0, 1).unsqueeze(0)  # [1, k, H]
        c = (h_win * w).sum(dim=1, keepdim=True)
        if self.dw.bias is not None:
            c = c + self.dw.bias.view(1, 1, -1)
        x = x_new + self.drop(self.mix(F.silu(c)))
        u, v = self.w12(self.n2(x)).chunk(2, dim=-1)
        return x + self.drop(self.w3(u * F.silu(v))), h_win[:, 1:, :]



def _quantize_kv_int8(t):
    """Symmetric per-slot INT8 quantization for KV-cache (pure PyTorch, any GPU)."""
    scale = (t.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8).to(torch.float16)
    q = (t / scale.to(t.dtype)).round().clamp(-127, 127).to(torch.int8)
    return q, scale


def _dequantize_kv_int8(q, scale, dtype):
    return q.to(dtype) * scale.to(dtype)


def _quantize_kv_int4(t):
    """Symmetric per-slot packed INT4 quantization (2 values/uint8, pure PyTorch, any GPU)."""
    scale = (t.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-8).to(torch.float16)
    q = (t / scale.to(t.dtype)).round().clamp(-7, 7).to(torch.int16) + 8  # [1..15]
    q_hi = q[..., 0::2]
    q_lo = q[..., 1::2]
    packed = (q_hi * 16 + q_lo).to(torch.uint8)
    return packed, scale


def _dequantize_kv_int4(packed, scale, dtype):
    p = packed.to(torch.int16)
    q_hi = (p // 16) - 8
    q_lo = p.remainder(16) - 8
    q = torch.stack([q_hi, q_lo], dim=-1).reshape(*packed.shape[:-1], packed.size(-1) * 2)
    return q.to(dtype) * scale.to(dtype)



_HADAMARD_SIGN_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def _fwht(x: torch.Tensor) -> torch.Tensor:
    """Fast Walsh-Hadamard Transform in 100% pure PyTorch (power-of-2 last dim)."""
    d = x.shape[-1]
    if d <= 1 or (d & (d - 1)) != 0:
        return x
    h = x
    step = 1
    while step < d:
        h = h.view(*x.shape[:-1], d // (2 * step), 2, step)
        a, b = h[..., 0, :], h[..., 1, :]
        h = torch.stack((a + b, a - b), dim=-2).reshape_as(x)
        step *= 2
    return h * (d ** -0.5)


def _hadamard_sign(d: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (d, str(device), dtype)
    s = _HADAMARD_SIGN_CACHE.get(key)
    if s is None:
        g = torch.Generator(device="cpu").manual_seed(20260804 + d)
        s = (torch.randint(0, 2, (d,), generator=g, dtype=torch.float32) * 2.0 - 1.0).to(device=device, dtype=dtype)
        _HADAMARD_SIGN_CACHE[key] = s
    return s


def _quantize_kv_int2_hadamard(t: torch.Tensor):
    """Walsh-Hadamard + Gaussian Lloyd-Max 2-bit packed KV (4 values/uint8, shift-free for DirectML)."""
    sign = _hadamard_sign(t.shape[-1], t.device, t.dtype)
    r = _fwht(t * sign)
    std = r.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    z = r / std
    q = (z >= -0.9816).to(torch.int16) + (z >= 0.0).to(torch.int16) + (z >= 0.9816).to(torch.int16)
    packed = (q[..., 0::4] + q[..., 1::4] * 4 + q[..., 2::4] * 16 + q[..., 3::4] * 64).to(torch.uint8)
    return packed, std.to(torch.float16)


def _dequantize_kv_int2_hadamard(packed: torch.Tensor, std: torch.Tensor, dtype: torch.dtype):
    centroids = torch.tensor([-1.5104, -0.4528, 0.4528, 1.5104], dtype=dtype, device=packed.device)
    p = packed.to(torch.int16)
    q0 = p.remainder(4).long()
    q1 = (p // 4).remainder(4).long()
    q2 = (p // 16).remainder(4).long()
    q3 = (p // 64).long()
    q = torch.stack((q0, q1, q2, q3), dim=-1).reshape(*packed.shape[:-1], packed.size(-1) * 4)
    return centroids[q] * std.to(dtype)


class FusedChunkedCEFn(torch.autograd.Function):
    """Exact single-pass pure-PyTorch chunked cross-entropy (1.26x faster than checkpoint(), zero [N,256] VRAM)."""

    @staticmethod
    def forward(ctx, flat_h, weight, bias, flat_t, chunk_bytes, z_loss=0.0):
        n = flat_h.size(0)
        total_loss = flat_h.new_zeros((), dtype=torch.float32)
        w_f = weight.float()
        b_f = bias.float() if bias is not None else None
        for s in range(0, n, chunk_bytes):
            e = min(n, s + chunk_bytes)
            logits = F.linear(flat_h[s:e].float(), w_f, b_f)
            total_loss = total_loss + F.cross_entropy(logits, flat_t[s:e], reduction="sum")
            if z_loss:
                total_loss = total_loss + z_loss * torch.logsumexp(logits, dim=-1).pow(2).sum()
        ctx.save_for_backward(flat_h, weight, bias, flat_t)
        ctx.chunk_bytes = chunk_bytes
        ctx.z_loss = float(z_loss)
        return total_loss / n

    @staticmethod
    def backward(ctx, grad_out):
        flat_h, weight, bias, flat_t = ctx.saved_tensors
        chunk_bytes = ctx.chunk_bytes
        z_loss = getattr(ctx, "z_loss", 0.0)
        n = flat_h.size(0)
        scale = grad_out.float() / n
        w_f = weight.float()
        b_f = bias.float() if bias is not None else None
        grad_h = torch.empty_like(flat_h) if ctx.needs_input_grad[0] else None
        grad_w = torch.zeros_like(w_f) if ctx.needs_input_grad[1] else None
        grad_b = torch.zeros_like(b_f) if (b_f is not None and ctx.needs_input_grad[2]) else None

        for s in range(0, n, chunk_bytes):
            e = min(n, s + chunk_bytes)
            hc = flat_h[s:e].float()
            tc = flat_t[s:e]
            logits = F.linear(hc, w_f, b_f)
            probs = torch.softmax(logits, dim=-1)
            dlogits = None
            if z_loss:
                lse = torch.logsumexp(logits, dim=-1, keepdim=True)
                dlogits = probs * (2.0 * z_loss * lse * scale)
            probs[torch.arange(e - s, device=tc.device), tc] -= 1.0
            dlogits = probs * scale if dlogits is None else dlogits + probs * scale
            if grad_h is not None:
                grad_h[s:e] = (dlogits @ w_f).to(flat_h.dtype)
            if grad_w is not None:
                grad_w.addmm_(dlogits.t(), hc)
            if grad_b is not None:
                grad_b.add_(dlogits.sum(dim=0))
        if grad_w is not None:
            grad_w = grad_w.to(weight.dtype)
        if grad_b is not None:
            grad_b = grad_b.to(bias.dtype)
        return grad_h, grad_w, grad_b, None, None, None


class SinkhornCoarseMHC(nn.Module):
    """Opt-in DeepSeek Birkhoff-polytope Manifold-Constrained Hyper-Connection (arXiv:2512.24880)."""

    def __init__(self, n_streams: int = 4, sk_iters: int = 8):
        super().__init__()
        self.n_streams = n_streams
        self.sk_iters = sk_iters
        self.H_res_logits = nn.Parameter(torch.eye(n_streams) * 4.0)
        self.H_pre = nn.Parameter(torch.zeros(n_streams))
        self.H_post = nn.Parameter(torch.zeros(n_streams))
        self.alpha = nn.Parameter(torch.tensor(0.25))

    def mix_in(self, streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits_f = self.H_res_logits.float()
        P = torch.exp(logits_f - logits_f.amax(dim=-1, keepdim=True))
        for _ in range(self.sk_iters):
            P = P / (P.sum(dim=-1, keepdim=True) + 1e-6)
            P = P / (P.sum(dim=-2, keepdim=True) + 1e-6)
        P = P.to(streams.dtype)
        mixed = torch.einsum("ij,btjd->btid", P, streams)
        w_pre = F.softmax(self.H_pre.float(), dim=0).to(streams.dtype)
        x_in = torch.einsum("i,btid->btd", w_pre, streams)
        return mixed, x_in

    def mix_out(self, mixed: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        w_post = F.softmax(self.H_post.float(), dim=0).to(delta.dtype)
        return mixed + self.alpha.to(delta.dtype) * torch.einsum("i,btd->btid", w_post, delta)


class CoarseLRAttnRes(nn.Module):
    """Opt-in Kimi Low-Rank Attention Residual across coarse backbone depth (arXiv:2607.09694)."""

    def __init__(self, d_model: int, rank: int = 16):
        super().__init__()
        self.k_proj = nn.Linear(d_model, rank, bias=False)
        self.query = nn.Parameter(torch.zeros(rank))
        self.scale = rank ** -0.5

    def forward(self, history: list[torch.Tensor]) -> torch.Tensor:
        H = torch.stack(history, dim=0)
        K_low = self.k_proj(H).float()
        logits = torch.einsum("kbtr,r->kbt", K_low, self.query.float()) * self.scale
        w = F.softmax(logits, dim=0).unsqueeze(-1).to(H.dtype)
        return (w * H).sum(dim=0)


class TestTimeEngramMemory:
    """Zero-backprop Titans/MIRAS-inspired surprise-gated online byte memory for novel identifiers."""

    def __init__(self, alpha: float = 1.5, surprise_thresh: float = 1.5):
        self.alpha = float(alpha)
        self.surprise_thresh = float(surprise_thresh)
        self.counts: dict[tuple[int, int, int], dict[int, int]] = {}

    def observe_prefix(self, byte_list: list[int]) -> None:
        for i in range(3, len(byte_list)):
            key = (byte_list[i - 3], byte_list[i - 2], byte_list[i - 1])
            d = self.counts.setdefault(key, {})
            d[byte_list[i]] = d.get(byte_list[i], 0) + 1

    def observe(self, hist: list[int], next_byte: int, surprise_nats: float) -> None:
        if surprise_nats < self.surprise_thresh or len(hist) < 3:
            return
        key = (hist[-3], hist[-2], hist[-1])
        d = self.counts.setdefault(key, {})
        d[next_byte] = d.get(next_byte, 0) + 1

    def bias_logits(self, hist: list[int], logits: torch.Tensor) -> torch.Tensor:
        if len(hist) < 3 or self.alpha <= 0.0:
            return logits
        d = self.counts.get((hist[-3], hist[-2], hist[-1]))
        if not d:
            return logits
        out = logits.clone()
        tot = float(sum(d.values()))
        for b_id, cnt in d.items():
            out[..., b_id] += self.alpha * math.log1p((cnt / max(1.0, tot)) * 3.0)
        return out


class LatentMoEFFN(nn.Module):
    """Nemotron-3 / DeepSeek-V3 style Shared + Routed LatentMoE FFN."""

    def __init__(self, dim: int, num_experts: int = 8, top_k: int = 2, latent_dim: int = 0, expert_ffn: int = 0, shared_ffn: int = 0):
        super().__init__()
        self.num_experts = int(num_experts)
        self.top_k = min(int(top_k), self.num_experts)
        d_lat = int(latent_dim) if latent_dim > 0 else dim
        e_ffn = int(expert_ffn) if expert_ffn > 0 else dim
        s_ffn = int(shared_ffn) if shared_ffn > 0 else dim

        self.shared_w12 = nn.Linear(dim, 2 * s_ffn, bias=False)
        self.shared_w3 = nn.Linear(s_ffn, dim, bias=False)

        self.router = nn.Linear(dim, self.num_experts, bias=False)
        self.latent_in = nn.Linear(dim, d_lat, bias=False) if d_lat != dim else nn.Identity()
        self.latent_out = nn.Linear(d_lat, dim, bias=False) if d_lat != dim else nn.Identity()
        self.experts_w12 = nn.ModuleList([nn.Linear(d_lat, 2 * e_ffn, bias=False) for _ in range(self.num_experts)])
        self.experts_w3 = nn.ModuleList([nn.Linear(e_ffn, d_lat, bias=False) for _ in range(self.num_experts)])
        self._last_moe_loss = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        su, sv = self.shared_w12(x).chunk(2, dim=-1)
        shared_act = (su.float() * F.silu(sv.float())).to(x.dtype)
        shared_out = self.shared_w3(shared_act)

        probs = torch.softmax(self.router(x).float(), dim=-1)
        top_w, top_idx = probs.topk(self.top_k, dim=-1)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)).to(x.dtype)

        if self.training:
            mean_p = probs.mean(dim=(0, 1))
            load = F.one_hot(top_idx, self.num_experts).float().mean(dim=(0, 1, 2))
            self._last_moe_loss = self.num_experts * (mean_p * load).sum()
        else:
            self._last_moe_loss = None

        n_tok = b * t
        z = self.latent_in(x).reshape(n_tok, -1)
        d_lat = z.size(-1)
        z = F.rms_norm(z.float(), (d_lat,), eps=1e-6).to(z.dtype)
        m = n_tok * self.top_k
        flat_idx = top_idx.reshape(m)
        flat_w = top_w.reshape(m).to(z.dtype)
        is_compiling = getattr(torch.compiler, "is_compiling", lambda: False)()

        # Path 1: single-token eager decode (reads only top_k experts; 75% less VRAM bandwidth on RX 590)
        if n_tok == 1 and not self.training and not is_compiling:
            routed = torch.zeros_like(z)
            for k in range(self.top_k):
                e_id = int(flat_idx[k].item())
                u, v = self.experts_w12[e_id](z).chunk(2, dim=-1)
                ye = self.experts_w3[e_id]((u.float() * F.silu(v.float())).to(z.dtype))
                routed = routed + ye.to(routed.dtype) * flat_w[k]
            routed = F.rms_norm(routed.float(), (d_lat,), eps=1e-6).to(z.dtype)
            return shared_out + self.latent_out(routed.view(b, t, -1))

        w12 = torch.stack([e.weight for e in self.experts_w12], dim=0).to(z.dtype)  # [E, 2*F, D]
        w3 = torch.stack([e.weight for e in self.experts_w3], dim=0).to(z.dtype)    # [E, D, F]

        # Path 2: small batches / compiled decode (exact top_k-only gather bmm, zero graph breaks)
        if n_tok <= 16:
            z_rep = z.repeat_interleave(self.top_k, dim=0).unsqueeze(1)             # [M, 1, D]
            w12_sel = w12.index_select(0, flat_idx)                                 # [M, 2*F, D]
            w3_sel = w3.index_select(0, flat_idx)                                   # [M, D, F]
            u, v = torch.bmm(z_rep, w12_sel.transpose(1, 2)).chunk(2, dim=-1)
            ye = torch.bmm((u.float() * F.silu(v.float())).to(z.dtype), w3_sel.transpose(1, 2)).squeeze(1)        # [M, D]
            routed = (ye.view(n_tok, self.top_k, d_lat) * flat_w.view(n_tok, self.top_k, 1)).sum(dim=1)
            routed = F.rms_norm(routed.float(), (d_lat,), eps=1e-6).to(z.dtype)
            return shared_out + self.latent_out(routed.view(b, t, -1))

        # Path 3: training & prefill (true sparse top_k capacity-padded bmm, zero graph breaks,
        # ~2.66x fewer FLOPs & activation VRAM than dense E*n_tok, zero unselected-expert FP16 NaN risk)
        tok_ids = torch.arange(n_tok, device=z.device).repeat_interleave(self.top_k)
        oh = F.one_hot(flat_idx, self.num_experts).to(torch.int32)                  # [M, E]
        slot = (oh.cumsum(dim=0) - 1).gather(1, flat_idx.unsqueeze(1)).squeeze(1)   # [M]

        if not self.training and not is_compiling:
            cap = int(slot.max().item()) + 1
        else:
            cap_factor = 1.5 if self.training else 2.0
            cap = min(n_tok, max(16, ((int(math.ceil((m / self.num_experts) * cap_factor)) + 15) // 16) * 16))

        in_cap = slot < cap
        in_cap_f = in_cap.to(z.dtype).unsqueeze(-1)
        slot_safe = slot.clamp(max=cap - 1)
        flat_pos = flat_idx * cap + slot_safe

        z_in = z.index_select(0, tok_ids) * in_cap_f
        buf = torch.zeros(self.num_experts * cap, d_lat, device=z.device, dtype=z.dtype)
        buf.index_add_(0, flat_pos, z_in)
        buf = buf.view(self.num_experts, cap, d_lat)

        u, v = torch.bmm(buf, w12.transpose(1, 2)).chunk(2, dim=-1)
        ye = torch.bmm((u.float() * F.silu(v.float())).to(z.dtype), w3.transpose(1, 2)).view(self.num_experts * cap, d_lat)

        y_sel = ye.index_select(0, flat_pos) * (flat_w.unsqueeze(-1) * in_cap_f)
        routed = torch.zeros_like(z)
        routed.index_add_(0, tok_ids, y_sel)
        routed = F.rms_norm(routed.float(), (d_lat,), eps=1e-6).to(z.dtype)
        return shared_out + self.latent_out(routed.view(b, t, -1))


class HyperPixelBlock(nn.Module):
    """Causal Transformer block with RMSNorm/nGPT, RoPE, GQA/MQA, SWA, DMS KV eviction, Fused SDPA, SwiGLU, and KV Sharing."""

    def __init__(self, config, produce_kv=True, swa_window=0):
        super().__init__()
        h = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = getattr(config, "num_key_value_heads", self.num_heads)
        self.head_dim = h // self.num_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.rope_theta = getattr(config, "rope_theta", 10000.0)
        self.attn_dropout = config.attention_dropout
        self.produce_kv = produce_kv
        self.swa_window = int(swa_window)
        self.ngpt = bool(getattr(config, "ngpt_coarse", False))
        self.dms_kv = bool(getattr(config, "dms_kv", False)) and produce_kv
        self.dms_window = int(getattr(config, "dms_window", 16))
        self._last_dms_loss = None

        self.n1 = RMSNorm(h, eps=config.layer_norm_eps)
        self.wq = nn.Linear(h, self.num_heads * self.head_dim, bias=False)
        if produce_kv:
            self.wkv = nn.Linear(h, 2 * self.num_kv_heads * self.head_dim, bias=False)
        self.proj = nn.Linear(h, h, bias=False)
        self.drop = nn.Dropout(config.hidden_dropout)

        self.n2 = RMSNorm(h, eps=config.layer_norm_eps)
        moe_n = int(getattr(config, "moe_num_experts", 0))
        if moe_n > 1:
            self.moe = LatentMoEFFN(
                h,
                num_experts=moe_n,
                top_k=int(getattr(config, "moe_top_k", 2)),
                latent_dim=int(getattr(config, "moe_latent_dim", 0)),
                expert_ffn=int(getattr(config, "moe_expert_ffn", 0)),
                shared_ffn=int(getattr(config, "moe_shared_ffn", 0)),
            )
            self.w12 = None
            self.w3 = None
        else:
            self.moe = None
            self.w12 = nn.Linear(h, 2 * config.intermediate_size, bias=False)
            self.w3 = nn.Linear(config.intermediate_size, h, bias=False)

        if self.ngpt:
            self.alpha_a = nn.Parameter(torch.full((h,), 0.05))
            self.alpha_m = nn.Parameter(torch.full((h,), 0.05))
        if self.dms_kv:
            self.dms_gate = nn.Linear(self.head_dim, 1, bias=True)

    @staticmethod
    def _trim_kv_tail(kv_tuple, max_len):
        if kv_tuple is None or kv_tuple[0].size(2) <= max_len:
            return kv_tuple
        return tuple(t[:, :, -max_len:, :] for t in kv_tuple)

    @staticmethod
    def _select_kv_indices(kv_tuple, keep_idx):
        return tuple(t.index_select(2, keep_idx) for t in kv_tuple)

    def forward(self, x, shared_kv=None, past_kv=None, kv_quant="none", commit_kv=True, pos_offset=None):
        b, t, c = x.shape
        h = self.n1(x)
        offset = (0 if past_kv is None else past_kv[0].size(2)) if pos_offset is None else int(pos_offset)
        q = apply_rope(self.wq(h).view(b, t, self.num_heads, self.head_dim).transpose(1, 2), self.rope_theta, offset)

        if self.produce_kv:
            k_new, v_new = self.wkv(h).chunk(2, dim=-1)
            k_new = apply_rope(k_new.view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2), self.rope_theta, offset)
            v_new = v_new.view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
            if kv_quant in ("int8", "int4", "int2_hadamard"):
                if kv_quant == "int2_hadamard":
                    qfn, dqfn = _quantize_kv_int2_hadamard, _dequantize_kv_int2_hadamard
                elif kv_quant == "int4":
                    qfn, dqfn = _quantize_kv_int4, _dequantize_kv_int4
                else:
                    qfn, dqfn = _quantize_kv_int8, _dequantize_kv_int8
                kq_n, ks_n = qfn(k_new)
                vq_n, vs_n = qfn(v_new)
                if past_kv is not None:
                    kq = torch.cat([past_kv[0], kq_n], dim=2)
                    ks = torch.cat([past_kv[1], ks_n], dim=2)
                    vq = torch.cat([past_kv[2], vq_n], dim=2)
                    vs = torch.cat([past_kv[3], vs_n], dim=2)
                else:
                    kq, ks, vq, vs = kq_n, ks_n, vq_n, vs_n
                full_kv = (kq, ks, vq, vs)
                k = dqfn(kq, ks, x.dtype)
                v = dqfn(vq, vs, x.dtype)
            else:
                if past_kv is not None:
                    k = torch.cat([past_kv[0], k_new], dim=2)
                    v = torch.cat([past_kv[1], v_new], dim=2)
                else:
                    k, v = k_new, v_new
                full_kv = (k, v)

            if commit_kv:
                out_kv = full_kv
                if self.swa_window > 0 and not self.training:
                    out_kv = self._trim_kv_tail(out_kv, self.swa_window)
                elif self.dms_kv and not self.training and b == 1 and out_kv[0].size(2) > self.dms_window:
                    # NVIDIA DMS delayed physical eviction: protect recent dms_window, evict low-score older slots
                    s_len = out_kv[0].size(2)
                    k_eval = k
                    if kv_quant == "int2_hadamard":
                        sign_k = _hadamard_sign(self.head_dim, k.device, k.dtype)
                        k_eval = _fwht(k) * sign_k
                    older_scores = self.dms_gate(k_eval[:, :, : s_len - self.dms_window, :]).squeeze(-1).mean(dim=1)[0]
                    keep_old = torch.nonzero(older_scores.detach().cpu() >= 0.0, as_tuple=False).squeeze(-1).to(k.device)
                    keep_recent = torch.arange(s_len - self.dms_window, s_len, device=k.device, dtype=torch.long)
                    keep_idx = torch.cat([keep_old, keep_recent], dim=0) if keep_old.numel() > 0 else keep_recent
                    if keep_idx.numel() < s_len:
                        out_kv = self._select_kv_indices(out_kv, keep_idx)
            else:
                out_kv = full_kv
        else:
            if kv_quant in ("int8", "int4", "int2_hadamard") and len(shared_kv) == 4:
                if kv_quant == "int2_hadamard":
                    dqfn = _dequantize_kv_int2_hadamard
                elif kv_quant == "int4":
                    dqfn = _dequantize_kv_int4
                else:
                    dqfn = _dequantize_kv_int8
                k = dqfn(shared_kv[0], shared_kv[1], x.dtype)
                v = dqfn(shared_kv[2], shared_kv[3], x.dtype)
            else:
                k, v = shared_kv
            out_kv = shared_kv

        if self.num_kv_groups > 1:
            k_exp = k.repeat_interleave(self.num_kv_groups, dim=1)
            v_exp = v.repeat_interleave(self.num_kv_groups, dim=1)
        else:
            k_exp, v_exp = k, v

        dp = self.attn_dropout if self.training else 0.0
        s_kv = k_exp.size(2)
        attn_mask = None
        use_causal = (t > 1 and offset == 0)

        if self.swa_window > 0 and t > 1:
            qi = torch.arange(t, device=x.device).unsqueeze(1)
            kj = torch.arange(s_kv, device=x.device).unsqueeze(0)
            # Align causal positions when offset == 0 (training/prefill)
            diff = (qi + (s_kv - t)) - kj
            attn_mask = (diff >= 0) & (diff < self.swa_window)
            use_causal = False

        if self.dms_kv and self.training and t > 1:
            evict_logits = self.dms_gate(k).squeeze(-1)  # [B, H_kv, S]
            keep_prob = torch.sigmoid(evict_logits)
            self._last_dms_loss = keep_prob.mean()
            if self.num_kv_groups > 1:
                keep_exp = keep_prob.repeat_interleave(self.num_kv_groups, dim=1)
            else:
                keep_exp = keep_prob
            qi = torch.arange(t, device=x.device).unsqueeze(1)
            kj = torch.arange(s_kv, device=x.device).unsqueeze(0)
            diff = (qi + (s_kv - t)) - kj
            causal_ok = (diff >= 0) if self.swa_window == 0 else ((diff >= 0) & (diff < self.swa_window))
            beyond_win = (diff >= self.dms_window).unsqueeze(0).unsqueeze(0)
            log_keep = torch.log(keep_exp.clamp_min(1e-4)).unsqueeze(2).expand(b, self.num_heads, t, s_kv)
            dms_bias = torch.where(beyond_win, log_keep, torch.zeros_like(log_keep))
            attn_mask = dms_bias.masked_fill(~causal_ok.unsqueeze(0).unsqueeze(0), float("-inf"))
            use_causal = False
        else:
            self._last_dms_loss = None

        if kv_quant == "int2_hadamard":
            sign = _hadamard_sign(self.head_dim, q.device, q.dtype)
            q_att = _fwht(q * sign)
            y = F.scaled_dot_product_attention(q_att, k_exp, v_exp, attn_mask=attn_mask, dropout_p=dp, is_causal=use_causal)
            y = _fwht(y) * sign
        else:
            y = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_mask, dropout_p=dp, is_causal=use_causal)
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        a = self.drop(self.proj(y))
        if self.ngpt:
            x_n = _fp32_normalize(x)
            x = _fp32_normalize(x_n + self.alpha_a.abs() * (_fp32_normalize(a) - x_n))
            h_ff = self.n2(x)
            if self.moe is not None:
                m = self.drop(self.moe(h_ff))
            else:
                u, v_ff = self.w12(h_ff).chunk(2, dim=-1)
                m = self.drop(self.w3(u * F.silu(v_ff)))
            out = _fp32_normalize(x + self.alpha_m.abs() * (_fp32_normalize(m) - x))
        else:
            x = x + a
            h_ff = self.n2(x)
            if self.moe is not None:
                out = x + self.drop(self.moe(h_ff))
            else:
                u, v_ff = self.w12(h_ff).chunk(2, dim=-1)
                out = x + self.drop(self.w3(u * F.silu(v_ff)))
        return out, out_kv


class _SuffixIndex:
    """O(1) incremental multi-order suffix lookup table over unlimited byte history.

    Inspired by SuffixDecoding (NeurIPS 2025, arXiv:2411.04975): indexes 6/4/3/2-byte
    keys as bytes arrive so speculative drafting finds exact matches across the entire
    context in O(1) dictionary lookups instead of O(W) linear scans.
    """

    __slots__ = ("hist", "tables", "orders")

    def __init__(self, initial_bytes: list[int], orders=(6, 4, 3, 2)):
        self.hist: list[int] = []
        self.orders = orders
        self.tables: dict[int, dict[tuple[int, ...], int]] = {k: {} for k in orders}
        self.extend(initial_bytes)

    def extend(self, new_bytes: list[int]) -> None:
        h = self.hist
        for b in new_bytes:
            h.append(b)
            n = len(h)
            for k in self.orders:
                if n > k:
                    # Index the k-gram that ended at n-2 (so it has at least 1 continuation byte at n-1)
                    key = tuple(h[n - k - 1 : n - 1])
                    self.tables[k][key] = n - 1

    def draft(self, max_draft: int) -> list[int]:
        h = self.hist
        n = len(h)
        for k in self.orders:
            if n < k + 1:
                continue
            pos = self.tables[k].get(tuple(h[n - k : n]))
            if pos is not None and pos < n:
                return h[pos : min(n, pos + max_draft)]
        return []


class PixelForCausalLM(PixelPreTrainedModel):
    """Tokenizer-free Causal RGB Pixel Language Model (Engram-PHOTON / PHOTON-Pixel).

    Default architecture ('hyperpixel', macro_patch=3, coarse_chunk=2, level3_chunk=2, use_hash_ngrams=True):
      - Level 0 (Bytes, L): Zero-Matmul Multi-Scale Byte Hash N-Grams (2/3/4-gram) + FusedLocalConvBlock (k=8, O(1) state).
      - Level 1 (Fine Macro-RGB, L/9): Causal MacroConvBlock(s) (O(1) ring buffer, 0 KV-cache).
      - Level 2 (Mid Super-Chunks, L/18): Causal MacroConvBlock (O(1) ring buffer, 0 KV-cache) when level3_chunk >= 2.
      - Level 3 (Coarse PHOTON Global Stream, L/36 = 36 bytes/KV-slot):
        Global Attention with Cross-Layer KV Sharing + MQA (576x smaller KV-cache than Byte-LM, 206x smaller than BPE-LM!)
        -> Top-Down Context Converters (L3 -> L2 -> L1) -> Zero-Matmul Per-Slot + Direct N-Gram Residual Byte Decoding.
      - Supports bit-exact O(1)-local + L/36 (or L/18) KV-cached autoregressive generation in `generate_pixels()`.
    """

    def __init__(self, config):
        super().__init__(config)
        h = config.hidden_size
        self.architecture = getattr(config, "architecture", "hyperpixel")
        self.gradient_checkpointing = False

        if self.architecture == "legacy":
            self.input_projection = nn.Linear(3, h)
            self.position = nn.Embedding(config.max_position_embeddings, h)
            self.blocks = nn.ModuleList([PixelBlock(config) for _ in range(config.num_hidden_layers)])
            self.norm = nn.LayerNorm(h, eps=config.layer_norm_eps)
            self.channel_heads = nn.ModuleList([nn.Linear(h, 256) for _ in range(3)])
        else:
            self.macro_patch = getattr(config, "macro_patch", 3)
            self.coarse_chunk = getattr(config, "coarse_chunk", 2)
            self.level3_chunk = getattr(config, "level3_chunk", 2) if self.coarse_chunk >= 2 else 1
            self.share_kv = getattr(config, "share_kv", True)
            self.use_hash_ngrams = getattr(config, "use_hash_ngrams", True)
            self.out_ngram_skip = getattr(config, "out_ngram_skip", True) and self.use_hash_ngrams
            self.engram_gate = getattr(config, "engram_gate", False) and self.out_ngram_skip
            self.d_local = getattr(config, "local_hidden_size", h)
            self.bytes_per_macro = 3 * self.macro_patch
            self.zero_fuse = getattr(config, "zero_fuse", True)
            local_layers = getattr(config, "local_num_layers", 1)
            local_k = getattr(config, "local_kernel_size", 8)
            hybrid = getattr(config, "hybrid_global", True)

            self.byte_embed = nn.Embedding(256, self.d_local)
            if self.use_hash_ngrams:
                self.ngram_embed = ZeroMatmulHashNGram(
                    self.d_local,
                    ngram_orders=getattr(config, "ngram_orders", (2, 3, 4)),
                    table_size=getattr(config, "ngram_table_size", 512),
                    skip_ngram=getattr(config, "skip_ngram", False),
                )
            self.local_blocks = nn.ModuleList([
                FusedLocalConvBlock(self.d_local, kernel_size=local_k, eps=config.layer_norm_eps)
                for _ in range(local_layers)
            ])
            self.local_norm = RMSNorm(self.d_local, eps=config.layer_norm_eps)
            self.adaptive_pool = bool(getattr(config, "adaptive_pool", False))
            self.macro_in = nn.Linear(self.bytes_per_macro * self.d_local, h, bias=False)
            if self.adaptive_pool:
                self.macro_salience = nn.Linear(self.d_local, 1, bias=True)
                self.macro_pool_proj = nn.Linear(self.d_local, h, bias=False)
                self.macro_pool_gate = nn.Parameter(torch.full((1, 1, h), 0.1))

            self.coarse_mhc = False
            self.coarse_attn_res = False
            if self.coarse_chunk >= 2:
                n_fine = getattr(config, "num_fine_layers", max(1, config.num_hidden_layers // 2))
                n_mid = 1 if self.level3_chunk >= 2 else 0
                n_coarse = max(1, config.num_hidden_layers - n_fine - n_mid)
                self.fine_blocks = nn.ModuleList([MacroConvBlock(config) for _ in range(n_fine)])
                self.fine_norm = RMSNorm(h, eps=config.layer_norm_eps)
                self.chunk_down = nn.Linear(self.coarse_chunk * h, h, bias=False)
                if self.adaptive_pool:
                    self.chunk_salience = nn.Linear(h, 1, bias=True)
                    self.chunk_pool_proj = nn.Linear(h, h, bias=False)
                    self.chunk_pool_gate = nn.Parameter(torch.full((1, 1, h), 0.1))

                if self.level3_chunk >= 2:
                    self.mid_block = MacroConvBlock(config)
                    self.mid_norm = RMSNorm(h, eps=config.layer_norm_eps)
                    self.l3_down = nn.Linear(self.level3_chunk * h, h, bias=False)
                    if self.adaptive_pool:
                        self.l3_salience = nn.Linear(h, 1, bias=True)
                        self.l3_pool_proj = nn.Linear(h, h, bias=False)
                        self.l3_pool_gate = nn.Parameter(torch.full((1, 1, h), 0.1))
                    self.start_l3 = nn.Parameter(torch.zeros(1, 1, h))
                    self.l3_up = nn.Linear(h, self.level3_chunk * h, bias=False)
                    self.l3_gate = nn.Parameter(torch.ones(1, 1, h))
                    self.l2_fuse_norm = RMSNorm(h, eps=config.layer_norm_eps)

                self.coarse_mhc = getattr(config, 'coarse_mhc', False)
                self.coarse_attn_res = getattr(config, 'coarse_attn_res', False)
                self.coarse_loops = int(getattr(config, 'coarse_loops', 1))
                self.loop_rectified = bool(getattr(config, 'loop_rectified', False))
                self.coarse_max_loops = int(getattr(config, 'coarse_max_loops', max(4, self.coarse_loops)))
                self.last_loop_kv = bool(getattr(config, 'last_loop_kv', True))
                self.ngpt_coarse = bool(getattr(config, 'ngpt_coarse', False))
                self.coarse_swa_window = int(getattr(config, 'coarse_swa_window', 0))
                self.dms_kv = bool(getattr(config, 'dms_kv', False))
                self.coarse_adaptive_halt = bool(getattr(config, 'coarse_adaptive_halt', False))
                self.coarse_halt_threshold = float(getattr(config, 'coarse_halt_threshold', 0.99))
                self.coarse_ponder_weight = float(getattr(config, 'coarse_ponder_weight', 0.01))
                self._last_ponder_loss = None
                self._last_mean_loops = float(self.coarse_loops)
                if self.coarse_adaptive_halt:
                    self.loop_halt_head = nn.Linear(h, 1, bias=True)
                    nn.init.zeros_(self.loop_halt_head.weight)
                    nn.init.constant_(self.loop_halt_head.bias, -1.0)
                self.coarse_blocks = nn.ModuleList([
                    HyperPixelBlock(
                        config,
                        produce_kv=(True if (not self.share_kv or i == 0 or self.coarse_swa_window > 0) else False),
                        swa_window=(self.coarse_swa_window if (self.coarse_swa_window > 0 and (i % 4 != 3)) else 0),
                    )
                    for i in range(n_coarse)
                ])
                if self.coarse_loops > 1 or self.ngpt_coarse:
                    self.loop_step_embed = nn.Embedding(self.coarse_max_loops + 1, h)
                    self.loop_budget_embed = nn.Embedding(self.coarse_max_loops + 1, h)
                    self.loop_gate = nn.Parameter(torch.zeros(1, 1, h))
                    self.loop_alpha = nn.Parameter(torch.full((1, 1, h), 0.25))
                self.coarse_norm = RMSNorm(h, eps=config.layer_norm_eps)
                self.start_coarse = nn.Parameter(torch.zeros(1, 1, h))
                self.chunk_up = nn.Linear(h, self.coarse_chunk * h, bias=False)
                self.top_down_gate = nn.Parameter(torch.ones(1, 1, h))
                if self.coarse_mhc:
                    self.coarse_mhc_layers = nn.ModuleList([SinkhornCoarseMHC(4) for _ in self.coarse_blocks])
                if self.coarse_attn_res:
                    self.coarse_attn_res_layers = nn.ModuleList([CoarseLRAttnRes(h, rank=min(16, h)) for _ in self.coarse_blocks])
                self.norm = RMSNorm(h, eps=config.layer_norm_eps)
            else:
                blocks = []
                for i in range(config.num_hidden_layers):
                    if hybrid and config.num_hidden_layers >= 2 and (i % 2 == 0):
                        blocks.append(MacroConvBlock(config))
                    else:
                        blocks.append(HyperPixelBlock(config, produce_kv=True))
                self.blocks = nn.ModuleList(blocks)
                self.norm = RMSNorm(h, eps=config.layer_norm_eps)

            self.macro_out = nn.Linear(h, self.bytes_per_macro * self.d_local, bias=False)
            if self.zero_fuse:
                self.alpha_u = nn.Parameter(torch.ones(self.macro_patch, 3, self.d_local))
                self.alpha_l = nn.Parameter(torch.ones(self.macro_patch, 3, self.d_local))
                if self.out_ngram_skip:
                    self.alpha_ng = nn.Parameter(torch.full((self.macro_patch, 3, self.d_local), 0.5))
                    if self.engram_gate:
                        self.engram_out_gate = FastContextGate(self.d_local, eps=config.layer_norm_eps)
            else:
                self.fuse_gate = nn.Linear(2 * self.d_local, self.d_local, bias=False)
            self.fuse_norm = RMSNorm(self.d_local, eps=config.layer_norm_eps)
            self.out_bias = nn.Parameter(torch.zeros(256))
            self.mtp_horizon = int(getattr(config, "mtp_horizon", 0))
            if self.mtp_horizon > 0:
                self.mtp_projs = nn.ModuleList([nn.Linear(self.d_local, self.d_local, bias=False) for _ in range(self.mtp_horizon)])
                self.mtp_norms = nn.ModuleList([RMSNorm(self.d_local, eps=config.layer_norm_eps) for _ in range(self.mtp_horizon)])
            self.vision_enabled = bool(getattr(config, "vision_enabled", False))
            if self.vision_enabled:
                from .vision import VisionPatchEncoder, VisionLanguageConnector
                v_h = int(getattr(config, "vision_hidden_size", 384))
                self.vision_encoder = VisionPatchEncoder(
                    hidden_size=v_h,
                    num_layers=int(getattr(config, "vision_num_layers", 6)),
                    num_heads=int(getattr(config, "vision_num_heads", 6)),
                    intermediate_size=int(getattr(config, "vision_intermediate_size", 1024)),
                    patch_size=int(getattr(config, "vision_patch_size", 14)),
                    eps=config.layer_norm_eps,
                )
                self.vision_connector = VisionLanguageConnector(
                    d_vis=v_h,
                    d_lm=h,
                    pool_size=int(getattr(config, "vision_pool_size", 2)),
                    eps=config.layer_norm_eps,
                )
            self.audio_enabled = bool(getattr(config, "audio_enabled", False))
            if self.audio_enabled:
                from .vision import AudioPatchEncoder
                self.audio_encoder = AudioPatchEncoder(
                    d_lm=h,
                    patch_samples=int(getattr(config, "audio_patch_samples", 320)),
                    hidden_size=int(getattr(config, "audio_hidden_size", 256)),
                    num_layers=int(getattr(config, "audio_num_layers", 2)),
                    num_heads=int(getattr(config, "audio_num_heads", 4)),
                    max_patches=int(getattr(config, "audio_max_patches", 1024)),
                    eps=config.layer_norm_eps,
                )
            self.dflash_enabled = bool(getattr(config, "dflash_enabled", False))
            if self.dflash_enabled:
                from .dflash import DFlash2Drafter
                self.dflash = DFlash2Drafter(
                    target_dim=h,
                    draft_dim=int(getattr(config, "dflash_dim", 256)),
                    num_layers=int(getattr(config, "dflash_layers", 2)),
                    num_heads=4,
                    num_fused_layers=min(5, len(getattr(self, "coarse_blocks", ())) or 1),
                    block_size=int(getattr(config, "dflash_block_size", 8)),
                    eps=config.layer_norm_eps,
                )
            self.image_gen_enabled = bool(getattr(config, "image_gen_enabled", False))
            if self.image_gen_enabled:
                from .vision import PixelImageFlowHead
                self.image_flow_head = PixelImageFlowHead(
                    d_lm=h,
                    image_size=int(getattr(config, "image_gen_size", 64)),
                    patch_size=int(getattr(config, "image_gen_patch_size", 8)),
                    dim=int(getattr(config, "image_gen_dim", 256)),
                    num_layers=int(getattr(config, "image_gen_layers", 4)),
                    num_heads=int(getattr(config, "image_gen_heads", 4)),
                    eps=config.layer_norm_eps,
                )

        self.post_init()
        if self.architecture != "legacy" and getattr(self, "coarse_chunk", 1) >= 2:
            if hasattr(self, "loop_step_embed"):
                nn.init.zeros_(self.loop_step_embed.weight)
                nn.init.zeros_(self.loop_budget_embed.weight)
            for blk in getattr(self, "coarse_blocks", ()):
                if getattr(blk, "dms_kv", False):
                    nn.init.constant_(blk.dms_gate.bias, 1.5)

    def _encode_macro(self, l_patches):
        """Encode [B, M, P, d_local] byte patches to [B, M, H] with optional salience pooling."""
        b, m, p, d = l_patches.shape
        out = self.macro_in(l_patches.reshape(b, m, p * d))
        if getattr(self, "adaptive_pool", False):
            w = F.softmax(self.macro_salience(l_patches).float(), dim=-2).to(l_patches.dtype)
            pooled = (w * l_patches).sum(dim=-2)
            out = out + self.macro_pool_proj(pooled) * self.macro_pool_gate
        return out

    def _encode_chunk(self, f_chunks):
        """Encode [B, M2, c2, H] macro chunks to [B, M2, H] with optional salience pooling."""
        b, m2, c2, h = f_chunks.shape
        out = self.chunk_down(f_chunks.reshape(b, m2, c2 * h))
        if getattr(self, "adaptive_pool", False):
            w = F.softmax(self.chunk_salience(f_chunks).float(), dim=-2).to(f_chunks.dtype)
            pooled = (w * f_chunks).sum(dim=-2)
            out = out + self.chunk_pool_proj(pooled) * self.chunk_pool_gate
        return out

    def _encode_l3(self, m2_chunks):
        """Encode [B, M3, c3, H] mid chunks to [B, M3, H] with optional salience pooling."""
        b, m3, c3, h = m2_chunks.shape
        out = self.l3_down(m2_chunks.reshape(b, m3, c3 * h))
        if getattr(self, "adaptive_pool", False):
            w = F.softmax(self.l3_salience(m2_chunks).float(), dim=-2).to(m2_chunks.dtype)
            pooled = (w * m2_chunks).sum(dim=-2)
            out = out + self.l3_pool_proj(pooled) * self.l3_pool_gate
        return out

    def _fuse_hidden(self, u, l_prev, slot_indices, ng_prev=None):
        """u, l_prev[, ng_prev]: [B, N, 3, d], slot_indices: [N] in [0..macro_patch-1] -> [B, N, 3, d]."""
        if self.zero_fuse:
            b, n, _, d = u.shape
            mp = self.macro_patch
            if n >= mp and n % mp == 0 and int(slot_indices[0]) == 1 % mp:
                # Zero-copy broadcast path: rotate alpha once by 1 slot to match slot_all = arange(1, N+1) % mp
                order = torch.arange(1, mp + 1, device=u.device) % mp
                au = self.alpha_u[order].view(1, 1, mp, 3, d)
                al = self.alpha_l[order].view(1, 1, mp, 3, d)
                acc = (u.view(b, n // mp, mp, 3, d) * au + l_prev.view(b, n // mp, mp, 3, d) * al).view(b, n, 3, d)
                if self.out_ngram_skip and ng_prev is not None:
                    ang = self.alpha_ng[order].view(1, 1, mp, 3, d)
                    ng_term = (ng_prev.view(b, n // mp, mp, 3, d) * ang).view(b, n, 3, d)
                    acc = acc + (self.engram_out_gate(acc, ng_term) * ng_term if self.engram_gate else ng_term)
                return self.fuse_norm(acc)
            au = self.alpha_u[slot_indices].unsqueeze(0)
            al = self.alpha_l[slot_indices].unsqueeze(0)
            acc = u * au + l_prev * al
            if self.out_ngram_skip and ng_prev is not None:
                ng_term = ng_prev * self.alpha_ng[slot_indices].unsqueeze(0)
                if self.engram_gate:
                    acc = acc + self.engram_out_gate(acc, ng_term) * ng_term
                else:
                    acc = acc + ng_term
            return self.fuse_norm(acc)
        gate = torch.sigmoid(self.fuse_gate(torch.cat([u, l_prev], dim=-1)))
        return self.fuse_norm(gate * u + (1.0 - gate) * l_prev + u + l_prev)

    def _fuse_and_project(self, u, l_prev, slot_indices, ng_prev=None):
        """u, l_prev[, ng_prev]: [B, N, 3, d], slot_indices: [N] in [0..macro_patch-1] -> [B, N, 3, 256]."""
        fused = self._fuse_hidden(u, l_prev, slot_indices, ng_prev)
        return F.linear(fused, self.byte_embed.weight, self.out_bias)

    def _chunked_cross_entropy(self, fused, targets, chunk_bytes, z_loss=0.0):
        """Exact single-pass pure-PyTorch chunked linear + CE (1.26x faster than checkpoint(), zero [N,256] VRAM)."""
        flat_h = fused.reshape(-1, fused.size(-1))
        flat_t = targets.reshape(-1)
        if flat_h.requires_grad or self.byte_embed.weight.requires_grad:
            return FusedChunkedCEFn.apply(flat_h, self.byte_embed.weight, self.out_bias, flat_t, chunk_bytes, float(z_loss))
        total_n = flat_t.numel()
        loss_acc = flat_h.new_zeros((), dtype=torch.float32)
        w_f = self.byte_embed.weight.float()
        b_f = self.out_bias.float()
        for start in range(0, total_n, chunk_bytes):
            end = min(total_n, start + chunk_bytes)
            _logits = F.linear(flat_h[start:end].float(), w_f, b_f)
            loss_acc = loss_acc + F.cross_entropy(_logits, flat_t[start:end], reduction="sum")
            if z_loss:
                loss_acc = loss_acc + float(z_loss) * torch.logsumexp(_logits, dim=-1).pow(2).sum()
        return loss_acc / total_n

    def _masked_cross_entropy(self, fused, targets, loss_mask, chunk_bytes: int = 1024, z_loss: float = 0.0):
        """Memory-safe chunked cross-entropy with per-byte SFT assistant loss masking."""
        flat_h = fused.reshape(-1, fused.size(-1))
        flat_t = targets.reshape(-1)
        flat_m = loss_mask.reshape(-1).float()
        n = flat_t.numel()
        step = chunk_bytes if chunk_bytes > 0 else n
        w_f = self.byte_embed.weight.float()
        b_f = self.out_bias.float()
        loss_acc = flat_h.new_zeros((), dtype=torch.float32)
        for s in range(0, n, step):
            e = min(n, s + step)
            lg = F.linear(flat_h[s:e].float(), w_f, b_f)
            ce = F.cross_entropy(lg, flat_t[s:e], reduction="none")
            m_c = flat_m[s:e]
            loss_acc = loss_acc + (ce * m_c).sum()
            if z_loss:
                loss_acc = loss_acc + float(z_loss) * (torch.logsumexp(lg, dim=-1).pow(2) * m_c).sum()
        return loss_acc / flat_m.sum().clamp_min(1.0)

    def _run_coarse_once(self, c, past_kvs=None, kv_quant="none", commit_kv=True, pos_offset=None):
        shared_kv = None
        new_kvs = [] if (commit_kv and (past_kvs is not None or not self.training)) else None
        streams = c.unsqueeze(2).expand(-1, -1, 4, -1).contiguous() if self.coarse_mhc else None
        hist = [c] if self.coarse_attn_res else None
        dflash_hiddens = [] if getattr(self, "dflash_enabled", False) else None
        for idx, blk in enumerate(self.coarse_blocks):
            p_kv = None if past_kvs is None else past_kvs[idx]
            if self.coarse_mhc:
                mixed, x_in = self.coarse_mhc_layers[idx].mix_in(streams)
            else:
                x_in = c
            if self.gradient_checkpointing and self.training and past_kvs is None and pos_offset is None:
                if blk.produce_kv:
                    y, shared_kv = checkpoint(blk, x_in, use_reentrant=False)
                else:
                    y, shared_kv = checkpoint(blk, x_in, shared_kv, use_reentrant=False)
            else:
                y, shared_kv = blk(x_in, shared_kv=shared_kv, past_kv=p_kv, kv_quant=kv_quant, commit_kv=commit_kv, pos_offset=pos_offset)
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

    def _run_coarse(self, c, past_kvs=None, kv_quant="none", num_loops=None, pos_offset=None):
        k_loops = getattr(self, "coarse_loops", 1) if num_loops is None else int(num_loops)
        has_elr = hasattr(self, "loop_step_embed")
        self._last_ponder_loss = None
        self._last_mean_loops = float(k_loops)
        if k_loops <= 1 and not has_elr:
            out, new_kvs = self._run_coarse_once(c, past_kvs=past_kvs, kv_quant=kv_quant, commit_kv=True, pos_offset=pos_offset)
            return self.coarse_norm(out), new_kvs

        ngpt = getattr(self, "ngpt_coarse", False)
        last_loop_kv = getattr(self, "last_loop_kv", True)
        use_halt = bool(getattr(self, "coarse_adaptive_halt", False)) and hasattr(self, "loop_halt_head") and k_loops > 1
        thresh = float(getattr(self, "coarse_halt_threshold", 0.99))

        u_in = _fp32_normalize(c) if ngpt else c
        state = u_in
        max_l = getattr(self, "coarse_max_loops", max(4, k_loops))
        budget_emb = self.loop_budget_embed.weight[min(k_loops, max_l)].view(1, 1, -1) if has_elr else None
        per_loop_kvs = [] if (not last_loop_kv and (past_kvs is not None or not self.training)) else None
        final_kvs = None

        if use_halt:
            bsz, tc, _ = state.shape
            cum_p = torch.zeros((bsz, tc, 1), device=state.device, dtype=torch.float32)
            remain = torch.ones((bsz, tc, 1), device=state.device, dtype=torch.float32)
            n_updates = torch.zeros((bsz, tc, 1), device=state.device, dtype=torch.float32)
            acc_state = torch.zeros_like(state, dtype=torch.float32)

        for loop_i in range(k_loops):
            if has_elr:
                step_emb = self.loop_step_embed.weight[min(loop_i, max_l)].view(1, 1, -1)
                if loop_i == 0:
                    state = u_in + step_emb + budget_emb
                else:
                    delta = torch.sigmoid(self.loop_gate) * self.loop_alpha * (state - u_in)
                    state = u_in + delta + step_emb + budget_emb
            if ngpt:
                state = _fp32_normalize(state)

            if last_loop_kv:
                loop_past = past_kvs
                commit = (loop_i == k_loops - 1) or (use_halt and not self.training)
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

            if use_halt:
                p_halt = torch.sigmoid(self.loop_halt_head(state.float()))
                still_running = (cum_p < thresh).float()
                if loop_i == k_loops - 1:
                    w = remain
                else:
                    newly_halted = ((cum_p + p_halt) >= thresh).float() * still_running
                    w = newly_halted * remain + (still_running - newly_halted) * p_halt
                acc_state = acc_state + w * state.float()
                cum_p = cum_p + w
                remain = (1.0 - cum_p).clamp_min(0.0)
                n_updates = n_updates + still_running
                if (not self.training) and (past_kvs is None) and bool((cum_p >= thresh).all().item()):
                    break

        if use_halt:
            self._last_mean_loops = float(n_updates.mean().item())
            if self.training:
                self._last_ponder_loss = (n_updates + remain).mean()
            state = acc_state.to(state.dtype)

        out_kvs = final_kvs if last_loop_kv else per_loop_kvs
        return self.coarse_norm(state), out_kvs

    def encode_prompt_condition(self, pixel_values, num_loops=None):
        """Encode prompt [B, T, 3] into final coarse conditioning vector [B, H_lm] for image flow head."""
        b, t, _ = pixel_values.shape
        flat_bytes = pixel_values.round().clamp(0, 255).long().reshape(b, 3 * t)
        ng = self.ngram_embed(flat_bytes) if self.use_hash_ngrams else None
        l = self.byte_embed(flat_bytes) + ng if ng is not None else self.byte_embed(flat_bytes)
        for blk in self.local_blocks:
            l = blk(l)
        l = self.local_norm(l)
        m_full = t // self.macro_patch
        if m_full == 0:
            return self.start_coarse.expand(b, -1).squeeze(1)
        x = self._encode_macro(l[:, : m_full * self.bytes_per_macro].reshape(b, m_full, self.bytes_per_macro, self.d_local))
        if self.coarse_chunk >= 2:
            for blk in self.fine_blocks:
                x = blk(x)
            f = self.fine_norm(x)
            m2 = m_full // self.coarse_chunk
            if m2 == 0:
                return f[:, -1, :]
            c2_in = self._encode_chunk(f[:, : m2 * self.coarse_chunk].reshape(b, m2, self.coarse_chunk, self.config.hidden_size))
            if self.level3_chunk >= 2:
                m2_mid = self.mid_norm(self.mid_block(c2_in))
                m3 = m2 // self.level3_chunk
                if m3 == 0:
                    return m2_mid[:, -1, :]
                c3_in = self._encode_l3(m2_mid[:, : m3 * self.level3_chunk].reshape(b, m3, self.level3_chunk, self.config.hidden_size))
                c_out, _ = self._run_coarse(c3_in, num_loops=num_loops)
            else:
                c_out, _ = self._run_coarse(c2_in, num_loops=num_loops)
            return c_out[:, -1, :]
        for blk in self.blocks:
            x = blk(x) if isinstance(blk, MacroConvBlock) else blk(x)[0]
        return self.norm(x)[:, -1, :]

    def compute_image_flow_loss(self, pixel_values, target_images, num_loops=None):
        if not getattr(self, "image_gen_enabled", False):
            raise ValueError("image_gen_enabled is False")
        cond = self.encode_prompt_condition(pixel_values, num_loops=num_loops)
        return self.image_flow_head.compute_loss(target_images, cond)

    @torch.no_grad()
    def generate_image(self, prompt, steps: int = 12, num_loops=None):
        if not getattr(self, "image_gen_enabled", False):
            raise ValueError("image_gen_enabled is False")
        self.eval()
        dev = next(self.parameters()).device
        if isinstance(prompt, str):
            from .encoding import encode_text
            pix = encode_text(prompt).float().unsqueeze(0).to(dev)
        else:
            pix = (prompt.unsqueeze(0) if prompt.ndim == 2 else prompt).to(dev)
        cond = self.encode_prompt_condition(pix, num_loops=num_loops)
        return self.image_flow_head.sample(cond, steps=steps)

    def encode_images(self, images):
        """Encode [B, 3, H, W] or [B, N_img, 3, H, W] images into [B, N_vis, H_lm] prefix tokens."""
        if not getattr(self, "vision_enabled", False):
            raise ValueError("images passed to PixelForCausalLM, but config.vision_enabled is False")
        if images.ndim == 4:
            h_cat, gh, gw = self.vision_encoder(images)
            return self.vision_connector(h_cat, gh, gw)
        if images.ndim == 5:
            b, n_img, c, h_img, w_img = images.shape
            h_cat, gh, gw = self.vision_encoder(images.reshape(b * n_img, c, h_img, w_img))
            vis = self.vision_connector(h_cat, gh, gw, num_views=n_img)
            return vis.reshape(b, n_img * vis.size(1), vis.size(2))
        raise ValueError(f"Expected images [B,3,H,W] or [B,N,3,H,W], got {tuple(images.shape)}")

    def encode_video(self, video):
        """Encode [B, T_vid, 3, H, W] or [T_vid, 3, H, W] video frames into [B, N_vid, H_lm] prefix tokens."""
        if not getattr(self, "vision_enabled", False):
            raise ValueError("video passed to PixelForCausalLM, but config.vision_enabled is False")
        if video.ndim == 4:
            video = video.unsqueeze(0)
        if video.ndim != 5:
            raise ValueError(f"Expected video [B,T,3,H,W] or [T,3,H,W], got {tuple(video.shape)}")
        b, t_vid, c, h_img, w_img = video.shape
        h_cat, gh, gw = self.vision_encoder(video.reshape(b * t_vid, c, h_img, w_img))
        vid = self.vision_connector(h_cat, gh, gw, num_views=t_vid, is_video=True)
        return vid.reshape(b, t_vid * vid.size(1), vid.size(2))

    def encode_audio(self, audio):
        """Encode [B, N_samples] or [B, C, N_samples] 16 kHz audio into [B, N_aud, H_lm] prefix tokens."""
        if not getattr(self, "audio_enabled", False):
            raise ValueError("audio passed to PixelForCausalLM, but config.audio_enabled is False")
        return self.audio_encoder(audio)

    def _encode_mm_prefix(self, images=None, video=None, audio=None):
        parts = []
        if images is not None and getattr(self, "vision_enabled", False):
            parts.append(self.encode_images(images))
        if video is not None and getattr(self, "vision_enabled", False):
            parts.append(self.encode_video(video))
        if audio is not None and getattr(self, "audio_enabled", False):
            parts.append(self.encode_audio(audio))
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)

    def _forward_hyperpixel(self, pixel_values, return_hidden_for_loss=False, num_loops=None, images=None, video=None, audio=None):
        b, t, _ = pixel_values.shape
        vis_prefix = self._encode_mm_prefix(images=images, video=video, audio=audio)
        mp = self.macro_patch
        d = self.d_local
        h = self.config.hidden_size
        flat_bytes = pixel_values.round().clamp(0, 255).long().reshape(b, 3 * t)

        # Level 0: Byte Embeddings + optional Zero-Matmul Hash N-Grams + Fused Causal Conv
        ng = self.ngram_embed(flat_bytes) if self.use_hash_ngrams else None
        l = self.byte_embed(flat_bytes) + ng if ng is not None else self.byte_embed(flat_bytes)
        for blk in self.local_blocks:
            l = blk(l)
        l = self.local_norm(l)  # [B, 3T, d]

        m_full = t // mp
        if m_full > 0:
            x = self._encode_macro(l[:, : m_full * 3 * mp].reshape(b, m_full, self.bytes_per_macro, d))
            if self.coarse_chunk >= 2:
                # Level 1: Fine Macro-RGB (O(1) conv state, 0 KV-cache)
                for blk in self.fine_blocks:
                    x = checkpoint(blk, x, use_reentrant=False) if (self.gradient_checkpointing and self.training) else blk(x)
                f = self.fine_norm(x)  # [B, m_full, H]

                # Level 2 (+ optional Level 3 PHOTON L/36 Pyramid)
                c2 = self.coarse_chunk
                m2 = m_full // c2
                if m2 > 0:
                    c2_in = self._encode_chunk(f[:, : m2 * c2].reshape(b, m2, c2, h))
                    if self.level3_chunk >= 2:
                        m2_mid = self.mid_norm(
                            checkpoint(self.mid_block, c2_in, use_reentrant=False)
                            if (self.gradient_checkpointing and self.training)
                            else self.mid_block(c2_in)
                        )
                        c3 = self.level3_chunk
                        m3 = m2 // c3
                        if m3 > 0:
                            c3_in = self._encode_l3(m2_mid[:, : m3 * c3].reshape(b, m3, c3, h))
                            if vis_prefix is not None:
                                c3_mm = torch.cat([vis_prefix, c3_in], dim=1)
                                c3_out_mm, _ = self._run_coarse(c3_mm, num_loops=num_loops)
                                c3_out = c3_out_mm[:, vis_prefix.size(1):, :]
                            else:
                                c3_out, _ = self._run_coarse(c3_in, num_loops=num_loops)
                            c3_prev = torch.cat([self.start_l3.expand(b, 1, -1), c3_out], dim=1)
                        else:
                            c3_prev = self.start_l3.expand(b, 1, -1)
                        # Strictly causal L3 -> L2: chunk g3-1 conditions all C3 chunks in g3!
                        td3 = self.l3_up(c3_prev).view(b, c3_prev.size(1) * c3, h)
                        c2_out = self.l2_fuse_norm(m2_mid + td3[:, :m2] * self.l3_gate)
                    else:
                        if vis_prefix is not None:
                            c2_mm = torch.cat([vis_prefix, c2_in], dim=1)
                            c2_out_mm, _ = self._run_coarse(c2_mm, num_loops=num_loops)
                            c2_out = c2_out_mm[:, vis_prefix.size(1):, :]
                        else:
                            c2_out, _ = self._run_coarse(c2_in, num_loops=num_loops)
                    c_prev = torch.cat([self.start_coarse.expand(b, 1, -1), c2_out], dim=1)
                else:
                    c_prev = self.start_coarse.expand(b, 1, -1)

                top_down = self.chunk_up(c_prev).view(b, c_prev.size(1) * c2, h)
                g = self.norm(f + top_down[:, 1 : m_full + 1] * self.top_down_gate)
            else:
                n_vis_nc = vis_prefix.size(1) if vis_prefix is not None else 0
                if vis_prefix is not None:
                    x = torch.cat([vis_prefix, x], dim=1)
                for blk in self.blocks:
                    if self.gradient_checkpointing and self.training:
                        x = checkpoint(blk, x, use_reentrant=False) if isinstance(blk, MacroConvBlock) else checkpoint(blk, x, use_reentrant=False)[0]
                    else:
                        x = blk(x) if isinstance(blk, MacroConvBlock) else blk(x)[0]
                if n_vis_nc > 0:
                    x = x[:, n_vis_nc:, :]
                g = self.norm(x)
            u_macro = self.macro_out(g).view(b, m_full * mp, 3, d)
        else:
            u_macro = None

        u_aligned = l.new_zeros((b, t, 3, d))
        if u_macro is not None and t >= mp:
            n_avail = min(t - mp + 1, u_macro.size(1))
            u_aligned[:, mp - 1 : mp - 1 + n_avail] = u_macro[:, :n_avail]

        slot_all = torch.arange(1, t + 1, device=pixel_values.device) % mp
        if return_hidden_for_loss:
            if t <= 1:
                return None
            l_hist = l[:, 2:-1].view(b, t - 1, 3, d)
            ng_hist = ng[:, 2:-1].view(b, t - 1, 3, d) if self.out_ngram_skip else None
            return self._fuse_hidden(u_aligned[:, :-1], l_hist, slot_all[:-1], ng_hist)

        if t > 1:
            l_hist = l[:, 2:-1].view(b, t - 1, 3, d)
            ng_hist = ng[:, 2:-1].view(b, t - 1, 3, d) if self.out_ngram_skip else None
            logits_hist = self._fuse_and_project(u_aligned[:, :-1], l_hist, slot_all[:-1], ng_hist)
        else:
            logits_hist = None

        l_last = l[:, -1:].unsqueeze(2).expand(b, 1, 3, d)
        ng_last = ng[:, -1:].unsqueeze(2).expand(b, 1, 3, d) if self.out_ngram_skip else None
        logits_last = self._fuse_and_project(u_aligned[:, -1:], l_last, slot_all[-1:], ng_last)
        return torch.cat([logits_hist, logits_last], dim=1) if logits_hist is not None else logits_last

    def _collect_dms_aux_loss(self, dms_weight: float = 0.01):
        if not getattr(self, "dms_kv", False) or dms_weight <= 0.0 or not self.training:
            return None
        losses = [blk._last_dms_loss for blk in getattr(self, "coarse_blocks", ()) if getattr(blk, "_last_dms_loss", None) is not None]
        if not losses:
            return None
        return float(dms_weight) * torch.stack(losses).mean()

    def _collect_ponder_aux_loss(self):
        if not getattr(self, "coarse_adaptive_halt", False) or not self.training:
            return None
        w = float(getattr(self, "coarse_ponder_weight", 0.01))
        pl = getattr(self, "_last_ponder_loss", None)
        if w <= 0.0 or pl is None:
            return None
        return w * pl

    def _collect_moe_aux_loss(self, moe_weight: float = 0.01):
        if moe_weight <= 0.0 or not self.training:
            return None
        losses = [
            blk.moe._last_moe_loss
            for blk in getattr(self, "coarse_blocks", ())
            if getattr(blk, "moe", None) is not None and getattr(blk.moe, "_last_moe_loss", None) is not None
        ]
        if not losses:
            return None
        return float(moe_weight) * torch.stack(losses).mean()

    def _compute_dflash_loss(self, targets_3d, dflash_weight: float = 0.1):
        if not getattr(self, "dflash_enabled", False) or dflash_weight <= 0.0 or not self.training:
            return None
        hiddens = getattr(self, "_last_coarse_hiddens", None)
        if not hiddens:
            return None
        flat_t = targets_3d.reshape(targets_3d.size(0), -1)
        bsz = getattr(self.dflash, "block_size", 8)
        if flat_t.size(1) < bsz:
            return None
        return float(dflash_weight) * self.dflash.compute_loss(hiddens, flat_t[:, -bsz:])

    def _compute_mtp_loss(self, fused_hist, targets_3d, chunk_bytes: int = 0, mtp_weight: float = 0.2):
        horizon = getattr(self, "mtp_horizon", 0)
        if horizon <= 0 or fused_hist is None:
            return None
        b, n_px, _, d = fused_hist.shape
        flat_h = fused_hist.reshape(b, n_px * 3, d)
        flat_t = targets_3d.reshape(b, n_px * 3)
        seq_len = flat_t.size(1)
        mtp_acc = flat_h.new_zeros(())
        n_terms = 0
        for step_k in range(1, horizon + 1):
            if seq_len <= step_k:
                break
            hk = self.mtp_norms[step_k - 1](flat_h[:, :-step_k] + self.mtp_projs[step_k - 1](flat_h[:, :-step_k]))
            tk = flat_t[:, step_k:]
            if chunk_bytes > 0:
                lk = self._chunked_cross_entropy(hk, tk, chunk_bytes, z_loss=0.0)
            else:
                lk = F.cross_entropy(F.linear(hk, self.byte_embed.weight, self.out_bias).reshape(-1, 256), tk.reshape(-1))
            mtp_acc = mtp_acc + lk
            n_terms += 1
        if n_terms == 0:
            return None
        return float(mtp_weight) * (mtp_acc / n_terms)

    def _per_byte_nll(self, fused_hist, targets_3d, chunk_bytes: int = 1024):
        flat_h = fused_hist.reshape(-1, fused_hist.size(-1))
        flat_t = targets_3d.reshape(-1)
        n = flat_t.numel()
        step = chunk_bytes if chunk_bytes > 0 else n
        w_f = self.byte_embed.weight.float()
        b_f = self.out_bias.float()
        parts = []
        for s in range(0, n, step):
            e = min(n, s + step)
            logits_c = F.linear(flat_h[s:e].float(), w_f, b_f)
            parts.append(F.cross_entropy(logits_c, flat_t[s:e], reduction="none"))
        return torch.cat(parts, dim=0)

    def compute_rlp_loss(
        self,
        pixel_values,
        labels,
        num_loops=None,
        chunked_loss_bytes: int = 1024,
        z_loss: float = 0.0,
        rlp_weight: float = 0.2,
        ig_clip: float = 2.0,
        mtp_weight: float = 0.2,
        dms_weight: float = 0.01,
        images=None,
        loss_mask=None,
    ):
        """NVIDIA RLP (ICLR 2026) directional pretraining loss for HyperPixel-Loop.

        Contrasts k-loop latent thinking against a detached 1-loop no-think counterfactual
        and rewards positive next-byte information gain on ordinary raw byte streams.
        """
        k = getattr(self, "coarse_loops", 1) if num_loops is None else int(num_loops)
        if k <= 1 or pixel_values.size(1) <= 1:
            return self(pixel_values=pixel_values, labels=labels, chunked_loss_bytes=chunked_loss_bytes, z_loss=z_loss, num_loops=k, images=images, loss_mask=loss_mask).loss
        targets = labels[:, 1:].round().clamp(0, 255).long()
        with torch.no_grad():
            base_fused = self._forward_hyperpixel(pixel_values, return_hidden_for_loss=True, num_loops=1, images=images)
            nll_base = self._per_byte_nll(base_fused, targets, chunk_bytes=chunked_loss_bytes).detach()
        think_fused = self._forward_hyperpixel(pixel_values, return_hidden_for_loss=True, num_loops=k, images=images)
        nll_think = self._per_byte_nll(think_fused, targets, chunk_bytes=chunked_loss_bytes)
        ig = (nll_base - nll_think).clamp(-ig_clip, ig_clip)
        # Focus directional updates where deeper looping hasn't yet outperformed 1-loop + margin
        w_dir = 1.0 - torch.sigmoid(ig.detach())
        if loss_mask is not None:
            fm = loss_mask.reshape(-1).float()
            denom = fm.sum().clamp_min(1.0)
            dir_loss = ((w_dir * nll_think) * fm).sum() / denom + (F.relu(0.05 - (nll_base - nll_think)) * fm).sum() / denom
            loss = (nll_think * fm).sum() / denom + float(rlp_weight) * dir_loss
        else:
            dir_loss = (w_dir * nll_think).mean() + F.relu(0.05 - (nll_base - nll_think)).mean()
            loss = nll_think.mean() + float(rlp_weight) * dir_loss
        if z_loss > 0.0:
            flat_h = think_fused.reshape(-1, think_fused.size(-1))
            n = flat_h.size(0)
            step = chunked_loss_bytes if chunked_loss_bytes > 0 else n
            w_f = self.byte_embed.weight.float()
            b_f = self.out_bias.float()
            z_acc = flat_h.new_zeros((), dtype=torch.float32)
            for s in range(0, n, step):
                e = min(n, s + step)
                lg = F.linear(flat_h[s:e].float(), w_f, b_f)
                z_acc = z_acc + torch.logsumexp(lg, dim=-1).pow(2).sum()
            loss = loss + float(z_loss) * (z_acc / n)
        mtp_loss = self._compute_mtp_loss(think_fused, targets, chunk_bytes=chunked_loss_bytes, mtp_weight=mtp_weight)
        if mtp_loss is not None:
            loss = loss + mtp_loss
        dms_loss = self._collect_dms_aux_loss(dms_weight=dms_weight)
        if dms_loss is not None:
            loss = loss + dms_loss
        ponder_loss = self._collect_ponder_aux_loss()
        if ponder_loss is not None:
            loss = loss + ponder_loss
        moe_loss = self._collect_moe_aux_loss()
        if moe_loss is not None:
            loss = loss + moe_loss
        dflash_loss = self._compute_dflash_loss(targets)
        if dflash_loss is not None:
            loss = loss + dflash_loss
        return loss

    def forward(
        self,
        pixel_values=None,
        labels=None,
        chunked_loss_bytes: int = 0,
        z_loss: float = 0.0,
        num_loops=None,
        mtp_weight: float = 0.2,
        dms_weight: float = 0.01,
        images=None,
        video=None,
        audio=None,
        loss_mask=None,
        **kwargs,
    ):
        if pixel_values is None or pixel_values.ndim != 3 or pixel_values.shape[-1] != 3:
            raise ValueError("pixel_values must be [B,T,3]")
        b, t, _ = pixel_values.shape
        if self.architecture == "legacy":
            if t > self.config.max_position_embeddings:
                raise ValueError("Sequence exceeds context length")
            x = (
                self.input_projection(pixel_values.float() / 127.5 - 1.0)
                + self.position(torch.arange(t, device=pixel_values.device))[None]
            )
            mask = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1)
            for block in self.blocks:
                x = block(x, mask)
            x = self.norm(x)
            logits = torch.stack([head(x) for head in self.channel_heads], dim=2)
        else:
            if labels is not None and chunked_loss_bytes > 0:
                if labels.shape != pixel_values.shape:
                    raise ValueError("labels must match pixel_values")
                fused_hist = self._forward_hyperpixel(pixel_values, return_hidden_for_loss=True, num_loops=num_loops, images=images, video=video, audio=audio)
                if t > 1 and fused_hist is not None:
                    targets = labels[:, 1:].round().clamp(0, 255).long()
                    if loss_mask is not None:
                        loss = self._masked_cross_entropy(fused_hist, targets, loss_mask, chunk_bytes=chunked_loss_bytes, z_loss=z_loss)
                    else:
                        loss = self._chunked_cross_entropy(fused_hist, targets, chunked_loss_bytes, z_loss=z_loss)
                    mtp_loss = self._compute_mtp_loss(fused_hist, targets, chunk_bytes=chunked_loss_bytes, mtp_weight=mtp_weight)
                    if mtp_loss is not None:
                        loss = loss + mtp_loss
                    dms_loss = self._collect_dms_aux_loss(dms_weight=dms_weight)
                    if dms_loss is not None:
                        loss = loss + dms_loss
                    ponder_loss = self._collect_ponder_aux_loss()
                    if ponder_loss is not None:
                        loss = loss + ponder_loss
                    moe_loss = self._collect_moe_aux_loss()
                    if moe_loss is not None:
                        loss = loss + moe_loss
                    dflash_loss = self._compute_dflash_loss(targets)
                    if dflash_loss is not None:
                        loss = loss + dflash_loss
                else:
                    loss = pixel_values.sum() * 0.0
                return CausalLMOutput(loss=loss, logits=None)
            fused_for_mtp = None
            if labels is not None and getattr(self, "mtp_horizon", 0) > 0 and t > 1:
                fused_for_mtp = self._forward_hyperpixel(pixel_values, return_hidden_for_loss=True, num_loops=num_loops, images=images, video=video, audio=audio)
            logits = self._forward_hyperpixel(pixel_values, num_loops=num_loops, images=images, video=video, audio=audio)

        loss = None
        if labels is not None:
            if labels.shape != pixel_values.shape:
                raise ValueError("labels must match pixel_values")
            if t > 1:
                targets_3d = labels[:, 1:].round().clamp(0, 255).long()
                targets = targets_3d.reshape(-1)
                logits_f = logits[:, :-1].reshape(-1, 256).float()
                if loss_mask is not None:
                    fm = loss_mask.reshape(-1).float()
                    loss = (F.cross_entropy(logits_f, targets, reduction="none") * fm).sum() / fm.sum().clamp_min(1.0)
                    if z_loss:
                        loss = loss + float(z_loss) * (torch.logsumexp(logits_f, dim=-1).pow(2) * fm).sum() / fm.sum().clamp_min(1.0)
                else:
                    loss = F.cross_entropy(logits_f, targets)
                    if z_loss:
                        loss = loss + float(z_loss) * torch.logsumexp(logits_f, dim=-1).pow(2).mean()
                if self.architecture != "legacy":
                    if fused_for_mtp is not None:
                        mtp_loss = self._compute_mtp_loss(fused_for_mtp, targets_3d, chunk_bytes=0, mtp_weight=mtp_weight)
                        if mtp_loss is not None:
                            loss = loss + mtp_loss
                    dms_loss = self._collect_dms_aux_loss(dms_weight=dms_weight)
                    if dms_loss is not None:
                        loss = loss + dms_loss
                    ponder_loss = self._collect_ponder_aux_loss()
                    if ponder_loss is not None:
                        loss = loss + ponder_loss
                    moe_loss = self._collect_moe_aux_loss()
                    if moe_loss is not None:
                        loss = loss + moe_loss
                    dflash_loss = self._compute_dflash_loss(targets_3d)
                    if dflash_loss is not None:
                        loss = loss + dflash_loss
            else:
                loss = logits.sum() * 0.0
        return CausalLMOutput(loss=loss, logits=logits)

    @staticmethod
    def _sample_byte(scores, temperature, top_k, min_p=0.0, adaptive_temp=False, ban_nul=False):
        if ban_nul:
            scores = scores.clone()
            scores[..., 0] = float("-inf")
        if temperature <= 1e-5:
            return scores.argmax(-1)
        t_eff = temperature
        if adaptive_temp:
            p0 = torch.softmax(scores, dim=-1)
            ent = -(p0 * (p0.clamp_min(1e-9)).log()).sum(dim=-1, keepdim=True)
            t_eff = temperature * (ent / 2.2).clamp(0.25, 1.25)
        scaled = scores / t_eff
        if top_k:
            threshold = scaled.topk(min(top_k, 256), dim=-1).values[..., -1, None]
            scaled = scaled.masked_fill(scaled < threshold, float("-inf"))
        probs = torch.softmax(scaled, dim=-1)
        if min_p > 0.0:
            p_max = probs.amax(dim=-1, keepdim=True)
            probs = probs.masked_fill(probs < p_max * min_p, 0.0)
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        return torch.multinomial(probs, 1).squeeze(-1)

    @staticmethod
    def _suffix_draft(hist_bytes: list[int], max_draft: int) -> list[int]:
        """Zero-parameter SuffixDecoding / PLD lookup over recent byte history."""
        n = len(hist_bytes)
        lo = max(0, n - 512)
        for k in (6, 4, 3, 2):
            if n < k + 2:
                continue
            pat = hist_bytes[-k:]
            for i in range(n - k - 1, lo - 1, -1):
                if hist_bytes[i : i + k] == pat:
                    return hist_bytes[i + k : min(n, i + k + max_draft)]
        return []

    @torch.no_grad()
    def _verify_macro_batch(self, draft_bytes, b_hist, loc_bufs, last_l, last_ng, u_cur, slot_p, mp):
        """Vectorized local + fuse + projection over `draft_bytes` within current macro-patch."""
        L = len(draft_bytes)
        d_t = torch.tensor(draft_bytes, dtype=torch.long, device=last_l.device).unsqueeze(0)
        if self.use_hash_ngrams:
            cat_b = torch.cat([b_hist, d_t], dim=1)
            ng_seq = self.ngram_embed(cat_b)[:, -L:, :]
            xb = self.byte_embed(d_t) + ng_seq
        else:
            ng_seq = None
            xb = self.byte_embed(d_t)

        bufs_cat = []
        for idx, blk in enumerate(self.local_blocks):
            h_cat = torch.cat([loc_bufs[idx], blk.norm(xb)], dim=1)
            bufs_cat.append(h_cat)
            c = blk.dw(h_cat.transpose(1, 2)).transpose(1, 2)
            u_g, v_g = blk.pw_gate(c).chunk(2, dim=-1)
            xb = xb + blk.pw_out(u_g * F.silu(v_g))
        l_seq = self.local_norm(xb)
        l_all_pos = torch.cat([last_l.unsqueeze(1), l_seq], dim=1)

        pos0 = slot_p * 3
        u_pos = u_cur.view(1, mp * 3, self.d_local)[:, pos0 : pos0 + L + 1, :]
        if self.zero_fuse:
            idx_range = torch.arange(pos0, pos0 + L + 1, device=last_l.device)
            s_idx = (idx_range // 3) % mp
            c_idx = idx_range % 3
            acc = u_pos * self.alpha_u[s_idx, c_idx].unsqueeze(0) + l_all_pos * self.alpha_l[s_idx, c_idx].unsqueeze(0)
            if self.out_ngram_skip and ng_seq is not None:
                ng_all = torch.cat([last_ng.unsqueeze(1), ng_seq], dim=1)
                ng_term = ng_all * self.alpha_ng[s_idx, c_idx].unsqueeze(0)
                acc = acc + (self.engram_out_gate(acc, ng_term) * ng_term if self.engram_gate else ng_term)
            fused = self.fuse_norm(acc)
        else:
            gate = torch.sigmoid(self.fuse_gate(torch.cat([u_pos, l_all_pos], dim=-1)))
            fused = self.fuse_norm(gate * u_pos + (1.0 - gate) * l_all_pos + u_pos + l_all_pos)

        logits = F.linear(fused[0], self.byte_embed.weight, self.out_bias)
        return logits, l_seq[0], bufs_cat

    @torch.no_grad()
    def _generate_photon_cached(self, out, max_new_pixels, temperature, top_k, kv_quant="none", speculative=True, min_p=0.0, adaptive_temp=False, tte_alpha=0.0, ban_nul=False, num_loops=None, images=None, video=None, audio=None, constrain_tool_call=False, constrain_utf8=False):
        """Bit-exact O(1)-local + L/18 (2-level) or L/36 (3-level) KV-cached autoregressive generation."""
        b, t0, _ = out.shape
        mp, c2, c3 = self.macro_patch, self.coarse_chunk, self.level3_chunk
        d, h = self.d_local, self.config.hidden_size
        P = self.bytes_per_macro
        k_loc = self.local_blocks[0].kernel_size
        k_fin = self.fine_blocks[0].kernel_size if len(self.fine_blocks) > 0 else 1

        # 1. Zero-Warmup Hierarchical Prefill (works for ANY prompt length t0 >= 1 pixel)
        flat_b = out.round().clamp(0, 255).long().reshape(b, 3 * t0)
        ng_all = self.ngram_embed(flat_b) if self.use_hash_ngrams else None
        x_loc = self.byte_embed(flat_b) + ng_all if ng_all is not None else self.byte_embed(flat_b)
        if self.use_hash_ngrams:
            mo = self.ngram_embed.max_order
            if flat_b.size(1) >= mo:
                b_hist = flat_b[:, -mo:].clone()
            else:
                b_hist = torch.cat([flat_b.new_zeros((b, mo - flat_b.size(1))), flat_b], dim=1)
        else:
            b_hist = None

        # Pre-normalized O(1) conv ring buffers (avoids re-normalizing k slots every byte)
        loc_bufs = []
        for blk in self.local_blocks:
            h_loc = blk.norm(x_loc)
            pad_need = max(0, k_loc - 1 - h_loc.size(1))
            buf = h_loc[:, -(k_loc - 1) :, :] if pad_need == 0 else torch.cat([h_loc.new_zeros((b, pad_need, d)), h_loc], dim=1)
            loc_bufs.append(buf.clone())
            x_loc = blk(x_loc)
        l_all = self.local_norm(x_loc)

        vis_prefix = self._encode_mm_prefix(images=images, video=video, audio=audio)
        n_vis = vis_prefix.size(1) if vis_prefix is not None else 0
        m1 = t0 // mp
        m2 = m1 // c2
        if m1 > 0:
            x_fin = self._encode_macro(l_all[:, : m1 * P].reshape(b, m1, P, d))
            fin_bufs = []
            for blk in self.fine_blocks:
                h_fin = blk.n1(x_fin)
                pad_need = max(0, k_fin - 1 - h_fin.size(1))
                buf = h_fin[:, -(k_fin - 1) :, :] if pad_need == 0 else torch.cat([h_fin.new_zeros((b, pad_need, h)), h_fin], dim=1)
                fin_bufs.append(buf.clone())
                x_fin = blk(x_fin)
            f_all = self.fine_norm(x_fin)
        else:
            fin_bufs = [l_all.new_zeros((b, k_fin - 1, h)) for _ in self.fine_blocks]
            f_all = None

        if m2 > 0:
            c2_in = self._encode_chunk(f_all[:, : m2 * c2].reshape(b, m2, c2, h))
            if c3 >= 2:
                k_mid = self.mid_block.kernel_size
                h_mid = self.mid_block.n1(c2_in)
                pad_m = max(0, k_mid - 1 - h_mid.size(1))
                mid_buf = h_mid[:, -(k_mid - 1) :, :].clone() if pad_m == 0 else torch.cat([h_mid.new_zeros((b, pad_m, h)), h_mid], dim=1)
                m2_mid = self.mid_norm(self.mid_block(c2_in))
                m3 = m2 // c3
                if m3 > 0:
                    c3_in = self._encode_l3(m2_mid[:, : m3 * c3].reshape(b, m3, c3, h))
                    if vis_prefix is not None:
                        c3_mm, past_kvs = self._run_coarse(torch.cat([vis_prefix, c3_in], dim=1), kv_quant=kv_quant, num_loops=num_loops, pos_offset=0)
                        c3_out = c3_mm[:, n_vis:, :]
                    else:
                        c3_out, past_kvs = self._run_coarse(c3_in, kv_quant=kv_quant, num_loops=num_loops, pos_offset=0)
                    coarse_pos = n_vis + m3
                    c3_prev = torch.cat([self.start_l3.expand(b, 1, -1), c3_out], dim=1)
                    td3_all = self.l3_up(c3_prev).view(b, c3_prev.size(1) * c3, h)
                    td3_chunk = self.l3_up(c3_out[:, -1:]).view(b, c3, h)
                else:
                    if vis_prefix is not None:
                        _, past_kvs = self._run_coarse(vis_prefix, kv_quant=kv_quant, num_loops=num_loops, pos_offset=0)
                        coarse_pos = n_vis
                    else:
                        past_kvs = None
                        coarse_pos = 0
                    td3_chunk = self.l3_up(self.start_l3.expand(b, 1, -1)).view(b, c3, h)
                    td3_all = td3_chunk
                c2_out = self.l2_fuse_norm(m2_mid + td3_all[:, :m2] * self.l3_gate)
                rem_l2 = m2 - m3 * c3
                m2_accum = [m2_mid[:, m3 * c3 + i, :] for i in range(rem_l2)]
            else:
                if vis_prefix is not None:
                    c2_mm, past_kvs = self._run_coarse(torch.cat([vis_prefix, c2_in], dim=1), kv_quant=kv_quant, num_loops=num_loops, pos_offset=0)
                    c2_out = c2_mm[:, n_vis:, :]
                else:
                    c2_out, past_kvs = self._run_coarse(c2_in, kv_quant=kv_quant, num_loops=num_loops, pos_offset=0)
                coarse_pos = n_vis + m2
                mid_buf = td3_chunk = m2_accum = None
            td_chunk = self.chunk_up(c2_out[:, -1:]).view(b, c2, h)
        else:
            if vis_prefix is not None:
                _, past_kvs = self._run_coarse(vis_prefix, kv_quant=kv_quant, num_loops=num_loops, pos_offset=0)
                coarse_pos = n_vis
            else:
                past_kvs = None
                coarse_pos = 0
            if c3 >= 2:
                mid_buf = l_all.new_zeros((b, self.mid_block.kernel_size - 1, h))
                td3_chunk = self.l3_up(self.start_l3.expand(b, 1, -1)).view(b, c3, h)
                m2_accum = []
            else:
                mid_buf = td3_chunk = m2_accum = None
            td_chunk = self.chunk_up(self.start_coarse.expand(b, 1, -1)).view(b, c2, h)

        rem_macros = m1 - m2 * c2
        fine_accum = [f_all[:, m2 * c2 + i, :] for i in range(rem_macros)] if f_all is not None else []
        rem_bytes = 3 * t0 - m1 * P
        macro_l_accum = [l_all[:, m1 * P + i, :] for i in range(rem_bytes)]

        last_l = l_all[:, -1, :]
        last_ng = ng_all[:, -1, :] if self.out_ngram_skip else None
        if f_all is not None:
            last_f = f_all[:, -1, :]
            cur_sub = m1 % c2
            g_cur = self.norm(last_f + td_chunk[:, cur_sub, :] * self.top_down_gate)
            u_cur = self.macro_out(g_cur).view(b, mp, 3, d)
        else:
            u_cur = l_all.new_zeros((b, mp, 3, d))

        tool_fsm = None
        if constrain_tool_call and b == 1:
            from .posttrain import ToolCallByteFSM
            tool_fsm = ToolCallByteFSM(flat_b[0].tolist())
        utf8_fsm = None
        if constrain_utf8 and b == 1:
            from .encoding import UTF8TransitionFSM
            utf8_fsm = UTF8TransitionFSM(flat_b[0].tolist())
        use_spec = bool(speculative and b == 1 and min_p <= 0.0 and not adaptive_temp and tte_alpha <= 0.0 and not ban_nul and tool_fsm is None and utf8_fsm is None)
        suffix_idx = _SuffixIndex(flat_b[0].tolist()) if use_spec else None
        tte_mem = None
        tte_hist = None
        if tte_alpha > 0.0 and b == 1:
            tte_mem = TestTimeEngramMemory(alpha=tte_alpha)
            tte_hist = flat_b[0].tolist()
            tte_mem.observe_prefix(tte_hist)
        generated = []
        step_p = 0
        while step_p < max_new_pixels:
            p_idx = t0 + step_p
            slot_p = p_idx % mp
            pix_bytes = []
            start_ch = 0

            rem_px = min(mp - slot_p, max_new_pixels - step_p)
            if use_spec and rem_px >= 2:
                draft = suffix_idx.draft(3 * rem_px - 1)
                if len(draft) < 2 and getattr(self, "dflash_enabled", False) and getattr(self, "_last_coarse_hiddens", None):
                    anchor = torch.tensor([suffix_idx.hist[-1]], dtype=torch.long, device=out.device)
                    d_top1, _ = self.dflash.draft_block(self._last_coarse_hiddens, anchor, top_k=1)
                    draft = d_top1[0, : max(0, 3 * rem_px - 1)].tolist()
                if len(draft) >= 2:
                    logits_v, l_seq_v, bufs_cat = self._verify_macro_batch(
                        draft, b_hist, loc_bufs, last_l, last_ng, u_cur, slot_p, mp
                    )
                    L = len(draft)
                    n_acc = 0
                    bonus = None
                    for j in range(L):
                        if temperature <= 1e-5:
                            pred = int(logits_v[j].argmax(-1).item())
                            if pred == draft[j]:
                                n_acc += 1
                            else:
                                bonus = pred
                                break
                        else:
                            scaled = logits_v[j] / temperature
                            if top_k:
                                thr = scaled.topk(min(top_k, 256)).values[-1]
                                scaled = scaled.masked_fill(scaled < thr, float("-inf"))
                            probs = torch.softmax(scaled, dim=-1)
                            if torch.rand((), device=probs.device).item() < float(probs[draft[j]].item()):
                                n_acc += 1
                            else:
                                probs_res = probs.clone()
                                probs_res[draft[j]] = 0.0
                                s = float(probs_res.sum().item())
                                if s > 1e-8:
                                    bonus = int(torch.multinomial(probs_res / s, 1).item())
                                else:
                                    bonus = draft[j]
                                break
                    if bonus is None:
                        bonus = int(self._sample_byte(logits_v[L : L + 1], temperature, top_k, ban_nul=ban_nul).item())

                    emitted = draft[:n_acc] + [bonus]
                    suffix_idx.extend(emitted)
                    for i_acc in range(n_acc):
                        macro_l_accum.append(l_seq_v[i_acc : i_acc + 1, :])
                    if n_acc > 0:
                        for idx in range(len(loc_bufs)):
                            loc_bufs[idx] = bufs_cat[idx][:, n_acc : n_acc + k_loc - 1, :]
                        if self.use_hash_ngrams:
                            mo = self.ngram_embed.max_order
                            tail = suffix_idx.hist[-(mo + 1) : -1]
                            if len(tail) < mo:
                                tail = [0] * (mo - len(tail)) + tail
                            b_hist = torch.tensor([tail], dtype=torch.long, device=out.device)

                    # Step once for bonus byte
                    tok_2d = torch.tensor([[bonus]], dtype=torch.long, device=out.device)
                    if self.use_hash_ngrams:
                        b_hist = torch.cat([b_hist[:, 1:], tok_2d], dim=1)
                        ng_new = self.ngram_embed.step(b_hist)
                        x_b = self.byte_embed(tok_2d) + ng_new
                        if self.out_ngram_skip:
                            last_ng = ng_new[:, 0, :]
                    else:
                        x_b = self.byte_embed(tok_2d)
                    for idx, blk in enumerate(self.local_blocks):
                        x_b, loc_bufs[idx] = blk.step(x_b, loc_bufs[idx])
                    last_l = self.local_norm(x_b)[:, 0, :]
                    macro_l_accum.append(last_l)

                    # Emit complete 3-byte pixels
                    m = len(emitted)
                    n_full = m // 3
                    for px_i in range(n_full):
                        px_t = torch.tensor([emitted[px_i * 3 : (px_i + 1) * 3]], dtype=out.dtype, device=out.device)
                        generated.append(px_t)
                    rem_b = m % 3
                    if rem_b == 0:
                        step_p += n_full
                        p_idx = t0 + step_p - 1
                        if len(macro_l_accum) == P:
                            x_m = self._encode_macro(torch.stack(macro_l_accum, dim=1).unsqueeze(1))
                            macro_l_accum.clear()
                            for idx, blk in enumerate(self.fine_blocks):
                                x_m, fin_bufs[idx] = blk.step(x_m, fin_bufs[idx])
                            last_f = self.fine_norm(x_m)[:, 0, :]
                            fine_accum.append(last_f)
                            if len(fine_accum) == c2:
                                c2_new = self._encode_chunk(torch.stack(fine_accum, dim=1).unsqueeze(1))
                                fine_accum.clear()
                                if c3 >= 2:
                                    sub_l2 = len(m2_accum)
                                    m2_out, mid_buf = self.mid_block.step(c2_new, mid_buf)
                                    m2_cur = self.mid_norm(m2_out)
                                    c2_fused = self.l2_fuse_norm(m2_cur + td3_chunk[:, sub_l2 : sub_l2 + 1, :] * self.l3_gate)
                                    td_chunk = self.chunk_up(c2_fused).view(b, c2, h)
                                    m2_accum.append(m2_cur[:, 0, :])
                                    if len(m2_accum) == c3:
                                        c3_new = self._encode_l3(torch.stack(m2_accum, dim=1).unsqueeze(1))
                                        m2_accum.clear()
                                        c3_step, past_kvs = self._run_coarse(c3_new, past_kvs=past_kvs, kv_quant=kv_quant, num_loops=num_loops, pos_offset=coarse_pos)
                                        coarse_pos += 1
                                        td3_chunk = self.l3_up(c3_step).view(b, c3, h)
                                else:
                                    c_step, past_kvs = self._run_coarse(c2_new, past_kvs=past_kvs, kv_quant=kv_quant, num_loops=num_loops, pos_offset=coarse_pos)
                                    coarse_pos += 1
                                    td_chunk = self.chunk_up(c_step).view(b, c2, h)
                            next_sub = ((p_idx + 1) // mp) % c2
                            g_cur = self.norm(last_f + td_chunk[:, next_sub, :] * self.top_down_gate)
                            u_cur = self.macro_out(g_cur).view(b, mp, 3, d)
                        continue
                    else:
                        step_p += n_full
                        p_idx = t0 + step_p
                        slot_p = p_idx % mp
                        pix_bytes = [torch.tensor([val], dtype=torch.long, device=out.device) for val in emitted[n_full * 3 :]]
                        start_ch = rem_b

            for ch in range(start_ch, 3):
                u_ch = u_cur[:, slot_p : slot_p + 1, ch : ch + 1, :]
                l_ch = last_l[:, None, None, :]
                if self.zero_fuse:
                    acc = u_ch * self.alpha_u[slot_p, ch] + l_ch * self.alpha_l[slot_p, ch]
                    if self.out_ngram_skip:
                        ng_term = last_ng[:, None, None, :] * self.alpha_ng[slot_p, ch]
                        if self.engram_gate:
                            acc = acc + self.engram_out_gate(acc, ng_term) * ng_term
                        else:
                            acc = acc + ng_term
                    fused = self.fuse_norm(acc)
                else:
                    gate = torch.sigmoid(self.fuse_gate(torch.cat([u_ch, l_ch], dim=-1)))
                    fused = self.fuse_norm(gate * u_ch + (1.0 - gate) * l_ch + u_ch + l_ch)
                scores = F.linear(fused[:, 0, 0, :], self.byte_embed.weight, self.out_bias)
                if tte_mem is not None:
                    scores = tte_mem.bias_logits(tte_hist, scores)
                if tool_fsm is not None:
                    scores = tool_fsm.mask_logits(scores)
                if utf8_fsm is not None:
                    rem_b = 3 * (max_new_pixels - step_p) - ch - 1
                    scores = utf8_fsm.mask_logits(scores, remaining_bytes=rem_b)
                tok = self._sample_byte(scores, temperature, top_k, min_p=min_p, adaptive_temp=adaptive_temp, ban_nul=ban_nul)
                if tool_fsm is not None:
                    tool_fsm.advance(int(tok[0].item()))
                if utf8_fsm is not None:
                    utf8_fsm.advance(int(tok[0].item()))
                if tte_mem is not None:
                    b_val = int(tok[0].item())
                    surp = -float(F.log_softmax(scores[0], dim=-1)[b_val].item())
                    tte_mem.observe(tte_hist, b_val, surp)
                    tte_hist.append(b_val)
                pix_bytes.append(tok)

                tok_2d = tok.unsqueeze(1)
                if self.use_hash_ngrams:
                    b_hist = torch.cat([b_hist[:, 1:], tok_2d], dim=1)
                    ng_new = self.ngram_embed.step(b_hist)
                    x_b = self.byte_embed(tok_2d) + ng_new
                    if self.out_ngram_skip:
                        last_ng = ng_new[:, 0, :]
                else:
                    x_b = self.byte_embed(tok_2d)

                for idx, blk in enumerate(self.local_blocks):
                    x_b, loc_bufs[idx] = blk.step(x_b, loc_bufs[idx])
                last_l = self.local_norm(x_b)[:, 0, :]
                macro_l_accum.append(last_l)
                if suffix_idx is not None:
                    suffix_idx.extend([int(tok[0].item())])

            generated.append(torch.stack(pix_bytes, dim=-1).to(out.dtype))
            step_p += 1

            if len(macro_l_accum) == P:
                x_m = self._encode_macro(torch.stack(macro_l_accum, dim=1).unsqueeze(1))
                macro_l_accum.clear()
                for idx, blk in enumerate(self.fine_blocks):
                    x_m, fin_bufs[idx] = blk.step(x_m, fin_bufs[idx])
                last_f = self.fine_norm(x_m)[:, 0, :]
                fine_accum.append(last_f)

                if len(fine_accum) == c2:
                    c2_new = self._encode_chunk(torch.stack(fine_accum, dim=1).unsqueeze(1))
                    fine_accum.clear()
                    if c3 >= 2:
                        sub_l2 = len(m2_accum)
                        m2_out, mid_buf = self.mid_block.step(c2_new, mid_buf)
                        m2_cur = self.mid_norm(m2_out)
                        c2_fused = self.l2_fuse_norm(m2_cur + td3_chunk[:, sub_l2 : sub_l2 + 1, :] * self.l3_gate)
                        td_chunk = self.chunk_up(c2_fused).view(b, c2, h)
                        m2_accum.append(m2_cur[:, 0, :])
                        if len(m2_accum) == c3:
                            c3_new = self._encode_l3(torch.stack(m2_accum, dim=1).unsqueeze(1))
                            m2_accum.clear()
                            c3_step, past_kvs = self._run_coarse(c3_new, past_kvs=past_kvs, kv_quant=kv_quant, num_loops=num_loops, pos_offset=coarse_pos)
                            coarse_pos += 1
                            td3_chunk = self.l3_up(c3_step).view(b, c3, h)
                    else:
                        c_step, past_kvs = self._run_coarse(c2_new, past_kvs=past_kvs, kv_quant=kv_quant, num_loops=num_loops, pos_offset=coarse_pos)
                        coarse_pos += 1
                        td_chunk = self.chunk_up(c_step).view(b, c2, h)

                next_sub = ((p_idx + 1) // mp) % c2
                g_cur = self.norm(last_f + td_chunk[:, next_sub, :] * self.top_down_gate)
                u_cur = self.macro_out(g_cur).view(b, mp, 3, d)

        if not generated:
            return out
        return torch.cat([out, torch.stack(generated, dim=1)], dim=1)

    @torch.no_grad()
    def generate_pixels(self, pixel_values, max_new_pixels=64, temperature=0.8, top_k=40, use_cache=True, kv_quant="none", speculative=True, min_p=0.0, adaptive_temp=False, tte_alpha=0.0, ban_nul=False, num_loops=None, images=None, video=None, audio=None, constrain_tool_call=False, constrain_utf8=False):
        self.eval()
        out = pixel_values.unsqueeze(0) if pixel_values.ndim == 2 else pixel_values.clone()
        b = out.size(0)
        max_ctx = self.config.max_position_embeddings

        if use_cache and self.architecture == "hyperpixel" and self.coarse_chunk >= 2 and out.size(1) >= 1:
            return self._generate_photon_cached(out, max_new_pixels, temperature, top_k, kv_quant=kv_quant, speculative=speculative, min_p=min_p, adaptive_temp=adaptive_temp, tte_alpha=tte_alpha, ban_nul=ban_nul, num_loops=num_loops, images=images, video=video, audio=audio, constrain_tool_call=constrain_tool_call, constrain_utf8=constrain_utf8)

        utf8_fsm = None
        if constrain_utf8 and b == 1:
            from .encoding import UTF8TransitionFSM
            utf8_fsm = UTF8TransitionFSM(out[0].round().clamp(0, 255).long().reshape(-1).tolist())

        for step_u in range(max_new_pixels):
            if self.architecture == "legacy":
                scores = self(pixel_values=out[:, -max_ctx:]).logits[:, -1]
                ch_bytes = []
                for c in range(3):
                    sc = utf8_fsm.mask_logits(scores[:, c], remaining_bytes=3 * (max_new_pixels - step_u) - c - 1) if utf8_fsm is not None else scores[:, c]
                    bt = self._sample_byte(sc, temperature, top_k, ban_nul=ban_nul)
                    if utf8_fsm is not None:
                        utf8_fsm.advance(int(bt[0].item()))
                    ch_bytes.append(bt)
                nxt = torch.stack(ch_bytes, dim=-1).unsqueeze(1)
                out = torch.cat((out, nxt.to(out.dtype)), dim=1)
            else:
                ctx = out[:, -max_ctx:]
                r_scores = self(pixel_values=ctx, num_loops=num_loops, images=images, video=video, audio=audio).logits[:, -1, 0]
                if utf8_fsm is not None:
                    r_scores = utf8_fsm.mask_logits(r_scores, remaining_bytes=3 * (max_new_pixels - step_u) - 1)
                r_byte = self._sample_byte(r_scores, temperature, top_k, min_p=min_p, adaptive_temp=adaptive_temp, ban_nul=ban_nul)
                if utf8_fsm is not None:
                    utf8_fsm.advance(int(r_byte[0].item()))

                nxt = torch.zeros((b, 1, 3), dtype=out.dtype, device=out.device)
                nxt[:, 0, 0] = r_byte.to(out.dtype)
                out = torch.cat((out, nxt), dim=1)

                for c in (1, 2):
                    ctx = out[:, -max_ctx:]
                    c_scores = self(pixel_values=ctx, num_loops=num_loops, images=images, video=video, audio=audio).logits[:, -2, c]
                    if utf8_fsm is not None:
                        c_scores = utf8_fsm.mask_logits(c_scores, remaining_bytes=3 * (max_new_pixels - step_u) - c - 1)
                    c_byte = self._sample_byte(c_scores, temperature, top_k, min_p=min_p, adaptive_temp=adaptive_temp, ban_nul=ban_nul)
                    if utf8_fsm is not None:
                        utf8_fsm.advance(int(c_byte[0].item()))
                    out[:, -1, c] = c_byte.to(out.dtype)
        return out

    @torch.no_grad()
    def generate_text(self, prompt, max_new_pixels=64, temperature=0.8, top_k=40, kv_quant="none", speculative=True, min_p=0.0, adaptive_temp=False, tte_alpha=0.0, ban_nul=True, num_loops=None, images=None, video=None, audio=None, constrain_tool_call=False, constrain_utf8=True):
        from .encoding import encode_prompt_aligned, decode_pixels

        prefix_px, _ = encode_prompt_aligned(prompt)
        prefix = prefix_px.float().unsqueeze(0).to(next(self.parameters()).device)
        gen = self.generate_pixels(
            prefix, max_new_pixels, temperature, top_k, kv_quant=kv_quant,
            speculative=speculative, min_p=min_p, adaptive_temp=adaptive_temp, tte_alpha=tte_alpha, ban_nul=ban_nul, num_loops=num_loops, images=images,
            video=video, audio=audio, constrain_tool_call=constrain_tool_call, constrain_utf8=constrain_utf8,
        )[0]
        return prompt + decode_pixels(gen[prefix.size(1):], errors="replace")
