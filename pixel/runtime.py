"""Universal Any-GPU Runtime & Presets for Engram-PHOTON Pixel.

100% pure PyTorch — zero custom CUDA/Triton kernels required.
Automatically configures the fastest safe device and precision across:
  - NVIDIA CUDA (bf16 on Ampere+ sm_80+, native fp16 Tensor Cores on Turing/Volta/Pascal)
  - AMD ROCm (bf16 on RDNA3/CDNA, fp16+GradScaler on Polaris RX 590 / RDNA1-2)
  - Windows DirectML via `torch-directml` (AMD RX 590 / Intel / NVIDIA on Windows)
  - Apple Silicon MPS
  - Intel Arc XPU
  - CPU (with optional pure-PyTorch dynamic INT8 inference quantization)
"""

from contextlib import nullcontext
import torch
from .configuration_pixel import PixelConfig


def detect_device(prefer: str = None):
    """Detect the best available compute device across all GPU vendors and CPU.

    Returns:
        tuple[torch.device, str]: (device, backend_name)
    """
    if prefer is not None:
        p = prefer.lower()
        if p == "directml":
            import torch_directml  # type: ignore

            return torch_directml.device(), "directml"
        return torch.device(p), p

    if torch.cuda.is_available():
        is_rocm = getattr(torch.version, "hip", None) is not None
        return torch.device("cuda"), ("rocm" if is_rocm else "cuda")

    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu"), "xpu"

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps"), "mps"

    try:
        import torch_directml  # type: ignore

        return torch_directml.device(), "directml"
    except Exception:
        pass

    return torch.device("cpu"), "cpu"


def get_amp_config(device=None, backend: str = None, allow_bf16: bool = True):
    """Return `(autocast_context_factory, grad_scaler_or_None, dtype)` safe for any GPU."""
    if device is None or backend is None:
        device, backend = detect_device()

    if backend in ("cuda", "rocm"):
        bf16_ok = allow_bf16 and torch.cuda.is_bf16_supported()
        if bf16_ok and backend == "cuda":
            # Require native hardware bf16 Tensor Cores (Ampere sm_80+); Turing T4 emulates bf16 slowly
            try:
                bf16_ok = torch.cuda.get_device_capability(device)[0] >= 8
            except Exception:
                pass
        if bf16_ok:
            return lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16), None, torch.bfloat16
        scaler = torch.amp.GradScaler("cuda")
        return lambda: torch.amp.autocast("cuda", dtype=torch.float16), scaler, torch.float16

    if backend == "xpu":
        return lambda: torch.amp.autocast("xpu", dtype=torch.bfloat16), None, torch.bfloat16

    if backend == "mps":
        return lambda: torch.amp.autocast("mps", dtype=torch.float16), None, torch.float16

    # DirectML and CPU default cleanly to fp32 (DirectML fp16 ops vary by driver)
    return nullcontext, None, torch.float32


def quantize_int8_dynamic(model: torch.nn.Module) -> torch.nn.Module:
    """Pure-PyTorch dynamic INT8 weight quantization for lightweight CPU/edge inference."""
    return torch.ao.quantization.quantize_dynamic(
        model.eval().cpu(),
        {torch.nn.Linear},
        dtype=torch.qint8,
    )


def estimate_num_params(cfg: PixelConfig) -> int:
    """Exact parameter count using PyTorch's meta device (zero RAM allocation)."""
    from .modeling_pixel import PixelForCausalLM

    with torch.device("meta"):
        m = PixelForCausalLM(cfg)
    return sum(p.numel() for p in m.parameters())


def preset_config(preset: str = "l72", **overrides) -> PixelConfig:
    """Create a verified Engram-PHOTON / HyperPixel-Loop PixelConfig preset.

    Presets:
      - 'l72'       : 1,152x smaller KV-cache than Byte-LM (72B/slot, 10,887x TPM, zero quality loss)
      - 'l48'       : 768x smaller KV-cache, -8.7% fewer MACs, fastest decode & best multilingual OOD
      - 'l36'       : 576x smaller KV-cache (36B/slot, balanced default)
      - 'l18'       : 288x smaller KV-cache (2-level hierarchy)
      - 'l72_loop'  : L/72 + Elastic Latent Recurrence (ELR) + nGPT + Last-Loop KV + DMS + MTP
      - 'l36_loop'  : L/36 + Elastic Latent Recurrence (ELR) + nGPT + Last-Loop KV + DMS + MTP
      - '50m_loop'  : ~50.1M HyperPixel-Loop fast-iteration preset (RX 590 / T4 friendly, head_dim=64)
      - '50m_l18'   : ~50M HyperPixel-Loop 2-level L/18 preset (2x finer attention + adaptive salience pooling)
      - '50m_moe_254k': ~65.2M total (~53.4M active) LatentMoE (8x top-2) + 254k-byte RoPE-500k + DFlash-2 preset (2x T4 / RX 590 friendly)
      - '50m_l12'   : ~50M HyperPixel-Loop 2-level L/12 preset (3x finer attention + adaptive salience pooling)
      - '100m_loop' : ~99.5M HyperPixel-Loop matched-compute research preset (L/36, 3:1 SWA, mHC, AttnRes)
      - '300m_loop' : ~322M HyperPixel-Loop cloud-validation preset (L/36, 3:1 SWA:Full, mHC, AttnRes)
      - '300m_moe_254k': ~334.5M total (~101.8M active matmul + 100.7M O(1) Engram) 8x top-2 LatentMoE + 254k-byte RoPE-500k + DFlash-2 (max safe 2x T4 preset)
      - '300m_v4_moe_254k': ~334.8M HyperPixel-v4 flagship (Ouro 3-loop exit-gated reasoning + Canon layers + Qwen Gated Attention + ResFormer V1 + 8x top-2 LatentMoE + 254k RoPE-500k + DFlash-2)
      - '3b_loop'   : ~2.99B HyperPixel-Loop frontier preset (1.07B O(1) Engram + 13L looped coarse + 12L fine)
    """
    p = preset.lower()
    table = {
        "l72": dict(macro_patch=3, coarse_chunk=2, level3_chunk=4, num_key_value_heads=1, share_kv=True),
        "l48": dict(macro_patch=4, coarse_chunk=2, level3_chunk=2, num_key_value_heads=1, share_kv=True),
        "l36": dict(macro_patch=3, coarse_chunk=2, level3_chunk=2, num_key_value_heads=1, share_kv=True),
        "l18": dict(macro_patch=3, coarse_chunk=2, level3_chunk=1, num_key_value_heads=1, share_kv=True),
        "l72_loop": dict(
            macro_patch=3, coarse_chunk=2, level3_chunk=4, num_key_value_heads=1, share_kv=True,
            skip_ngram=True, engram_gate=True, coarse_loops=2, coarse_max_loops=4,
            last_loop_kv=True, ngpt_coarse=True, dms_kv=True, mtp_horizon=2,
        ),
        "l36_loop": dict(
            macro_patch=3, coarse_chunk=2, level3_chunk=2, num_key_value_heads=1, share_kv=True,
            skip_ngram=True, engram_gate=True, coarse_loops=2, coarse_max_loops=4,
            last_loop_kv=True, ngpt_coarse=True, dms_kv=True, mtp_horizon=2,
        ),
        "50m_loop": dict(
            macro_patch=3, coarse_chunk=2, level3_chunk=2,
            hidden_size=512, num_hidden_layers=10, num_attention_heads=8, num_key_value_heads=2,
            intermediate_size=1536, local_hidden_size=256, local_num_layers=2,
            ngram_table_size=32768, skip_ngram=True, engram_gate=True,
            coarse_loops=2, coarse_max_loops=4, loop_rectified=True, last_loop_kv=True, ngpt_coarse=True,
            coarse_swa_window=64, dms_kv=True, coarse_mhc=True, coarse_attn_res=True, mtp_horizon=2,
        ),
        "50m_l18": dict(
            macro_patch=3, coarse_chunk=2, level3_chunk=1, adaptive_pool=True,
            hidden_size=512, num_hidden_layers=10, num_attention_heads=8, num_key_value_heads=2,
            intermediate_size=1536, local_hidden_size=256, local_num_layers=2,
            ngram_table_size=32768, skip_ngram=True, engram_gate=True,
            coarse_loops=2, coarse_max_loops=4, last_loop_kv=True, ngpt_coarse=True,
            coarse_swa_window=64, dms_kv=True, coarse_mhc=True, coarse_attn_res=True, mtp_horizon=2,
        ),
        "50m_moe_254k": dict(
            macro_patch=3, coarse_chunk=2, level3_chunk=1, adaptive_pool=True,
            max_position_embeddings=84672, rope_theta=500000.0,
            hidden_size=512, num_hidden_layers=10, num_attention_heads=8, num_key_value_heads=2,
            intermediate_size=1536, local_hidden_size=256, local_num_layers=2,
            ngram_table_size=32768, skip_ngram=True, engram_gate=True,
            coarse_loops=2, coarse_max_loops=4, loop_rectified=True, last_loop_kv=True, ngpt_coarse=True,
            coarse_swa_window=64, dms_kv=True, coarse_mhc=True, coarse_attn_res=True, mtp_horizon=2,
            moe_num_experts=8, moe_top_k=2, moe_latent_dim=256, moe_expert_ffn=512, moe_shared_ffn=1024,
            dflash_enabled=True, dflash_dim=256, dflash_layers=2, dflash_block_size=8,
        ),
        "50m_mm_254k": dict(
            macro_patch=3, coarse_chunk=2, level3_chunk=1, adaptive_pool=True,
            max_position_embeddings=84672, rope_theta=500000.0,
            hidden_size=512, num_hidden_layers=10, num_attention_heads=8, num_key_value_heads=2,
            intermediate_size=1536, local_hidden_size=256, local_num_layers=2,
            ngram_table_size=32768, skip_ngram=True, engram_gate=True,
            coarse_loops=2, coarse_max_loops=4, last_loop_kv=True, ngpt_coarse=True,
            coarse_swa_window=64, dms_kv=True, coarse_mhc=True, coarse_attn_res=True, mtp_horizon=2,
            vision_enabled=True, vision_hidden_size=384, vision_num_layers=6, vision_num_heads=6,
            vision_intermediate_size=1024, vision_patch_size=14, vision_pool_size=4, vision_image_size=224,
            image_gen_enabled=True, image_gen_size=64, image_gen_patch_size=8,
            image_gen_dim=256, image_gen_layers=4, image_gen_heads=4,
        ),
        "50m_l18_mm": dict(
            macro_patch=3, coarse_chunk=2, level3_chunk=1, adaptive_pool=True,
            hidden_size=512, num_hidden_layers=10, num_attention_heads=8, num_key_value_heads=2,
            intermediate_size=1536, local_hidden_size=256, local_num_layers=2,
            ngram_table_size=32768, skip_ngram=True, engram_gate=True,
            coarse_loops=2, coarse_max_loops=4, last_loop_kv=True, ngpt_coarse=True,
            coarse_swa_window=64, dms_kv=True, coarse_mhc=True, coarse_attn_res=True, mtp_horizon=2,
            vision_enabled=True, vision_hidden_size=384, vision_num_layers=6, vision_num_heads=6,
            vision_intermediate_size=1024, vision_patch_size=14, vision_pool_size=2, vision_image_size=224,
        ),
        "50m_l12": dict(
            macro_patch=2, coarse_chunk=2, level3_chunk=1, adaptive_pool=True,
            hidden_size=512, num_hidden_layers=10, num_attention_heads=8, num_key_value_heads=2,
            intermediate_size=1536, local_hidden_size=256, local_num_layers=2,
            ngram_table_size=32768, skip_ngram=True, engram_gate=True,
            coarse_loops=2, coarse_max_loops=4, last_loop_kv=True, ngpt_coarse=True,
            coarse_swa_window=64, dms_kv=True, coarse_mhc=True, coarse_attn_res=True, mtp_horizon=2,
        ),
        "100m_loop": dict(
            macro_patch=3, coarse_chunk=2, level3_chunk=2,
            hidden_size=640, num_hidden_layers=12, num_attention_heads=10, num_key_value_heads=2,
            intermediate_size=1920, local_hidden_size=384, local_num_layers=2,
            ngram_table_size=49152, skip_ngram=True, engram_gate=True,
            coarse_loops=2, coarse_max_loops=4, last_loop_kv=True, ngpt_coarse=True,
            coarse_swa_window=64, dms_kv=True, coarse_mhc=True, coarse_attn_res=True, mtp_horizon=2,
        ),
        "300m_loop": dict(
            macro_patch=3, coarse_chunk=2, level3_chunk=2,
            hidden_size=1152, num_hidden_layers=14, num_attention_heads=18, num_key_value_heads=2,
            intermediate_size=3456, local_hidden_size=512, local_num_layers=2,
            ngram_table_size=98304, skip_ngram=True, engram_gate=True,
            coarse_loops=2, coarse_max_loops=4, last_loop_kv=True, ngpt_coarse=True,
            coarse_swa_window=64, dms_kv=True, coarse_mhc=True, coarse_attn_res=True, mtp_horizon=2,
        ),
        "300m_moe_254k": dict(
            macro_patch=3, coarse_chunk=2, level3_chunk=1, adaptive_pool=True,
            max_position_embeddings=84672, rope_theta=500000.0,
            hidden_size=1024, num_hidden_layers=14, num_attention_heads=16, num_key_value_heads=2,
            intermediate_size=2816, local_hidden_size=512, local_num_layers=2,
            ngram_table_size=98304, skip_ngram=True, engram_gate=True,
            coarse_loops=2, coarse_max_loops=4, loop_rectified=True, last_loop_kv=True, ngpt_coarse=True,
            coarse_swa_window=128, dms_kv=True, coarse_mhc=True, coarse_attn_res=True, mtp_horizon=2,
            moe_num_experts=8, moe_top_k=2, moe_latent_dim=512, moe_expert_ffn=1024, moe_shared_ffn=1536,
            dflash_enabled=True, dflash_dim=256, dflash_layers=2, dflash_block_size=8,
        ),
        "300m_v4_moe_254k": dict(
            macro_patch=3, coarse_chunk=2, level3_chunk=1, adaptive_pool=True,
            max_position_embeddings=84672, rope_theta=500000.0,
            hidden_size=1024, num_hidden_layers=14, num_attention_heads=16, num_key_value_heads=2,
            intermediate_size=2816, local_hidden_size=512, local_num_layers=2,
            ngram_table_size=98304, skip_ngram=True, engram_gate=True,
            coarse_loops=3, coarse_max_loops=6, loop_rectified=True, last_loop_kv=True, ngpt_coarse=True,
            coarse_swa_window=128, dms_kv=True, coarse_mhc=True, coarse_attn_res=True, mtp_horizon=2,
            moe_num_experts=8, moe_top_k=2, moe_latent_dim=512, moe_expert_ffn=1024, moe_shared_ffn=1536,
            dflash_enabled=True, dflash_dim=256, dflash_layers=2, dflash_block_size=8,
            gated_attn=True, value_residual=True, canon_layers=True, ouro_loop_loss=True, ouro_kl_weight=0.02,
        ),
        "2b_a0.6b_mm_254k": dict(
            macro_patch=3, coarse_chunk=2, level3_chunk=2, adaptive_pool=True,
            max_position_embeddings=84672, rope_theta=500000.0,
            hidden_size=1536, num_hidden_layers=18, num_attention_heads=12, num_key_value_heads=2,
            intermediate_size=4096, local_hidden_size=512, local_num_layers=2,
            ngram_table_size=131072, skip_ngram=True, engram_gate=True,
            coarse_loops=2, coarse_max_loops=4, loop_rectified=True, last_loop_kv=True, ngpt_coarse=True,
            coarse_swa_window=128, dms_kv=True, coarse_mhc=True, coarse_attn_res=True, mtp_horizon=4,
            moe_num_experts=8, moe_top_k=2, moe_latent_dim=768, moe_expert_ffn=1536, moe_shared_ffn=2048,
            vision_enabled=True, vision_hidden_size=384, vision_num_layers=6, vision_num_heads=6,
            vision_intermediate_size=1024, vision_patch_size=14, vision_pool_size=4, vision_image_size=224,
            image_gen_enabled=True, image_gen_size=64, image_gen_patch_size=8,
            image_gen_dim=256, image_gen_layers=4, image_gen_heads=4,
            dflash_enabled=True, dflash_dim=256, dflash_layers=2, dflash_block_size=8,
        ),
        "3b_loop": dict(
            macro_patch=3, coarse_chunk=2, level3_chunk=2,
            hidden_size=2560, num_hidden_layers=26, num_attention_heads=20, num_key_value_heads=2,
            intermediate_size=7680, local_hidden_size=1024, local_num_layers=2,
            ngram_table_size=524288, skip_ngram=True, engram_gate=True,
            coarse_loops=2, coarse_max_loops=4, last_loop_kv=True, ngpt_coarse=True,
            coarse_swa_window=128, dms_kv=True, coarse_mhc=True, coarse_attn_res=True, mtp_horizon=2,
        ),
    }
    if p not in table:
        raise ValueError(f"Unknown preset '{preset}'. Choose from: {list(table.keys())}")
    kw = dict(table[p])
    kw.update(overrides)
    return PixelConfig(**kw)
