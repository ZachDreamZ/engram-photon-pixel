#!/usr/bin/env python3
"""Local Inference & KV-Cache Quantization Benchmark for RX 590 (DirectML) / CUDA / ROCm / CPU.

Verifies `generate_text(..., constrain_tool_call=True, constrain_utf8=True)` with RGB pixel-boundary
alignment (`encode_prompt_aligned`) and benchmarks `kv_quant` modes (`none`, `int8`, `int4`,
`int2_hadamard`) for throughput (bytes/s, pixels/s) and UTF-8 / JSON validity.

Usage (Windows RX 590 DirectML):
    python scripts/bench_directml_rx590.py --checkpoint path/to/stage4_0_tir_teacher_sft/best --device directml
    python scripts/bench_directml_rx590.py --smoke --device cpu
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

import torch

from pixel import PixelConfig, PixelForCausalLM, detect_device, extract_tool_calls, preset_config

DEFAULT_PROMPTS = [
    (
        "tool_weather",
        "<|im_start|>system\nUse <tool_call> when needed.\n<|im_end|>\n"
        "<|im_start|>user\nCheck weather in Tokyo using get_weather.\n<|im_end|>\n"
        "<|im_start|>assistant\n",
    ),
    (
        "tir_calc",
        "<|im_start|>system\nUse <tool_call> calc for arithmetic.\n<|im_end|>\n"
        "<|im_start|>user\nSolve 7x - 9 = 4x + 12.\n<|im_end|>\n"
        "<|im_start|>assistant\n",
    ),
]


def _sync_device(backend: str) -> None:
    if backend in ("cuda", "rocm") and torch.cuda.is_available():
        torch.cuda.synchronize()


def run_benchmark(
    model: PixelForCausalLM,
    backend: str,
    kv_modes: list[str],
    max_new_pixels: int = 32,
) -> list[dict[str, Any]]:
    model.eval()
    rows: list[dict[str, Any]] = []
    for kv_mode in kv_modes:
        total_bytes = 0
        total_s = 0.0
        utf8_ok = 0
        malformed_total = 0
        for _, prompt in DEFAULT_PROMPTS:
            _sync_device(backend)
            t0 = time.perf_counter()
            out = model.generate_text(
                prompt,
                max_new_pixels=max_new_pixels,
                temperature=0.0,
                kv_quant=kv_mode,
                ban_nul=True,
                constrain_utf8=True,
                constrain_tool_call=True,
            )
            _sync_device(backend)
            dt = max(1e-6, time.perf_counter() - t0)
            resp = out[len(prompt):]
            raw = resp.encode("utf-8", errors="strict")
            utf8_ok += int("\ufffd" not in resp)
            _, malformed = extract_tool_calls(resp)
            malformed_total += malformed
            total_bytes += len(raw)
            total_s += dt

        rows.append({
            "backend": backend,
            "kv_quant": kv_mode,
            "bytes_per_sec": round(total_bytes / total_s, 1),
            "pixels_per_sec": round((total_bytes / 3.0) / total_s, 1),
            "avg_latency_ms": round(1000.0 * total_s / len(DEFAULT_PROMPTS), 1),
            "utf8_clean": f"{utf8_ok}/{len(DEFAULT_PROMPTS)}",
            "malformed_tool_calls": malformed_total,
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark HyperPixel local inference across KV-cache quant modes")
    ap.add_argument("--checkpoint", type=str, default=None, help="Path to saved checkpoint directory")
    ap.add_argument("--preset", type=str, default="50m_l18")
    ap.add_argument("--device", type=str, default=None, help="Override device (directml, cuda, rocm, mps, cpu)")
    ap.add_argument("--max-new-pixels", type=int, default=32)
    ap.add_argument("--kv-modes", type=str, default="none,int8,int4,int2_hadamard")
    ap.add_argument("--smoke", action="store_true", help="Run tiny config for fast CI/sanity validation")
    args = ap.parse_args()

    device, backend = detect_device(prefer=args.device)
    if args.checkpoint:
        model = PixelForCausalLM.from_pretrained(args.checkpoint).to(device)
    elif args.smoke:
        cfg = PixelConfig(
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=128,
            local_hidden_size=32,
            max_position_embeddings=128,
        )
        model = PixelForCausalLM(cfg).to(device)
    else:
        model = PixelForCausalLM(preset_config(args.preset)).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[bench] device={device} ({backend}) params={n_params / 1e6:.2f}M max_new_pixels={args.max_new_pixels}")
    kv_modes = [m.strip() for m in args.kv_modes.split(",") if m.strip()]
    rows = run_benchmark(model, backend=backend, kv_modes=kv_modes, max_new_pixels=args.max_new_pixels)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
