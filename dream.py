#!/usr/bin/env python3
"""Tsuki overnight continual RL & self-distillation CLI for HyperPixel.

Usage:
    python3 dream.py \
        --checkpoint /path/to/checkpoint \
        --episodes waking_logs.jsonl \
        --canary canary.txt \
        --store ./tsuki_overlays \
        --target-preset all_spine --rank 16 --nullspace-dim 64 --max-kl 0.02 --merge-out ./merged_ckpt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pixel import (
    PixelForCausalLM,
    DreamEpisode,
    TsukiConfig,
    TsukiDreamer,
    TsukiOverlayStore,
    merge_overlay,
    detect_device,
)


def load_episodes(path: str) -> list[DreamEpisode]:
    episodes: list[DreamEpisode] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            episodes.append(
                DreamEpisode(
                    prompt=obj.get("prompt", ""),
                    response=obj["response"],
                    advantage=float(obj.get("advantage", 1.0)),
                    kind=obj.get("kind", "correction"),
                )
            )
    return episodes


def load_canaries(path: str) -> list[str]:
    p = Path(path)
    raw = p.read_text(encoding="utf-8")
    if p.suffix == ".jsonl":
        return [json.loads(ln)["text"] for ln in raw.splitlines() if ln.strip()]
    chunks = [c.strip() for c in raw.split("\n\n") if c.strip()]
    return chunks if chunks else [raw]


def main() -> None:
    ap = argparse.ArgumentParser(description="Tsuki O(1)-VRAM continual RL & self-distillation for HyperPixel")
    ap.add_argument("--checkpoint", required=True, help="Path to saved HyperPixel checkpoint directory")
    ap.add_argument("--episodes", required=True, help="JSONL file with {prompt, response, advantage?, kind?}")
    ap.add_argument("--canary", required=True, help="Text or JSONL file with general Canary texts")
    ap.add_argument("--store", default="./tsuki_overlays", help="Versioned overlay store directory")
    ap.add_argument("--merge-out", default=None, help="Optional directory to save merged weights (0% serving overhead)")
    ap.add_argument("--target-preset", default="all_spine", choices=["all_spine", "coarse_only"], help="Hierarchy layers to update")
    ap.add_argument("--targets", nargs="+", default=["w3"], help="Coarse block linear targets when --target-preset coarse_only")
    ap.add_argument("--nullspace-dim", type=int, default=64)
    ap.add_argument("--canary-protect-rank", type=int, default=32)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--ridge-lambda", type=float, default=1.0)
    ap.add_argument("--max-rel-step", type=float, default=0.25)
    ap.add_argument("--max-kl", type=float, default=0.02)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-seq-pixels", type=int, default=128)
    ap.add_argument("--num-loops", type=int, default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device, backend = detect_device(args.device)
    print(f"[tsuki] loading {args.checkpoint} on {device} ({backend})...")
    model = PixelForCausalLM.from_pretrained(args.checkpoint).to(device)

    episodes = load_episodes(args.episodes)
    canaries = load_canaries(args.canary)
    cfg = TsukiConfig(
        nullspace_dim=args.nullspace_dim,
        canary_protect_rank=args.canary_protect_rank,
        overlay_rank=args.rank,
        ridge_lambda=args.ridge_lambda,
        max_rel_step=args.max_rel_step,
        max_canary_kl=args.max_kl,
        batch_size=args.batch_size,
        max_seq_pixels=args.max_seq_pixels,
        target_preset=args.target_preset,
        target_modules=tuple(args.targets),
        num_loops=args.num_loops,
    )

    store = TsukiOverlayStore(args.store)
    dreamer = TsukiDreamer(model, cfg)
    overlay, report = dreamer.dream(episodes=episodes, canary_texts=canaries, store=store)

    print(
        f"[tsuki] promoted={report.promoted} | alpha={report.alpha:.4g} | "
        f"loss {report.target_loss_before:.4f} -> {report.target_loss_after:.4f} | "
        f"canary_kl={report.canary_kl:.5f} | targets={report.num_targets} | "
        f"acc={report.accumulator_bytes/1024:.1f} KB | overlay={report.overlay_bytes/1024:.1f} KB | {report.elapsed_s:.2f}s"
    )
    if report.version:
        print(f"[tsuki] saved version: {report.version}")

    if report.promoted and overlay is not None and args.merge_out:
        merge_overlay(model, overlay, scale=1.0)
        Path(args.merge_out).mkdir(parents=True, exist_ok=True)
        model.save_pretrained(args.merge_out)
        print(f"[tsuki] merged checkpoint saved to {args.merge_out}")


if __name__ == "__main__":
    main()
