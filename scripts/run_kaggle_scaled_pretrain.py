#!/usr/bin/env python3
"""Auto-resuming Kaggle 2x T4 Scaled Base Pretraining Launcher for HyperPixel-v4.

Streams a multi-domain 1-2 GB SOTA corpus (if not already present) and launches
`torchrun --nproc_per_node=2 train.py` with HybridMuonAdamW (Polar Express + Cautious WD),
WSD LR schedule, fp16 + torch.compile() + gradient checkpointing, and seamless
checkpoint auto-resume across Kaggle's 12-hour session boundary.

Usage:
    python scripts/run_kaggle_scaled_pretrain.py \
        --preset 300m_v4_moe_254k \
        --data-path /kaggle/working/data/sota_1gb \
        --target-mb 1024 --steps 20000 \
        --out-dir /kaggle/working/runs/300m_v4_moe_254k_pretrain
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional


def find_latest_checkpoint(out_dir: Path) -> Optional[Path]:
    """Return the latest resumable checkpoint directory (containing train_state.pt) under `out_dir`."""
    if not out_dir.exists():
        return None
    last = out_dir / "last"
    if (last / "train_state.pt").is_file():
        return last
    candidates = [p for p in out_dir.glob("step_*") if (p / "train_state.pt").is_file()]
    if candidates:
        def _step_num(p: Path) -> int:
            try:
                return int(p.name.split("_")[-1])
            except ValueError:
                return -1
        candidates.sort(key=_step_num)
        return candidates[-1]
    best = out_dir / "best"
    return best if (best / "train_state.pt").is_file() else None


def build_commands(args: argparse.Namespace) -> tuple[Optional[list[str]], list[str]]:
    data_path = Path(args.data_path)
    out_dir = Path(args.out_dir)

    stream_cmd: Optional[list[str]] = None
    if not data_path.exists() or (data_path.is_dir() and not any(data_path.glob("*.txt"))) or (data_path.is_file() and data_path.stat().st_size < int(args.target_mb * 0.9 * 1024 * 1024)):
        stream_cmd = [
            sys.executable,
            "scripts/stream_sota_corpus.py",
            "--out-dir", str(data_path),
            "--total-mb", str(args.target_mb),
        ]

    resume_ckpt = find_latest_checkpoint(out_dir)
    train_cmd = [
        "torchrun",
        f"--nproc_per_node={args.gpus}",
        "train.py",
        "--preset", args.preset,
        "--data", str(data_path),
        "--output-dir", str(out_dir),
        "--steps", str(args.steps),
        "--batch-size", str(args.batch_size),
        "--grad-accum", str(args.grad_accum),
        "--ctx", str(args.ctx_bytes),
        "--lr-muon", str(args.lr_muon),
        "--lr-adam", str(args.lr_adam),
        "--lr-schedule", str(args.lr_schedule),
        "--z-loss", str(args.z_loss),
        "--muon-clip", str(args.muon_clip),
        "--save-every", str(args.save_every),
        "--eval-every", str(args.eval_every),
        "--cautious-wd",
        "--compile",
    ]
    if not data_path.is_file():
        train_cmd.extend(["--ext", ".txt"])
    if not args.grad_checkpoint:
        train_cmd.append("--no-grad-checkpoint")
    if resume_ckpt is not None:
        train_cmd.extend(["--resume", str(resume_ckpt)])
    return stream_cmd, train_cmd


def main() -> None:
    ap = argparse.ArgumentParser(description="Auto-resuming 2x T4 scaled pretraining launcher for HyperPixel-v4")
    ap.add_argument("--preset", type=str, default="300m_v4_moe_254k")
    ap.add_argument("--data-path", type=str, default="/kaggle/working/data/sota_1gb")
    ap.add_argument("--target-mb", type=int, default=1024)
    ap.add_argument("--out-dir", type=str, default="/kaggle/working/runs/300m_v4_moe_254k_pretrain")
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--ctx-bytes", type=int, default=1536)
    ap.add_argument("--lr-muon", type=float, default=0.015)
    ap.add_argument("--lr-adam", type=float, default=1.5e-3)
    ap.add_argument("--lr-schedule", type=str, default="wsd", choices=["cosine", "wsd"])
    ap.add_argument("--z-loss", type=float, default=1e-4)
    ap.add_argument("--muon-clip", type=float, default=3.0)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--grad-checkpoint", action="store_true", help="enable activation checkpointing (off by default to saturate T4 speed)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    stream_cmd, train_cmd = build_commands(args)
    if stream_cmd:
        print("[scaled-pretrain] corpus cmd:", " ".join(stream_cmd))
    print("[scaled-pretrain] train cmd: ", " ".join(train_cmd))
    if args.dry_run:
        return

    Path(args.data_path).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "2")
    if stream_cmd:
        subprocess.run(stream_cmd, check=True, env=env)
    subprocess.run(train_cmd, check=True, env=env)


if __name__ == "__main__":
    main()
