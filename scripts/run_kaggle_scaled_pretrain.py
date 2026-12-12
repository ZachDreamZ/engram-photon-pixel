#!/usr/bin/env python3
"""Auto-resuming Kaggle 2x T4 Scaled Base Pretraining Launcher for HyperPixel 50m_l18.

Streams a multi-domain 1-2 GB SOTA corpus (if not already present) and launches
`torchrun --nproc_per_node=2 train.py` with fp16 + torch.compile() and seamless
checkpoint auto-resume across Kaggle's 12-hour session boundary.

Usage:
    python scripts/run_kaggle_scaled_pretrain.py \
        --data-path /kaggle/working/data/sota_1gb.bin \
        --target-mb 1024 --steps 20000 \
        --out-dir /kaggle/working/runs/50m_l18_scaled_pretrain
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional


def find_latest_checkpoint(out_dir: Path) -> Optional[Path]:
    """Return the latest resumable checkpoint directory under `out_dir`, if any."""
    if not out_dir.exists():
        return None
    candidates = [p for p in out_dir.glob("step_*") if p.is_dir()]
    if candidates:
        def _step_num(p: Path) -> int:
            try:
                return int(p.name.split("_")[-1])
            except ValueError:
                return -1
        candidates.sort(key=_step_num)
        return candidates[-1]
    best = out_dir / "best"
    return best if best.is_dir() else None


def build_commands(args: argparse.Namespace) -> tuple[Optional[list[str]], list[str]]:
    data_path = Path(args.data_path)
    out_dir = Path(args.out_dir)

    stream_cmd: Optional[list[str]] = None
    if not data_path.exists() or data_path.stat().st_size < int(args.target_mb * 0.9 * 1024 * 1024):
        stream_cmd = [
            sys.executable,
            "scripts/stream_sota_corpus.py",
            "--out", str(data_path),
            "--target-mb", str(args.target_mb),
        ]

    resume_ckpt = find_latest_checkpoint(out_dir)
    train_cmd = [
        "torchrun",
        f"--nproc_per_node={args.gpus}",
        "train.py",
        "--preset", args.preset,
        "--data", str(data_path),
        "--out-dir", str(out_dir),
        "--steps", str(args.steps),
        "--batch-size", str(args.batch_size),
        "--grad-accum", str(args.grad_accum),
        "--ctx-bytes", str(args.ctx_bytes),
        "--lr", str(args.lr),
        "--save-every", str(args.save_every),
        "--eval-every", str(args.eval_every),
        "--compile",
    ]
    if resume_ckpt is not None:
        train_cmd.extend(["--init-from", str(resume_ckpt)])
    return stream_cmd, train_cmd


def main() -> None:
    ap = argparse.ArgumentParser(description="Auto-resuming 2x T4 scaled pretraining launcher for HyperPixel")
    ap.add_argument("--preset", type=str, default="50m_l18")
    ap.add_argument("--data-path", type=str, default="/kaggle/working/data/sota_1gb.bin")
    ap.add_argument("--target-mb", type=int, default=1024)
    ap.add_argument("--out-dir", type=str, default="/kaggle/working/runs/50m_l18_scaled_pretrain")
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--ctx-bytes", type=int, default=1536)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=500)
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
