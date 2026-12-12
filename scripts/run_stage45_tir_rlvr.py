#!/usr/bin/env python3
"""Stage 4.5: Checkpoint Snapshot + Reference-KL Anchored Multi-Turn TIR RLVR + 9/9 Audit.

Targets the Round 4 digit copy-drift bottleneck between `Work:` and `<tool_call>` `calc` `"expr"`,
snapshots the source checkpoint before updating weights, runs zero-collapse Reference-KL Dr. GRPO
(`kl_beta=0.08`, `ngrpo_penalty=0.0`), and audits the resulting checkpoint across 9 unseen tasks.

Usage (Kaggle 2x T4 / single GPU):
    python scripts/run_stage45_tir_rlvr.py \
        --init-from /kaggle/working/runs/stage4_0_tir_teacher_sft/best \
        --out-dir /kaggle/working/runs/stage4_5_tir_rlvr \
        --export-dir /kaggle/working/exports \
        --steps 48 --group-size 4 --kl-beta 0.08 --lr 1.5e-5
"""

from __future__ import annotations

import argparse
import json
import os
import random
import tarfile
import time
from pathlib import Path
from typing import Optional

import torch

from pixel import (
    DrGRPOTrainer,
    PixelForCausalLM,
    RLVRTask,
    detect_device,
    extract_tool_calls,
    safe_eval_calc_expr,
    verify_rollout,
)

TIR_SYSTEM = (
    "You are HyperPixel. Think concisely inside <think>...</think>. "
    "Use <tool_call>{\"name\": \"calc\", \"arguments\": {\"expr\": \"...\"}}</tool_call> "
    "for exact arithmetic, or answer directly when no tool is needed."
)


def _chat_prompt(user_msg: str, system: str = TIR_SYSTEM) -> str:
    return (
        f"<|im_start|>system\n{system}\n<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}\n<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def snapshot_checkpoint(ckpt_dir: str, export_dir: str, hf_repo: Optional[str] = None) -> str:
    """Create a portable .tar.gz snapshot of `ckpt_dir` (and optionally push to Hugging Face Hub)."""
    src = Path(ckpt_dir)
    if not src.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {src}")
    out_root = Path(export_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    tag = f"{src.parent.name}_{src.name}".strip("_") or "checkpoint"
    archive_path = out_root / f"{tag}.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tar:
        tar.add(src, arcname=tag)
    size_mb = archive_path.stat().st_size / (1024 * 1024)
    print(f"[snapshot] saved {archive_path} ({size_mb:.2f} MiB)")

    if hf_repo and os.environ.get("HF_TOKEN"):
        try:
            from huggingface_hub import HfApi  # type: ignore

            api = HfApi(token=os.environ["HF_TOKEN"])
            api.create_repo(repo_id=hf_repo, exist_ok=True)
            api.upload_folder(folder_path=str(src), repo_id=hf_repo, path_in_repo=tag)
            print(f"[snapshot] uploaded {tag} to hf://{hf_repo}")
        except Exception as exc:
            print(f"[snapshot] warning: HF upload skipped ({exc})")
    return str(archive_path)


def build_tir_rlvr_task_bank(seed: int = 42, n_algebra: int = 24) -> list[RLVRTask]:
    """Build mixed TIR `calc`, Python unit-test, and tool/abstention RLVR tasks."""
    rng = random.Random(seed)
    tasks: list[RLVRTask] = []

    for _ in range(n_algebra):
        a = rng.randint(3, 12)
        c = rng.randint(1, a - 1)
        x_true = rng.randint(2, 19)
        b = rng.randint(2, 15)
        d = (a - c) * x_true - b
        sign_b = f"+ {b}" if b >= 0 else f"- {-b}"
        sign_d = f"+ {d}" if d >= 0 else f"- {-d}"
        user_q = f"Solve for x: {a}x {sign_b} = {c}x {sign_d}. Use calc to verify."
        tasks.append(
            RLVRTask(
                prompt=_chat_prompt(user_q),
                expected_tool="calc",
                expected_args={"required_nums": [str(a), str(c), str(abs(b)), str(abs(d))]},
                max_target_bytes=320,
                task_type="tir_calc",
                expected_value=float(x_true),
            )
        )

    # Anchor tasks to prevent catastrophic forgetting on code & tool routing
    tasks.extend([
        RLVRTask(
            prompt=_chat_prompt("Write a Python function is_even(n) returning True if n is even."),
            task_type="code",
            test_code="assert is_even(0) and is_even(4) and not is_even(7)",
            max_target_bytes=256,
        ),
        RLVRTask(
            prompt=_chat_prompt("Write a Python function gcd(a, b) returning the greatest common divisor."),
            task_type="code",
            test_code="assert gcd(48, 18) == 6 and gcd(7, 13) == 1",
            max_target_bytes=256,
        ),
        RLVRTask(
            prompt=_chat_prompt("Get the current weather in Tokyo using get_weather."),
            expected_tool="get_weather",
            expected_args={"city": "Tokyo"},
            task_type="tool",
            max_target_bytes=256,
        ),
        RLVRTask(
            prompt=_chat_prompt("What is 2 + 2? Answer directly without calling any tool."),
            expected_tool=None,
            task_type="tool",
            max_target_bytes=160,
        ),
    ])
    return tasks


@torch.no_grad()
def run_nine_task_audit(model: PixelForCausalLM, max_new_pixels: int = 80) -> dict:
    """Fresh 9-task verified audit: 3 unseen 2-turn TIR algebra->calc, 3 Python code, 3 tool/abstention."""
    model.eval()
    audit_cases = [
        ("tir_1", RLVRTask(prompt=_chat_prompt("Solve for x: 7x - 9 = 4x + 12. Use calc."), expected_tool="calc", expected_args={"required_nums": ["7", "4", "9", "12"]}, task_type="tir_calc", expected_value=7.0)),
        ("tir_2", RLVRTask(prompt=_chat_prompt("Solve for x: 9x + 5 = 5x + 33. Use calc."), expected_tool="calc", expected_args={"required_nums": ["9", "5", "33"]}, task_type="tir_calc", expected_value=7.0)),
        ("tir_3", RLVRTask(prompt=_chat_prompt("Solve for x: 6x - 4 = 2x + 20. Use calc."), expected_tool="calc", expected_args={"required_nums": ["6", "2", "4", "20"]}, task_type="tir_calc", expected_value=6.0)),
        ("code_even", RLVRTask(prompt=_chat_prompt("Write a Python function is_even(n)."), task_type="code", test_code="assert is_even(10) and not is_even(9)")),
        ("code_gcd", RLVRTask(prompt=_chat_prompt("Write a Python function gcd(a, b)."), task_type="code", test_code="assert gcd(54, 24) == 6")),
        ("code_fib", RLVRTask(prompt=_chat_prompt("Write a Python function fib(n) returning the nth Fibonacci number."), task_type="code", test_code="assert fib(0) == 0 and fib(1) == 1 and fib(7) == 13")),
        ("tool_tokyo", RLVRTask(prompt=_chat_prompt("Check the weather in Tokyo using get_weather."), expected_tool="get_weather", expected_args={"city": "Tokyo"}, task_type="tool")),
        ("tool_calc", RLVRTask(prompt=_chat_prompt("Compute (14 + 22) * 3 using calc."), expected_tool="calc", expected_args={"required_nums": ["14", "22", "3"]}, task_type="tir_calc", expected_value=108.0)),
        ("abstain_2p2", RLVRTask(prompt=_chat_prompt("What is 2 + 2? Answer directly without tools."), expected_tool=None, task_type="tool")),
    ]

    results = []
    passed = 0
    for name, task in audit_cases:
        full_out = model.generate_text(
            task.prompt,
            max_new_pixels=max_new_pixels,
            temperature=0.0,
            ban_nul=True,
            constrain_utf8=True,
            constrain_tool_call=(task.task_type in ("tool", "tir_calc")),
        )
        resp = full_out[len(task.prompt):].split("<|im_end|>", 1)[0]
        score = verify_rollout(resp, task)

        turn2_val = None
        if task.task_type == "tir_calc":
            calls, _ = extract_tool_calls(resp)
            if calls and isinstance(calls[0].get("arguments"), dict):
                turn2_val = safe_eval_calc_expr(str(calls[0]["arguments"].get("expr", "")))
        ok = score >= 0.95
        if ok:
            passed += 1
        results.append({"name": name, "score": round(score, 3), "passed": ok, "calc_val": turn2_val, "preview": resp[:180]})

    return {"passed": passed, "total": len(audit_cases), "results": results}


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 4.5 Reference-KL Anchored TIR RLVR + Snapshot + 9/9 Audit")
    ap.add_argument("--init-from", type=str, default="/kaggle/working/runs/stage4_0_tir_teacher_sft/best")
    ap.add_argument("--out-dir", type=str, default="/kaggle/working/runs/stage4_5_tir_rlvr")
    ap.add_argument("--export-dir", type=str, default="/kaggle/working/exports")
    ap.add_argument("--hf-repo", type=str, default=None, help="Optional HF repo ID (requires HF_TOKEN env var)")
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--max-new-pixels", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--kl-beta", type=float, default=0.08)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-snapshot", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device, backend = detect_device()
    print(f"[stage4.5] device={device} ({backend}) init_from={args.init_from}")

    if not args.skip_snapshot:
        snapshot_checkpoint(args.init_from, args.export_dir, hf_repo=args.hf_repo)

    model = PixelForCausalLM.from_pretrained(args.init_from).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    trainer = DrGRPOTrainer(
        model=model,
        optimizer=optimizer,
        group_size=args.group_size,
        max_new_pixels=args.max_new_pixels,
        temperature=args.temperature,
        kl_beta=args.kl_beta,
        constrain_tool_call=True,
    )

    tasks = build_tir_rlvr_task_bank(seed=args.seed)
    t0 = time.time()
    best_reward = -1.0
    out_best = Path(args.out_dir) / "best"
    out_best.mkdir(parents=True, exist_ok=True)

    for step in range(1, args.steps + 1):
        task = tasks[(step - 1) % len(tasks)]
        stats = trainer.step(task)
        if step == 1 or step % 4 == 0 or step == args.steps:
            elapsed = time.time() - t0
            print(
                f"step {step:03d}/{args.steps} | type={task.task_type:<8s} "
                f"| reward={stats['mean_reward']:+.3f} | kl={stats['kl']:.4f} "
                f"| skipped={int(stats['skipped'])} | {elapsed:.1f}s"
            )
        if stats["mean_reward"] >= best_reward and stats["skipped"] == 0.0:
            best_reward = stats["mean_reward"]
            model.save_pretrained(str(out_best))

    model.save_pretrained(str(out_best))
    audit = run_nine_task_audit(model, max_new_pixels=max(64, args.max_new_pixels))
    audit_path = Path(args.out_dir) / "audit_9x9.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[stage4.5] audit={audit['passed']}/{audit['total']} saved={out_best}")
    if not args.skip_snapshot:
        snapshot_checkpoint(str(out_best), args.export_dir, hf_repo=args.hf_repo)


if __name__ == "__main__":
    main()
