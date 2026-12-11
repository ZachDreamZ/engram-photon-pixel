#!/usr/bin/env python3
"""Matched-Compute Eval, Elastic Loop-Scaling, & Phase-Shift Needle Probe for HyperPixel.

Three subcommands:
  1. `eval`: Evaluate any saved HyperPixel checkpoint on held-out byte corpora across
     elastic loop counts (e.g. k=1, 2, 3, 4), reporting exact NLL, Bits-Per-Byte (BPB),
     byte perplexity, effective mean loops (with adaptive halting), latency (ms/seq),
     throughput (KB/s), and peak VRAM.
  2. `ablate`: Run a controlled matched-byte-budget ablation comparing a flat baseline
     (coarse_loops=1) against HyperPixel-Loop (coarse_loops=2, nGPT, Sinkhorn mHC, RLP)
     under identical data order, byte budget, and optimizer, then evaluate elastic loop
     scaling on the held-out validation split.
  3. `needle`: Run a PHOTON-style lattice phase-shift needle recall probe across byte
     offsets (aligned vs. shifted RGB/patch/chunk phases) to detect grid phase aliasing.

Examples:
  python eval_benchmark.py eval --checkpoint runs/50m_loop/best --data val.py --loops 1 2 3 4
  python eval_benchmark.py ablate --data pixel/ --ext .py --steps 40 --hidden-size 128 --layers 4
  python eval_benchmark.py needle --checkpoint runs/50m_loop/best --loops 2
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

from pixel import (
    HybridMuonAdamW,
    PixelForCausalLM,
    detect_device,
    get_amp_config,
    preset_config,
)


def load_corpus_bytes(paths: list[str], extensions: Optional[list[str]] = None) -> bytes:
    """Load UTF-8/raw bytes from files or directories in deterministic sorted order."""
    ext_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in (extensions or [])}
    chunks: list[bytes] = []
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            chunks.append(p.read_bytes())
        elif p.is_dir():
            for fp in sorted(p.rglob("*")):
                if fp.is_file() and (not ext_set or fp.suffix.lower() in ext_set):
                    chunks.append(fp.read_bytes())
        else:
            raise FileNotFoundError(f"Data path not found: {raw}")
    data = b"\n".join(chunks)
    if len(data) < 64:
        raise ValueError(f"Corpus too small ({len(data)} bytes); provide more text/code data.")
    return data


def _align_ctx_bytes(cfg, ctx_bytes: int) -> int:
    c2 = cfg.coarse_chunk if cfg.coarse_chunk >= 2 else 1
    c3 = cfg.level3_chunk if (cfg.coarse_chunk >= 2 and cfg.level3_chunk >= 2) else 1
    gran = 3 * cfg.macro_patch * c2 * c3
    aligned = (ctx_bytes // gran) * gran
    if aligned < 2 * gran:
        aligned = 2 * gran
    return aligned


def make_eval_batches(
    raw_bytes: bytes,
    ctx_bytes: int,
    batch_size: int,
    max_chunks: int = 0,
) -> list[torch.Tensor]:
    """Slice raw bytes into non-overlapping [B, T_px, 3] float32 RGB tensors in [0, 1]."""
    n_chunks = len(raw_bytes) // ctx_bytes
    if max_chunks > 0:
        n_chunks = min(n_chunks, max_chunks)
    if n_chunks == 0:
        padded = raw_bytes + (b"\x00" * (ctx_bytes - len(raw_bytes)))
        arr = torch.tensor(list(padded), dtype=torch.float32).view(1, ctx_bytes // 3, 3) / 255.0
        return [arr]

    seqs = []
    for i in range(n_chunks):
        sl = raw_bytes[i * ctx_bytes : (i + 1) * ctx_bytes]
        seqs.append(torch.tensor(list(sl), dtype=torch.float32).view(ctx_bytes // 3, 3) / 255.0)

    batches = []
    bs = max(1, int(batch_size))
    for i in range(0, len(seqs), bs):
        batches.append(torch.stack(seqs[i : i + bs], dim=0))
    return batches


@torch.no_grad()
def evaluate_checkpoint(
    model: PixelForCausalLM,
    batches: list[torch.Tensor],
    device: torch.device,
    backend: str,
    loop_counts: list[int],
    allow_bf16: bool = True,
) -> list[dict]:
    """Evaluate exact NLL, BPB, perplexity, effective loops, latency, and throughput."""
    was_training = model.training
    model.eval()
    amp_ctx, _, _ = get_amp_config(device, backend, allow_bf16=allow_bf16)
    results: list[dict] = []

    try:
        for k in loop_counts:
            if backend == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)

            total_nll = 0.0
            total_bytes = 0
            total_seqs = 0
            mean_loops_acc = 0.0
            t0 = time.perf_counter()

            for px_cpu in batches:
                px = px_cpu.to(device=device, non_blocking=False)
                bsz = px.size(0)
                with amp_ctx():
                    logits = model(pixel_values=px, num_loops=k).logits
                mean_loops_acc += float(getattr(model, "_last_mean_loops", k)) * bsz
                logits_f = logits.float().reshape(bsz, -1, 256)[:, :-1]
                tgt = (px * 255.0).round().clamp(0, 255).long().reshape(bsz, -1)[:, 1:]
                nll_sum = F.cross_entropy(logits_f.reshape(-1, 256), tgt.reshape(-1), reduction="sum").item()
                total_nll += nll_sum
                total_bytes += tgt.numel()
                total_seqs += bsz

            if backend == "cuda":
                torch.cuda.synchronize(device)
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            else:
                peak_gb = 0.0

            elapsed = max(1e-9, time.perf_counter() - t0)
            mean_nll = total_nll / max(1, total_bytes)
            bpb = mean_nll / math.log(2.0)
            ppl = math.exp(min(mean_nll, 20.0))
            results.append(
                {
                    "loops": int(k),
                    "mean_loops": round(mean_loops_acc / max(1, total_seqs), 3),
                    "nll": round(mean_nll, 6),
                    "bpb": round(bpb, 6),
                    "byte_ppl": round(ppl, 4),
                    "eval_bytes": int(total_bytes),
                    "latency_ms_per_seq": round((elapsed / max(1, total_seqs)) * 1000.0, 2),
                    "throughput_kb_s": round((total_bytes / 1024.0) / elapsed, 2),
                    "peak_vram_gb": round(peak_gb, 3),
                }
            )
    finally:
        if was_training:
            model.train()
    return results


@torch.no_grad()
def run_phase_shift_needle_probe(
    model: PixelForCausalLM,
    device: torch.device,
    backend: str,
    num_loops: Optional[int] = None,
    haystack_bytes: int = 216,
    offsets: list[int] = [0, 1, 2, 3, 6, 9, 12, 18],
    needles: list[str] = ["48291", "73904", "15682", "90417"],
) -> dict:
    """PHOTON-style lattice phase-shift needle recall diagnostic across byte offsets.

    Measures whether placing a 5-digit needle at shifted byte offsets (sub-pixel RGB
    shifts 1/2, macro-patch shifts 3/6, coarse chunk shifts 9/12/18) degrades exact
    needle recall NLL / BPB / top-1 byte accuracy relative to aligned offset=0.
    """
    was_training = model.training
    model.eval()
    amp_ctx, _, _ = get_amp_config(device, backend)
    filler = (b"The archived system log records routine status checks without anomalies. " * 40)

    rows: list[dict] = []
    try:
        for off in offsets:
            total_nll = 0.0
            total_correct = 0
            total_needle_bytes = 0

            for nd in needles:
                prefix = b" " * int(off)
                fact = f"SECRET_CODE={nd}. ".encode("utf-8")
                body = filler[: max(36, int(haystack_bytes))]
                query = b"\nRepeat SECRET_CODE="
                ans = nd.encode("utf-8")
                full = prefix + fact + body + query + ans
                pad = (-len(full)) % 3
                full_p = full + (b"\x00" * pad)

                ans_start = len(prefix) + len(fact) + len(body) + len(query)
                ans_end = ans_start + len(ans)

                px = torch.tensor(list(full_p), dtype=torch.float32, device=device).view(1, -1, 3) / 255.0
                with amp_ctx():
                    logits = model(pixel_values=px, num_loops=num_loops).logits
                logits_f = logits.float().reshape(1, -1, 256)[:, :-1]
                tgt = (px * 255.0).round().clamp(0, 255).long().reshape(1, -1)[:, 1:]

                # Position i in logits predicts byte i+1, so answer byte `ans_start` is at index `ans_start - 1`
                sl_logits = logits_f[0, ans_start - 1 : ans_end - 1]
                sl_tgt = tgt[0, ans_start - 1 : ans_end - 1]
                total_nll += F.cross_entropy(sl_logits, sl_tgt, reduction="sum").item()
                total_correct += int((sl_logits.argmax(dim=-1) == sl_tgt).sum().item())
                total_needle_bytes += sl_tgt.numel()

            mean_nll = total_nll / max(1, total_needle_bytes)
            rows.append(
                {
                    "offset": int(off),
                    "rgb_phase": int(off % 3),
                    "needle_nll": round(mean_nll, 6),
                    "needle_bpb": round(mean_nll / math.log(2.0), 6),
                    "top1_byte_acc": round(total_correct / max(1, total_needle_bytes), 4),
                }
            )
    finally:
        if was_training:
            model.train()

    bpbs = [r["needle_bpb"] for r in rows]
    aligned_bpb = rows[0]["needle_bpb"] if rows else 0.0
    max_gap = round(max(abs(b - aligned_bpb) for b in bpbs), 6) if bpbs else 0.0
    return {
        "num_loops": num_loops,
        "haystack_bytes": haystack_bytes,
        "aligned_bpb": aligned_bpb,
        "max_phase_gap_bpb": max_gap,
        "rows": rows,
    }


def format_needle_markdown(rep: dict) -> str:
    lines = [
        f"### Phase-Shift Needle Recall Probe (`haystack={rep['haystack_bytes']}B`, `max_phase_gap={rep['max_phase_gap_bpb']:.4f}` BPB)",
        "",
        "| Byte Offset | RGB Phase | Needle NLL | Needle BPB | Top-1 Byte Acc |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in rep["rows"]:
        lines.append(
            f"| {r['offset']} | {r['rgb_phase']} | {r['needle_nll']:.4f} | "
            f"**{r['needle_bpb']:.4f}** | {r['top1_byte_acc']:.2%} |"
        )
    return "\n".join(lines)


def _format_eval_markdown(title: str, num_params: int, rows: list[dict]) -> str:
    lines = [
        f"### {title} ({num_params / 1e6:.2f}M params)",
        "",
        "| Loops (`k`) | Eff. Loops | NLL | BPB | Byte PPL | Latency (ms/seq) | Throughput (KB/s) | Peak VRAM (GB) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['loops']} | {r['mean_loops']:.2f} | {r['nll']:.4f} | {r['bpb']:.4f} | {r['byte_ppl']:.2f} | "
            f"{r['latency_ms_per_seq']:.1f} | {r['throughput_kb_s']:.1f} | {r['peak_vram_gb']:.2f} |"
        )
    return "\n".join(lines)


def run_matched_ablation(
    raw_bytes: bytes,
    device: torch.device,
    backend: str,
    preset: str = "l36_loop",
    hidden_size: int = 128,
    layers: int = 4,
    heads: int = 4,
    ctx_bytes: int = 144,
    batch_size: int = 4,
    steps: int = 20,
    lr: float = 1e-3,
    val_fraction: float = 0.15,
    eval_loops: list[int] = [1, 2, 4],
    seed: int = 42,
) -> dict:
    """Train flat (k=1) vs looped (k=2 + nGPT + mHC + RLP) on the exact same byte budget."""
    split = max(ctx_bytes * 2, int(len(raw_bytes) * (1.0 - val_fraction)))
    train_bytes = raw_bytes[:split]
    val_bytes = raw_bytes[split:] if len(raw_bytes) - split >= ctx_bytes else raw_bytes[-ctx_bytes * 2 :]

    is_sized = preset.lower() in ("50m_loop", "100m_loop", "300m_loop", "3b_loop")
    base_ov = {} if is_sized else dict(hidden_size=hidden_size, num_hidden_layers=layers, num_attention_heads=heads, intermediate_size=hidden_size * 3)

    variants = {
        "hyperpixel_flat": preset_config(
            preset,
            **{
                **base_ov,
                "coarse_loops": 1,
                "coarse_max_loops": 4,
                "ngpt_coarse": False,
                "coarse_mhc": False,
                "coarse_attn_res": False,
                "mtp_horizon": 0,
            },
        ),
        "hyperpixel_loop": preset_config(
            preset,
            **{
                **base_ov,
                "coarse_loops": 2,
                "coarse_max_loops": 4,
                "ngpt_coarse": True,
                "coarse_mhc": True,
                "coarse_attn_res": True,
                "mtp_horizon": 0,
            },
        ),
    }

    aligned_ctx = _align_ctx_bytes(variants["hyperpixel_loop"], ctx_bytes)
    train_batches = make_eval_batches(train_bytes, aligned_ctx, batch_size)
    val_batches = make_eval_batches(val_bytes, aligned_ctx, batch_size)
    amp_ctx, scaler, _ = get_amp_config(device, backend)

    report: dict = {
        "preset": preset,
        "ctx_bytes": aligned_ctx,
        "batch_size": batch_size,
        "steps": steps,
        "train_bytes_seen": 0,
        "variants": {},
    }

    for vname, cfg in variants.items():
        torch.manual_seed(seed)
        model = PixelForCausalLM(cfg).to(device)
        model.train()
        opt = HybridMuonAdamW(model, muon_lr=lr * 5.0, adam_lr=lr, weight_decay=0.01)
        num_params = sum(p.numel() for p in model.parameters())

        t0 = time.perf_counter()
        bytes_seen = 0
        final_train_loss = 0.0

        for step in range(steps):
            px = train_batches[step % len(train_batches)].to(device)
            opt.zero_grad(set_to_none=True)
            with amp_ctx():
                if vname == "hyperpixel_loop":
                    rlp_out = model.compute_rlp_loss(px, labels=px, num_loops=2)
                    loss = rlp_out[0] if isinstance(rlp_out, tuple) else rlp_out
                else:
                    loss = model(pixel_values=px, labels=px, num_loops=1).loss
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            bytes_seen += px.numel()
            final_train_loss = float(loss.item())

        train_s = max(1e-9, time.perf_counter() - t0)
        eval_rows = evaluate_checkpoint(
            model,
            val_batches,
            device,
            backend,
            loop_counts=[1] if vname == "hyperpixel_flat" else eval_loops,
        )
        report["train_bytes_seen"] = bytes_seen
        report["variants"][vname] = {
            "num_params": num_params,
            "train_time_s": round(train_s, 3),
            "train_kb_s": round((bytes_seen / 1024.0) / train_s, 2),
            "final_train_loss": round(final_train_loss, 6),
            "eval": eval_rows,
        }

    return report


def format_ablation_markdown(report: dict) -> str:
    lines = [
        f"### Matched-Compute Ablation (`{report['preset']}`, `{report['steps']}` steps, `{report['train_bytes_seen'] / 1024:.1f} KB` seen)",
        "",
        "| Variant | Params | Eval `k` | Val BPB | Val NLL | Train KB/s | Eval KB/s |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for vname, vdata in report["variants"].items():
        for r in vdata["eval"]:
            lines.append(
                f"| `{vname}` | {vdata['num_params'] / 1e6:.2f}M | {r['loops']} | "
                f"**{r['bpb']:.4f}** | {r['nll']:.4f} | {vdata['train_kb_s']:.1f} | {r['throughput_kb_s']:.1f} |"
            )
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="HyperPixel Matched-Compute Eval, Ablation & Phase-Shift Needle Harness")
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("eval", help="Evaluate a saved checkpoint across elastic loop counts")
    pe.add_argument("--checkpoint", type=str, required=True, help="Path to saved PixelForCausalLM checkpoint dir")
    pe.add_argument("--data", nargs="+", required=True, help="Held-out evaluation file(s) or directory(ies)")
    pe.add_argument("--ext", nargs="+", default=None, help="File extensions filter when --data is a dir")
    pe.add_argument("--ctx", type=int, default=1152, help="Context length in bytes")
    pe.add_argument("--batch-size", type=int, default=4)
    pe.add_argument("--max-chunks", type=int, default=0, help="Cap evaluation chunks (0 = all)")
    pe.add_argument("--loops", nargs="+", type=int, default=[1, 2, 3, 4], help="Loop counts to sweep")
    pe.add_argument("--device", type=str, default=None)
    pe.add_argument("--out-json", type=str, default=None)

    pa = sub.add_parser("ablate", help="Run matched-byte-budget flat vs HyperPixel-Loop ablation")
    pa.add_argument("--data", nargs="+", required=True, help="Corpus file(s) or directory(ies)")
    pa.add_argument("--ext", nargs="+", default=None)
    pa.add_argument("--preset", type=str, default="l36_loop")
    pa.add_argument("--hidden-size", type=int, default=128)
    pa.add_argument("--layers", type=int, default=4)
    pa.add_argument("--heads", type=int, default=4)
    pa.add_argument("--ctx", type=int, default=144)
    pa.add_argument("--batch-size", type=int, default=4)
    pa.add_argument("--steps", type=int, default=20)
    pa.add_argument("--lr", type=float, default=1e-3)
    pa.add_argument("--eval-loops", nargs="+", type=int, default=[1, 2, 4])
    pa.add_argument("--seed", type=int, default=42)
    pa.add_argument("--device", type=str, default=None)
    pa.add_argument("--out-json", type=str, default=None)

    pn = sub.add_parser("needle", help="Run PHOTON lattice phase-shift needle recall probe")
    pn.add_argument("--checkpoint", type=str, required=True, help="Path to saved PixelForCausalLM checkpoint dir")
    pn.add_argument("--loops", type=int, default=None, help="Override coarse loop count")
    pn.add_argument("--haystack-bytes", type=int, default=216)
    pn.add_argument("--offsets", nargs="+", type=int, default=[0, 1, 2, 3, 6, 9, 12, 18])
    pn.add_argument("--device", type=str, default=None)
    pn.add_argument("--out-json", type=str, default=None)

    args = p.parse_args()
    device, backend = detect_device(args.device)

    if args.cmd == "eval":
        model = PixelForCausalLM.from_pretrained(args.checkpoint).to(device)
        ctx = _align_ctx_bytes(model.config, args.ctx)
        raw = load_corpus_bytes(args.data, args.ext)
        batches = make_eval_batches(raw, ctx, args.batch_size, max_chunks=args.max_chunks)
        rows = evaluate_checkpoint(model, batches, device, backend, args.loops)
        n_params = sum(p.numel() for p in model.parameters())
        print(_format_eval_markdown(f"Eval: {args.checkpoint}", n_params, rows))
        if args.out_json:
            Path(args.out_json).write_text(json.dumps({"checkpoint": args.checkpoint, "num_params": n_params, "rows": rows}, indent=2))
    elif args.cmd == "needle":
        model = PixelForCausalLM.from_pretrained(args.checkpoint).to(device)
        rep = run_phase_shift_needle_probe(
            model,
            device,
            backend,
            num_loops=args.loops,
            haystack_bytes=args.haystack_bytes,
            offsets=args.offsets,
        )
        print(format_needle_markdown(rep))
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(rep, indent=2))
    else:
        raw = load_corpus_bytes(args.data, args.ext)
        rep = run_matched_ablation(
            raw,
            device,
            backend,
            preset=args.preset,
            hidden_size=args.hidden_size,
            layers=args.layers,
            heads=args.heads,
            ctx_bytes=args.ctx,
            batch_size=args.batch_size,
            steps=args.steps,
            lr=args.lr,
            eval_loops=args.eval_loops,
            seed=args.seed,
        )
        print(format_ablation_markdown(rep))
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
