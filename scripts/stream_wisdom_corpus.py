#!/usr/bin/env python3
"""Stream highest-quality Reasoning, Math, Coding, Tool-Use & Wisdom Corpus.

Streams 100% open, verified public Hugging Face Parquet shards into unified ChatML
(.txt) with <think>...</think>, <tool_call>...</tool_call>, and verified solutions:
  - nvidia/OpenMathReasoning (CoT competition math, 20%)
  - open-thoughts/OpenThoughts-114k (systematic CoT reasoning, 20%)
  - PrimeIntellect/SYNTHETIC-1 (verified score=1.0 code/math reasoning, 15%)
  - allenai/tulu-3-sft-mixture (diverse wisdom, safety & instruction, 15%)
  - NousResearch/hermes-function-calling-v1 (multi-turn tool use, 15%)
  - OpenCoder-LLM/opc-sft-stage2 (coding + unit test verification, 15%)

Example:
  python3 scripts/stream_wisdom_corpus.py --out-dir /content/wisdom_sft --total-mb 250
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time
from typing import Any

import pyarrow.parquet as pq
import requests

UA = "Mozilla/5.0 (compatible; HyperPixel-WisdomStreamer/1.0)"


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url: str, timeout: int = 60):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": UA})
        self.timeout = timeout
        r = self.session.head(url, allow_redirects=True, timeout=30)
        r.raise_for_status()
        self.url = r.url
        self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.size, self.pos))
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        end = (self.size - 1) if (size is None or size < 0) else min(self.size - 1, self.pos + size - 1)
        if end < self.pos:
            return b""
        for attempt in range(4):
            try:
                r = self.session.get(
                    self.url,
                    headers={"Range": f"bytes={self.pos}-{end}"},
                    timeout=self.timeout,
                )
                r.raise_for_status()
                data = r.content
                self.pos += len(data)
                return data
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
        return b""

    def readinto(self, b: bytearray | memoryview) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def turn(role: str, content: str) -> str:
    return f"<|im_start|>{role}\n{content.strip()}\n<|im_end|>"


def fmt_openmath(row: dict[str, Any]) -> str | None:
    p = str(row.get("problem", "")).strip()
    s = str(row.get("generated_solution", "")).strip()
    if not p or not s:
        return None
    return "\n".join([
        turn("system", "Reason step by step inside <think>...</think> before giving a concise final answer."),
        turn("user", p),
        turn("assistant", s),
    ]) + "\n\n"


def fmt_openthoughts(row: dict[str, Any]) -> str | None:
    sys_msg = str(row.get("system", "")).strip()
    convs = row.get("conversations")
    if not isinstance(convs, list) or not convs:
        return None
    parts = [turn("system", sys_msg)] if sys_msg else []
    rmap = {"user": "user", "human": "user", "assistant": "assistant", "gpt": "assistant"}
    for c in convs:
        if isinstance(c, dict) and str(c.get("value", "")).strip():
            parts.append(turn(rmap.get(str(c.get("from", "user")).lower(), "user"), str(c["value"])))
    return ("\n".join(parts) + "\n\n") if len(parts) >= 2 else None


def fmt_synthetic1(row: dict[str, Any]) -> str | None:
    if row.get("score") is not None and float(row["score"]) < 1.0:
        return None
    p = str(row.get("prompt", "")).strip()
    r = str(row.get("llm_response", "")).strip()
    if not p or not r:
        return None
    return "\n".join([
        turn("system", "Solve carefully, verify logic step by step, and produce an accurate answer."),
        turn("user", p),
        turn("assistant", r),
    ]) + "\n\n"


def fmt_messages(row: dict[str, Any]) -> str | None:
    msgs = row.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        return None
    parts = [turn(str(m.get("role", "user")).lower(), str(m.get("content", ""))) for m in msgs if isinstance(m, dict) and str(m.get("content", "")).strip()]
    return ("\n".join(parts) + "\n\n") if len(parts) >= 2 else None


def fmt_hermes(row: dict[str, Any]) -> str | None:
    convs = row.get("conversations")
    if not isinstance(convs, list) or not convs:
        return None
    rmap = {"system": "system", "human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "tool": "tool"}
    parts = []
    for c in convs:
        if not isinstance(c, dict):
            continue
        v = str(c.get("value", "")).strip()
        if not v:
            continue
        r = rmap.get(str(c.get("from", "user")).lower(), "user")
        parts.append(turn("user", f"<tool_response>\n{v}\n</tool_response>") if r == "tool" else turn(r, v))
    return ("\n".join(parts) + "\n\n") if len(parts) >= 2 else None


def fmt_opc(row: dict[str, Any]) -> str | None:
    inst = str(row.get("instruction", "")).strip()
    out = str(row.get("output", "")).strip()
    if not inst or not out:
        return None
    tests = row.get("testcase")
    if isinstance(tests, list) and tests:
        out = f"{out}\n\n```python\n" + "\n".join(str(t) for t in tests[:4]) + "\n```"
    return "\n".join([
        turn("system", "You are an expert coding & verification assistant."),
        turn("user", inst),
        turn("assistant", out),
    ]) + "\n\n"


FORMATTERS = {
    "openmath": fmt_openmath,
    "openthoughts": fmt_openthoughts,
    "synthetic1": fmt_synthetic1,
    "messages": fmt_messages,
    "hermes": fmt_hermes,
    "opc": fmt_opc,
}


WISDOM_SPECS: list[dict[str, Any]] = [
    dict(
        id="openmath_cot",
        name="NVIDIA OpenMathReasoning (CoT)",
        url_template="https://huggingface.co/api/datasets/nvidia/OpenMathReasoning/parquet/default/cot/{idx}.parquet",
        max_shards=4,
        out_filename="01_openmath_cot.txt",
        weight=0.20,
        formatter="openmath",
        cols=["problem", "generated_solution"],
    ),
    dict(
        id="openthoughts_114k",
        name="OpenThoughts-114k (<think> Reasoning)",
        url_template="https://huggingface.co/api/datasets/open-thoughts/OpenThoughts-114k/parquet/default/train/{idx}.parquet",
        max_shards=4,
        out_filename="02_openthoughts_114k.txt",
        weight=0.20,
        formatter="openthoughts",
        cols=["system", "conversations"],
    ),
    dict(
        id="synthetic1_verified",
        name="PrimeIntellect SYNTHETIC-1 (Verified)",
        url_template="https://huggingface.co/api/datasets/PrimeIntellect/SYNTHETIC-1/parquet/default/train/{idx}.parquet",
        max_shards=4,
        out_filename="03_synthetic1_verified.txt",
        weight=0.15,
        formatter="synthetic1",
        cols=["prompt", "llm_response", "score"],
    ),
    dict(
        id="tulu3_wisdom",
        name="AllenAI Tulu-3 SFT Mixture",
        url_template="https://huggingface.co/api/datasets/allenai/tulu-3-sft-mixture/parquet/default/train/{idx}.parquet",
        max_shards=4,
        out_filename="04_tulu3_sft.txt",
        weight=0.15,
        formatter="messages",
        cols=["messages"],
    ),
    dict(
        id="hermes_tools",
        name="Hermes Multi-Turn Function Calling",
        url_template="https://huggingface.co/api/datasets/NousResearch/hermes-function-calling-v1/parquet/func_calling/train/{idx}.parquet",
        max_shards=1,
        out_filename="05_hermes_tools.txt",
        weight=0.15,
        formatter="hermes",
        cols=["conversations"],
    ),
    dict(
        id="opc_code_tests",
        name="OpenCoder SFT Stage-2 (Code + Tests)",
        url_template="https://huggingface.co/api/datasets/OpenCoder-LLM/opc-sft-stage2/parquet/educational_instruct/train/{idx}.parquet",
        max_shards=2,
        out_filename="06_opc_code_tests.txt",
        weight=0.15,
        formatter="opc",
        cols=["instruction", "output", "testcase"],
    ),
]


def stream_spec(spec: dict[str, Any], out_dir: str, target_mib: float, max_bytes: int) -> dict[str, Any]:
    out_path = os.path.join(out_dir, spec["out_filename"])
    target_bytes = int(target_mib * 1024 * 1024)
    fmt_fn = FORMATTERS[spec["formatter"]]
    cols = spec["cols"]
    written, docs, skipped = 0, 0, 0
    t0 = time.time()
    print(f"[{spec['name']}] target {target_mib:.1f} MiB ...", flush=True)

    with open(out_path, "wb") as f:
        for shard_idx in range(spec["max_shards"]):
            if written >= target_bytes:
                break
            url = spec["url_template"].format(idx=shard_idx)
            try:
                pf = pq.ParquetFile(HTTPRangeFile(url))
            except Exception as exc:
                print(f"  [warn] shard {shard_idx} unavailable ({exc}); stopping.", flush=True)
                break
            for rg_idx in range(pf.num_row_groups):
                table = pf.read_row_group(rg_idx, columns=cols)
                col_lists = {c: table[c].to_pylist() for c in cols}
                n_rows = len(col_lists[cols[0]])
                for i in range(n_rows):
                    row = {c: col_lists[c][i] for c in cols}
                    formatted = fmt_fn(row)
                    if not formatted:
                        skipped += 1
                        continue
                    b = formatted.encode("utf-8", errors="ignore")
                    if len(b) < 100 or len(b) > max_bytes:
                        skipped += 1
                        continue
                    f.write(b)
                    written += len(b)
                    docs += 1
                    if written >= target_bytes:
                        break
                if written >= target_bytes:
                    break

    dt = time.time() - t0
    mib = written / (1024 * 1024)
    print(f"  -> {spec['out_filename']}: {mib:.2f} MiB | {docs:,} episodes | {skipped:,} skipped | {dt:.1f}s", flush=True)
    return {"id": spec["id"], "file": spec["out_filename"], "mib": round(mib, 3), "bytes": written, "docs": docs, "skipped": skipped}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stream HyperPixel High-Wisdom Reasoning/Coding/Tool Corpus")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--total-mb", type=float, default=250.0)
    ap.add_argument("--max-bytes", type=int, default=12000, help="Max episode length in bytes")
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    manifest = {"total_mb_target": args.total_mb, "max_bytes": args.max_bytes, "shards": []}
    for spec in WISDOM_SPECS:
        manifest["shards"].append(stream_spec(spec, args.out_dir, args.total_mb * spec["weight"], args.max_bytes))

    total_bytes = sum(s["bytes"] for s in manifest["shards"])
    manifest["total_mib"] = round(total_bytes / (1024 * 1024), 3)
    manifest["total_docs"] = sum(s["docs"] for s in manifest["shards"])
    with open(os.path.join(args.out_dir, "MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[DONE] Wisdom corpus: {manifest['total_mib']:.2f} MiB | {manifest['total_docs']:,} episodes -> {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
