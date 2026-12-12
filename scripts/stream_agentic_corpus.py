#!/usr/bin/env python3
"""Fast zero-hang HTTP-Range Parquet streamer for HyperPixel-v3 Agentic Post-Training.

Streams multi-turn tool-calling, coding, and reasoning trajectories directly from
public Hugging Face Parquet files into unified ChatML (.txt) shards, filtered to
fit cleanly inside the 4032-byte context window of 50m_l18.

Example:
  python3 scripts/stream_agentic_corpus.py --out-dir /content/agentic_sft --total-mb 120
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import time
from typing import Any

import pyarrow.parquet as pq
import requests

UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file-like object backed by HTTP Range requests."""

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


def chatml_turn(role: str, content: str) -> str:
    return f"<|im_start|>{role}\n{content.strip()}\n<|im_end|>"


def format_hermes(row: dict[str, Any]) -> str | None:
    convs = row.get("conversations")
    if not isinstance(convs, list) or not convs:
        return None
    role_map = {"system": "system", "human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "tool": "tool"}
    parts = []
    for turn in convs:
        if not isinstance(turn, dict):
            continue
        role = role_map.get(str(turn.get("from", "")).lower(), "user")
        val = str(turn.get("value", "")).strip()
        if not val:
            continue
        if role == "tool":
            parts.append(chatml_turn("user", f"<tool_response>\n{val}\n</tool_response>"))
        else:
            parts.append(chatml_turn(role, val))
    return ("\n".join(parts) + "\n\n") if len(parts) >= 2 else None


def format_glaive(row: dict[str, Any]) -> str | None:
    sys_msg = str(row.get("system", "")).strip()
    chat = str(row.get("chat", "")).strip()
    if not chat:
        return None
    if sys_msg.startswith("SYSTEM:"):
        sys_msg = sys_msg[len("SYSTEM:"):].strip()
    parts = [chatml_turn("system", sys_msg)] if sys_msg else []
    # Split on USER: / ASSISTANT: / FUNCTION RESPONSE:
    tokens = re.split(r"(?:^|\n+)(USER:|ASSISTANT:|FUNCTION RESPONSE:)\s*", chat)
    i = 1
    while i + 1 < len(tokens):
        tag, body = tokens[i], tokens[i + 1].strip()
        i += 2
        if not body:
            continue
        body = body.replace("<|endoftext|>", "").strip()
        if tag == "USER:":
            parts.append(chatml_turn("user", body))
        elif tag == "FUNCTION RESPONSE:":
            parts.append(chatml_turn("user", f"<tool_response>\n{body}\n</tool_response>"))
        elif tag == "ASSISTANT:":
            body = re.sub(r"<functioncall>\s*", "<tool_call>\n", body)
            if "<tool_call>" in body and "</tool_call>" not in body:
                body = body + "\n</tool_call>"
            parts.append(chatml_turn("assistant", body))
    return ("\n".join(parts) + "\n\n") if len(parts) >= 2 else None


def format_smoltalk(row: dict[str, Any]) -> str | None:
    msgs = row.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        return None
    parts = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", "user")).strip().lower()
        content = str(m.get("content", "")).strip()
        if content:
            parts.append(chatml_turn(role, content))
    return ("\n".join(parts) + "\n\n") if len(parts) >= 2 else None


def format_opc(row: dict[str, Any]) -> str | None:
    inst = str(row.get("instruction", "")).strip()
    out = str(row.get("output", "")).strip()
    if not inst or not out:
        return None
    tests = row.get("testcase")
    parts = [
        chatml_turn("system", "You are an expert coding agent. Solve the task cleanly and verify with unit tests when applicable."),
        chatml_turn("user", inst),
    ]
    if isinstance(tests, list) and tests:
        test_block = "\n".join(str(t) for t in tests[:4])
        parts.append(chatml_turn("assistant", f"{out}\n\n```python\n# Verification tests\n{test_block}\n```"))
    else:
        parts.append(chatml_turn("assistant", out))
    return "\n".join(parts) + "\n\n"


FORMATTERS = {
    "hermes": format_hermes,
    "glaive": format_glaive,
    "smoltalk": format_smoltalk,
    "opc": format_opc,
}


AGENTIC_SPECS: list[dict[str, Any]] = [
    dict(
        id="hermes_fc_multi",
        name="Hermes Function Calling (Multi-Turn)",
        url_template="https://huggingface.co/api/datasets/NousResearch/hermes-function-calling-v1/parquet/func_calling/train/{idx}.parquet",
        max_shards=1,
        out_filename="01_hermes_fc_multi.txt",
        weight=0.25,
        formatter="hermes",
        cols=["conversations"],
    ),
    dict(
        id="hermes_fc_single",
        name="Hermes Function Calling (Single-Turn)",
        url_template="https://huggingface.co/api/datasets/NousResearch/hermes-function-calling-v1/parquet/func_calling_singleturn/train/{idx}.parquet",
        max_shards=1,
        out_filename="02_hermes_fc_single.txt",
        weight=0.15,
        formatter="hermes",
        cols=["conversations"],
    ),
    dict(
        id="glaive_fc_v2",
        name="Glaive Function Calling v2",
        url_template="https://huggingface.co/api/datasets/glaiveai/glaive-function-calling-v2/parquet/default/train/{idx}.parquet",
        max_shards=1,
        out_filename="03_glaive_fc_v2.txt",
        weight=0.25,
        formatter="glaive",
        cols=["system", "chat"],
    ),
    dict(
        id="opc_sft_code",
        name="OpenCoder SFT Stage-2 (Code + Tests)",
        url_template="https://huggingface.co/api/datasets/OpenCoder-LLM/opc-sft-stage2/parquet/educational_instruct/train/{idx}.parquet",
        max_shards=1,
        out_filename="04_opc_sft_code.txt",
        weight=0.15,
        formatter="opc",
        cols=["instruction", "output", "testcase"],
    ),
    dict(
        id="smoltalk_agentic",
        name="SmolTalk Multi-Turn Reasoning & Code",
        url_template="https://huggingface.co/api/datasets/HuggingFaceTB/smoltalk/parquet/all/train/{idx}.parquet",
        max_shards=4,
        out_filename="05_smoltalk_agentic.txt",
        weight=0.20,
        formatter="smoltalk",
        cols=["messages"],
    ),
]


def stream_spec(spec: dict[str, Any], out_dir: str, target_mib: float, max_bytes: int) -> dict[str, Any]:
    out_path = os.path.join(out_dir, spec["out_filename"])
    target_bytes = int(target_mib * 1024 * 1024)
    fmt_fn = FORMATTERS[spec["formatter"]]
    cols = spec["cols"]
    written = 0
    docs = 0
    skipped = 0
    t0 = time.time()
    print(f"[{spec['name']}] target {target_mib:.1f} MiB (max_bytes={max_bytes}) ...", flush=True)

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
    ap = argparse.ArgumentParser(description="Stream HyperPixel-v3 Agentic Post-Training Corpus")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--total-mb", type=float, default=120.0)
    ap.add_argument("--max-bytes", type=int, default=3800, help="Max episode length in bytes")
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    manifest = {"total_mb_target": args.total_mb, "max_bytes": args.max_bytes, "shards": []}
    for spec in AGENTIC_SPECS:
        info = stream_spec(spec, args.out_dir, args.total_mb * spec["weight"], args.max_bytes)
        manifest["shards"].append(info)

    total_bytes = sum(s["bytes"] for s in manifest["shards"])
    total_docs = sum(s["docs"] for s in manifest["shards"])
    manifest["total_mib"] = round(total_bytes / (1024 * 1024), 3)
    manifest["total_docs"] = total_docs
    with open(os.path.join(args.out_dir, "MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[DONE] Agentic corpus: {manifest['total_mib']:.2f} MiB | {total_docs:,} episodes -> {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
