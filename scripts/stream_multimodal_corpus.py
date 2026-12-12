#!/usr/bin/env python3
"""Fast zero-hang HTTP-Range Parquet streamer for HyperPixel-MM (Text + Image).

Streams paired images + unified ChatML conversations from HuggingFaceM4/the_cauldron
(textvqa, docvqa, chartqa, ocrvqa, ai2d, vqav2) into <out_dir>/images/*.jpg and
<out_dir>/manifest.jsonl for `train.py --mm-manifest`.

Example:
  python3 scripts/stream_multimodal_corpus.py --out-dir /content/mm_data --max-samples 4000
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time
from typing import Any

from PIL import Image
import pyarrow.parquet as pq
import requests

UA = "Mozilla/5.0 (compatible; HyperPixel-MM-Streamer/1.0)"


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


CAULDRON_SUBSETS: list[tuple[str, float]] = [
    ("textvqa", 0.20),
    ("docvqa", 0.20),
    ("chartqa", 0.20),
    ("ocrvqa", 0.15),
    ("ai2d", 0.15),
    ("vqav2", 0.10),
]


def format_cua_step(instruction: str, thought: str, action_name: str, action_args: dict[str, Any], history_steps: list[str] | None = None) -> str:
    """Format a computer-use / web-browsing step into compact ChatML + <think> + <tool_call>."""
    hist_txt = ""
    if history_steps:
        hist_txt = "Recent actions (last 30 max):\n" + "\n".join(history_steps[-30:]) + "\n\n"
    call_json = json.dumps({"name": action_name, "arguments": action_args}, ensure_ascii=False)
    assistant_body = (
        f"<think>\n{thought.strip()}\n</think>\n<tool_call>\n{call_json}\n</tool_call>"
        if thought.strip()
        else f"<tool_call>\n{call_json}\n</tool_call>"
    )
    return "\n".join([
        "<|im_start|>system\nYou are HyperPixel-MM, a computer-use and web-browsing agent. Inspect the current screenshot and emit one valid <tool_call>.\n<|im_end|>",
        f"<|im_start|>user\n{hist_txt}Task: {instruction.strip()}\n<|im_end|>",
        f"<|im_start|>assistant\n{assistant_body}\n<|im_end|>\n",
    ])


CUA_DATASETS: list[dict[str, Any]] = [
    dict(
        id="molmowebmix2",
        name="MolmoWebMix2 (Visual Web Browsing)",
        url="https://huggingface.co/api/datasets/allenai/MolmoWebMix2/parquet/default/train/0.parquet",
        tool_name="computer_use",
    ),
    dict(
        id="agentnet",
        name="OpenCUA AgentNet (Desktop Computer Use)",
        url="https://huggingface.co/api/datasets/xlangai/AgentNet/parquet/default/train/0.parquet",
        tool_name="gui_action",
    ),
]


def format_cauldron_texts(texts: list[dict[str, Any]]) -> str | None:
    if not isinstance(texts, list) or not texts:
        return None
    parts = ["<|im_start|>system\nYou are HyperPixel-MM, a helpful multimodal assistant for text and images.\n<|im_end|>"]
    for t in texts:
        if not isinstance(t, dict):
            continue
        u = str(t.get("user", "")).strip()
        a = str(t.get("assistant", "")).strip()
        if u and a:
            parts.append(f"<|im_start|>user\n{u}\n<|im_end|>")
            parts.append(f"<|im_start|>assistant\n{a}\n<|im_end|>")
    return ("\n".join(parts) + "\n") if len(parts) >= 3 else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stream HyperPixel-MM Image+Text Corpus")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-samples", type=int, default=4000)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--include-cua", action="store_true", help="also stream MolmoWebMix2 web browsing + AgentNet desktop CUA pairs")
    ap.add_argument("--cua-frac", type=float, default=0.35, help="fraction of --max-samples allocated to CUA/web trajectories")
    args = ap.parse_args(argv)

    img_dir = os.path.join(args.out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    manifest_path = os.path.join(args.out_dir, "manifest.jsonl")

    count = 0
    with open(manifest_path, "w", encoding="utf-8") as mf:
        for subset, frac in CAULDRON_SUBSETS:
            target = max(1, int(args.max_samples * frac))
            got = 0
            url = f"https://huggingface.co/api/datasets/HuggingFaceM4/the_cauldron/parquet/{subset}/train/0.parquet"
            print(f"[{subset}] target {target} pairs ...", flush=True)
            try:
                pf = pq.ParquetFile(HTTPRangeFile(url))
            except Exception as exc:
                print(f"  [warn] {subset} unavailable ({exc})", flush=True)
                continue
            for rg_idx in range(pf.num_row_groups):
                if got >= target:
                    break
                tbl = pf.read_row_group(rg_idx, columns=["images", "texts"])
                imgs_col = tbl["images"].to_pylist()
                txts_col = tbl["texts"].to_pylist()
                for im_list, tx_list in zip(imgs_col, txts_col):
                    if got >= target:
                        break
                    if not im_list or not isinstance(im_list[0], dict) or not im_list[0].get("bytes"):
                        continue
                    chat = format_cauldron_texts(tx_list)
                    if not chat:
                        continue
                    try:
                        with Image.open(io.BytesIO(im_list[0]["bytes"])) as im:
                            im = im.convert("RGB").resize((args.image_size, args.image_size), Image.BICUBIC)
                            out_img = os.path.join(img_dir, f"{subset}_{count:06d}.jpg")
                            im.save(out_img, format="JPEG", quality=92)
                    except Exception:
                        continue
                    mf.write(json.dumps({"image": out_img, "text": chat}) + "\n")
                    count += 1
                    got += 1
            print(f"  -> {subset}: {got} pairs", flush=True)

        if args.include_cua:
            cua_budget = max(2, int(args.max_samples * args.cua_frac))
            per_cua = max(1, cua_budget // len(CUA_DATASETS))
            for spec in CUA_DATASETS:
                got = 0
                print(f"[{spec['name']}] target {per_cua} pairs ...", flush=True)
                try:
                    pf = pq.ParquetFile(HTTPRangeFile(spec["url"]))
                except Exception as exc:
                    print(f"  [warn] {spec['id']} unavailable ({exc})", flush=True)
                    continue
                schema_cols = set(pf.schema_arrow.names)
                read_cols = [c for c in ("images", "image", "instruction", "task", "messages", "conversations", "steps") if c in schema_cols]
                if not read_cols:
                    continue
                for rg_idx in range(pf.num_row_groups):
                    if got >= per_cua:
                        break
                    tbl = pf.read_row_group(rg_idx, columns=read_cols)
                    col_data = {c: tbl[c].to_pylist() for c in read_cols}
                    n_rows = len(col_data[read_cols[0]])
                    for r_i in range(n_rows):
                        if got >= per_cua:
                            break
                        row = {c: col_data[c][r_i] for c in read_cols}
                        im_raw = row.get("image") or (row.get("images")[0] if isinstance(row.get("images"), list) and row.get("images") else None)
                        im_bytes = im_raw.get("bytes") if isinstance(im_raw, dict) else (im_raw if isinstance(im_raw, (bytes, bytearray)) else None)
                        if not im_bytes:
                            continue
                        inst = str(row.get("instruction") or row.get("task") or "").strip()
                        if not inst:
                            continue
                        chat = format_cua_step(inst, "Inspecting current screen state.", spec["tool_name"], {"action": "step"})
                        try:
                            with Image.open(io.BytesIO(im_bytes)) as im:
                                im = im.convert("RGB").resize((args.image_size, args.image_size), Image.BICUBIC)
                                out_img = os.path.join(img_dir, f"{spec['id']}_{count:06d}.jpg")
                                im.save(out_img, format="JPEG", quality=92)
                        except Exception:
                            continue
                        mf.write(json.dumps({"image": out_img, "text": chat}) + "\n")
                        count += 1
                        got += 1
                print(f"  -> {spec['id']}: {got} pairs", flush=True)

    print(f"[DONE] Multimodal corpus: {count} pairs -> {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
