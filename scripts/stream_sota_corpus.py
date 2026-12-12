#!/usr/bin/env python3
"""Fast zero-hang HTTP-Range Parquet streamer for the 8-domain HyperPixel-v3 SOTA corpus.

Streams clean UTF-8 .txt shards directly from Hugging Face Parquet files via HTTP Range
requests (no `datasets` library required, zero interpreter-exit hangs). Supports scaling
from 200 MiB to multi-GB corpora and generating a WSD 15% reasoning/math/code cooldown mix.

Example:
  python3 scripts/stream_sota_corpus.py --out-dir ./data/sota_1gb --total-mb 1000
  python3 scripts/stream_sota_corpus.py --out-dir ./data/wsd_cooldown --total-mb 200 --cooldown-mix
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from typing import Any

import pyarrow.parquet as pq
import requests

UA = "Mozilla/5.0 (compatible; HyperPixel-CorpusStreamer/1.0)"


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file-like object backed by HTTP Range requests."""

    def __init__(self, url: str, timeout: int = 60):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": UA})
        self.timeout = timeout
        r = self.session.head(url, allow_redirects=True, timeout=30)
        r.raise_for_status()
        self.url = r.url  # follow CDN redirect once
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


# Base 8-domain pretraining weights (sum = 1.0)
BASE_SPECS: list[dict[str, Any]] = [
    dict(
        id="fineweb_edu",
        name="FineWeb-Edu Top (score>=4)",
        repo="HuggingFaceFW/fineweb-edu",
        config="sample-10BT",
        url_template="https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/000_{idx:05d}.parquet",
        max_shards=14,
        out_filename="01_fineweb_edu_score4plus.txt",
        weight=0.15,
        cooldown_weight=0.05,
        text_col="text",
        min_score_col="int_score",
        min_score_val=4,
        license="ODC-By",
    ),
    dict(
        id="finepdfs_edu",
        name="FinePDFs-Edu (English)",
        repo="HuggingFaceFW/finepdfs-edu",
        config="eng_Latn",
        url_template="https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu/resolve/main/data/eng_Latn/train/000_{idx:05d}.parquet",
        max_shards=16,
        out_filename="02_finepdfs_edu_en.txt",
        weight=0.14,
        cooldown_weight=0.15,
        text_col="text",
        license="ODC-By",
    ),
    dict(
        id="finemath_4plus",
        name="FineMath-4+ (Top Math & Reasoning)",
        repo="HuggingFaceTB/finemath",
        config="finemath-4plus",
        url_template="https://huggingface.co/datasets/HuggingFaceTB/finemath/resolve/main/finemath-4plus/train-{idx:05d}-of-00064.parquet",
        max_shards=64,
        out_filename="03_finemath_4plus.txt",
        weight=0.14,
        cooldown_weight=0.35,
        text_col="text",
        license="ODC-By",
    ),
    dict(
        id="opencoder_code",
        name="OpenCoder FineWeb-Code",
        repo="OpenCoder-LLM/opc-fineweb-code-corpus",
        config="default",
        url_template="https://huggingface.co/datasets/OpenCoder-LLM/opc-fineweb-code-corpus/resolve/main/data/train-{idx:05d}-of-00510.parquet",
        max_shards=510,
        out_filename="04_opencoder_code.txt",
        weight=0.14,
        cooldown_weight=0.30,
        text_col="text",
        license="MIT",
    ),
    dict(
        id="cosmopedia_v2",
        name="Cosmopedia v2 (Synthetic Textbooks)",
        repo="HuggingFaceTB/smollm-corpus",
        config="cosmopedia-v2",
        url_template="https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus/resolve/main/cosmopedia-v2/train-{idx:05d}-of-00104.parquet",
        max_shards=104,
        out_filename="05_cosmopedia_v2.txt",
        weight=0.13,
        cooldown_weight=0.0,
        text_col="text",
        license="ODC-By",
    ),
    dict(
        id="finewiki_en",
        name="FineWiki (English)",
        repo="HuggingFaceFW/finewiki",
        config="en",
        url_template="https://huggingface.co/datasets/HuggingFaceFW/finewiki/resolve/main/data/enwiki/000_{idx:05d}.parquet",
        max_shards=8,
        out_filename="06_finewiki_en.txt",
        weight=0.10,
        cooldown_weight=0.0,
        text_col="text",
        title_col="title",
        license="CC-BY-SA-4.0",
    ),
    dict(
        id="nemotron_facts",
        name="Nemotron-3 Specialized Fact-Seeking",
        repo="nvidia/Nemotron-Pretraining-Specialized-v1.2",
        config="Nemotron-Pretraining-Fact-Seeking",
        url_template="https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Specialized-v1.2/resolve/main/Nemotron-Pretraining-Fact-Seeking/part_{idx:06d}.parquet",
        max_shards=20,
        out_filename="07_nemotron_fact_seeking.txt",
        weight=0.10,
        cooldown_weight=0.15,
        text_col="text",
        license="CC-BY-4.0",
    ),
]

MULTILINGUAL_LANGS: list[tuple[str, str, str, str, str | None]] = [
    ("jpn_Jpan", "HuggingFaceFW/finepdfs-edu", "https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu/resolve/main/data/jpn_Jpan/train/000_00000.parquet", "text", None),
    ("cmn_Hani", "HuggingFaceFW/finepdfs-edu", "https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu/resolve/main/data/cmn_Hani/train/000_00000.parquet", "text", None),
    ("kor_Hang", "HuggingFaceFW/finepdfs-edu", "https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu/resolve/main/data/kor_Hang/train/000_00000.parquet", "text", None),
    ("arb_Arab", "HuggingFaceFW/finepdfs-edu", "https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu/resolve/main/data/arb_Arab/train/000_00000.parquet", "text", None),
    ("rus_Cyrl", "HuggingFaceFW/finepdfs-edu", "https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu/resolve/main/data/rus_Cyrl/train/000_00000.parquet", "text", None),
    ("hin_Deva", "HuggingFaceFW/finepdfs-edu", "https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu/resolve/main/data/hin_Deva/train/000_00000.parquet", "text", None),
    ("spa_Latn", "HuggingFaceFW/finepdfs-edu", "https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu/resolve/main/data/spa_Latn/train/000_00000.parquet", "text", None),
    ("tl_wiki", "HuggingFaceFW/finewiki", "https://huggingface.co/datasets/HuggingFaceFW/finewiki/resolve/main/data/tlwiki/000_00000.parquet", "text", "title"),
]


def stream_spec(spec: dict[str, Any], out_dir: str, target_mib: float, start_shard: int = 0) -> dict[str, Any]:
    out_path = os.path.join(out_dir, spec["out_filename"])
    target_bytes = int(target_mib * 1024 * 1024)
    text_col = spec.get("text_col", "text")
    min_score_col = spec.get("min_score_col")
    min_score_val = spec.get("min_score_val")
    title_col = spec.get("title_col")
    cols = [text_col]
    if min_score_col and min_score_col not in cols:
        cols.append(min_score_col)
    if title_col and title_col not in cols:
        cols.append(title_col)

    written = 0
    docs = 0
    skipped = 0
    t0 = time.time()
    print(f"[{spec['name']}] target {target_mib:.1f} MiB ...", flush=True)

    with open(out_path, "wb") as f:
        for shard_idx in range(start_shard, spec["max_shards"]):
            if written >= target_bytes:
                break
            url = spec["url_template"].format(idx=shard_idx)
            try:
                pf = pq.ParquetFile(HTTPRangeFile(url))
            except Exception as exc:
                print(f"  [warn] shard {shard_idx} unavailable ({exc}); stopping shard loop.", flush=True)
                break
            for rg_idx in range(pf.num_row_groups):
                table = pf.read_row_group(rg_idx, columns=cols)
                texts = table[text_col].to_pylist()
                scores = table[min_score_col].to_pylist() if min_score_col else None
                titles = table[title_col].to_pylist() if title_col else None
                for i, txt in enumerate(texts):
                    if not txt:
                        continue
                    if scores is not None and min_score_val is not None:
                        sc = scores[i]
                        if sc is None or sc < min_score_val:
                            skipped += 1
                            continue
                    txt_s = txt.strip()
                    if len(txt_s) < 80:
                        skipped += 1
                        continue
                    chunk = f"# {titles[i].strip()}\n\n{txt_s}\n\n" if (titles is not None and titles[i]) else (txt_s + "\n\n")
                    b = chunk.encode("utf-8", errors="ignore")
                    f.write(b)
                    written += len(b)
                    docs += 1
                    if written >= target_bytes:
                        break
                if written >= target_bytes:
                    break

    mib = written / (1024 * 1024)
    print(f"[{spec['name']}] DONE {mib:.2f} MiB | {docs:,} docs (skipped {skipped:,}) in {time.time() - t0:.1f}s", flush=True)
    return {
        "file": spec["out_filename"],
        "name": spec["name"],
        "hf_repo": spec["repo"],
        "config": spec["config"],
        "license": spec["license"],
        "bytes": written,
        "mib": round(mib, 2),
        "docs": docs,
    }


def stream_multilingual(out_dir: str, target_mib: float) -> dict[str, Any]:
    out_path = os.path.join(out_dir, "08_multilingual_utf8_edu.txt")
    per_lang_bytes = int((target_mib / len(MULTILINGUAL_LANGS)) * 1024 * 1024)
    total_bytes = 0
    total_docs = 0
    t0 = time.time()
    print(f"[Multilingual 8-Script UTF-8] target {target_mib:.1f} MiB ...", flush=True)
    with open(out_path, "wb") as f:
        for tag, _repo, url, tcol, title_col in MULTILINGUAL_LANGS:
            try:
                pf = pq.ParquetFile(HTTPRangeFile(url))
            except Exception as exc:
                print(f"  [warn] {tag} unavailable ({exc}); skipping.", flush=True)
                continue
            cols = [tcol] + ([title_col] if title_col else [])
            w = 0
            d = 0
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=cols)
                texts = tbl[tcol].to_pylist()
                titles = tbl[title_col].to_pylist() if title_col else None
                for i, txt in enumerate(texts):
                    if not txt:
                        continue
                    s = txt.strip()
                    if len(s) < 80:
                        continue
                    chunk = f"# {titles[i].strip()}\n\n{s}\n\n" if (titles and titles[i]) else (s + "\n\n")
                    b = chunk.encode("utf-8", errors="ignore")
                    f.write(b)
                    w += len(b)
                    d += 1
                    if w >= per_lang_bytes:
                        break
                if w >= per_lang_bytes:
                    break
            total_bytes += w
            total_docs += d
    mib = total_bytes / (1024 * 1024)
    print(f"[Multilingual 8-Script UTF-8] DONE {mib:.2f} MiB | {total_docs:,} docs in {time.time() - t0:.1f}s", flush=True)
    return {
        "file": "08_multilingual_utf8_edu.txt",
        "name": "Multilingual 8-Script UTF-8 Edu",
        "hf_repo": "HuggingFaceFW/finepdfs-edu + HuggingFaceFW/finewiki",
        "config": "jpn/cmn/kor/arb/rus/hin/spa/tl",
        "license": "ODC-By / CC-BY-SA-4.0",
        "bytes": total_bytes,
        "mib": round(mib, 2),
        "docs": total_docs,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stream multi-domain SOTA Hugging Face corpus for HyperPixel-v3.")
    p.add_argument("--out-dir", default="./data/sota_corpus", help="Output directory for UTF-8 .txt shards")
    p.add_argument("--total-mb", type=float, default=200.0, help="Total target corpus size in MiB")
    p.add_argument(
        "--cooldown-mix",
        action="store_true",
        help="Use WSD final-15%% cooldown curriculum (heavy math, code, fact-seeking, PDFs; zero multilingual)",
    )
    p.add_argument("--start-shard", type=int, default=0, help="Starting parquet shard index (use >0 for disjoint cooldown data)")
    p.add_argument("--domains", nargs="+", default=None, help="Optional subset of domain ids to stream")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    weight_key = "cooldown_weight" if args.cooldown_mix else "weight"
    multilingual_weight = 0.0 if args.cooldown_mix else 0.10

    active = [s for s in BASE_SPECS if s[weight_key] > 0 and (not args.domains or s["id"] in args.domains)]
    include_multi = (multilingual_weight > 0) and (not args.domains or "multilingual" in args.domains)
    w_sum = sum(s[weight_key] for s in active) + (multilingual_weight if include_multi else 0.0)
    if w_sum <= 0:
        print("No active domains selected.", file=sys.stderr)
        return 1

    results: list[dict[str, Any]] = []
    for spec in active:
        target_mib = args.total_mb * (spec[weight_key] / w_sum)
        results.append(stream_spec(spec, args.out_dir, target_mib, start_shard=args.start_shard))
    if include_multi:
        results.append(stream_multilingual(args.out_dir, args.total_mb * (multilingual_weight / w_sum)))

    manifest = {
        "mode": "wsd_cooldown" if args.cooldown_mix else "pretrain_8domain",
        "total_mib": round(sum(r.get("mib", 0.0) for r in results), 2),
        "total_docs": sum(r.get("docs", 0) for r in results),
        "shards": results,
    }
    manifest_path = os.path.join(args.out_dir, "MANIFEST.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[stream_sota_corpus] Wrote {manifest['total_mib']:.2f} MiB ({manifest['total_docs']:,} docs) -> {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
