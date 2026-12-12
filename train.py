#!/usr/bin/env python
"""Engram-PHOTON Pixel — consumer-GPU training CLI (100% pure PyTorch).

Trains a tokenizer-free RGB byte LM directly on raw UTF-8/text files with the
verified Engram-PHOTON stack:

    preset_config() -> HybridMuonAdamW (Muon-NS3 + AdamW) -> chunked cross-entropy
    -> gradient checkpointing -> Any-GPU runtime (CUDA / ROCm / DirectML / MPS / XPU / CPU)

No Hugging Face Trainer, no Triton, no CUDA-only kernels: every step runs on an
8 GB consumer card (RX 590 GME, GTX 1060, RTX 3050, Arc A750, Apple M-series...).

Examples
--------
    # 3-level L/72, ~4k-byte context, gradient-accumulated to a 16k-byte step
    python train.py --data corpus/*.txt --preset l72 --hidden-size 512 --layers 8 \
        --heads 8 --ctx 4032 --batch-size 2 --grad-accum 8 --steps 20000

    # Crash-safe resume (restores weights + optimizer + step, keeps history)
    python train.py --data corpus/*.txt --resume runs/l72/last

    # Small smoke run on CPU (any machine)
    python train.py --data README.md --preset l36 --hidden-size 96 --layers 4 \
        --heads 4 --ctx 144 --steps 5 --batch-size 2 --grad-accum 1
"""

import argparse
from contextlib import nullcontext
import glob
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from pixel import (
    HybridMuonAdamW,
    ModelEMA,
    WSDScheduler,
    PixelConfig,
    PixelForCausalLM,
    detect_device,
    get_amp_config,
    preset_config,
    compute_chatml_assistant_mask,
    DrGRPOTrainer,
    load_rlvr_tasks,
)

LN2 = math.log(2.0)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Consumer-GPU trainer for Engram-PHOTON Pixel",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    d = p.add_argument_group("data")
    d.add_argument("--data", nargs="*", default=[],
                   help="text/code files or glob patterns (raw bytes, no tokenizer)")
    d.add_argument("--mm-manifest", default="",
                   help="JSONL manifest of {image, text} pairs for multimodal text+image training")
    d.add_argument("--image-size", type=int, default=0,
                   help="override square image resolution for --mm-manifest (0 = config.vision_image_size)")
    d.add_argument("--ctx", type=int, default=4096,
                   help="context length in BYTES per sample (rounded down to the preset granularity)")
    d.add_argument("--val-frac", type=float, default=0.02,
                   help="fraction of the corpus held out for validation")
    d.add_argument("--ext", nargs="+", default=None,
                   help="only load these file extensions, e.g. --ext .py .pyi .md "
                        "(strongly recommended when --data is a directory)")
    d.add_argument("--batch-size", type=int, default=2, help="micro-batch size")

    m = p.add_argument_group("model")
    m.add_argument("--preset", default="l72",
                   choices=['l72', 'l48', 'l36', 'l18', 'l72_loop', 'l36_loop', '50m_loop', '50m_l18', '50m_l18_mm', '50m_mm_254k', '50m_l12', '50m_moe_254k', '100m_loop', '300m_loop', '300m_moe_254k', '300m_v4_moe_254k', '2b_a0.6b_mm_254k', '3b_loop'],
                   help="verified KV-cache / HyperPixel-Loop / HyperPixel-v4 preset")
    m.add_argument("--hidden-size", type=int, default=384)
    m.add_argument("--layers", type=int, default=6)
    m.add_argument("--heads", type=int, default=6)
    m.add_argument("--intermediate-size", type=int, default=0, help="0 = 4 * hidden_size")
    m.add_argument("--engram-gate", action="store_true",
                   help="enable the zero-matmul DeepSeek Engram FastContextGate")
    m.add_argument("--skip-ngram", action="store_true",
                   help="enable dilated skip-gram Engram table")
    m.add_argument("--ngram-table-size", type=int, default=0,
                   help="Engram hash table rows per order (0 = config default 512; 4096-8192 gives -0.21 to -0.27 BPB at 0 extra FLOPs)")
    m.add_argument("--coarse-loops", type=int, default=0,
                   help="Elastic Latent Recurrence (ELR) coarse loop count (0 = preset default; 2-4 for looped thinking)")
    m.add_argument("--loop-rectified", action="store_true",
                   help="enable Rectified Looped Transformer (RLT) interpolation in coarse loops")
    m.add_argument("--mixed-loops", action="store_true",
                   help="ELR mixed-depth training: sample loop count k in [1..coarse_loops] per micro-batch")
    m.add_argument("--ngpt-coarse", action="store_true",
                   help="enable NVIDIA Dory/nGPT hyperspherical normalization in looped coarse trunk")
    m.add_argument("--dms-kv", action="store_true",
                   help="enable NVIDIA DMS learned delayed KV eviction gates")
    m.add_argument("--swa-window", type=int, default=0,
                   help="3:1 Sliding-Window Attention coarse window size (0 = preset default)")
    m.add_argument("--mtp-horizon", type=int, default=0,
                   help="Multi-Token/Byte Prediction directional lookahead horizon (0 = preset default)")
    m.add_argument("--coarse-mhc", action="store_true",
                   help="enable DeepSeek Sinkhorn mHC across coarse layers (recommended for L>=12)")
    m.add_argument("--coarse-attn-res", action="store_true",
                   help="enable Kimi LR-AttnRes across coarse layers (recommended for L>=12)")
    m.add_argument("--no-last-loop-kv", action="store_true",
                   help="use per-loop KV cache instead of flat 1x last-loop KV caching")
    m.add_argument("--adaptive-halt", action="store_true",
                   help="enable ACT per-chunk adaptive halting controller on coarse loops")
    m.add_argument("--adaptive-pool", action="store_true",
                   help="enable phase-invariant salience-weighted pooling in macro/chunk downsamplers")

    o = p.add_argument_group("optimization")
    o.add_argument("--steps", type=int, default=2000, help="optimizer steps")
    o.add_argument("--grad-accum", type=int, default=8, help="micro-batches per optimizer step")
    o.add_argument("--lr-muon", type=float, default=0.04)
    o.add_argument("--lr-adam", type=float, default=3e-3)
    o.add_argument("--weight-decay", type=float, default=0.01)
    o.add_argument("--cautious-wd", action="store_true", help="Use ICLR 2026 Cautious Weight Decay (arXiv:2510.12402)")
    o.add_argument("--ns-steps", type=int, default=2, help="Polar Express orthogonalization steps (enforced on --resume too)")
    o.add_argument("--z-loss", type=float, default=0.0, help="logsumexp^2 auxiliary loss coefficient (e.g. 1e-4)")
    o.add_argument("--muon-clip", type=float, default=0.0, help="Kimi-style QK spectral clip threshold (0 disables)")
    o.add_argument("--rlp-weight", type=float, default=0.0,
                   help="NVIDIA RLP (ICLR 2026) info-gain directional pretraining weight (requires coarse_loops >= 2)")
    o.add_argument("--lr-schedule", default="cosine", choices=["cosine", "wsd"], help="LR schedule: cosine or WSD river-valley (arXiv:2601.09000)")
    o.add_argument("--cooldown-frac", type=float, default=0.15, help="WSD 1-sqrt cooldown tail fraction (saves pre_cooldown/ checkpoint)")
    o.add_argument("--ema-decay", type=float, default=0.0, help="Post-cooldown ModelEMA decay (e.g. 0.995; 0 disables)")
    o.add_argument("--grad-clip", type=float, default=1.0, help="0 disables clipping")
    o.add_argument("--warmup-frac", type=float, default=0.03, help="fraction of steps for LR warmup")
    o.add_argument("--min-lr-frac", type=float, default=0.05, help="cosine floor as a fraction of peak LR")
    o.add_argument("--switch-at", type=float, default=0.0,
                   help="Muon -> AdamW river-valley switch at this fraction of steps (0 disables)")
    o.add_argument("--freeze-backbone", action="store_true",
                   help="freeze text/coarse backbone and train only vision_encoder + vision_connector + image_flow_head (Stage-1 alignment)")
    o.add_argument("--image-gen-weight", type=float, default=0.0,
                   help="joint flow-matching image generation loss weight when --mm-manifest is active")
    o.add_argument("--chunked-loss-bytes", type=int, default=1024,
                   help="pure-PyTorch chunked CE chunk size in bytes (0 = full logits)")
    o.add_argument("--sft-mask-assistant", action="store_true",
                   help="mask SFT cross-entropy loss to <|im_start|>assistant...<|im_end|> spans only")
    o.add_argument("--rlvr-manifest", default="",
                   help="JSONL manifest of {prompt, expected_tool, expected_args} for Dr. GRPO RLVR post-training")
    o.add_argument("--rlvr-group-size", type=int, default=4, help="rollouts G per prompt in Dr. GRPO")
    o.add_argument("--rlvr-max-pixels", type=int, default=48, help="max new RGB pixels (x3 bytes) per RLVR rollout")
    o.add_argument("--rlvr-kl-beta", type=float, default=0.02, help="entropy/KL regularization coefficient in Dr. GRPO")
    o.add_argument("--rlvr-constrain-tool", action="store_true", help="enforce byte-level JSON FSM inside <tool_call> during RLVR rollouts")

    r = p.add_argument_group("runtime")
    r.add_argument("--device", default="auto",
                   help="auto | cpu | cuda | cuda:1 | mps | xpu | directml")
    r.add_argument("--dtype", default="auto", choices=["auto", "fp32", "bf16", "fp16"])
    r.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = leave default)")
    r.add_argument("--no-grad-checkpoint", action="store_true",
                   help="disable activation checkpointing (more VRAM, faster steps)")
    r.add_argument("--compile", action="store_true",
                   help="enable torch.compile() on CUDA/ROCm for fused kernel speedup")
    r.add_argument("--seed", type=int, default=1337)

    c = p.add_argument_group("checkpointing & logging")
    c.add_argument("--output-dir", default="./runs/photon")
    c.add_argument("--resume", default="", help="checkpoint directory to resume from")
    c.add_argument("--init-from", default="", help="checkpoint directory to initialize weights+config from (fresh optimizer/step=0 for post-training)")
    c.add_argument("--save-every", type=int, default=500)
    c.add_argument("--log-every", type=int, default=10)
    c.add_argument("--eval-every", type=int, default=250, help="0 disables validation")
    c.add_argument("--eval-batches", type=int, default=8)
    return p.parse_args(argv)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def resolve_paths(patterns, exts=None):
    """Expand files/globs/directories, optionally keeping only given extensions.

    Filtering matters for real corpora: pointing --data at a stdlib tree without
    --ext .py silently ingests .pyc / .pyd / .dll / .whl binaries.
    """
    exts = {e.lower() if e.startswith(".") else "." + e.lower() for e in exts} if exts else None
    paths = []
    for pat in patterns:
        if os.path.isdir(pat):
            hits = sorted(glob.glob(os.path.join(pat, "**", "*"), recursive=True))
            hits = [h for h in hits if os.path.isfile(h)]
        else:
            hits = sorted(glob.glob(pat)) or ([pat] if os.path.isfile(pat) else [])
        if exts is not None:
            hits = [h for h in hits if os.path.splitext(h)[1].lower() in exts]
        if not hits:
            raise SystemExit(f"train.py: no files match {pat!r}" + (f" with --ext {sorted(exts)}" if exts else ""))
        paths.extend(hits)
    return paths


def load_corpus(patterns, exts=None):
    blobs = []
    for path in resolve_paths(patterns, exts):
        with open(path, "rb") as f:
            blob = f.read().replace(b"\x00", b"")  # strip NULs: prevents greedy 0x00 loops, negligible for text corpora
        if blob:
            blobs.append(blob)
    if not blobs:
        raise SystemExit("train.py: corpus is empty")
    return np.frombuffer(b"".join(blobs), dtype=np.uint8).copy()


class ByteCorpus:
    """Random-crop sampler over a raw byte stream packed as [B, T, 3] RGB pixels."""

    def __init__(self, raw, ctx_bytes, val_frac, seed):
        assert ctx_bytes % 3 == 0
        self.ctx = int(ctx_bytes)
        if isinstance(raw, (bytes, bytearray, memoryview)):
            raw = np.frombuffer(bytes(raw), dtype=np.uint8).copy()
        data = torch.from_numpy(raw)
        n = data.numel()
        if n < self.ctx + 2:
            raise SystemExit(f"train.py: corpus has {n} bytes, need >= {self.ctx + 2}")
        split = int(n * (1.0 - val_frac))
        split = max(self.ctx, min(split, n - self.ctx))
        self.train = data[:split]
        self.val = data[split:]
        if self.val.numel() < self.ctx:
            self.val = self.train
        self.gen = torch.Generator().manual_seed(seed)

    def _crop(self, buf, starts):
        ctx = self.ctx
        x = torch.stack([buf[int(s): int(s) + ctx] for s in starts])
        return x.view(x.size(0), ctx // 3, 3).float()

    def sample(self, batch):
        hi = self.train.numel() - self.ctx
        starts = torch.randint(0, hi + 1, (batch,), generator=self.gen)
        return self._crop(self.train, starts)

    def val_batches(self, batch, n_batches):
        hi = self.val.numel() - self.ctx
        grid = torch.linspace(0, hi, n_batches * batch).long()
        return [self._crop(self.val, grid[i * batch:(i + 1) * batch]) for i in range(n_batches)]


class MultimodalCorpus:
    """Paired (image, text) sampler from JSONL manifest {image, text} -> ([B, T, 3], [B, 3, H, W])."""

    def __init__(self, manifest_path, ctx_bytes, image_size, val_frac, seed):
        assert ctx_bytes % 3 == 0
        self.ctx = int(ctx_bytes)
        self.image_size = int(image_size)
        rows = []
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                imgs = rec.get("images") or ([rec["image"]] if rec.get("image") else [])
                imgs = [p for p in imgs if isinstance(p, str) and os.path.isfile(p)]
                if imgs and rec.get("text"):
                    rows.append((imgs, rec["text"]))
        if len(rows) < 2:
            raise SystemExit(f"train.py: --mm-manifest {manifest_path!r} needs >= 2 valid rows")
        n_val = max(1, int(len(rows) * val_frac))
        self.train_rows = rows[:-n_val] if len(rows) > n_val else rows
        self.val_rows = rows[-n_val:]
        self.gen = torch.Generator().manual_seed(seed)

    def _load_pair(self, img_paths, text):
        from PIL import Image
        if isinstance(img_paths, str):
            img_paths = [img_paths]
        views = []
        for img_path in img_paths:
            with Image.open(img_path) as im:
                im = im.convert("RGB").resize((self.image_size, self.image_size), Image.BICUBIC)
                arr = np.asarray(im, dtype=np.uint8).copy()
            views.append(torch.from_numpy(arr).permute(2, 0, 1).float())
        img_t = views[0] if len(views) == 1 else torch.stack(views, dim=0)  # [3,H,W] or [V,3,H,W]
        raw = text.encode("utf-8", errors="ignore").replace(b"\x00", b"")
        if len(raw) >= self.ctx:
            b = raw[:self.ctx]
        else:
            b = (raw + b"\n" * (self.ctx - len(raw)))[:self.ctx]
        pix = torch.from_numpy(np.frombuffer(b, dtype=np.uint8).copy()).view(self.ctx // 3, 3).float()
        return pix, img_t

    @staticmethod
    def _collate_imgs(imgs):
        max_v = max(1 if im.ndim == 3 else im.size(0) for im in imgs)
        if max_v == 1:
            return torch.stack([im if im.ndim == 3 else im[0] for im in imgs])
        padded = []
        for im in imgs:
            v_im = im.unsqueeze(0) if im.ndim == 3 else im
            if v_im.size(0) < max_v:
                pad = v_im[-1:].expand(max_v - v_im.size(0), -1, -1, -1)
                v_im = torch.cat([v_im, pad], dim=0)
            padded.append(v_im)
        return torch.stack(padded)  # [B, max_V, 3, H, W]

    def sample(self, batch):
        idx = torch.randint(0, len(self.train_rows), (batch,), generator=self.gen).tolist()
        pairs = [self._load_pair(*self.train_rows[i]) for i in idx]
        return torch.stack([p[0] for p in pairs]), self._collate_imgs([p[1] for p in pairs])

    def val_batches(self, batch, n_batches):
        out = []
        n = len(self.val_rows)
        for bi in range(n_batches):
            pairs = [self._load_pair(*self.val_rows[(bi * batch + j) % n]) for j in range(batch)]
            out.append((torch.stack([p[0] for p in pairs]), self._collate_imgs([p[1] for p in pairs])))
        return out


# --------------------------------------------------------------------------- #
# Model / optimizer / schedule helpers
# --------------------------------------------------------------------------- #
def amp_context(device, backend, args_dtype, default_ctx, default_dtype):
    """Resolve the autocast context, honouring --dtype on backends that support it."""
    if args_dtype == "auto":
        return default_ctx, default_dtype

    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args_dtype]
    if dtype is torch.float32 or backend == "directml":
        from contextlib import nullcontext
        return nullcontext, torch.float32

    amp_device = "cuda" if backend in ("cuda", "rocm") else str(getattr(device, "type", backend))
    try:
        return (lambda: torch.amp.autocast(amp_device, dtype=dtype)), dtype
    except Exception:
        return default_ctx, default_dtype


def preset_granularity(cfg):
    """Smallest byte count that fills Levels 1-3 exactly (no dropped tail slots)."""
    c2 = cfg.coarse_chunk if cfg.coarse_chunk >= 2 else 1
    c3 = cfg.level3_chunk if (cfg.coarse_chunk >= 2 and cfg.level3_chunk >= 2) else 1
    return 3 * cfg.macro_patch * c2 * c3


def build_config(args):
    is_sized_preset = args.preset.lower() in ('50m_loop', '50m_l18', '50m_l18_mm', '50m_mm_254k', '50m_l12', '50m_moe_254k', '100m_loop', '300m_loop', '300m_moe_254k', '300m_v4_moe_254k', '2b_a0.6b_mm_254k', '3b_loop')
    overrides = {}
    if not is_sized_preset or args.hidden_size != 384:
        overrides["hidden_size"] = args.hidden_size
        overrides["intermediate_size"] = args.intermediate_size or 4 * args.hidden_size
    elif args.intermediate_size:
        overrides["intermediate_size"] = args.intermediate_size
    if not is_sized_preset or args.layers != 6:
        overrides["num_hidden_layers"] = args.layers
    if not is_sized_preset or args.heads != 6:
        overrides["num_attention_heads"] = args.heads
    if args.engram_gate:
        overrides["engram_gate"] = True
    if getattr(args, "skip_ngram", False):
        overrides["skip_ngram"] = True
    if getattr(args, "ngram_table_size", 0) > 0:
        overrides["ngram_table_size"] = args.ngram_table_size
    if getattr(args, "coarse_loops", 0) > 0:
        overrides["coarse_loops"] = args.coarse_loops
    if getattr(args, "loop_rectified", False):
        overrides["loop_rectified"] = True
    if getattr(args, "ngpt_coarse", False):
        overrides["ngpt_coarse"] = True
    if getattr(args, "dms_kv", False):
        overrides["dms_kv"] = True
    if getattr(args, "swa_window", 0) > 0:
        overrides["coarse_swa_window"] = args.swa_window
    if getattr(args, "mtp_horizon", 0) > 0:
        overrides["mtp_horizon"] = args.mtp_horizon
    if getattr(args, "coarse_mhc", False):
        overrides["coarse_mhc"] = True
    if getattr(args, "coarse_attn_res", False):
        overrides["coarse_attn_res"] = True
    if getattr(args, "no_last_loop_kv", False):
        overrides["last_loop_kv"] = False
    if getattr(args, "adaptive_halt", False):
        overrides["coarse_adaptive_halt"] = True
    if getattr(args, "adaptive_pool", False):
        overrides["adaptive_pool"] = True
    cfg = preset_config(args.preset, **overrides)
    gran = preset_granularity(cfg)
    ctx = (args.ctx // gran) * gran
    if ctx != args.ctx:
        print(f"[train] ctx {args.ctx} -> {ctx} bytes (preset {args.preset} granularity {gran})")
    if ctx < 2 * gran:
        raise SystemExit(f"train.py: --ctx must be >= {2 * gran} bytes for preset {args.preset}")
    cfg.max_position_embeddings = max(int(getattr(cfg, 'max_position_embeddings', 0)), ctx // 3)
    return cfg, ctx


def lr_scale(step, total, warmup_frac, min_frac, resume_step=0, resume_warmup=0):
    warmup = max(1, int(total * warmup_frac))
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    target = min_frac + (1.0 - min_frac) * cosine
    if resume_warmup > 0 and resume_step <= step < resume_step + resume_warmup:
        alpha = (step - resume_step + 1) / resume_warmup
        return min_frac + (target - min_frac) * alpha
    return target


def vram_mb(backend):
    """Peak VRAM (CUDA/XPU) in MB. DirectML reports per-tile lists, not bytes, so it is n/a."""
    try:
        if backend in ("cuda", "rocm"):
            return torch.cuda.max_memory_allocated() / 2 ** 20
        if backend == "xpu" and hasattr(torch, "xpu"):
            return torch.xpu.max_memory_allocated() / 2 ** 20
    except Exception:
        pass
    return None


def reset_peak_vram(backend):
    try:
        if backend in ("cuda", "rocm"):
            torch.cuda.reset_peak_memory_stats()
        elif backend == "xpu" and hasattr(torch, "xpu"):
            torch.xpu.reset_peak_memory_stats()
    except Exception:
        pass


def param_report(model, opt):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    muon = sum(p.numel() for p in opt.muon_params)
    adam = sum(p.numel() for p in opt.adam_params)
    return total, trainable, muon, adam


# --------------------------------------------------------------------------- #
# Checkpointing
# --------------------------------------------------------------------------- #
def _cpu_state(obj):
    """Recursively move tensors in an optimizer/model state dict to CPU.

    DirectML (privateuse1) tensors are opaque: neither safetensors nor torch.save
    can read their storage, so checkpoints are always written from CPU copies.
    """
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu")
    if isinstance(obj, dict):
        return {k: _cpu_state(v) for k, v in obj.items()}
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        return type(obj)(*(_cpu_state(v) for v in obj))
    if isinstance(obj, (list, tuple)):
        return type(obj)(_cpu_state(v) for v in obj)
    return obj


def _cpu_state_dict(model):
    """Copy model.state_dict() to CPU without moving live Parameter objects.

    Calling model.to("cpu") / model.to(device) on DirectML (and other
    non-CPU backends) can replace Parameter instances inside module._parameters,
    orphaning the optimizer's param_groups references and freezing training
    after the first checkpoint save. Passing a detached CPU state_dict to
    save_pretrained avoids touching live Parameters while preserving tied
    tensor aliasing.
    """
    cache = {}
    out = {}
    for k, v in model.state_dict().items():
        vid = id(v)
        if vid not in cache:
            cache[vid] = v.detach().to("cpu")
        out[k] = cache[vid]
    return out


def save_checkpoint(model, opt, cfg, args, step, best, path):
    os.makedirs(path, exist_ok=True)
    model.save_pretrained(path, state_dict=_cpu_state_dict(model))
    torch.save(
        {
            "step": step,
            "best_val": best,
            "optimizer": _cpu_state(opt.state_dict()),
            "model_config": cfg.to_dict(),
            "args": vars(args),
        },
        os.path.join(path, "train_state.pt"),
    )


def read_checkpoint(path):
    state_path = os.path.join(path, "train_state.pt")
    if not os.path.isfile(state_path):
        raise SystemExit(f"train.py: no train_state.pt in {path!r}")
    return torch.load(state_path, map_location="cpu", weights_only=False)


# --------------------------------------------------------------------------- #
# Train / eval (+ torchrun DDP helper)
# --------------------------------------------------------------------------- #
class _DDPForwardWrapper(nn.Module):
    """Routes both standard forward and compute_rlp_loss through DDP.forward()
    so gradient all-reduce and no_sync() work identically across all loss modes."""

    def __init__(self, module: PixelForCausalLM):
        super().__init__()
        self.module = module

    def forward(
        self,
        pixel_values,
        labels,
        *,
        chunked_loss_bytes: int,
        z_loss: float,
        num_loops=None,
        rlp_weight: float = 0.0,
        images=None,
        image_gen_weight: float = 0.0,
        sft_mask_assistant: bool = False,
    ):
        cfg = self.module.config
        loss_mask = compute_chatml_assistant_mask(pixel_values) if sft_mask_assistant else None
        if rlp_weight > 0.0 and (num_loops or getattr(cfg, "coarse_loops", 1)) > 1:
            return self.module.compute_rlp_loss(
                pixel_values=pixel_values,
                labels=labels,
                num_loops=num_loops,
                chunked_loss_bytes=chunked_loss_bytes,
                z_loss=z_loss,
                rlp_weight=rlp_weight,
                images=images,
                loss_mask=loss_mask,
            )
        loss = self.module(
            pixel_values=pixel_values,
            labels=labels,
            chunked_loss_bytes=chunked_loss_bytes,
            z_loss=z_loss,
            num_loops=num_loops,
            images=images,
            loss_mask=loss_mask,
        ).loss
        if images is not None and image_gen_weight > 0.0 and getattr(self.module, "image_gen_enabled", False):
            loss = loss + float(image_gen_weight) * self.module.compute_image_flow_loss(pixel_values, images, num_loops=num_loops)
        return loss

@torch.no_grad()
def evaluate(model, corpus, args, device, amp_ctx):
    model.eval()
    batches = corpus.val_batches(args.batch_size, args.eval_batches)
    total, n = 0.0, 0
    for item in batches:
        if isinstance(item, tuple):
            x, imgs = item[0].to(device, non_blocking=True), item[1].to(device, non_blocking=True)
        else:
            x, imgs = item.to(device, non_blocking=True), None
        with amp_ctx():
            loss = model(pixel_values=x, labels=x, chunked_loss_bytes=args.chunked_loss_bytes, images=imgs).loss
        total += float(loss.detach())
        n += 1
    model.train()
    return total / max(1, n)


def main(argv=None):
    args = parse_args(argv)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    ddp = world_size > 1
    is_master = (rank == 0)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    device, backend = detect_device(None if args.device == "auto" else args.device)
    if ddp:
        dist_backend = "nccl" if backend in ("cuda", "rocm") else "gloo"
        if backend in ("cuda", "rocm"):
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        dist.init_process_group(backend=dist_backend)

    try:
        _run_train(args, device, backend, ddp=ddp, world_size=world_size,
                   rank=rank, local_rank=local_rank, is_master=is_master)
    finally:
        if ddp and dist.is_initialized():
            dist.destroy_process_group()


def _run_train(args, device, backend, *, ddp, world_size, rank, local_rank, is_master):
    base_ctx, base_scaler, base_dtype = get_amp_config(device, backend)
    amp_ctx, amp_dtype = amp_context(device, backend, args.dtype, base_ctx, base_dtype)
    if amp_dtype is torch.float16 and backend in ("cuda", "rocm"):
        scaler = base_scaler if base_scaler is not None else torch.amp.GradScaler("cuda")
    else:
        scaler = None

    resume_state = None
    if args.resume:
        if args.init_from:
            raise ValueError("Cannot pass both --resume and --init-from")
        resume_state = read_checkpoint(args.resume)
        cfg = PixelConfig.from_dict(resume_state["model_config"])
        gran = preset_granularity(cfg)
        saved_ctx = int(resume_state.get("args", {}).get("ctx", 0) or 0)
        raw_ctx = args.ctx if args.ctx != 4096 else (saved_ctx or min(cfg.max_position_embeddings * 3, 4096))
        args.ctx = max(2 * gran, (min(raw_ctx, cfg.max_position_embeddings * 3) // gran) * gran)
        model = PixelForCausalLM.from_pretrained(args.resume)
        if is_master:
            print(f"[train] resumed weights+config from {args.resume}")
    elif args.init_from:
        cfg = PixelConfig.from_pretrained(args.init_from)
        if (args.preset.lower() in ("50m_l18_mm", "50m_mm_254k") or bool(args.mm_manifest)) and not getattr(cfg, "vision_enabled", False):
            mm_cfg = preset_config("50m_mm_254k" if args.preset.lower() == "50m_mm_254k" else "50m_l18_mm")
            for k in ("vision_enabled", "vision_hidden_size", "vision_num_layers", "vision_num_heads",
                      "vision_intermediate_size", "vision_patch_size", "vision_pool_size", "vision_image_size",
                      "image_gen_enabled", "image_gen_size", "image_gen_patch_size", "image_gen_dim",
                      "image_gen_layers", "image_gen_heads"):
                setattr(cfg, k, getattr(mm_cfg, k))
            if args.image_size > 0:
                cfg.vision_image_size = int(args.image_size)
        gran = preset_granularity(cfg)
        raw_ctx = args.ctx if args.ctx != 4096 else min(cfg.max_position_embeddings * 3, 4096)
        args.ctx = max(2 * gran, (min(raw_ctx, cfg.max_position_embeddings * 3) // gran) * gran)
        model = PixelForCausalLM(cfg)
        sf_path = os.path.join(args.init_from, "model.safetensors")
        if os.path.isfile(sf_path):
            from safetensors.torch import load_file
            sd = load_file(sf_path)
        else:
            sd = torch.load(os.path.join(args.init_from, "pytorch_model.bin"), map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if is_master:
            print(f"[train] initialized from {args.init_from} (missing={len(missing)}, unexpected={len(unexpected)})")
    else:
        cfg, args.ctx = build_config(args)
        model = PixelForCausalLM(cfg)

    if args.freeze_backbone:
        for name, p in model.named_parameters():
            if not (name.startswith("vision_encoder.") or name.startswith("vision_connector.") or name.startswith("image_flow_head.")):
                p.requires_grad_(False)
        if is_master:
            n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"[train] --freeze-backbone active: {n_tr:,} trainable vision/connector params")

    # Distinct per-rank sampling seeds so DDP workers see different training slices
    rlvr_tasks = None
    if getattr(args, "rlvr_manifest", ""):
        rlvr_tasks = load_rlvr_tasks(args.rlvr_manifest)
        corpus = None
    elif args.mm_manifest:
        img_sz = args.image_size or int(getattr(cfg, "vision_image_size", 224))
        corpus = MultimodalCorpus(args.mm_manifest, args.ctx, img_sz, args.val_frac, args.seed + rank * 1009)
    elif args.data:
        corpus = ByteCorpus(load_corpus(args.data, args.ext), args.ctx, args.val_frac, args.seed + rank * 1009)
    else:
        raise SystemExit("train.py: provide --data, --mm-manifest, or --rlvr-manifest")
    model.to(device)

    if not args.no_grad_checkpoint:
        model.gradient_checkpointing_enable()
        if not model.gradient_checkpointing:  # guard against transformers API drift
            model.gradient_checkpointing = True
    model.train()

    raw_model = model
    wrapped_model = _DDPForwardWrapper(raw_model)
    if getattr(args, "compile", False) and hasattr(torch, "compile") and backend in ("cuda", "rocm"):
        try:
            wrapped_model = torch.compile(wrapped_model)
            if is_master:
                print("[train] enabled torch.compile()")
        except Exception as exc:
            if is_master:
                print(f"[train] torch.compile() unavailable ({exc}); continuing eager")
    if ddp:
        ddp_kwargs = {"find_unused_parameters": True, "gradient_as_bucket_view": True}
        if backend in ("cuda", "rocm"):
            ddp_kwargs["device_ids"] = [local_rank]
            ddp_kwargs["output_device"] = local_rank
        train_model = DDP(wrapped_model, **ddp_kwargs)
    else:
        train_model = wrapped_model

    opt = HybridMuonAdamW(
        raw_model,
        muon_lr=args.lr_muon,
        adam_lr=args.lr_adam,
        ns_steps=args.ns_steps,
        weight_decay=args.weight_decay,
        cautious_wd=args.cautious_wd,
        muon_clip=args.muon_clip,
    )

    start_step, best_val = 0, float("inf")
    if resume_state is not None:
        opt.load_state_dict(resume_state["optimizer"])
        # Prevent legacy checkpoints from silently overriding Polar-2 ns_steps or cautious_wd
        opt.override_resume_hyperparams(
            ns_steps=args.ns_steps, polar_express=True, cautious_wd=args.cautious_wd, muon_clip=args.muon_clip
        )
        start_step = int(resume_state["step"])
        best_val = float(resume_state.get("best_val", float("inf")))

    total, trainable, muon_n, adam_n = param_report(raw_model, opt)
    switch_step = int(args.steps * args.switch_at) if 0 < args.switch_at < 1 else None
    level = 3 * cfg.macro_patch * max(1, cfg.coarse_chunk) * (
        cfg.level3_chunk if (cfg.coarse_chunk >= 2 and cfg.level3_chunk >= 2) else 1)

    if is_master:
        ddp_tag = f" ddp={world_size}x" if ddp else ""
        print(
            f"[train] backend={backend} device={device}{ddp_tag} dtype={str(amp_dtype).replace('torch.', '')} "
            f"preset={args.preset} L/{level} d={cfg.hidden_size} layers={cfg.num_hidden_layers} "
            f"ctx={args.ctx}B batch={args.batch_size}x{args.grad_accum}"
            f"{f'x{world_size}' if ddp else ''} steps={args.steps} resume_from={start_step}"
        )
        print(
            f"[train] params={total:,} trainable={trainable:,} | muon={muon_n:,} adam={adam_n:,} "
            f"| opt_state={opt.optimizer_state_bytes() / 2 ** 20:.2f} MB fp32"
        )
        os.makedirs(args.output_dir, exist_ok=True)
        json.dump(vars(args), open(os.path.join(args.output_dir, "run_config.json"), "w"), indent=2)
    log_path = os.path.join(args.output_dir, "metrics.jsonl")
    if ddp:
        dist.barrier()

    bytes_per_step = args.batch_size * args.grad_accum * args.ctx * world_size
    tokens_seen = start_step * bytes_per_step
    t0 = time.time()
    last_log = t0
    last_log_tokens = tokens_seen
    window_loss = 0.0
    window_steps = 0
    consec_nonfinite = 0
    peak_vram = 0.0
    reset_peak_vram(backend)

    wsd = (
        WSDScheduler(
            peak_lr=1.0,
            min_lr=args.min_lr_frac,
            total_steps=args.steps,
            warmup_steps=max(1, int(args.steps * args.warmup_frac)),
            cooldown_frac=args.cooldown_frac,
        )
        if args.lr_schedule == "wsd"
        else None
    )
    ema = None
    ema_start = wsd.cooldown_start if wsd is not None else int(args.steps * (1.0 - args.cooldown_frac))

    if rlvr_tasks is not None:
        rlvr_trainer = DrGRPOTrainer(
            raw_model,
            opt,
            group_size=args.rlvr_group_size,
            max_new_pixels=args.rlvr_max_pixels,
            kl_beta=args.rlvr_kl_beta,
            constrain_tool_call=args.rlvr_constrain_tool,
        )
        for step in range(start_step, args.steps):
            task = rlvr_tasks[step % len(rlvr_tasks)]
            stats = rlvr_trainer.step(task)
            if is_master and args.log_every and (step + 1) % args.log_every == 0:
                print(
                    f"[rlvr] step {step + 1:>6}/{args.steps} | reward {stats['mean_reward']:.3f} "
                    f"| loss {stats['loss']:.4f} | skipped={int(stats['skipped'])}"
                )
            if is_master and args.save_every and (step + 1) % args.save_every == 0:
                save_checkpoint(raw_model, opt, cfg, args, step + 1, best_val, os.path.join(args.output_dir, "last"))
        if is_master:
            save_checkpoint(raw_model, opt, cfg, args, args.steps, best_val, os.path.join(args.output_dir, "last"))
        return

    for step in range(start_step, args.steps):
        if wsd is not None:
            scale = wsd.get_lr_scale(step)
            if wsd.should_save_pre_cooldown(step) and step > start_step:
                if is_master:
                    save_checkpoint(raw_model, opt, cfg, args, step, best_val,
                                    os.path.join(args.output_dir, "pre_cooldown"))
                    print(f"[train] step {step}: saved shock-free pre_cooldown/ checkpoint")
                if ddp:
                    dist.barrier()
        else:
            resume_warmup = min(100, max(1, (args.steps - start_step) // 20)) if start_step > 0 else 0
            scale = lr_scale(step, args.steps, args.warmup_frac, args.min_lr_frac, resume_step=start_step, resume_warmup=resume_warmup)
        opt.set_lr_scale(scale)
        if switch_step is not None and step == switch_step:
            opt.switch_to_adamw()
            if is_master:
                print(f"[train] step {step}: switched all params to AdamW (river-valley refinement)")

        opt.zero_grad(set_to_none=True)
        step_loss, step_lr = 0.0, 0.0
        nonfinite = False
        for micro_i in range(args.grad_accum):
            batch_item = corpus.sample(args.batch_size)
            if isinstance(batch_item, tuple):
                x = batch_item[0].to(device, non_blocking=True)
                imgs = batch_item[1].to(device, non_blocking=True)
            else:
                x = batch_item.to(device, non_blocking=True)
                imgs = None
            k_cur = None
            if getattr(args, "mixed_loops", False) and getattr(cfg, "coarse_loops", 1) > 1:
                k_cur = 1 + ((step * args.grad_accum + micro_i) % cfg.coarse_loops)
            sync_ctx = train_model.no_sync() if (ddp and micro_i < args.grad_accum - 1) else nullcontext()
            with sync_ctx:
                with amp_ctx():
                    loss = train_model(
                        pixel_values=x,
                        labels=x,
                        chunked_loss_bytes=args.chunked_loss_bytes,
                        z_loss=args.z_loss,
                        num_loops=k_cur,
                        rlp_weight=getattr(args, "rlp_weight", 0.0),
                        images=imgs,
                        image_gen_weight=getattr(args, "image_gen_weight", 0.0),
                        sft_mask_assistant=getattr(args, "sft_mask_assistant", False),
                    ) / args.grad_accum
                micro_bad = not torch.isfinite(loss)
                if ddp:
                    nf_m = torch.tensor(1 if micro_bad else 0, device=device, dtype=torch.int32)
                    dist.all_reduce(nf_m, op=dist.ReduceOp.MAX)
                    micro_bad = bool(nf_m.item())
                if micro_bad:
                    nonfinite = True
                    break
                (scaler.scale(loss) if scaler is not None else loss).backward()
                step_loss += float(loss.detach())
        step_lr = opt.adam.param_groups[0]["lr"] if opt.adam is not None else opt.muon_lr

        if nonfinite:
            consec_nonfinite += 1
            opt.zero_grad(set_to_none=True)
            if is_master:
                print(f"[train] step {step}: non-finite loss, skipped (streak={consec_nonfinite})")
            if consec_nonfinite >= 20:
                if is_master:
                    bad_p = [n for n, p in raw_model.named_parameters() if not torch.isfinite(p).all()][:5]
                    print(f"[train] ABORT: {consec_nonfinite} consecutive non-finite steps (bad_params={bad_p})")
                raise SystemExit(1)
            continue
        consec_nonfinite = 0

        if scaler is not None:
            if opt.muon is not None:
                scaler.unscale_(opt.muon)
            if opt.adam is not None:
                scaler.unscale_(opt.adam)

        if args.grad_clip > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
            grad_bad = not torch.isfinite(grad_norm)
            if ddp:
                gb_t = torch.tensor(1 if grad_bad else 0, device=device, dtype=torch.int32)
                dist.all_reduce(gb_t, op=dist.ReduceOp.MAX)
                grad_bad = bool(gb_t.item())
            if grad_bad:
                opt.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.update()
                if is_master:
                    print(f"[train] step {step}: non-finite grad_norm ({float(grad_norm)}), skipped")
                continue

        if scaler is not None:
            if opt.muon is not None:
                scaler.step(opt.muon)
                if opt.muon_clip > 0:
                    opt._apply_muon_clip()
            if opt.adam is not None:
                scaler.step(opt.adam)
            scaler.update()
        else:
            opt.step()
        if args.ema_decay > 0.0 and step >= ema_start:
            if ema is None:
                ema = ModelEMA(raw_model, decay=args.ema_decay)
            else:
                ema.update(raw_model)

        if ddp:
            loss_t = torch.tensor(step_loss, device=device, dtype=torch.float32)
            dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
            step_loss = float(loss_t.item()) / world_size

        tokens_seen += bytes_per_step
        window_loss += step_loss
        window_steps += 1

        if is_master and args.log_every and (step + 1) % args.log_every == 0:
            now = time.time()
            dt, db = now - last_log, tokens_seen - last_log_tokens
            bps = db / max(1e-9, dt)
            window_mean = window_loss / max(1, window_steps)
            vram = vram_mb(backend)
            if vram is not None:
                peak_vram = max(peak_vram, vram)
            vram_txt = f" | {peak_vram / 1024:.2f} GB VRAM" if vram is not None else ""
            print(
                f"step {step + 1:>6}/{args.steps} | loss {window_mean:.4f} (last {step_loss:.4f}) "
                f"| bpb {window_mean / LN2:.4f} | lr {step_lr:.2e} | {bps / 1024:.1f} KB/s{vram_txt}"
            )
            with open(log_path, "a") as f:
                f.write(json.dumps({
                    "step": step + 1, "loss": window_mean, "step_loss": step_loss,
                    "bpb": window_mean / LN2, "lr": step_lr, "bytes_per_sec": bps,
                    "vram_mb": peak_vram or None, "elapsed_s": now - t0, "bytes_seen": tokens_seen,
                }) + "\n")
            last_log, last_log_tokens = now, tokens_seen
            window_loss, window_steps = 0.0, 0

        if args.eval_every and (step + 1) % args.eval_every == 0:
            if is_master:
                val = evaluate(raw_model, corpus, args, device, amp_ctx)
                print(f"[eval] step {step + 1}: val loss {val:.4f} | val bpb {val / LN2:.4f}")
                with open(log_path, "a") as f:
                    f.write(json.dumps({"step": step + 1, "val_loss": val, "val_bpb": val / LN2}) + "\n")
                if val < best_val:
                    best_val = val
                    save_checkpoint(raw_model, opt, cfg, args, step + 1, best_val,
                                    os.path.join(args.output_dir, "best"))
            if ddp:
                dist.barrier()

        if args.save_every and (step + 1) % args.save_every == 0:
            if is_master:
                save_checkpoint(raw_model, opt, cfg, args, step + 1, best_val,
                                os.path.join(args.output_dir, "last"))
            if ddp:
                dist.barrier()

    if is_master:
        save_checkpoint(raw_model, opt, cfg, args, args.steps, best_val, os.path.join(args.output_dir, "last"))
        if ema is not None:
            ema.apply_to(raw_model)
            if args.eval_every:
                ema_val = evaluate(raw_model, corpus, args, device, amp_ctx)
                print(f"[eval] post-cooldown EMA: val loss {ema_val:.4f} | val bpb {ema_val / LN2:.4f}")
                with open(log_path, "a") as f:
                    f.write(json.dumps({"step": args.steps, "ema_val_loss": ema_val, "ema_val_bpb": ema_val / LN2}) + "\n")
                if ema_val < best_val:
                    best_val = ema_val
                    save_checkpoint(raw_model, opt, cfg, args, args.steps, best_val,
                                    os.path.join(args.output_dir, "best"))
            save_checkpoint(raw_model, opt, cfg, args, args.steps, best_val, os.path.join(args.output_dir, "ema"))
        elapsed = time.time() - t0
        print(
            f"[train] done | {args.steps - start_step} steps | {tokens_seen / 2 ** 20:.2f} MiB seen "
            f"| {(tokens_seen - start_step * bytes_per_step) / max(1e-9, elapsed) / 1024:.1f} KB/s "
            f"| best val bpb {best_val / LN2:.4f} | saved -> {args.output_dir}"
        )
    if ddp:
        dist.barrier()
if __name__ == "__main__":
    main()
