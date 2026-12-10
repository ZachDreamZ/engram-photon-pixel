<p align="center">
  <img src="assets/banner.svg" alt="Engram-PHOTON Pixel Banner" width="100%" />
</p>

<p align="center">
  <a href="#-benchmarks"><img src="https://img.shields.io/badge/TPM_vs_Byte--LM-5%2C426%C3%97-38bdf8?style=for-the-badge" alt="5426x TPM"></a>
  <a href="#-benchmarks"><img src="https://img.shields.io/badge/KV--Cache-576%C3%97_Smaller-10b981?style=for-the-badge" alt="576x Smaller KV-Cache"></a>
  <a href="#-benchmarks"><img src="https://img.shields.io/badge/Quality--0.43_BPB_Gain-f59e0b?style=for-the-badge" alt="-0.43 BPB Gain"></a>
  <a href="tests/test_model.py"><img src="https://img.shields.io/badge/Tests-55%2F55_Passing-22c55e?style=for-the-badge" alt="55/55 Passing"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-a855f7?style=for-the-badge" alt="MIT License"></a>
</p>

<p align="center">
  <b>Tokenizer-Free RGB Causal Language Model</b> •
  Built on <a href="https://github.com/Summer110622/Pixel">Summer110622/Pixel</a> &amp; inspired by
  <a href="https://aclanthology.org/2026.acl-long.1778.pdf">Fujitsu PHOTON (ACL 2026)</a>
</p>

<p align="center">
  <a href="#-why-engram-photon-pixel">Overview</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-benchmarks">Benchmarks</a> •
  <a href="#-quickstart">Quickstart</a> •
  <a href="#-configuration-presets">Presets</a> •
  <a href="#-credits--references">Credits &amp; Citations</a>
</p>

---

## ✨ Why Engram-PHOTON Pixel?

**Engram-PHOTON Pixel** packs raw UTF-8 bytes directly into `[B, T, 3]` RGB `pixel_values` tensors—with **zero tokenizer, zero vocabulary drift, and zero out-of-vocabulary failures across any language or code syntax**—while solving the two historical bottlenecks of byte-level and RGB language models:

| Bottleneck | Original Pixel / Byte-LM | **Engram-PHOTON Pixel (`L/36`)** |
| :--- | :--- | :--- |
| **Within-Pixel Entropy Gap** | Parallel RGB heads suffer an irreducible `+0.1868 BPB` penalty | Strictly causal byte-level conditioning (`0.000000` leakage) |
| **Long-Context $O(L^2)$ Cost** | Byte-LM attends over all $L$ bytes; BPE fragments non-Latin UTF-8 | **3-Level PHOTON Pyramid (`L → L/9 → L/18 → L/36`)**: 36 bytes per global attention slot |
| **KV-Cache Memory Wall** | `3,400.5 KB` (Byte) / `1,218.0 KB` (BPE) at 2,268B context | **`5.91 KB`** total (**576× smaller than Byte-LM**, **206× smaller than BPE-LM**) |
| **Subword Memorization** | Dense local FFN burns FLOPs re-learning common byte sequences | **Zero-Matmul 2/3/4-Gram Hash Tables + Direct Output Skip** (`-0.43 BPB` for free!) |
| **Consumer GPU Training** | Slow steps & high activation VRAM | **10.7× faster training** & **6.5× less activation VRAM** than Byte-LM + activation checkpointing |

---

## 🧠 Architecture

<p align="center">
  <img src="assets/architecture.svg" alt="Engram-PHOTON 3-Level Architecture Diagram" width="100%" />
</p>

1. **Level 0 — Bytes + Zero-Matmul Multi-Scale Hash N-Grams (Rate $L$, 0 KV-Cache)**
   - Every byte position $i$ computes strictly causal rolling polynomial hashes over 2-byte, 3-byte, and 4-byte prefixes ($\le i$) into compact `512`-row tables split cleanly across `local_hidden_size` (**zero linear projection matmul**).
   - Feeds a single-kernel causal depthwise `FusedLocalConvBlock` ($k=8$, $O(1)$ 7-byte ring buffer at inference).
2. **Level 1 — Fine Macro-RGB (Rate $L/9$, 0 KV-Cache)**
   - Packs `macro_patch=3` RGB pixels (9 bytes) into a macro-pixel processed by attention-free `MacroConvBlock` ($k=4$, $O(1)$ 3-slot ring buffer).
3. **Level 2 — Mid PHOTON Super-Chunks (Rate $L/18$, 0 KV-Cache)**
   - Bottom-up `chunk_down` ($C_2=2$) into an attention-free `MacroConvBlock` ($O(1)$ 3-slot ring buffer).
4. **Level 3 — Coarse PHOTON Global Stream (Rate $L/36$, 1 Shared MQA KV-Cache)**
   - Bottom-up `l3_down` ($C_3=2 \implies$ **36 bytes per KV slot**) into `HyperPixelBlock` layers with **Cross-Layer KV Sharing (CLA)** + **Multi-Query Attention (MQA, `n_kv=1`)** + **RoPE** + **SwiGLU**.
   - Only the first coarse layer produces `(K, V)`; all deeper layers reuse it.
5. **Top-Down Context Converters + Direct Engram Output Residual**
   - Strictly causal top-down expansion (`L3 → L2 → L1`) fuses with fine skip states and unpacks into 9 byte slots combined with `l_prev` and `ng_prev` via zero-matmul learned per-slot scales (`u * α_u + l_prev * α_l + ng_prev * α_ng`).
6. **Bit-Exact Cached Generation (`generate_pixels(..., use_cache=True)`)**
   - Advances the Level-3 global KV-cache **only once every 36 bytes** while maintaining $O(1)$ conv ring buffers for Levels 0–2. Matches full-sequence `forward()` to `2.86e-06` max logit diff (`torch.equal()` exact greedy match).

---

## 📊 Benchmarks

<p align="center">
  <img src="assets/benchmarks.svg" alt="Engram-PHOTON TPM and KV-Cache Benchmarks" width="100%" />
</p>

### 1. Real KV-Cached Autoregressive Generation (`2,016B` Prefill + `252B` Decode)
Clock-matched single-thread CPU benchmark at ~360k parameters (`fp16` KV-cache accounting):

| Model | Prefill (`2,016B`) | Decode Speed | Total KV-Cache | **TPM (`B/s` per `KB`)** |
| :--- | ---: | ---: | ---: | ---: |
| `Byte-LM-v3` (Modern RoPE + SwiGLU) | 99.0 ms | 302.6 B/s | 3,400.50 KB | 0.09 |
| `BPE-LM-v3` (Vocab 1024, RoPE + SwiGLU) | 21.0 ms | 1,337.4 B/s | 1,218.00 KB | 1.10 |
| `PHOTON-2F2C-MQA` (`L/18` 2-Level) | **5.3 ms** | **3,079.9 B/s** | 11.81 KB | 260.73 |
| **`Engram-PHOTON-L36` (`L/36` 3-Level)** | **5.4 ms** | **2,851.6 B/s** | **5.91 KB** | **482.81 (`5,426×` Byte / `440×` BPE)** |

### 2. 3-Seed Iso-Wall-Clock Training (`1,152B` Context, ~361k Params, Seeds `7, 17, 27`)
Evaluated on held-out Python 3.11 standard library code and 5% byte-level typos:

| Model | Params | ms/step | Train KB/s | Act VRAM | **KV / 1kB** | **ID BPB (mean ± std)** | **5% Typo BPB** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PHOTON-2F2C-MQA` (`L/18`) | 360,224 | 110.0 ms | 41.5 KB/s | 6.25 MB | 5.33 KB | 3.0159 (±0.0381) | 3.2557 |
| `Engram-PHOTON-L18` (`2/3/4-g + Skip`) | 361,312 | 108.8 ms | 43.1 KB/s | 6.08 MB | 5.33 KB | 2.6272 (**-0.389**) | 2.9770 |
| **`Engram-PHOTON-L36` (`3-Level L/36`)** | **361,696** | **105.5 ms** | **46.0 KB/s** | **5.52 MB** | **2.67 KB** | **2.5870 (-0.429)** | **2.9493 (-0.306)** |

### 3. Long-Context Stress Test (`2,304B` Context, ~360k Params, 30s Iso-Wall-Clock)
Evaluated on Python code, 5% typos, and native 14-language UTF-8:

| Model | ms/step | Train KB/s | Act VRAM | **KV / 1kB** | **ID BPB** | **5% Typo** | **14-Lang UTF-8** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Byte-LM-v3` (2,304 pos) | 601.2 ms | 7.5 KB/s | 36.00 MB | 1,536.00 KB | 4.1758 | 4.2608 | 7.2981 |
| `BPE-LM-v3` (826 pos, vocab 1024) | 158.4 ms | 28.4 KB/s | 11.19 MB | 550.54 KB | 2.9749 | 3.3155 | 11.7929 |
| `HyperPixel-Ultra` (`L/9`) | 61.6 ms | 73.0 KB/s | 7.15 MB | 42.67 KB | 2.7922 | 3.0770 | 7.3448 |
| **`PHOTON-2F2C-MQA` (`L/18`)** | **56.4 ms** | **79.7 KB/s** | **6.25 MB** | **5.33 KB** | **2.7151** | **3.0193** | **7.3391** |

---

## 🚀 Quickstart

### Install
```bash
pip install -e .
```

### Forward Pass, Training & Bit-Exact Cached Generation
```python
import torch
from pixel import PixelConfig, PixelForCausalLM, encode_text, decode_pixels

# Default: Engram-PHOTON L/36 (3-level hierarchy + 2/3/4-gram hash n-grams + CLA MQA)
config = PixelConfig(
    hidden_size=384,
    num_hidden_layers=6,
    num_attention_heads=6,
    intermediate_size=1024,
)
model = PixelForCausalLM(config)

# Tokenizer-free RGB pixel input [B, T, 3]
x = encode_text("def photon_pixel(x): return x").float().unsqueeze(0)
out = model(pixel_values=x, labels=x)
out.loss.backward()

# Bit-exact O(1)-local + L/36-coarse KV-cached generation
generated = model.generate_pixels(x, max_new_pixels=32, temperature=0.8, top_k=40, use_cache=True)
# Optional pure-PyTorch INT8, packed INT4 (~4,335x smaller), or shift-free Hadamard INT2 (~8,200x smaller) KV-cache,
# plus lossless O(1) suffix-lookup speculative decoding, Min-P / adaptive temperature, and Test-Time Engram (tte_alpha):
# generated = model.generate_pixels(x, max_new_pixels=32, use_cache=True, kv_quant="int2_hadamard", min_p=0.05, adaptive_temp=True)
print(decode_pixels(generated[0], errors="replace"))

# Fast Consumer-GPU Training: Hybrid Muon-NS3 + AdamW (-45.5% optimizer VRAM, -0.1375 BPB)
from pixel import HybridMuonAdamW
opt = HybridMuonAdamW(model, muon_lr=0.04, adam_lr=3e-3)  # Polar Express 2-step default (ICLR 2026)
opt.zero_grad()
model(pixel_values=x, labels=x).loss.backward()
opt.step()
# Optional late-stage river-valley refinement (arXiv:2606.21514):
# opt.switch_to_adamw()

# Universal Any-GPU Runtime (CUDA / AMD ROCm / Windows DirectML / Apple MPS / Intel XPU / CPU)
# + Pure-PyTorch Chunked Cross-Entropy (32x smaller logits VRAM on long contexts, exact gradients)
from pixel import detect_device, get_amp_config, preset_config
device, backend = detect_device()
amp_ctx, scaler, dtype = get_amp_config(device, backend)
model_l72 = PixelForCausalLM(preset_config("l72")).to(device)  # 1,152x smaller KV-cache!
with amp_ctx():
    loss = model_l72(pixel_values=x.to(device), labels=x.to(device), chunked_loss_bytes=1024).loss

# Full Hugging Face Transformers compatibility
model.save_pretrained("./engram-photon-ckpt")
reloaded = PixelForCausalLM.from_pretrained("./engram-photon-ckpt")
```

### Train on a Consumer GPU (`train.py`)

One CLI wires up the whole verified stack — `preset_config("l72")` + `HybridMuonAdamW` + `chunked_loss_bytes=1024` + gradient checkpointing + `detect_device()` / `get_amp_config()` + gradient accumulation + resumable checkpoints. No `Trainer`, no custom kernels, 8 GB of VRAM is enough:

```bash
# L/72 (1,152x–8,200x smaller KV-cache): WSD + Post-Cooldown EMA + Polar Express-2 + CWD
python train.py --data C:/Python314/Lib --ext .py --preset l72 \
    --hidden-size 384 --layers 6 --heads 6 --ngram-table-size 4096 \
    --ctx 4032 --batch-size 8 --grad-accum 1 --steps 20000 \
    --lr-schedule wsd --cooldown-frac 0.15 --switch-at 0.85 \
    --ema-decay 0.995 --cautious-wd --ns-steps 2 \
    --device directml --output-dir runs/l72

# Shock-free WSD resume from pre_cooldown/ (or crash resume from last/)
python train.py --data C:/Python314/Lib --ext .py --resume runs/l72/pre_cooldown \
    --lr-schedule wsd --steps 40000 --ns-steps 2 --device directml --output-dir runs/l72

# CPU smoke run: 5 steps in a few seconds
python train.py --data README.md --preset l36 --hidden-size 96 --layers 4 \
    --heads 4 --ctx 144 --steps 5 --batch-size 2 --grad-accum 1
```

`--ext .py` is strongly recommended for directory corpora: without it, pointing `--data` at a stdlib tree silently ingests `.pyc` / `.pyd` / `.dll` binaries. It logs the mean loss over the current `--log-every` window plus the last step, `BPB / LR / KB/s / peak VRAM` to stdout and `metrics.jsonl`, validates every `--eval-every` steps, and keeps `last/` (resumable) plus `best/` (lowest val BPB) checkpoints.

**Measured on an RX 590 GME 8 GB (`torch-directml 0.2.5`, `torch 2.4.1`) vs the Ryzen 5 5600G CPU** — 15.95M params, `L/72`, 4,032-byte context, fp32, pure PyTorch, gradient checkpointing unless noted:

| Device / config | Steady | vs CPU |
| :--- | ---: | ---: |
| CPU, `b=1` + checkpointing | 5.6 KB/s | 1.0x |
| DirectML, `b=1` + checkpointing | 4–7 KB/s | ~1.0x |
| DirectML, `b=4`, no checkpointing | 21.1 KB/s | 3.8x |
| DirectML, `b=4` + checkpointing | 18.0 KB/s | 3.2x |
| **DirectML, `b=8` + checkpointing** | **28.1 KB/s** | **5.0x** |
| DirectML, `b=16` + checkpointing | 25.5 KB/s | 4.6x |

**Zero-FLOP Engram Table Scaling & INT8 KV-Cache on RX 590 GME DirectML (`b=8`, `L/72`, `ctx=4,032 B`):**
- `--ngram-table-size 4096` adds `+917,504` sparse hash-table params (`15.95M → 16.87M`) at **identical throughput (`25.3 KB/s` mean, `28.2–28.8 KB/s` steady)** while lowering loss at every step (`2.8078` vs `2.8836` at step 10), with zero `aten::lerp` CPU fallback warnings thanks to `PortableAdamW`.
- `kv_quant="int8"` stores coarse `(K, V)` as `int8` + `fp16` scales (`0.266×` FP32 / `0.53×` FP16, max coarse diff `0.0015–0.0024`), running natively on DirectML with faster decode (`610 ms` vs `829 ms`).

**Full 2,500-Step From-Scratch Run on RX 590 GME 8 GB DirectML (`16.87M` params, `L/72`, `--ngram-table-size 4096`, `ctx=4,032 B`, `b=8`, `80.64 MB` / ~1 epoch of Python 3.14 stdlib `.py` in `46.3 min`):**

| Step | 250 | 500 | 750 | 1,000 | 1,250 | 1,500 | 1,750 | 2,000 | 2,250 | **2,500** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Val BPB** | 2.1839 | 1.9755 | 1.8892 | 1.8714 | 1.8347 | 1.8149 | 1.7879 | 1.7744 | 1.7623 | **1.7572** |

- **10/10 monotonic validation drops** (`val_loss 1.5137 → 1.2180`, final train `1.7265 BPB` vs. val `1.7572 BPB` — virtually zero overfitting) across 10 `best` + 5 `last` checkpoint saves.
- **Muon→PortableAdamW switch (`--switch-at 0.85`, step `2,125`)**: smooth validation transition (`−0.0122 BPB` across the switch) plus a **+14% throughput jump** (`27.9 KB/s` Muon → **`31.8 KB/s`** PortableAdamW; **`28.36 KB/s`** overall = `5.06×` Ryzen 5 5600G CPU).
- Extending via `--resume` to **5,000 steps** (`161.3 MB`, `+41.7 min` at **`31.4 KB/s`**) reached **`1.7386 val BPB`** (`val_loss 1.2051`) with real Python syntax (`def`, `self`, `*args, **kwargs`, type annotations, indentation) emerging from raw UTF-8 RGB bytes.
- **Zero-Warmup Cached Decode + Packed INT4 KV-Cache:** `_generate_photon_cached()` runs from **1 pixel** with zero uncached warmup, pre-normalized fast-dot conv ring buffers, and cached RoPE — **`15.15×` faster** short-prompt decode at 16.87M (`570.6 px/s` vs `37.7 px/s` uncached on CPU, bit-exact `torch.equal`), with `kv_quant="int4"` shrinking coarse KV-cache to **`0.133×` FP32 / `0.266×` FP16 (`4,335×` smaller than Byte-LM)**.
- **Verified `7a202ea` RX 590 GME DirectML Stack (`55/55` tests passing, zero DirectML fallback warnings):**
  - **Training:** Polar Express-2 (`--ns-steps 2`) averages **~29.9 KB/s** steady on DirectML (`+7.2%` vs. prior 27.9 KB/s NS3 Muon), paired with exact single-pass `FusedChunkedCEFn` (`1.26×` faster chunked CE fwd+bwd, zero `[N, 256]` logits VRAM), `--lr-schedule wsd` (saves shock-free `pre_cooldown/`), and post-cooldown `ModelEMA` (`--ema-decay 0.995`).
  - **Decode (64 new px, temp 0.7, step-5,000 checkpoint, ~3× faster than pre-patch uncached 4.7–4.9 px/s):**

| Prompt | `int2_hadamard` (~8,200× KV) | `int4` (~4,335× KV) | `int8` (~2,234× KV) | `none` (FP32) |
| :--- | ---: | ---: | ---: | ---: |
| `def parse_args(` (5 px) | **4.77 s · 13.4 px/s** | 4.59 s · 13.9 px/s | 4.52 s · 14.2 px/s | 4.22 s · 15.2 px/s |
| `class Cache:…` (12 px) | **4.74 s · 13.5 px/s** | 4.83 s · 13.3 px/s | 4.72 s · 13.6 px/s | 4.85 s · 13.2 px/s |

  - **Opt-in Scale & Inference Extensions:** `skip_ngram=True` (gapped `(b_{t-4}, b_{t-2}, b_t)` hash), `coarse_mhc=True` (DeepSeek Birkhoff-polytope Sinkhorn-Knopp mixing), `coarse_attn_res=True` (Kimi low-rank depth attention), O(1) lossless `_SuffixIndex` speculative decoding (`speculative=True`), `min_p`, `adaptive_temp`, and `tte_alpha` (Titans/MIRAS-inspired Test-Time Engram Memory).

Batch size, not recompute, was the real bottleneck: `b=1` starves DirectML's dispatch, while checkpointing costs only ~15% at `b=4`. VRAM peak is reported on CUDA/XPU; DirectML exposes per-tile values that are not byte-summable, so it prints none. Save/resume is verified end to end on DirectML (`privateuse1` storages are opaque to safetensors, so checkpoints write from a detached CPU `state_dict` copy via `save_pretrained(path, state_dict=...)` without moving live `Parameter` objects; optimizer state is copied to CPU before `torch.save` and restored on resume).

Windows + AMD needs a separate interpreter: `torch-directml` has no wheel for CPython 3.13+, so create the env with Python 3.12 (`py -3.12 -m venv .venv`), then `pip install torch-directml transformers safetensors pytest` — it pins `torch 2.4.1` and works alongside the main install.

### Run Tests (55/55 Passing — Causality, Cache Equivalence, INT8 KV-Cache, L/72 & L/48, Chunked Loss, PortableAdamW/Muon, Any-GPU Runtime, Trainer CLI)
```bash
pytest -v
```

---

### 4. Frontier 2026 Optimizer & Engram Gate Ablation (3-Seed Mean ± Std, 1,152B Context, 25s Iso-Wall-Clock)

| Method (`605.9k` params) | Opt. FP32 State | ms / step | ID Code BPB (3-seed) | 5% Typo BPB | 14-Lang UTF-8 | Non-Latin UTF-8 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Engram-PHOTON-L36` + **AdamW** | 4,734 KB | 67.3 ms | `2.5026 (±0.0128)` | `3.3151` | `6.8385` | `9.4870` |
| `Engram-PHOTON-L36` + **Muon-NS3** (`lr=0.04`) | **2,580 KB (-45.5%)** | 77.6 ms | **`2.3654 (±0.0107)`** | **`3.2161`** | `6.9020` | `9.8979` |
| `Engram-PHOTON-L36` + **Muon-NS3 → AdamW (80/20)** | **2,580 KB (-45.5%)** | 72.9 ms | **`2.3651 (±0.0141)`** | **`3.2177`** | `6.9492` | `9.9529` |
| `Engram-PHOTON-L36` (`engram_gate=True`) + **Muon-NS3** | **2,580 KB (-45.5%)** | 81.1 ms | `2.3851 (±0.0183)` | `3.2254` | **`6.8506`** | **`9.7381`** |

> **Consumer-GPU Impact:** `HybridMuonAdamW` (3-step Newton-Schulz on 91.0% of weights + AdamW on embeddings/1D params) cuts FP32 optimizer state memory by **45.5%**, reaches AdamW's 25-second BPB (`2.5026`) in **15.6 seconds (`1.60×` faster wall-clock convergence)**, and improves final 25s BPB by **`-0.1375`** with **zero inference overhead**. Enabling `engram_gate=True` (+66 params, strict `0.000000` causality) improves multilingual & non-Latin OOD generalization across all 3 seeds.

### 5. Ultra-Compressed `L/72` & `L/48` + Pure-PyTorch Chunked Loss (3-Seed Iso-Step, 300 Steps, Muon-NS3, Any GPU)

| Preset | Forward MACs (1,152B) | KV / 1kB | Real Decode (`2,016B+252B`) | Real TPM (`B/s/KB`) | ID Code BPB (3-seed) | 14-Lang UTF-8 | Non-Latin UTF-8 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Engram-PHOTON-L36` | 73.4 MMAC | 2.67 KB (`576×`) | 2,746.3 B/s | 465.0 (`5,166×`) | `2.3960 (±0.0099)` | `6.8213` | `9.6400` |
| **`Engram-PHOTON-L48`** (`mp=4`) | **67.0 MMAC (-8.7%)** | 2.00 KB (`768×`) | **2,952.3 B/s** | 666.5 (`7,405×`) | `2.4036 (±0.0057)` | **`6.6469`** | **`9.2388`** |
| **`Engram-PHOTON-L72`** (`c3=4`) | 70.4 MMAC (-4.1%) | **1.33 KB (`1,152×`)** | 2,893.6 B/s | **979.8 (`10,887×`!)** | `2.4041 (±0.0072)` | `6.7542` | `9.5261` |

> **Any-GPU Zero-Kernel Stack:** Passing `chunked_loss_bytes=1024` to `forward()` reduces logits+grad VRAM at `B=4, L=8,192B` from **`64.0 MB` → `2.0 MB` (`32×` smaller)** with exact `0.00e+00` hidden-grad difference using 100% pure PyTorch ops—running natively on **NVIDIA CUDA, AMD ROCm (including RX 590 Polaris), Windows DirectML, Apple Silicon MPS, Intel Arc XPU, and CPU**.

---

## ⚙️ Configuration Presets

| Preset | Config Arguments | KV / 1kB (360k) | Best For |
| :--- | :--- | ---: | :--- |
| **`Engram-PHOTON-L72`** | `preset_config("l72")` (`level3_chunk=4`) | **1.33 KB** | **1,152×** KV compression, **10,887×** TPM, 72B/KV-slot |
| **`Engram-PHOTON-L48`** | `preset_config("l48")` (`macro_patch=4`) | **2.00 KB** | **-8.7%** FLOPs, fastest decode, best multilingual OOD |
| **`Engram-PHOTON-L36`** *(default)* | `macro_patch=3, coarse_chunk=2, level3_chunk=2, use_hash_ngrams=True, num_key_value_heads=1` | 2.67 KB | Balanced 3-level default (`576×` KV compression) |
| **`Engram-PHOTON-L18`** | `macro_patch=3, coarse_chunk=2, level3_chunk=1, use_hash_ngrams=True, num_key_value_heads=1` | 5.33 KB | Ultra-fast 2-level decoding |
| **`PHOTON-CLA-GQA`** | `macro_patch=3, coarse_chunk=2, level3_chunk=1, use_hash_ngrams=False, num_key_value_heads=2` | 10.67 KB | Multilingual UTF-8 without hash tables |
| **`HyperPixel-Ultra`** | `macro_patch=3, coarse_chunk=1, hybrid_global=True, use_hash_ngrams=False` | 42.67 KB | Single-level hybrid RGB backbone |
| **`Legacy Pixel`** | `architecture="legacy"` | 1,536 KB | Exact reproduction of [Summer110622/Pixel](https://github.com/Summer110622/Pixel) baseline |

---

## 🙏 Credits & References

This project builds directly upon the following open-source repositories and research papers:

1. **Base Framework — Pixel (`Summer110622/Pixel`)**
   - Original tokenizer-free RGB pixel-color language-model framework, UTF-8 pixel codec (`pixel/encoding.py`), Lean 4 formal proof (`formal/Pixel.lean`), synthetic benchmark (`experiments/`), paper (`paper/pixel.tex`), and MIT license by **Summer110622**.
   - Repository: [https://github.com/Summer110622/Pixel](https://github.com/Summer110622/Pixel)

2. **Hierarchical Vertical KV-Cache — Fujitsu PHOTON (ACL 2026)**
   - Yuma Ichikawa, Naoya Takagi, Takumi Nakagawa, Yuzi Kanazawa, and Akira Sakai (Fujitsu Limited, RIKEN Center for AIP, Institute of Science Tokyo, Tokai University).
   - *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation*, Proceedings of ACL 2026 (Long Papers), pp. 38365–38383.
   - Paper: [ACL Anthology (2026.acl-long.1778)](https://aclanthology.org/2026.acl-long.1778.pdf) · [arXiv:2512.20687](https://arxiv.org/abs/2512.20687) · [Fujitsu Kozuchi PHOTON Announcement](https://global.fujitsu/en-global/pr/news/2026/12/04-02)

3. **Byte Hash N-Grams, Context-Aware Gating & Sparse Local Memory**
   - **DeepSeek Engram (2026)**: *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models*, [arXiv:2601.07372](https://arxiv.org/abs/2601.07372) · [deepseek-ai/Engram](https://github.com/deepseek-ai/Engram)
   - **Byte Latent Transformer (BLT)**: Pagnoni et al., Meta FAIR (2024)

4. **Orthogonalized Matrix Optimization & Linear-Attention Ablations (2026)**
   - **Muon → AdamW Switching (NeurIPS 2026)**: *Towards Understanding the Power and Limits of the Muon Optimizer: A River-Valley Perspective*, [arXiv:2606.21514](https://arxiv.org/abs/2606.21514)
   - **Gated DeltaNet-2 (2026)**: *Decoupling Erase and Write in Linear Attention*, [arXiv:2605.22791](https://arxiv.org/abs/2605.22791) (empirically evaluated at Level 2 `L/18`)

5. **KV-Cache & Transformer Efficiency Primitives**
   - **Cross-Layer Attention / KV Sharing (CLA & YOCO)**: Brandon et al. (2024), Sun et al. (2024)
   - **Multi-Query & Grouped-Query Attention (MQA / GQA)**: Shazeer (2019), Ainslie et al. (2023)
   - **RoPE, RMSNorm & SwiGLU**: Su et al. (2021), Zhang & Sennrich (2019), Shazeer (2020)

### BibTeX
```bibtex
@inproceedings{ichikawa-etal-2026-photon,
  title     = {{PHOTON}: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation},
  author    = {Ichikawa, Yuma and Takagi, Naoya and Nakagawa, Takumi and Kanazawa, Yuzi and Sakai, Akira},
  booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year      = {2026},
  pages     = {38365--38383},
  url       = {https://aclanthology.org/2026.acl-long.1778/}
}
```

---

## 📄 License

Distributed under the **[MIT License](LICENSE)**, preserving full original copyright attribution to `Summer110622`.
