<p align="center">
  <img src="assets/banner.svg" alt="Engram-PHOTON Pixel Banner" width="100%" />
</p>

<p align="center">
  <a href="#-benchmarks"><img src="https://img.shields.io/badge/TPM_vs_Byte--LM-5%2C426%C3%97-38bdf8?style=for-the-badge" alt="5426x TPM"></a>
  <a href="#-benchmarks"><img src="https://img.shields.io/badge/KV--Cache-576%C3%97_Smaller-10b981?style=for-the-badge" alt="576x Smaller KV-Cache"></a>
  <a href="#-benchmarks"><img src="https://img.shields.io/badge/Quality--0.43_BPB_Gain-f59e0b?style=for-the-badge" alt="-0.43 BPB Gain"></a>
  <a href="tests/test_model.py"><img src="https://img.shields.io/badge/Tests-17%2F17_Passing-22c55e?style=for-the-badge" alt="17/17 Passing"></a>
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
print(decode_pixels(generated[0], errors="replace"))

# Full Hugging Face Transformers compatibility
model.save_pretrained("./engram-photon-ckpt")
reloaded = PixelForCausalLM.from_pretrained("./engram-photon-ckpt")
```

### Run Tests (17/17 Passing — Causality, Cache Equivalence, Checkpointing & Reload)
```bash
pytest -v
```

---

## ⚙️ Configuration Presets

| Preset | Config Arguments | KV / 1kB (360k) | Best For |
| :--- | :--- | ---: | :--- |
| **`Engram-PHOTON-L36`** *(default)* | `macro_patch=3, coarse_chunk=2, level3_chunk=2, use_hash_ngrams=True, num_key_value_heads=1` | **2.67 KB** | Max TPM (`5,426×`), min VRAM, lowest BPB |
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

3. **Byte Hash N-Grams & Sparse Local Memory**
   - Inspired by **Byte Latent Transformer (BLT)** (Pagnoni et al., Meta FAIR, 2024) and **DeepSeek Engram**-style multi-scale n-gram hash memory.

4. **KV-Cache & Transformer Efficiency Primitives**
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
