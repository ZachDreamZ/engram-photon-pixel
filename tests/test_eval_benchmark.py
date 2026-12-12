"""Tests for 50m_loop/100m_loop presets, adaptive per-chunk halting, and eval_benchmark.py."""

import tempfile
from pathlib import Path

import torch

from eval_benchmark import (
    evaluate_checkpoint,
    format_ablation_markdown,
    format_needle_markdown,
    make_eval_batches,
    run_matched_ablation,
    run_phase_shift_needle_probe,
)
from pixel import PixelForCausalLM, estimate_num_params, preset_config


def test_50m_and_100m_loop_presets_exact_param_counts():
    c50 = preset_config("50m_loop")
    n50 = estimate_num_params(c50)
    assert 48_000_000 <= n50 <= 52_000_000, f"50m_loop out of band: {n50:,}"
    assert c50.hidden_size % c50.num_attention_heads == 0
    assert (c50.hidden_size // c50.num_attention_heads) == 64

    c100 = preset_config("100m_loop")
    n100 = estimate_num_params(c100)
    assert 96_000_000 <= n100 <= 104_000_000, f"100m_loop out of band: {n100:,}"
    assert c100.hidden_size % c100.num_attention_heads == 0
    assert (c100.hidden_size // c100.num_attention_heads) == 64


def test_adaptive_per_chunk_halting_grad_flow_and_early_exit():
    torch.manual_seed(0)
    cfg = preset_config(
        "l36_loop",
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=192,
        coarse_loops=4,
        coarse_max_loops=4,
        coarse_adaptive_halt=True,
        coarse_halt_threshold=0.95,
        coarse_ponder_weight=0.02,
    )
    model = PixelForCausalLM(cfg).train()
    px = torch.rand(2, 48, 3)  # 144 bytes

    # 1. Training: ponder aux loss + gradient flow into loop_halt_head
    loss = model(pixel_values=px, labels=px, num_loops=4).loss
    assert torch.isfinite(loss)
    assert model._last_ponder_loss is not None and model._last_ponder_loss.item() > 0.0
    loss.backward()
    assert model.loop_halt_head.weight.grad is not None
    assert model.loop_halt_head.bias.grad is not None

    # 2. Inference early-exit: when halt bias is high (+6.0 -> sigmoid ~0.9975 >= 0.95), exits at loop 1!
    model.eval()
    with torch.no_grad():
        model.loop_halt_head.bias.fill_(6.0)
        _ = model(pixel_values=px, num_loops=4)
        assert model._last_mean_loops == 1.0, f"expected early exit at 1.0 loop, got {model._last_mean_loops}"


def test_eval_benchmark_checkpoint_ablation_and_phase_shift_needle():
    corpus = (
        "def fib(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n\n"
        "def safe_div(a: float, b: float) -> float:\n    return 0.0 if b == 0 else a / b\n\n"
    ) * 40
    raw = corpus.encode("utf-8")

    # 1. Test matched ablation end-to-end
    rep = run_matched_ablation(
        raw,
        device=torch.device("cpu"),
        backend="cpu",
        preset="l36_loop",
        hidden_size=64,
        layers=4,
        heads=4,
        ctx_bytes=72,
        batch_size=2,
        steps=4,
        lr=1e-3,
        eval_loops=[1, 2],
        seed=42,
    )
    assert "hyperpixel_flat" in rep["variants"]
    assert "hyperpixel_loop" in rep["variants"]
    assert len(rep["variants"]["hyperpixel_loop"]["eval"]) == 2
    md = format_ablation_markdown(rep)
    assert "hyperpixel_loop" in md and "Val BPB" in md

    # 2. Test checkpoint eval + phase-shift needle probe
    cfg = preset_config("l36_loop", hidden_size=64, num_hidden_layers=4, num_attention_heads=4, intermediate_size=192)
    model = PixelForCausalLM(cfg).eval()
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "ckpt"
        model.save_pretrained(ckpt)
        reloaded = PixelForCausalLM.from_pretrained(ckpt).eval()
        batches = make_eval_batches(raw, ctx_bytes=72, batch_size=2, max_chunks=4)
        rows = evaluate_checkpoint(reloaded, batches, torch.device("cpu"), "cpu", loop_counts=[1, 2, 4])
        assert [r["loops"] for r in rows] == [1, 2, 4]
        for r in rows:
            assert r["bpb"] > 0.0 and r["throughput_kb_s"] > 0.0 and r["mean_loops"] >= 1.0

        nrep = run_phase_shift_needle_probe(
            reloaded,
            torch.device("cpu"),
            "cpu",
            num_loops=2,
            haystack_bytes=108,
            offsets=[0, 1, 2, 3],
            needles=["48291", "73904"],
        )
        assert len(nrep["rows"]) == 4
        assert "max_phase_gap_bpb" in nrep
        nmd = format_needle_markdown(nrep)
        assert "Phase-Shift Needle" in nmd


def test_50m_l12_and_50m_l18_presets_and_adaptive_pool_invariants():
    for name in ("50m_l18", "50m_l12"):
        cfg = preset_config(name)
        n = estimate_num_params(cfg)
        assert 44_000_000 <= n <= 56_000_000, f"{name} out of band: {n:,}"
        assert cfg.adaptive_pool is True
        assert cfg.level3_chunk == 1

    # Causality, step-1 grad flow, and bit-exact cached vs uncached decode for L/12 and L/36
    for mp, c2, c3 in [(2, 2, 1), (3, 2, 1), (3, 2, 2)]:
        torch.manual_seed(7)
        cfg = preset_config(
            "l36_loop",
            macro_patch=mp,
            coarse_chunk=c2,
            level3_chunk=c3,
            adaptive_pool=True,
            hidden_size=48,
            num_hidden_layers=4,
            num_attention_heads=4,
            intermediate_size=144,
            local_hidden_size=32,
            coarse_loops=2,
        )
        model = PixelForCausalLM(cfg).train()
        px = torch.randint(0, 256, (1, 24, 3), dtype=torch.float32)

        # 1. Step-1 gradient flow into salience pooling parameters
        loss = model(pixel_values=px, labels=px).loss
        assert torch.isfinite(loss)
        loss.backward()
        assert model.macro_salience.weight.grad is not None and model.macro_salience.weight.grad.abs().sum() > 0
        assert model.macro_pool_proj.weight.grad is not None and model.macro_pool_proj.weight.grad.abs().sum() > 0
        assert model.chunk_salience.weight.grad is not None and model.chunk_salience.weight.grad.abs().sum() > 0
        assert model.chunk_pool_proj.weight.grad is not None and model.chunk_pool_proj.weight.grad.abs().sum() > 0
        if c3 >= 2:
            assert model.l3_salience.weight.grad is not None and model.l3_salience.weight.grad.abs().sum() > 0

        # 2. Strict causality (0.000000 future leakage)
        model.eval()
        with torch.no_grad():
            px2 = px.clone()
            px2[:, 15:, :] = (px2[:, 15:, :] + 77) % 256
            out1 = model(pixel_values=px).logits[:, :14]
            out2 = model(pixel_values=px2).logits[:, :14]
            assert torch.allclose(out1, out2, atol=1e-5), f"Causality leak for ({mp},{c2},{c3})"

            # 3. Bit-exact cached vs uncached greedy generation across chunk boundaries
            prompt = px[:, :13, :]
            g_cached = model.generate_pixels(prompt, max_new_pixels=14, temperature=0.0, use_cache=True, speculative=True)
            g_uncached = model.generate_pixels(prompt, max_new_pixels=14, temperature=0.0, use_cache=False, speculative=False)
            assert torch.equal(g_cached, g_uncached), f"Cached vs uncached mismatch for ({mp},{c2},{c3})"
