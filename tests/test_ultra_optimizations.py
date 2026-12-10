import torch
from pixel.configuration_pixel import PixelConfig
from pixel.modeling_pixel import PixelForCausalLM
from pixel.optim import HybridMuonAdamW, WSDScheduler, ModelEMA


def test_speculative_decode_bit_exact_across_hierarchies():
    for ms in (72, 36, 18):
        torch.manual_seed(0)
        cfg = PixelConfig(
            vocab_size=256,
            d_model=128,
            n_layers=4,
            n_heads=4,
            local_kernel_size=4,
            macro_stride=ms,
            use_ngram=True,
            ngram_table_size=512,
        )
        m = PixelForCausalLM(cfg).eval()
        for t0 in (1, 5, 12, 23, 24):
            base = torch.randint(40, 120, (1, max(4, t0 // 2), 3), dtype=torch.float32)
            px = torch.cat([base, base], dim=1)[:, :t0, :]
            ref = m.generate_pixels(px, max_new_pixels=20, temperature=0.0, use_cache=True, speculative=False)
            spec = m.generate_pixels(px, max_new_pixels=20, temperature=0.0, use_cache=True, speculative=True)
            assert torch.equal(ref, spec), f"Speculative mismatch for L/{ms}, t0={t0}"

        # Stochastic lossless rejection path smoke check
        px_stoch = torch.randint(32, 126, (1, 12, 3), dtype=torch.float32)
        px_rep = torch.cat([px_stoch, px_stoch], dim=1)
        out_stoch = m.generate_pixels(px_rep, max_new_pixels=16, temperature=0.7, top_k=20, use_cache=True, speculative=True)
        assert out_stoch.shape == (1, 40, 3)
        assert (out_stoch >= 0).all() and (out_stoch <= 255).all()


def test_wsd_scheduler_and_model_ema_zero_lerp():
    sched = WSDScheduler(peak_lr=2e-3, min_lr=1e-4, total_steps=100, warmup_steps=10, cooldown_frac=0.2)
    assert sched.cooldown_start == 80
    assert sched.should_save_pre_cooldown(80)
    assert abs(sched.get_lr(50) - 2e-3) < 1e-12
    assert sched.get_lr(90) < 2e-3 and sched.get_lr(90) > 1e-4
    assert abs(sched.get_lr(100) - 1e-4) < 1e-12

    cfg = PixelConfig(vocab_size=256, d_model=64, n_layers=2, n_heads=2, local_kernel_size=4, macro_stride=18)
    m = PixelForCausalLM(cfg)
    ema = ModelEMA(m, decay=0.9)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(1.0)
    ema.update(m)
    ema.apply_to(m)


def test_hybrid_muon_resume_override():
    cfg = PixelConfig(vocab_size=256, d_model=64, n_layers=2, n_heads=2, local_kernel_size=4, macro_stride=18)
    m = PixelForCausalLM(cfg)
    legacy_opt = HybridMuonAdamW(m, ns_steps=3, polar_express=False)
    state = legacy_opt.state_dict()

    new_opt = HybridMuonAdamW(m, ns_steps=2, polar_express=True)
    new_opt.load_state_dict(state)
    assert new_opt.muon.param_groups[0]["ns_steps"] == 3
    new_opt.override_resume_hyperparams(ns_steps=2, polar_express=True, cautious_wd=True)
    assert new_opt.muon.param_groups[0]["ns_steps"] == 2
    assert new_opt.muon.param_groups[0]["polar_express"] is True
    assert new_opt.muon.param_groups[0]["cautious_wd"] is True


def test_suffix_index_unlimited_history_lookup():
    from pixel.modeling_pixel import _SuffixIndex

    # Pattern occurs 1,000 bytes ago (far beyond the old 512-byte linear scan window)
    pat = [65, 66, 67, 68, 69, 70]
    cont = [71, 72, 73, 74]
    filler = [32] * 1000
    idx = _SuffixIndex(pat + cont + filler + pat)
    draft = idx.draft(4)
    assert draft == cont, f"Expected {cont}, got {draft}"


def test_train_cli_wsd_ema_and_pre_cooldown_resume(tmp_path):
    import os
    import train

    corpus_file = tmp_path / "sample.py"
    corpus_file.write_text(("def hello(x):\n    return x * 2\n" * 200), encoding="utf-8")
    out_dir = tmp_path / "run_wsd"

    train.main([
        "--data", str(corpus_file),
        "--preset", "l18",
        "--hidden-size", "64",
        "--layers", "2",
        "--heads", "2",
        "--ctx", "144",
        "--batch-size", "2",
        "--grad-accum", "1",
        "--steps", "6",
        "--lr-schedule", "wsd",
        "--cooldown-frac", "0.34",
        "--ema-decay", "0.9",
        "--cautious-wd",
        "--ns-steps", "2",
        "--eval-every", "3",
        "--eval-batches", "2",
        "--save-every", "6",
        "--log-every", "3",
        "--device", "cpu",
        "--no-grad-checkpoint",
        "--output-dir", str(out_dir),
    ])

    assert os.path.isdir(out_dir / "pre_cooldown")
    assert os.path.isdir(out_dir / "ema")
    assert os.path.isdir(out_dir / "last")
