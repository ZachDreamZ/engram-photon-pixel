import torch
from pixel.configuration_pixel import PixelConfig
from pixel.modeling_pixel import PixelForCausalLM
from pixel.optim import HybridMuonAdamW, WSDScheduler, ModelEMA


def test_speculative_decode_bit_exact_across_hierarchies():
    for ms in (72, 36, 18):
        torch.manual_seed(0)
        from pixel import preset_config

        cfg = preset_config(
            f"l{ms}", hidden_size=48, num_hidden_layers=4, num_attention_heads=4,
            intermediate_size=96, max_position_embeddings=96,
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
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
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


def test_fused_chunked_ce_exact_gradients():
    from pixel.modeling_pixel import FusedChunkedCEFn
    import torch.nn.functional as F

    torch.manual_seed(11)
    h1 = torch.randn(512, 64, requires_grad=True)
    w1 = torch.randn(256, 64, requires_grad=True)
    b1 = torch.randn(256, requires_grad=True)
    t = torch.randint(0, 256, (512,))

    h2 = h1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)
    b2 = b1.detach().clone().requires_grad_(True)

    loss_ref = F.cross_entropy(F.linear(h1, w1, b1), t)
    loss_ref.backward()
    loss_fused = FusedChunkedCEFn.apply(h2, w2, b2, t, 128)
    loss_fused.backward()

    assert abs(loss_ref.item() - loss_fused.item()) < 1e-6
    assert (h1.grad - h2.grad).abs().max().item() < 1e-6
    assert (w1.grad - w2.grad).abs().max().item() < 1e-5
    assert (b1.grad - b2.grad).abs().max().item() < 1e-5


def test_int2_hadamard_kv_cache_generation():
    torch.manual_seed(2)
    cfg = PixelConfig(
        hidden_size=128, num_hidden_layers=4, num_attention_heads=4,
        local_kernel_size=4, macro_patch=3, coarse_chunk=2, level3_chunk=2,
        use_hash_ngrams=True, ngram_table_size=256,
    )
    m = PixelForCausalLM(cfg).eval()
    px = torch.randint(32, 126, (1, 24, 3), dtype=torch.float32)
    out = m.generate_pixels(px, max_new_pixels=12, temperature=0.0, use_cache=True, kv_quant="int2_hadamard")
    assert out.shape == (1, 36, 3)
    assert (out >= 0).all() and (out <= 255).all()


def test_skip_ngram_bit_exact_cached_vs_uncached():
    torch.manual_seed(3)
    cfg = PixelConfig(
        hidden_size=96, num_hidden_layers=4, num_attention_heads=4,
        local_kernel_size=4, macro_patch=3, coarse_chunk=2, level3_chunk=1,
        use_hash_ngrams=True, ngram_table_size=256, skip_ngram=True,
    )
    m = PixelForCausalLM(cfg).eval()
    assert getattr(m.ngram_embed, 'skip_ngram', False) is True
    assert hasattr(m.ngram_embed, 'skip_table')
    px = torch.randint(32, 126, (1, 8, 3), dtype=torch.float32)
    ref = m.generate_pixels(px, max_new_pixels=10, temperature=0.0, use_cache=False)
    cached = m.generate_pixels(px, max_new_pixels=10, temperature=0.0, use_cache=True, speculative=True)
    assert torch.equal(ref, cached)


def test_opt_in_coarse_mhc_and_attn_res_scaling():
    torch.manual_seed(4)
    cfg = PixelConfig(
        hidden_size=96, num_hidden_layers=6, num_attention_heads=4,
        local_kernel_size=4, macro_patch=3, coarse_chunk=2, level3_chunk=2,
        coarse_mhc=True, coarse_attn_res=True,
    )
    m = PixelForCausalLM(cfg)
    x = torch.randint(0, 256, (2, 48, 3), dtype=torch.float32)
    loss = m(pixel_values=x, labels=x, chunked_loss_bytes=128).loss
    loss.backward()
    assert torch.isfinite(loss)
    # Verify Birkhoff polytope doubly stochastic property on mHC
    mhc = m.coarse_mhc_layers[0]
    P = torch.exp(mhc.H_res_logits - mhc.H_res_logits.amax(dim=-1, keepdim=True))
    for _ in range(mhc.sk_iters):
        P = P / (P.sum(dim=-1, keepdim=True) + 1e-6)
        P = P / (P.sum(dim=-2, keepdim=True) + 1e-6)
    assert torch.linalg.matrix_norm(P, ord=2).item() <= 1.001


def test_test_time_engram_memory_and_min_p_sampler():
    from pixel.modeling_pixel import TestTimeEngramMemory
    import math, torch.nn.functional as F

    tte = TestTimeEngramMemory(alpha=2.0, surprise_thresh=1.0)
    seq = list(b"quant_hadamard_v9 " * 3)
    tte.observe_prefix(seq[:18])
    base = torch.zeros(256)
    biased = tte.bias_logits(seq[18:21], base)
    # Next byte after 'qua' is 'n' (ord('n') == 110)
    assert biased[ord("n")] > biased[ord("z")]

    # Entropy-adaptive Min-P sampler smoke test
    scores = torch.randn(2, 256)
    tok = PixelForCausalLM._sample_byte(scores, temperature=0.8, top_k=40, min_p=0.05, adaptive_temp=True)
    assert tok.shape == (2,)


def test_eval_step_weight_cache_invalidates_on_load_state_dict():
    torch.manual_seed(5)
    cfg = PixelConfig(
        hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
        local_kernel_size=4, macro_patch=3, coarse_chunk=2, level3_chunk=1,
    )
    m = PixelForCausalLM(cfg).eval()
    px = torch.randint(32, 126, (1, 8, 3), dtype=torch.float32)
    out_before = m.generate_pixels(px, max_new_pixels=6, temperature=0.0, use_cache=True)

    # Mutate local_blocks[0].dw.weight via load_state_dict while staying in eval()
    sd = {k: v.clone() for k, v in m.state_dict().items()}
    sd["local_blocks.0.dw.weight"] = sd["local_blocks.0.dw.weight"] * -3.5 + 0.25
    m.load_state_dict(sd)
    out_after_cached = m.generate_pixels(px, max_new_pixels=6, temperature=0.0, use_cache=True)
    out_after_uncached = m.generate_pixels(px, max_new_pixels=6, temperature=0.0, use_cache=False)
    assert torch.equal(out_after_cached, out_after_uncached), "Stale _eval_step_w cache after load_state_dict!"


def test_generate_pixels_min_p_adaptive_temp_and_tte_end_to_end():
    torch.manual_seed(6)
    cfg = PixelConfig(
        hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
        local_kernel_size=4, macro_patch=3, coarse_chunk=2, level3_chunk=1,
    )
    m = PixelForCausalLM(cfg).eval()
    px = torch.randint(48, 90, (1, 12, 3), dtype=torch.float32)
    out_std = m.generate_pixels(px, max_new_pixels=8, temperature=0.8, top_k=20, min_p=0.05, adaptive_temp=True)
    out_tte = m.generate_pixels(px, max_new_pixels=8, temperature=0.0, tte_alpha=2.5)
    assert out_std.shape == (1, 20, 3)
    assert out_tte.shape == (1, 20, 3)


def test_fused_chunked_ce_zloss_exact_gradients():
    from pixel.modeling_pixel import FusedChunkedCEFn
    import torch.nn.functional as F

    torch.manual_seed(12)
    h1 = torch.randn(384, 64, requires_grad=True)
    w1 = torch.randn(256, 64, requires_grad=True)
    b1 = torch.randn(256, requires_grad=True)
    t = torch.randint(0, 256, (384,))
    h2 = h1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)
    b2 = b1.detach().clone().requires_grad_(True)
    z = 1e-3

    logits = F.linear(h1, w1, b1)
    loss_ref = F.cross_entropy(logits, t) + z * torch.logsumexp(logits, dim=-1).pow(2).mean()
    loss_ref.backward()
    loss_fused = FusedChunkedCEFn.apply(h2, w2, b2, t, 96, z)
    loss_fused.backward()

    assert abs(loss_ref.item() - loss_fused.item()) < 1e-6
    assert (h1.grad - h2.grad).abs().max().item() < 1e-6
    assert (w1.grad - w2.grad).abs().max().item() < 1e-5
    assert (b1.grad - b2.grad).abs().max().item() < 1e-5


def test_ban_nul_sampler_and_generation():
    scores = torch.full((4, 256), -5.0)
    scores[:, 0] = 10.0  # NUL would win argmax without the ban
    scores[:, 65] = 5.0
    greedy = PixelForCausalLM._sample_byte(scores, temperature=0.0, top_k=0, ban_nul=True)
    assert (greedy != 0).all()
    sampled = PixelForCausalLM._sample_byte(
        scores.repeat(200, 1), temperature=1.0, top_k=0, ban_nul=True
    )
    assert (sampled != 0).all()

    torch.manual_seed(1)
    cfg = PixelConfig(
        hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
        local_kernel_size=4, macro_patch=3, coarse_chunk=2, level3_chunk=1,
    )
    m = PixelForCausalLM(cfg).eval()
    px = torch.randint(48, 90, (1, 12, 3), dtype=torch.float32)
    out = m.generate_pixels(px, max_new_pixels=10, temperature=0.0, use_cache=True, ban_nul=True)
    assert (out[:, 12:] != 0).all()


def test_muonclip_limits_qk_spectral_norm():
    torch.manual_seed(2)
    cfg = PixelConfig(
        hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
        local_kernel_size=4, macro_patch=3, coarse_chunk=2, level3_chunk=1,
    )
    m = PixelForCausalLM(cfg)
    opt = HybridMuonAdamW(m, muon_lr=0.04, adam_lr=3e-3, muon_clip=0.5)
    assert opt._clip_params, "no QK params collected for MuonClip"
    x = torch.randint(0, 256, (2, 36, 3), dtype=torch.float32)
    m(pixel_values=x, labels=x, chunked_loss_bytes=128).loss.backward()
    opt.step()
    for name, p in opt._clip_params:
        sn = torch.linalg.matrix_norm(p.detach().float(), ord=2).item()
        assert sn <= 0.6, f"{name} spectral norm {sn} exceeds clip tolerance"
    opt.override_resume_hyperparams(muon_clip=0.25)
    assert opt.muon_clip == 0.25
