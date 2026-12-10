import pytest
import torch
from pixel import PixelConfig, PixelForCausalLM


def test_forward_loss():
    cfg = PixelConfig(
        hidden_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=96,
        max_position_embeddings=24,
    )
    model = PixelForCausalLM(cfg)
    x = torch.randint(0, 256, (2, 18, 3)).float()
    out = model(pixel_values=x, labels=x)
    assert out.logits.shape == (2, 18, 3, 256)
    assert out.loss.ndim == 0


@pytest.mark.parametrize(
    "macro_patch,coarse_chunk,level3_chunk,seq_len,use_hash",
    [
        (1, 1, 1, 10, False),
        (3, 1, 1, 12, True),
        (3, 2, 1, 13, True),
        (3, 2, 2, 12, True),
        (3, 2, 2, 17, True),
        (3, 2, 2, 24, False),
        (4, 2, 2, 20, True),
    ],
)
def test_strict_causality(macro_patch, coarse_chunk, level3_chunk, seq_len, use_hash):
    """Verify perturbing byte (p, c) never affects any logit predicting byte <= (p, c),
    across 1-level Ultra, 2-level L/18 PHOTON, and 3-level L/36 Engram-PHOTON (with & without hash n-grams)."""
    torch.manual_seed(0)
    cfg = PixelConfig(
        hidden_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=64,
        max_position_embeddings=32,
        macro_patch=macro_patch,
        coarse_chunk=coarse_chunk,
        level3_chunk=level3_chunk,
        use_hash_ngrams=use_hash,
    )
    model = PixelForCausalLM(cfg).eval()
    x = torch.randint(0, 256, (2, seq_len, 3)).float()
    with torch.no_grad():
        base = model(pixel_values=x).logits
        assert base.shape == (2, seq_len, 3, 256)
        base_flat = base[:, :-1].reshape(2, -1, 256)
        for target_byte in (3, 4, 5, 6, 8, 9, 12, 17, 18, 35, 36, 37, seq_len * 3 - 1):
            if target_byte >= seq_len * 3:
                continue
            x2 = x.clone()
            p, c = divmod(target_byte, 3)
            x2[:, p, c] = (x2[:, p, c] + 77) % 256
            alt_flat = model(pixel_values=x2).logits[:, :-1].reshape(2, -1, 256)
            k_max = target_byte - 3
            diff = (base_flat[:, : k_max + 1] - alt_flat[:, : k_max + 1]).abs().max().item()
            assert diff == 0.0, f"Causality violation (mp={macro_patch}, c2={coarse_chunk}, c3={level3_chunk}, T={seq_len}) at byte {target_byte}: {diff}"


@pytest.mark.parametrize("level3_chunk,prompt_len", [(1, 6), (1, 11), (2, 12), (2, 15), (2, 23)])
def test_photon_cached_generation_equivalence(level3_chunk, prompt_len):
    """Verify 2-level (L/18) and 3-level (L/36) Engram-PHOTON KV-cached generation matches uncached forward() identically."""
    torch.manual_seed(7)
    cfg = PixelConfig(
        hidden_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=64,
        max_position_embeddings=48,
        macro_patch=3,
        coarse_chunk=2,
        level3_chunk=level3_chunk,
        share_kv=True,
        use_hash_ngrams=True,
    )
    model = PixelForCausalLM(cfg).eval()
    prefix = torch.randint(32, 126, (2, prompt_len, 3)).float()
    gen_cached = model.generate_pixels(prefix, max_new_pixels=13, temperature=0.0, top_k=0, use_cache=True)
    gen_uncached = model.generate_pixels(prefix, max_new_pixels=13, temperature=0.0, top_k=0, use_cache=False)
    assert torch.equal(gen_cached, gen_uncached), f"Cached vs uncached mismatch (c3={level3_chunk}, prompt={prompt_len})"


def test_gradient_checkpointing():
    cfg = PixelConfig(
        hidden_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=24,
        macro_patch=3,
        coarse_chunk=2,
        level3_chunk=2,
    )
    model = PixelForCausalLM(cfg)
    model.gradient_checkpointing_enable()
    model.train()
    x = torch.randint(0, 256, (2, 18, 3)).float()
    loss = model(pixel_values=x, labels=x).loss
    loss.backward()
    assert model.byte_embed.weight.grad is not None
    assert model.ngram_embed.tables[0].weight.grad is not None


def test_legacy_compatibility():
    cfg = PixelConfig(
        hidden_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=96,
        max_position_embeddings=12,
        architecture="legacy",
    )
    model = PixelForCausalLM(cfg)
    x = torch.randint(0, 256, (2, 12, 3)).float()
    out = model(pixel_values=x, labels=x)
    assert out.logits.shape == (2, 12, 3, 256)
    assert out.loss.ndim == 0


def test_generate_and_save_reload(tmp_path):
    cfg = PixelConfig(
        hidden_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=32,
        macro_patch=3,
        coarse_chunk=2,
        level3_chunk=2,
    )
    model = PixelForCausalLM(cfg).eval()
    prefix = torch.randint(32, 126, (1, 14, 3)).float()
    gen = model.generate_pixels(prefix, max_new_pixels=6, temperature=0.0, top_k=0)
    assert gen.shape == (1, 20, 3)

    text = model.generate_text("Hello world, Engram-PHOTON L/36!", max_new_pixels=5, temperature=0.0, top_k=0)
    assert isinstance(text, str) and len(text) >= 12

    save_dir = tmp_path / "pixel-ckpt"
    model.save_pretrained(save_dir)
    reloaded = PixelForCausalLM.from_pretrained(save_dir).eval()
    with torch.no_grad():
        diff = (model(pixel_values=prefix).logits - reloaded(pixel_values=prefix).logits).abs().max().item()
    assert diff < 1e-5


def test_engram_gate_causality_and_cache():
    """Verify optional DeepSeek Engram context-aware gate preserves 0.000000 causality and bit-exact cache."""
    torch.manual_seed(11)
    cfg = PixelConfig(
        hidden_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=64,
        max_position_embeddings=48,
        macro_patch=3,
        coarse_chunk=2,
        level3_chunk=2,
        use_hash_ngrams=True,
        out_ngram_skip=True,
        engram_gate=True,
    )
    model = PixelForCausalLM(cfg).eval()
    x = torch.randint(32, 126, (2, 15, 3)).float()
    with torch.no_grad():
        base = model(pixel_values=x).logits[:, :-1].reshape(2, -1, 256)
        x2 = x.clone()
        x2[:, 7, 1] = (x2[:, 7, 1] + 55) % 256
        alt = model(pixel_values=x2).logits[:, :-1].reshape(2, -1, 256)
        k_max = (7 * 3 + 1) - 3
        assert (base[:, : k_max + 1] - alt[:, : k_max + 1]).abs().max().item() == 0.0

    gen_cached = model.generate_pixels(x, max_new_pixels=10, temperature=0.0, top_k=0, use_cache=True)
    gen_uncached = model.generate_pixels(x, max_new_pixels=10, temperature=0.0, top_k=0, use_cache=False)
    assert torch.equal(gen_cached, gen_uncached)


def test_hybrid_muon_adamw_optimizer():
    """Verify HybridMuonAdamW parameter partitioning, state memory savings, descent, and AdamW switching."""
    from pixel import HybridMuonAdamW

    torch.manual_seed(0)
    cfg = PixelConfig(
        hidden_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=64,
        max_position_embeddings=32,
    )
    model = PixelForCausalLM(cfg)
    opt = HybridMuonAdamW(model, muon_lr=0.04, adam_lr=3e-3, ns_steps=3)

    total_p = sum(p.numel() for p in model.parameters())
    assert len(opt.muon_params) > 0 and len(opt.adam_params) > 0
    assert opt.optimizer_state_bytes() < total_p * 8 * 0.70

    x = torch.randint(32, 126, (2, 12, 3)).float()
    init_loss = model(pixel_values=x, labels=x).loss.item()
    for _ in range(5):
        opt.zero_grad()
        loss = model(pixel_values=x, labels=x).loss
        loss.backward()
        opt.step()
    mid_loss = model(pixel_values=x, labels=x).loss.item()
    assert mid_loss < init_loss

    opt.switch_to_adamw()
    assert opt.switched and opt.muon is None
    for _ in range(3):
        opt.zero_grad()
        loss = model(pixel_values=x, labels=x).loss
        loss.backward()
        opt.step()
    end_loss = model(pixel_values=x, labels=x).loss.item()
    assert end_loss < mid_loss


@pytest.mark.parametrize("preset", ["l72", "l48"])
def test_ultra_compressed_presets_causality_and_cache(preset):
    """Verify Engram-PHOTON L/72 (1,152x KV) and L/48 (768x KV) presets have 0.000000 causality and bit-exact cache."""
    from pixel import preset_config

    torch.manual_seed(19)
    cfg = preset_config(
        preset,
        hidden_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    model = PixelForCausalLM(cfg).eval()
    x = torch.randint(32, 126, (2, 27, 3)).float()
    with torch.no_grad():
        base = model(pixel_values=x).logits[:, :-1].reshape(2, -1, 256)
        x2 = x.clone()
        x2[:, 14, 2] = (x2[:, 14, 2] + 63) % 256
        alt = model(pixel_values=x2).logits[:, :-1].reshape(2, -1, 256)
        k_max = (14 * 3 + 2) - 3
        assert (base[:, : k_max + 1] - alt[:, : k_max + 1]).abs().max().item() == 0.0

    gen_c = model.generate_pixels(x[:, :20], max_new_pixels=12, temperature=0.0, top_k=0, use_cache=True)
    gen_u = model.generate_pixels(x[:, :20], max_new_pixels=12, temperature=0.0, top_k=0, use_cache=False)
    assert torch.equal(gen_c, gen_u)


def test_chunked_cross_entropy_exact_equivalence():
    """Verify pure-PyTorch chunked_loss_bytes produces identical loss and gradients to full logits."""
    torch.manual_seed(0)
    cfg = PixelConfig(
        hidden_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=32,
    )
    m_full = PixelForCausalLM(cfg)
    m_chunk = PixelForCausalLM(cfg)
    m_chunk.load_state_dict(m_full.state_dict())

    x = torch.randint(0, 256, (2, 18, 3)).float()
    out_full = m_full(pixel_values=x, labels=x)
    out_full.loss.backward()

    out_chunk = m_chunk(pixel_values=x, labels=x, chunked_loss_bytes=32)
    assert out_chunk.logits is None
    out_chunk.loss.backward()

    assert abs(out_full.loss.item() - out_chunk.loss.item()) < 1e-5
    for (n, p1), (_, p2) in zip(m_full.named_parameters(), m_chunk.named_parameters()):
        if p1.grad is not None:
            diff = (p1.grad - p2.grad).abs().max().item()
            assert diff < 1e-4, f"Gradient mismatch in {n}: {diff}"


def test_any_gpu_runtime_helpers():
    """Verify device detection, AMP config, and dynamic INT8 inference quantization."""
    from pixel import detect_device, get_amp_config, quantize_int8_dynamic, preset_config

    dev, backend = detect_device()
    assert backend in ("cuda", "rocm", "directml", "mps", "xpu", "cpu")
    amp_ctx, scaler, dtype = get_amp_config(dev, backend)
    with amp_ctx():
        cfg = preset_config("l72", hidden_size=48, num_hidden_layers=4, num_attention_heads=4, intermediate_size=64)
        model = PixelForCausalLM(cfg)
        x = torch.randint(0, 256, (1, 12, 3)).float()
        out = model(pixel_values=x)
        assert out.logits.shape == (1, 12, 3, 256)

    q_model = quantize_int8_dynamic(model)
    with torch.no_grad():
        q_out = q_model(pixel_values=x)
    assert q_out.logits.shape == (1, 12, 3, 256)


def test_portable_adamw_exact_equivalence_and_zero_lerp(monkeypatch):
    """Verify PortableAdamW matches torch.optim.AdamW (<1e-6) without ever calling aten::lerp."""
    from pixel import PortableAdamW

    torch.manual_seed(0)
    w_ref = torch.randn(32, 32, requires_grad=True)
    w_port = w_ref.detach().clone().requires_grad_(True)
    b_ref = torch.randn(32, requires_grad=True)
    b_port = b_ref.detach().clone().requires_grad_(True)

    opt_ref = torch.optim.AdamW([w_ref, b_ref], lr=3e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    opt_port = PortableAdamW([w_port, b_port], lr=3e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

    for step in range(10):
        g_w = torch.randn(32, 32)
        g_b = torch.randn(32)
        w_ref.grad, b_ref.grad = g_w.clone(), g_b.clone()
        opt_ref.step()

        # Assert PortableAdamW never calls lerp_ or lerp (DirectML CPU fallback trigger)
        def _forbid(*args, **kwargs):
            raise AssertionError("PortableAdamW must not call aten::lerp!")

        with monkeypatch.context() as mp:
            mp.setattr(torch.Tensor, "lerp_", _forbid)
            mp.setattr(torch.Tensor, "lerp", _forbid)
            w_port.grad, b_port.grad = g_w.clone(), g_b.clone()
            opt_port.step()

    assert (w_ref - w_port).abs().max().item() < 1e-6
    assert (b_ref - b_port).abs().max().item() < 1e-6


def test_int8_kv_cache_quantization_l72():
    """Verify pure-PyTorch INT8 KV-cache stores int8+fp16 scales, halves FP16 KV memory, and stays accurate."""
    from pixel import preset_config

    torch.manual_seed(23)
    cfg = preset_config(
        "l72",
        hidden_size=96,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=64,
    )
    model = PixelForCausalLM(cfg).eval()

    # Check coarse block produces int8 + fp16 scale KV tensors and accurate attention output
    c_in = torch.randn(1, 16, 96)
    with torch.no_grad():
        out_fp, kvs_fp = model._run_coarse(c_in, kv_quant="none")
        out_q, kvs_q = model._run_coarse(c_in, kv_quant="int8")

    kv0 = kvs_q[0]
    assert len(kv0) == 4
    assert kv0[0].dtype == torch.int8 and kv0[2].dtype == torch.int8
    assert kv0[1].dtype == torch.float16 and kv0[3].dtype == torch.float16
    fp16_bytes = sum(t.numel() * 2 for t in kvs_fp[0])
    int8_bytes = sum(t.numel() * t.element_size() for t in kv0)
    assert int8_bytes < fp16_bytes * 0.65
    assert (out_fp - out_q).abs().max().item() < 0.05

    # End-to-end cached generation with kv_quant="int8"
    prefix = torch.randint(32, 126, (1, 30, 3)).float()
    gen_q = model.generate_pixels(prefix, max_new_pixels=12, temperature=0.0, top_k=0, use_cache=True, kv_quant="int8")
    assert gen_q.shape == (1, 42, 3)


def test_portable_adamw_loads_torch_adamw_checkpoint():
    """Verify pre-f173694 checkpoints saved with torch.optim.AdamW resume cleanly into PortableAdamW."""
    from pixel import PortableAdamW

    torch.manual_seed(5)
    p1 = torch.randn(16, 16, requires_grad=True)
    p2 = p1.detach().clone().requires_grad_(True)
    opt_old = torch.optim.AdamW([p1], lr=3e-3, weight_decay=0.01)
    for _ in range(3):
        p1.grad = torch.randn_like(p1)
        opt_old.step()

    import copy
    sd = copy.deepcopy(opt_old.state_dict())
    opt_new = PortableAdamW([p2], lr=3e-3, weight_decay=0.01)
    opt_new.load_state_dict(sd)
    p2.data.copy_(p1.data)

    g = torch.randn_like(p1)
    p1.grad = g.clone()
    p2.grad = g.clone()
    opt_old.step()
    opt_new.step()
    assert (p1 - p2).abs().max().item() < 1e-6


def test_short_prompt_cached_handoff_bit_exact_l72():
    """Prompts shorter than min_cached_pix (24 px for L/72) must warm up to 24 px
    and hand off bit-exactly into _generate_photon_cached (including kv_quant='int8')."""
    from pixel import preset_config
    torch.manual_seed(0)
    cfg = preset_config("l72", hidden_size=48, num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=96)
    model = PixelForCausalLM(cfg).eval()
    short_prompt = torch.randint(32, 126, (1, 5, 3), dtype=torch.float32)  # 5 px < 24 px

    ref = model.generate_pixels(short_prompt, max_new_pixels=30, temperature=0.0, use_cache=False)
    cached = model.generate_pixels(short_prompt, max_new_pixels=30, temperature=0.0, use_cache=True, kv_quant="none")
    assert torch.equal(ref, cached), "short-prompt cached handoff diverged from uncached reference"

    # Also verify INT8 KV-cache runs cleanly on short prompts via handoff
    cached_int8 = model.generate_pixels(short_prompt, max_new_pixels=30, temperature=0.0, use_cache=True, kv_quant="int8")
    assert cached_int8.shape == ref.shape


def test_polar_express_2step_and_cautious_wd_zero_lerp(monkeypatch):
    from pixel import HybridMuonAdamW, zeropower_via_polar_express

    torch.manual_seed(0)
    g = torch.randn(32, 64)
    q = zeropower_via_polar_express(g, steps=2)
    assert q.shape == g.shape and torch.isfinite(q).all()
    sv2 = torch.linalg.svdvals(q)
    sv5 = torch.linalg.svdvals(zeropower_via_polar_express(g, steps=5))
    assert float(sv2.min()) > 0.1 and float(sv2.max()) < 2.2
    assert float(sv5.min()) > 0.7 and float(sv5.max()) < 1.25

    def _forbid(*_a, **_kw):
        raise AssertionError("lerp must not be called in PortableAdamW / Polar Express Muon")

    monkeypatch.setattr(torch.Tensor, "lerp_", _forbid)
    monkeypatch.setattr(torch.Tensor, "lerp", _forbid)
    monkeypatch.setattr(torch, "lerp", _forbid)

    cfg = PixelConfig(hidden_size=48, num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=64)
    m = PixelForCausalLM(cfg)
    opt = HybridMuonAdamW(m, muon_lr=0.04, adam_lr=3e-3, polar_express=True, ns_steps=2, cautious_wd=True)
    x = torch.randint(0, 256, (2, 18, 3), dtype=torch.float32)
    m(pixel_values=x, labels=x).loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)


def test_zero_warmup_cached_decode_all_boundaries(monkeypatch):
    from pixel import preset_config

    for preset in ("l72", "l36", "l18"):
        torch.manual_seed(42)
        cfg = preset_config(preset, hidden_size=48, num_hidden_layers=4, num_attention_heads=4, max_position_embeddings=96)
        m = PixelForCausalLM(cfg).eval()
        for t0 in (1, 2, 3, 5, 12, 23, 24):
            x = torch.randint(32, 126, (1, t0, 3), dtype=torch.float32)
            ref = m.generate_pixels(x, max_new_pixels=26, temperature=0.0, use_cache=False)
            monkeypatch.setattr(m, "_forward_hyperpixel", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("uncached forward called")))
            got = m.generate_pixels(x, max_new_pixels=26, temperature=0.0, use_cache=True, kv_quant="none")
            monkeypatch.undo()
            assert torch.equal(ref, got), f"zero-warmup mismatch preset={preset} t0={t0}"


def test_int4_kv_cache_quantization_l72():
    from pixel import preset_config

    torch.manual_seed(7)
    cfg = preset_config("l72", hidden_size=96, num_hidden_layers=4, num_attention_heads=4, max_position_embeddings=128)
    m = PixelForCausalLM(cfg).eval()
    c3 = torch.randn(1, 16, 96)
    out_fp32, kvs_fp32 = m._run_coarse(c3, kv_quant="none")
    out_int4, kvs_int4 = m._run_coarse(c3, kv_quant="int4")

    kv0 = kvs_int4[0]
    assert len(kv0) == 4 and kv0[0].dtype == torch.uint8 and kv0[1].dtype == torch.float16
    b_fp32 = sum(t.numel() * t.element_size() for t in kvs_fp32[0])
    b_int4 = sum(t.numel() * t.element_size() for t in kv0)
    assert b_int4 < b_fp32 * 0.20, f"expected INT4 KV < 0.20x FP32, got {b_int4}/{b_fp32}"
    assert float((out_fp32 - out_int4).detach().abs().max()) < 0.35

    prompt = torch.randint(32, 126, (1, 5, 3), dtype=torch.float32)
    gen = m.generate_pixels(prompt, max_new_pixels=24, temperature=0.0, use_cache=True, kv_quant="int4")
    assert gen.shape == (1, 29, 3)
