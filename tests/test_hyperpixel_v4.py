import torch

from pixel import PixelConfig, PixelForCausalLM, preset_config, encode_text


def _tiny_v4_config(**overrides) -> PixelConfig:
    kw = dict(
        macro_patch=3,
        coarse_chunk=2,
        level3_chunk=1,
        adaptive_pool=True,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        local_hidden_size=32,
        local_num_layers=1,
        ngram_table_size=64,
        skip_ngram=True,
        engram_gate=True,
        coarse_loops=3,
        coarse_max_loops=6,
        loop_rectified=True,
        last_loop_kv=True,
        ngpt_coarse=True,
        coarse_swa_window=8,
        dms_kv=True,
        coarse_mhc=True,
        coarse_attn_res=True,
        mtp_horizon=2,
        moe_num_experts=4,
        moe_top_k=2,
        moe_latent_dim=32,
        moe_expert_ffn=64,
        moe_shared_ffn=64,
        dflash_enabled=True,
        dflash_dim=32,
        dflash_layers=1,
        dflash_block_size=4,
        gated_attn=True,
        value_residual=True,
        canon_layers=True,
        ouro_loop_loss=True,
        ouro_kl_weight=0.02,
    )
    kw.update(overrides)
    return PixelConfig(**kw)


def test_v4_forward_backward_all_gradients_flow():
    torch.manual_seed(0)
    cfg = _tiny_v4_config()
    model = PixelForCausalLM(cfg)
    model.train()
    x = torch.randint(0, 256, (2, 18, 3), dtype=torch.long)
    out = model(x, labels=x, chunked_loss_bytes=32)
    assert torch.isfinite(out.loss), f"non-finite loss: {out.loss}"
    out.loss.backward()

    # Verify gradients reach every v4 breakthrough parameter
    assert model.ouro_exit_head.weight.grad is not None
    assert model.ouro_exit_head.bias.grad is not None
    has_attn_gate_grad = False
    has_v_res_grad = False
    has_canon_a_grad = False
    has_canon_c_grad = False
    for idx, blk in enumerate(model.coarse_blocks):
        if blk.attn_gate.weight.grad is not None and blk.attn_gate.weight.grad.abs().sum() > 0:
            has_attn_gate_grad = True
        if idx > 0 and blk.v_res_gate is not None and blk.v_res_gate.grad is not None:
            has_v_res_grad = True
        if blk.canon_a.conv.weight.grad is not None:
            has_canon_a_grad = True
        if blk.canon_c.conv.weight.grad is not None:
            has_canon_c_grad = True
    assert has_attn_gate_grad, "Gated Attention received no gradient"
    assert has_v_res_grad, "Value Residual gate received no gradient"
    assert has_canon_a_grad and has_canon_c_grad, "Canon layers received no gradient"


def test_v4_gradient_checkpointing_and_test_time_loop_scaling():
    torch.manual_seed(1)
    cfg = _tiny_v4_config()
    model = PixelForCausalLM(cfg)
    model.gradient_checkpointing_enable()
    model.train()
    x = torch.randint(0, 256, (1, 18, 3), dtype=torch.long)
    out = model(x, labels=x, chunked_loss_bytes=32)
    assert torch.isfinite(out.loss)
    out.loss.backward()

    # Test-time latent compute scaling: run with num_loops=2 and num_loops=5 on same weights
    model.eval()
    with torch.no_grad():
        logits_2 = model(x, num_loops=2).logits
        logits_5 = model(x, num_loops=5).logits
    assert logits_2.shape == logits_5.shape == (1, 18, 3, 256)
    assert torch.isfinite(logits_2).all() and torch.isfinite(logits_5).all()


def test_v4_cached_generation_works():
    torch.manual_seed(2)
    cfg = _tiny_v4_config()
    model = PixelForCausalLM(cfg)
    model.eval()
    prompt = encode_text("hello world").unsqueeze(0)
    with torch.no_grad():
        gen = model.generate_pixels(prompt, max_new_pixels=8, temperature=0.0, use_cache=True)
    assert gen.shape[1] == prompt.shape[1] + 8


def test_300m_v4_moe_254k_preset_meta_and_flags():
    cfg = preset_config("300m_v4_moe_254k")
    assert cfg.max_position_embeddings * 3 == 254016
    assert cfg.rope_theta == 500000.0
    assert cfg.moe_num_experts == 8 and cfg.moe_top_k == 2
    assert cfg.coarse_loops == 3 and cfg.coarse_max_loops == 6
    assert cfg.gated_attn and cfg.value_residual and cfg.canon_layers and cfg.ouro_loop_loss
    with torch.device("meta"):
        m = PixelForCausalLM(cfg)
    total = sum(p.numel() for p in m.parameters())
    assert 330_000_000 < total < 345_000_000
