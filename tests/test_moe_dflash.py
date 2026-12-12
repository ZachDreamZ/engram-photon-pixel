import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from pixel import PixelConfig, PixelForCausalLM, preset_config
from scripts.stream_wisdom_corpus import fmt_openmath, fmt_openthoughts, fmt_synthetic1, fmt_messages


def test_latent_moe_shared_plus_routed_forward_and_aux_loss():
    cfg = PixelConfig(
        macro_patch=3,
        coarse_chunk=2,
        level3_chunk=1,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        local_hidden_size=32,
        local_num_layers=1,
        max_position_embeddings=64,
        moe_num_experts=4,
        moe_top_k=2,
        moe_latent_dim=32,
        moe_expert_ffn=64,
        moe_shared_ffn=64,
        ngpt_coarse=True,
    )
    m = PixelForCausalLM(cfg).train()
    pix = torch.randint(32, 122, (2, 12, 3), dtype=torch.float32)
    out = m(pixel_values=pix, labels=pix)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    # Verify MoE auxiliary load-balance loss was populated
    moe_losses = [blk.moe._last_moe_loss for blk in m.coarse_blocks if blk.moe is not None]
    assert len(moe_losses) > 0 and all(l is not None and torch.isfinite(l) for l in moe_losses)


def test_dflash2_parallel_block_drafter_and_loss():
    cfg = PixelConfig(
        macro_patch=3,
        coarse_chunk=2,
        level3_chunk=1,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        local_hidden_size=32,
        local_num_layers=1,
        max_position_embeddings=64,
        dflash_enabled=True,
        dflash_dim=32,
        dflash_layers=2,
        dflash_block_size=8,
    )
    m = PixelForCausalLM(cfg)
    layer_hiddens = [torch.randn(2, 6, 64) for _ in range(3)]
    targets = torch.randint(0, 256, (2, 8))
    loss = m.dflash.compute_loss(layer_hiddens, targets)
    assert torch.isfinite(loss)
    loss.backward()

    draft_top1, lattice = m.dflash.draft_block(layer_hiddens, targets[:, 0], top_k=2)
    assert draft_top1.shape == (2, 7)
    assert lattice.shape == (2, 7, 2)


def test_2b_a06b_mm_254k_preset_config():
    cfg = preset_config("2b_a0.6b_mm_254k")
    assert cfg.max_position_embeddings * 3 == 254016
    assert cfg.rope_theta == 500000.0
    assert cfg.moe_num_experts == 8 and cfg.moe_top_k == 2
    assert cfg.vision_enabled is True and cfg.vision_pool_size == 4
    assert cfg.image_gen_enabled is True
    assert cfg.dflash_enabled is True


def test_wisdom_formatters():
    assert "<think>" in fmt_openmath({"problem": "1+1?", "generated_solution": "<think>2</think>2"})
    assert "<|im_start|>assistant" in fmt_openthoughts({"system": "Think.", "conversations": [{"from": "user", "value": "Hi"}, {"from": "assistant", "value": "Hello"}]})
    assert fmt_synthetic1({"prompt": "p", "llm_response": "r", "score": 0.5}) is None
    assert "<|im_start|>assistant" in fmt_synthetic1({"prompt": "p", "llm_response": "r", "score": 1.0})
    assert "<|im_start|>user" in fmt_messages({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]})


def test_rectified_loop_norm_stability_and_grad_flow():
    cfg = PixelConfig(
        macro_patch=3,
        coarse_chunk=2,
        level3_chunk=1,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        local_hidden_size=32,
        local_num_layers=1,
        max_position_embeddings=64,
        coarse_loops=4,
        coarse_max_loops=4,
        loop_rectified=True,
        ngpt_coarse=False,
    )
    m = PixelForCausalLM(cfg).train()
    pix = torch.randint(32, 122, (2, 12, 3), dtype=torch.float32)
    out = m(pixel_values=pix, labels=pix)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert preset_config("2b_a0.6b_mm_254k").loop_rectified is True


def test_dflash_joint_training_generation_and_tsuki_moe_targeting():
    from pixel.tsuki import TsukiConfig, _iter_target_linears

    cfg = PixelConfig(
        macro_patch=3,
        coarse_chunk=2,
        level3_chunk=1,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        local_hidden_size=32,
        local_num_layers=1,
        max_position_embeddings=64,
        coarse_loops=3,
        loop_rectified=True,
        moe_num_experts=4,
        moe_top_k=2,
        moe_latent_dim=32,
        moe_expert_ffn=64,
        moe_shared_ffn=64,
        dflash_enabled=True,
        dflash_dim=32,
        dflash_layers=2,
        dflash_block_size=8,
    )
    m = PixelForCausalLM(cfg).train()
    assert m.loop_rectified is True
    pix = torch.randint(32, 122, (2, 12, 3), dtype=torch.float32)
    out = m(pixel_values=pix, labels=pix)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert m.dflash.lm_head.weight.grad is not None and torch.isfinite(m.dflash.lm_head.weight.grad).all()

    txt = m.generate_text("hello", max_new_pixels=4, temperature=0.0)
    assert isinstance(txt, str) and len(txt) >= 5

    targets = _iter_target_linears(m, TsukiConfig(target_preset="coarse_only"))
    assert any("moe.shared_w3" in name for name, _ in targets)


def test_latent_moe_sparse_paths_exact_and_fp16_safe():
    """Verify all 3 sparse LatentMoEFFN paths match exact top-k math, compile fullgraph, and avoid unselected FP16 NaN."""
    import torch.nn.functional as F
    from pixel.modeling_pixel import LatentMoEFFN

    torch.manual_seed(42)
    moe = LatentMoEFFN(dim=32, num_experts=8, top_k=2, latent_dim=24, expert_ffn=48, shared_ffn=48)

    def ref_forward(mod: LatentMoEFFN, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        su, sv = mod.shared_w12(x).chunk(2, dim=-1)
        shared_out = mod.shared_w3(su * F.silu(sv))
        probs = torch.softmax(mod.router(x).float(), dim=-1)
        top_w, top_idx = probs.topk(mod.top_k, dim=-1)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)).to(x.dtype)
        z = mod.latent_in(x).reshape(b * t, -1)
        z = F.rms_norm(z.float(), (z.size(-1),), eps=1e-6).to(z.dtype)
        flat_idx = top_idx.reshape(b * t, mod.top_k)
        flat_w = top_w.reshape(b * t, mod.top_k)
        routed = torch.zeros_like(z)
        for e_id in range(mod.num_experts):
            mask = flat_idx == e_id
            if not mask.any():
                continue
            tok_pos, slot_pos = mask.nonzero(as_tuple=True)
            ze = z.index_select(0, tok_pos)
            u, v = mod.experts_w12[e_id](ze).chunk(2, dim=-1)
            ye = mod.experts_w3[e_id](u * F.silu(v)) * flat_w[tok_pos, slot_pos].unsqueeze(-1)
            routed.index_add_(0, tok_pos, ye.to(routed.dtype))
        routed = F.rms_norm(routed.float(), (routed.size(-1),), eps=1e-6).to(z.dtype)
        return shared_out + mod.latent_out(routed.view(b, t, -1))

    # Path 1: single-token eager decode (n_tok=1, eval)
    moe.eval()
    x1 = torch.randn(1, 1, 32)
    assert torch.allclose(moe(x1), ref_forward(moe, x1), atol=1e-5)

    # Path 2: small batch gather bmm (n_tok=8)
    moe.train()
    x8 = torch.randn(2, 4, 32)
    assert torch.allclose(moe(x8), ref_forward(moe, x8), atol=1e-5)

    # Path 3: training & eval capacity-padded bmm (n_tok=64) + fullgraph torch.compile
    x64 = torch.randn(4, 16, 32)
    moe.eval()
    assert torch.allclose(moe(x64), ref_forward(moe, x64), atol=1e-5)
    moe.train()
    compiled = torch.compile(moe, fullgraph=True)
    y_c = compiled(x64)
    assert torch.isfinite(y_c).all()

    # FP16 inf * 0 = NaN immunity: poison an unselected expert with huge weights
    moe_fp16 = LatentMoEFFN(dim=16, num_experts=8, top_k=2, latent_dim=16, expert_ffn=32, shared_ffn=32).half().eval()
    with torch.no_grad():
        moe_fp16.router.weight.zero_()
        moe_fp16.router.weight[0, 0] = 10.0
        moe_fp16.router.weight[1, 0] = 9.0
        moe_fp16.experts_w12[7].weight.fill_(1000.0)
        moe_fp16.experts_w3[7].weight.fill_(1000.0)
    x_pos = torch.ones(2, 16, 16, dtype=torch.float16)
    y_fp16 = moe_fp16(x_pos)
    assert torch.isfinite(y_fp16).all(), "Unselected expert overflowed and poisoned fp16 output!"
