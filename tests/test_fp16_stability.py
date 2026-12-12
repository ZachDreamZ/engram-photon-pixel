import torch

from pixel.configuration_pixel import PixelConfig
from pixel.modeling_pixel import (
    CoarseLRAttnRes,
    FusedChunkedCEFn,
    PixelForCausalLM,
    RMSNorm,
    SinkhornCoarseMHC,
    _fp32_normalize,
)
from train import parse_args


def test_fp32_normalize_prevents_fp16_overflow():
    # Values around 1e3 square to 1e6 > 65504 (fp16 max), which overflows raw F.normalize in fp16
    x = torch.full((2, 8, 64), 1000.0, dtype=torch.float16, requires_grad=True)
    y = _fp32_normalize(x)
    assert y.dtype == torch.float16
    assert torch.isfinite(y).all()
    norms = y.float().norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-2)
    y.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_rmsnorm_mhc_attnres_fp16_stability():
    norm = RMSNorm(32).half()
    x = (torch.randn(2, 6, 32, dtype=torch.float16) * 1000.0).detach().requires_grad_(True)
    y = norm(x)
    assert y.dtype == torch.float16 and torch.isfinite(y).all()
    y.sum().backward()
    assert torch.isfinite(x.grad).all()

    mhc = SinkhornCoarseMHC(n_streams=4).half()
    streams = torch.randn(2, 4, 4, 32, dtype=torch.float16, requires_grad=True)
    mixed, x_in = mhc.mix_in(streams)
    out = mhc.mix_out(mixed, x_in * 10.0)
    assert out.dtype == torch.float16 and torch.isfinite(out).all()
    out.sum().backward()
    assert torch.isfinite(streams.grad).all()

    attn_res = CoarseLRAttnRes(d_model=32, rank=8).half()
    hist = [(torch.randn(2, 4, 32, dtype=torch.float16) * 50.0).detach().requires_grad_(True) for _ in range(3)]
    res = attn_res(hist)
    assert res.dtype == torch.float16 and torch.isfinite(res).all()
    res.sum().backward()
    assert all(torch.isfinite(h.grad).all() for h in hist)


def test_fused_chunked_ce_returns_fp32_loss_for_fp16_inputs():
    flat_h = (torch.randn(64, 32, dtype=torch.float16) * 20.0).detach().requires_grad_(True)
    w = (torch.randn(256, 32, dtype=torch.float16) * 0.5).detach().requires_grad_(True)
    b = torch.zeros(256, dtype=torch.float16, requires_grad=True)
    flat_t = torch.randint(0, 256, (64,))
    loss = FusedChunkedCEFn.apply(flat_h, w, b, flat_t, 16, 1e-4)
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(flat_h.grad).all()
    assert torch.isfinite(w.grad).all()
    assert torch.isfinite(b.grad).all()


def test_hyperpixel_full_fp16_forward_backward_and_rlp():
    cfg = PixelConfig(
        architecture="hyperpixel",
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        macro_patch=2,
        coarse_chunk=2,
        level3_chunk=1,
        coarse_loops=2,
        ngpt_coarse=True,
        coarse_mhc=True,
        coarse_attn_res=True,
        adaptive_pool=True,
    )
    model = PixelForCausalLM(cfg).half()
    pv = torch.randint(0, 256, (2, 24, 3), dtype=torch.float16)

    out = model(pixel_values=pv, labels=pv, chunked_loss_bytes=16, z_loss=1e-4)
    assert out.loss.dtype == torch.float32
    assert torch.isfinite(out.loss)
    out.loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad in {name}"

    model.zero_grad(set_to_none=True)
    rlp_loss = model.compute_rlp_loss(pv, pv, chunked_loss_bytes=16, z_loss=1e-4, rlp_weight=0.1)
    assert torch.isfinite(rlp_loss)
    rlp_loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite RLP grad in {name}"


def test_train_cli_compile_flag():
    args = parse_args(["--data", "dummy.txt", "--compile", "--no-grad-checkpoint"])
    assert args.compile is True
    assert args.no_grad_checkpoint is True
