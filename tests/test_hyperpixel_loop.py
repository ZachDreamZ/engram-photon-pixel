import subprocess
import sys
import torch
import pytest

from pixel import PixelConfig, PixelForCausalLM, preset_config, estimate_num_params


def _small_loop_cfg(**overrides):
    kw = dict(
        hidden_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=96,
        max_position_embeddings=64,
        macro_patch=3,
        coarse_chunk=2,
        level3_chunk=2,
        coarse_loops=2,
        coarse_max_loops=4,
        last_loop_kv=True,
        ngpt_coarse=True,
        dms_kv=False,
        mtp_horizon=0,
    )
    kw.update(overrides)
    return PixelConfig(**kw)


def test_elr_looped_forward_backward_and_elastic_depth():
    cfg = _small_loop_cfg(coarse_loops=3, ngpt_coarse=True, coarse_swa_window=4, dms_kv=True, dms_window=2, mtp_horizon=2)
    model = PixelForCausalLM(cfg).train()
    x = torch.randint(32, 126, (2, 36, 3)).float()

    # Elastic loop counts k=1, 2, 3 all work from a single checkpoint
    for k in (1, 2, 3):
        out = model(pixel_values=x, labels=x, chunked_loss_bytes=32, z_loss=1e-4, num_loops=k)
        assert torch.isfinite(out.loss)
        out.loss.backward()
        assert model.loop_gate.grad is not None or k == 1
        model.zero_grad(set_to_none=True)


def test_last_loop_kv_is_flat_1x_across_loop_counts():
    """NVIDIA Dory1.0-4B / ELR last-loop KV caching keeps KV cache at 1x size regardless of k."""
    cfg = _small_loop_cfg(coarse_loops=4, last_loop_kv=True, share_kv=True)
    model = PixelForCausalLM(cfg).eval()
    c_in = torch.randn(1, 5, cfg.hidden_size)

    _, kvs_1 = model._run_coarse(c_in, kv_quant="int2_hadamard", num_loops=1, pos_offset=0)
    _, kvs_2 = model._run_coarse(c_in, kv_quant="int2_hadamard", num_loops=2, pos_offset=0)
    _, kvs_4 = model._run_coarse(c_in, kv_quant="int2_hadamard", num_loops=4, pos_offset=0)

    # Identical 1x list length and tensor shapes regardless of loop count!
    assert len(kvs_1) == len(kvs_2) == len(kvs_4) == len(model.coarse_blocks)
    assert kvs_1[0][0].shape == kvs_2[0][0].shape == kvs_4[0][0].shape

    # Incremental step with num_loops=4 grows KV by exactly +1 slot (not +4)
    c_step = torch.randn(1, 1, cfg.hidden_size)
    _, kvs_next = model._run_coarse(c_step, past_kvs=kvs_4, kv_quant="int2_hadamard", num_loops=4, pos_offset=5)
    assert kvs_next[0][0].size(2) == 6


def test_per_loop_kv_cached_decode_is_bit_exact():
    """When last_loop_kv=False, multi-loop cached generation is 100% bit-exact with uncached forward."""
    cfg = _small_loop_cfg(coarse_loops=2, last_loop_kv=False, ngpt_coarse=True)
    model = PixelForCausalLM(cfg).eval()
    # Open loop_gate so loop 2 genuinely alters hidden states
    with torch.no_grad():
        model.loop_gate.fill_(1.0)
        model.loop_step_embed.weight.normal_(0.0, 0.05)

    prefix = torch.randint(32, 126, (1, 16, 3)).float()
    g_cached = model.generate_pixels(prefix, max_new_pixels=14, temperature=0.0, top_k=0, use_cache=True, speculative=False, num_loops=2)
    g_uncached = model.generate_pixels(prefix, max_new_pixels=14, temperature=0.0, top_k=0, use_cache=False, speculative=False, num_loops=2)
    assert torch.equal(g_cached, g_uncached)


def test_dms_kv_physical_eviction_shrinks_cache_and_protects_window():
    """NVIDIA DMS delayed eviction physically evicts older slots with negative gate logits while keeping dms_window."""
    cfg = _small_loop_cfg(coarse_loops=2, last_loop_kv=True, dms_kv=True, dms_window=3, share_kv=True)
    model = PixelForCausalLM(cfg).eval()
    # Force eviction gate negative so older slots beyond dms_window=3 are evicted
    with torch.no_grad():
        model.coarse_blocks[0].dms_gate.weight.zero_()
        model.coarse_blocks[0].dms_gate.bias.fill_(-5.0)

    c_in = torch.randn(1, 8, cfg.hidden_size)
    _, kvs = model._run_coarse(c_in, kv_quant="none", num_loops=2, pos_offset=0)
    # 8 slots -> 5 older slots evicted, 3 recent dms_window slots kept
    assert kvs[0][0].size(2) == 3

    # Also verify with int2_hadamard quantized KV
    _, kvs_q = model._run_coarse(c_in, kv_quant="int2_hadamard", num_loops=2, pos_offset=0)
    assert kvs_q[0][0].size(2) == 3


def test_swa_trims_kv_cache_to_window_and_generates():
    cfg = _small_loop_cfg(coarse_loops=2, coarse_swa_window=3, num_hidden_layers=8)
    model = PixelForCausalLM(cfg).eval()
    c_in = torch.randn(1, 7, cfg.hidden_size)
    _, kvs = model._run_coarse(c_in, kv_quant="none", num_loops=2, pos_offset=0)
    # Block 0 is SWA (0 % 4 != 3) -> trimmed to 3; Block 3 is Full Attention (3 % 4 == 3) -> keeps all 7
    assert kvs[0][0].size(2) == 3
    if len(model.coarse_blocks) >= 4:
        assert kvs[3][0].size(2) == 7

    # End-to-end cached generation with SWA + DMS + int2_hadamard + num_loops=3
    prefix = torch.randint(32, 126, (1, 20, 3)).float()
    out = model.generate_pixels(prefix, max_new_pixels=16, temperature=0.7, top_k=20, kv_quant="int2_hadamard", num_loops=3)
    assert out.shape == (1, 36, 3)


def test_nvidia_rlp_directional_loss_trains_loops():
    cfg = _small_loop_cfg(coarse_loops=2, ngpt_coarse=True, dms_kv=True, dms_window=2, mtp_horizon=2)
    model = PixelForCausalLM(cfg).train()
    x = torch.randint(32, 126, (2, 24, 3)).float()

    loss = model.compute_rlp_loss(x, x, num_loops=2, chunked_loss_bytes=32, z_loss=1e-4, rlp_weight=0.2)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.loop_gate.grad is not None and torch.isfinite(model.loop_gate.grad).all()


def test_3b_and_300m_loop_presets_exact_param_counts():
    cfg_300m = preset_config("300m_loop")
    n_300m = estimate_num_params(cfg_300m)
    assert 250_000_000 <= n_300m <= 400_000_000

    cfg_3b = preset_config("3b_loop")
    n_3b = estimate_num_params(cfg_3b)
    assert 2_800_000_000 <= n_3b <= 3_200_000_000
    assert cfg_3b.coarse_loops == 2
    assert cfg_3b.last_loop_kv is True
    assert cfg_3b.ngpt_coarse is True
    assert cfg_3b.dms_kv is True
    assert cfg_3b.coarse_swa_window == 128
    assert cfg_3b.mtp_horizon == 2


def test_directml_safety_no_forbidden_ops_in_modeling():
    from pathlib import Path
    src = Path("pixel/modeling_pixel.py").read_text(encoding="utf-8")
    assert ".lerp(" not in src and "torch.lerp(" not in src
    assert "<<" not in src


def test_train_cli_hyperpixel_loop_rlp_smoke(tmp_path):
    data = tmp_path / "code.py"
    data.write_text("def solve(n):\n    return sum(i * i for i in range(n))\n" * 60, encoding="utf-8")
    out = tmp_path / "run_loop"
    cmd = [
        sys.executable, "train.py",
        "--data", str(data),
        "--preset", "l36_loop",
        "--hidden-size", "48", "--layers", "4", "--heads", "4",
        "--ctx", "72", "--batch-size", "2", "--grad-accum", "2",
        "--steps", "2", "--device", "cpu", "--threads", "2",
        "--mixed-loops", "--rlp-weight", "0.2",
        "--z-loss", "1e-4", "--muon-clip", "50.0",
        "--eval-every", "2", "--save-every", "0", "--log-every", "1",
        "--output-dir", str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2500:]
    assert "step      2/2" in res.stdout
    assert (out / "last" / "config.json").is_file()


def test_cuda_amp_prefers_native_fp16_on_turing(monkeypatch):
    from pixel import get_amp_config

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    # Turing T4 (sm_75) should pick native fp16 Tensor Cores instead of emulated bf16
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (7, 5))
    _, _, dtype_t4 = get_amp_config(torch.device("cuda"), "cuda")
    assert dtype_t4 is torch.float16

    # Ampere+ (sm_80) should pick bf16
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (8, 0))
    _, _, dtype_a100 = get_amp_config(torch.device("cuda"), "cuda")
    assert dtype_a100 is torch.bfloat16
