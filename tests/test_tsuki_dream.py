"""Unit & mathematical verification tests for pixel.tsuki (O(1)-VRAM continual RL & self-distillation)."""

import tempfile

import torch

from pixel import (
    PixelConfig,
    PixelForCausalLM,
    DreamEpisode,
    TsukiConfig,
    TsukiDreamer,
    TsukiOverlayStore,
    build_canary_nullspace,
    merge_overlay,
    unmerge_overlay,
    stack_overlays,
)
from pixel.tsuki import compute_episode_loss


def _tiny_loop_model(seed: int = 42) -> PixelForCausalLM:
    torch.manual_seed(seed)
    cfg = PixelConfig(
        architecture="hyperpixel",
        macro_patch=4,
        d_local=32,
        local_layers=1,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,  # 1 local + 1 fine + 2 coarse blocks
        num_attention_heads=4,
        num_key_value_heads=2,
        coarse_loops=2,
        coarse_max_loops=4,
        ngpt_coarse=True,
        coarse_mhc=True,
        coarse_swa_pattern="3:1",
        coarse_swa_window=8,
        last_loop_kv=True,
        dms_kv=False,
        mtp_bytes=0,
        hash_ngram_size=64,
        vocab_size=256,
    )
    return PixelForCausalLM(cfg).eval()


CANARY_TEXTS = [
    "def fibonacci(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
    "The quick brown fox jumps over the lazy dog in the quiet sunlit valley every morning.\n",
]

EPISODES = [
    DreamEpisode(
        prompt="def fix_port(cfg: dict, default_port: int = 8080) -> int:\n    # Resolve server port safely\n",
        response="    port = cfg.get('port', default_port)\n    return int(port) if port is not None else default_port\n",
        advantage=1.0,
        kind="correction",
    ),
    DreamEpisode(
        prompt="def safe_div(a: float, b: float, fallback: float = 0.0) -> float:\n    # Guard zero division\n",
        response="    if b == 0.0:\n        return fallback\n    return a / b\n",
        advantage=1.0,
        kind="tool_recovery",
    ),
]

HELD_OUT = [
    DreamEpisode(
        prompt="def fix_host(cfg: dict, default_host: str = '127.0.0.1') -> str:\n    # Resolve server host safely\n",
        response="    host = cfg.get('host', default_host)\n    return str(host) if host is not None else default_host\n",
        advantage=1.0,
    ),
]


def test_canary_nullspace_is_orthonormal_and_covers_spine():
    model = _tiny_loop_model()
    cfg = TsukiConfig(nullspace_dim=16, canary_protect_rank=16, max_seq_pixels=128, target_preset="all_spine")
    bases, base_lps = build_canary_nullspace(model, CANARY_TEXTS, cfg, torch.device("cpu"))
    assert len(bases) >= 4  # local + fine + mid + coarse
    assert len(base_lps) >= 1
    for name, q in bases.items():
        gram = q.t() @ q
        eye = torch.eye(q.size(1))
        assert torch.allclose(gram, eye, atol=1e-4), f"Q not orthonormal for {name}"


def test_tsuki_dream_improves_target_and_heldout_within_canary_kl_budget():
    model = _tiny_loop_model()
    cfg = TsukiConfig(
        nullspace_dim=32,
        canary_protect_rank=16,
        overlay_rank=8,
        ridge_lambda=0.5,
        max_rel_step=0.25,
        max_canary_kl=0.02,
        max_seq_pixels=128,
        target_preset="all_spine",
        overlay_dtype="bfloat16",
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        store = TsukiOverlayStore(tmpdir)
        dreamer = TsukiDreamer(model, cfg)
        ho_before = compute_episode_loss(model, HELD_OUT, cfg, torch.device("cpu"))
        overlay, report = dreamer.dream(EPISODES, CANARY_TEXTS, store=store)

        assert report.promoted is True, f"expected promotion, got: {report}"
        assert overlay is not None
        assert report.target_loss_after < report.target_loss_before - 0.05
        assert report.canary_kl <= cfg.max_canary_kl
        assert report.version is not None

        merge_overlay(model, overlay, scale=1.0)
        ho_after = compute_episode_loss(model, HELD_OUT, cfg, torch.device("cpu"))
        assert ho_after < ho_before, f"expected held-out improvement: {ho_before:.4f} -> {ho_after:.4f}"

        # Verify store load + rollback
        ver, loaded_ov, _meta = store.load()
        assert ver == report.version
        assert set(loaded_ov.keys()) == set(overlay.keys())
        assert store.rollback() is None


def test_o1_accumulator_memory_constant_across_dataset_sizes():
    model = _tiny_loop_model()
    cfg = TsukiConfig(nullspace_dim=24, canary_protect_rank=8, overlay_rank=8, max_seq_pixels=128)
    dreamer = TsukiDreamer(model, cfg)

    _, rep_small = dreamer.dream(EPISODES[:1], CANARY_TEXTS)
    _, rep_large = dreamer.dream(EPISODES * 5, CANARY_TEXTS)

    assert rep_large.total_response_bytes > rep_small.total_response_bytes * 4
    assert rep_large.accumulator_bytes == rep_small.accumulator_bytes
    assert rep_large.overlay_bytes == rep_small.overlay_bytes


def test_merge_unmerge_and_multi_night_stacking():
    model = _tiny_loop_model()
    cfg = TsukiConfig(
        nullspace_dim=24,
        canary_protect_rank=8,
        overlay_rank=8,
        max_rel_step=0.25,
        max_canary_kl=0.02,
        max_seq_pixels=128,
    )
    dreamer = TsukiDreamer(model, cfg)
    ov1, rep1 = dreamer.dream(EPISODES, CANARY_TEXTS)
    assert rep1.promoted and ov1 is not None

    orig_w = {k: v.weight.detach().clone() for k, v in model.named_modules() if k in ov1}
    merge_overlay(model, ov1, scale=1.0)
    for k, w0 in orig_w.items():
        w1 = dict(model.named_modules())[k].weight.detach()
        assert not torch.allclose(w0, w1), f"{k} did not change on merge"

    unmerge_overlay(model, ov1, scale=1.0)
    for k, w0 in orig_w.items():
        w2 = dict(model.named_modules())[k].weight.detach()
        assert torch.allclose(w0, w2, atol=1e-6), f"{k} did not revert cleanly"

    stacked = stack_overlays([ov1, ov1], max_rank=10, dtype=torch.bfloat16)
    for k, (a, b) in stacked.items():
        assert a.shape[1] == 10 and b.shape[0] == 10
