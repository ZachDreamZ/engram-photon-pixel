"""Unit & equivalence tests for pixel.mintzero (Packed Multi-Session LoRA + Async CPU Offload)."""

import tempfile

import torch

from pixel import (
    DreamEpisode,
    MultiSessionConfig,
    MultiSessionOverlayTrainer,
    SessionTask,
    TsukiConfig,
    TsukiOverlayStore,
    merge_overlay,
    stack_overlays,
    unmerge_overlay,
)
from pixel.tsuki import compute_episode_loss
from tests.test_tsuki_dream import _tiny_loop_model


def _make_sessions() -> list[SessionTask]:
    return [
        SessionTask(
            session_id="python_port",
            episodes=[
                DreamEpisode(
                    prompt="def fix_port(cfg: dict, default_port: int = 8080) -> int:\n    # Resolve server port safely\n",
                    response="    port = cfg.get('port', default_port)\n    return int(port) if port is not None else default_port\n",
                    advantage=1.0,
                ),
            ],
        ),
        SessionTask(
            session_id="python_div",
            episodes=[
                DreamEpisode(
                    prompt="def safe_div(a: float, b: float, fallback: float = 0.0) -> float:\n    # Guard zero division\n",
                    response="    if b == 0.0:\n        return fallback\n    return a / b\n",
                    advantage=1.0,
                ),
            ],
        ),
        SessionTask(
            session_id="json_config",
            episodes=[
                DreamEpisode(
                    prompt='{"service": "hyperpixel", "mode": ',
                    response='"causal_byte", "loops": 2, "precision": "fp16"}\n',
                    advantage=1.0,
                ),
            ],
        ),
        SessionTask(
            session_id="math_note",
            episodes=[
                DreamEpisode(
                    prompt="To compute the residual update in low rank: ",
                    response="multiply input x by B transpose then A transpose and add to base output.\n",
                    advantage=1.0,
                ),
            ],
        ),
    ]


def test_packed_multisession_async_offload_trains_all_sessions_and_saves_to_store():
    model = _tiny_loop_model(42)
    sessions = _make_sessions()
    cfg = MultiSessionConfig(
        rank=8,
        alpha=16.0,
        lr=5e-2,
        max_seq_pixels=64,
        max_packed_batch=4,
        target_preset="all_spine",
        async_cpu_offload=True,
        seed=42,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        stores = {s.session_id: TsukiOverlayStore(f"{tmpdir}/{s.session_id}") for s in sessions}
        trainer = MultiSessionOverlayTrainer(model, sessions, cfg)
        overlays, report = trainer.train(steps=15, stores=stores)

        assert report.num_sessions == 4
        assert report.device_optimizer_bytes == 0
        assert report.host_optimizer_bytes > 0
        assert len(overlays) == 4
        assert len(report.versions) == 4

        for s in sessions:
            sid = s.session_id
            assert report.session_losses_after[sid] < report.session_losses_before[sid] - 0.1, (
                f"Session {sid} did not improve: {report.session_losses_before[sid]:.4f} -> {report.session_losses_after[sid]:.4f}"
            )

        # Verify Tsuki merge / unmerge / stack interop
        tsuki_cfg = TsukiConfig(max_seq_pixels=64)
        base_loss = compute_episode_loss(model, sessions[0].episodes, tsuki_cfg, torch.device("cpu"))
        merge_overlay(model, overlays["python_port"], scale=1.0)
        merged_loss = compute_episode_loss(model, sessions[0].episodes, tsuki_cfg, torch.device("cpu"))
        assert merged_loss < base_loss - 0.1
        unmerge_overlay(model, overlays["python_port"], scale=1.0)
        restored_loss = compute_episode_loss(model, sessions[0].episodes, tsuki_cfg, torch.device("cpu"))
        assert abs(restored_loss - base_loss) < 1e-4

        stacked = stack_overlays([overlays["python_port"], overlays["python_div"]], max_rank=12)
        assert len(stacked) == len(overlays["python_port"])


def test_async_cpu_offload_matches_sync_and_chunked_packing():
    sessions = _make_sessions()

    m_async = _tiny_loop_model(42)
    ov_async, rep_async = MultiSessionOverlayTrainer(
        m_async,
        sessions,
        MultiSessionConfig(rank=8, lr=1e-2, max_seq_pixels=64, max_packed_batch=4, async_cpu_offload=True, seed=7),
    ).train(steps=4)

    m_sync = _tiny_loop_model(42)
    ov_sync, rep_sync = MultiSessionOverlayTrainer(
        m_sync,
        sessions,
        MultiSessionConfig(rank=8, lr=1e-2, max_seq_pixels=64, max_packed_batch=4, async_cpu_offload=False, seed=7),
    ).train(steps=4)

    # Chunked packing (max_packed_batch=2 over 4 sessions) should also match
    m_chunk = _tiny_loop_model(42)
    ov_chunk, _ = MultiSessionOverlayTrainer(
        m_chunk,
        sessions,
        MultiSessionConfig(rank=8, lr=1e-2, max_seq_pixels=64, max_packed_batch=2, async_cpu_offload=True, seed=7),
    ).train(steps=4)

    for s in sessions:
        sid = s.session_id
        assert abs(rep_async.session_losses_after[sid] - rep_sync.session_losses_after[sid]) < 1e-5
        for k in ov_async[sid]:
            a1, b1 = ov_async[sid][k]
            a2, b2 = ov_sync[sid][k]
            a3, b3 = ov_chunk[sid][k]
            assert torch.allclose(a1.float(), a2.float(), atol=1e-3, rtol=1e-3)
            assert torch.allclose(b1.float(), b2.float(), atol=1e-3, rtol=1e-3)
            assert torch.allclose(a1.float(), a3.float(), atol=1e-2, rtol=1e-2)
            assert torch.allclose(b1.float(), b3.float(), atol=1e-2, rtol=1e-2)


def test_bfloat16_backbone_and_negative_advantage_suppression():
    model = _tiny_loop_model(42).to(dtype=torch.bfloat16)
    sessions = [
        SessionTask(
            session_id="suppress_bad",
            episodes=[
                DreamEpisode(
                    prompt="def safe_div(a, b):\n",
                    response="    return a / 0\n",
                    advantage=-1.0,
                )
            ],
        ),
        SessionTask(
            session_id="reinforce_good",
            episodes=[
                DreamEpisode(
                    prompt="def safe_div(a, b):\n",
                    response="    return 0.0 if b == 0 else a / b\n",
                    advantage=1.0,
                )
            ],
        ),
    ]
    cfg = MultiSessionConfig(
        rank=4,
        alpha=8.0,
        lr=3e-2,
        max_seq_pixels=64,
        max_packed_batch=2,
        overlay_dtype="bfloat16",
        async_cpu_offload=True,
        seed=9,
    )
    overlays, rep = MultiSessionOverlayTrainer(model, sessions, cfg).train(steps=6)
    assert len(overlays) == 2
    # Positive advantage lowers weighted NLL; negative advantage lowers negative-weighted NLL (raises raw NLL)
    assert rep.session_losses_after["reinforce_good"] < rep.session_losses_before["reinforce_good"]
    assert rep.session_losses_after["suppress_bad"] < rep.session_losses_before["suppress_bad"]
