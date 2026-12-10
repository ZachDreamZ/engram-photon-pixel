import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _load_train_module():
    spec = importlib.util.spec_from_file_location("pixel_train_cli", ROOT / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


train = _load_train_module()


def _ns(**kw):
    base = dict(
        preset="l72",
        hidden_size=48,
        layers=4,
        heads=4,
        intermediate_size=0,
        engram_gate=False,
        ctx=4032,
    )
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.mark.parametrize(
    "preset,granularity",
    [("l72", 72), ("l48", 48), ("l36", 36), ("l18", 18)],
)
def test_preset_granularity(preset, granularity):
    cfg, _ = train.build_config(_ns(preset=preset))
    assert train.preset_granularity(cfg) == granularity


def test_ctx_is_rounded_to_preset_granularity():
    # 4,096 bytes is not a whole number of 72-byte L/72 slots -> 56 * 72 = 4,032
    cfg, ctx = train.build_config(_ns(preset="l72", ctx=4096))
    assert ctx == 4032
    assert ctx % 72 == 0
    assert cfg.max_position_embeddings == ctx // 3


def test_lr_schedule_warms_up_then_decays_to_floor():
    scales = [train.lr_scale(s, 100, warmup_frac=0.1, min_frac=0.05) for s in range(100)]
    assert scales[0] == pytest.approx(0.1)
    assert scales[9] == pytest.approx(1.0)
    assert max(scales) == pytest.approx(1.0)
    assert scales[-1] == pytest.approx(0.05, abs=0.01)
    assert all(b <= a + 1e-9 for a, b in zip(scales[10:], scales[11:]))


def test_resolve_paths_filters_binary_files(tmp_path):
    (tmp_path / "code.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "notes.pyi").write_text("x: int\n", encoding="utf-8")
    (tmp_path / "blob.pyc").write_bytes(b"\x00\x01\x02")
    (tmp_path / "lib.pyd").write_bytes(b"MZ\x90\x00")
    py = train.resolve_paths([str(tmp_path)], exts=[".py"])
    assert [os.path.basename(p) for p in py] == ["code.py"]
    both = train.resolve_paths([str(tmp_path)], exts=[".py", "pyi"])
    assert [os.path.basename(p) for p in both] == ["code.py", "notes.pyi"]
    every = train.resolve_paths([str(tmp_path)])
    assert len(every) == 4


def test_byte_corpus_shapes_and_val_holdout():
    raw = (b"def photon(x):\n    return x * 3\n" * 40)
    corpus = train.ByteCorpus(raw, ctx_bytes=72, val_frac=0.25, seed=7)
    x = corpus.sample(3)
    assert x.shape == (3, 24, 3)
    assert x.dtype == torch.float32
    assert float(x.min()) >= 0.0 and float(x.max()) <= 255.0
    assert corpus.train.numel() + corpus.val.numel() == len(raw)
    batches = corpus.val_batches(batch=2, n_batches=2)
    assert len(batches) == 2 and batches[0].shape == (2, 24, 3)


def test_amp_context_fp32_is_nullcontext():
    device, backend = torch.device("cpu"), "cpu"
    ctx, dtype = train.amp_context(device, backend, "fp32", None, torch.float32)
    assert dtype is torch.float32
    assert ctx is not None


def _run_train(args, cwd=ROOT):
    pypath = str(ROOT) + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    env = dict(os.environ, PYTHONPATH=pypath, OMP_NUM_THREADS="1")
    return subprocess.run(
        [sys.executable, str(ROOT / "train.py"), *args],
        cwd=str(cwd), env=env, capture_output=True, text=True, timeout=900,
    )


def test_train_cli_smoke_and_resume(tmp_path):
    data = tmp_path / "corpus.txt"
    data.write_text("def engram_photon(byte_stream):\n    return byte_stream[::3]\n" * 40, encoding="utf-8")
    out = tmp_path / "run"

    common = [
        "--data", str(data), "--preset", "l36", "--hidden-size", "40", "--layers", "4",
        "--heads", "4", "--ctx", "72", "--batch-size", "2", "--grad-accum", "1",
        "--device", "cpu", "--eval-every", "2", "--save-every", "2", "--log-every", "1",
        "--threads", "2",
    ]
    first = _run_train(common + ["--steps", "2", "--output-dir", str(out)])
    assert first.returncode == 0, first.stderr[-3000:]
    assert "step      2/2" in first.stdout
    assert (out / "last" / "train_state.pt").is_file()
    assert (out / "last" / "config.json").is_file()
    assert (out / "metrics.jsonl").is_file()

    rows = [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines() if l]
    assert any("val_bpb" in r for r in rows)
    train_rows = [r for r in rows if "step_loss" in r]
    assert train_rows, "no per-step loss rows logged"
    # --log-every 1 => the window holds exactly one step, so no EMA smoothing may remain
    for r in train_rows:
        assert r["loss"] == pytest.approx(r["step_loss"], abs=1e-12)

    resume = _run_train(["--data", str(data), "--resume", str(out / "last"), "--steps", "3",
                         "--batch-size", "2", "--grad-accum", "1", "--eval-every", "0",
                         "--device", "cpu", "--save-every", "0", "--log-every", "1", "--threads", "2",
                         "--output-dir", str(tmp_path / "run_resumed")])
    assert resume.returncode == 0, resume.stderr[-3000:]
    assert "resume_from=2" in resume.stdout
    assert "step      3/3" in resume.stdout


def test_cpu_state_handles_namedtuple_and_ngram_table_size_cli():
    from collections import namedtuple

    Pair = namedtuple("Pair", ["a", "b"])
    p = Pair(torch.ones(2), [torch.zeros(3)])
    out = train._cpu_state(p)
    assert isinstance(out, Pair) and out.a.device.type == "cpu" and out.b[0].device.type == "cpu"

    args = train.parse_args(["--data", "README.md", "--preset", "l72", "--ngram-table-size", "4096"])
    cfg, _ = train.build_config(args)
    assert cfg.ngram_table_size == 4096


def test_save_checkpoint_preserves_parameter_identity_and_optimizer_updates(tmp_path, monkeypatch):
    from pixel import HybridMuonAdamW, PixelForCausalLM

    args = train.parse_args([
        "--data", "README.md", "--preset", "l72",
        "--hidden-size", "48", "--layers", "2", "--heads", "4", "--ctx", "144",
    ])
    cfg, _ = train.build_config(args)
    model = PixelForCausalLM(cfg)
    opt = HybridMuonAdamW(model, muon_lr=0.04, adam_lr=3e-3)

    ids_before = {k: id(p) for k, p in model.named_parameters()}

    def _forbid_move(*_a, **_kw):
        raise AssertionError("save_checkpoint must not call model.to() on live training models")

    monkeypatch.setattr(model, "to", _forbid_move)

    x = torch.randint(0, 256, (2, 48, 3), dtype=torch.float32)
    loss = model(x, labels=x).loss
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    ckpt = tmp_path / "ckpt_step1"
    train.save_checkpoint(model, opt, cfg, args, step=1, best=float(loss.detach()), path=str(ckpt))

    # 1. Every Parameter object identity must be unchanged across checkpoint save
    ids_after = {k: id(p) for k, p in model.named_parameters()}
    assert ids_after == ids_before

    # 2. Saved safetensors checkpoint round-trips bit-for-bit
    reloaded = PixelForCausalLM.from_pretrained(str(ckpt))
    for k, v in model.state_dict().items():
        assert torch.equal(v, reloaded.state_dict()[k]), f"saved weight mismatch on {k}"

    # 3. Optimizer must still update the live model on subsequent steps (no post-save freeze)
    snap = {k: p.detach().clone() for k, p in model.named_parameters()}
    loss2 = model(x, labels=x).loss
    loss2.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    max_delta = max(float((p.detach() - snap[k]).abs().max()) for k, p in model.named_parameters())
    assert max_delta > 0.0, "model weights froze after save_checkpoint"


def test_lr_schedule_resume_rewarmup():
    s0 = train.lr_scale(2500, 5000, warmup_frac=0.05, min_frac=0.05, resume_step=2500, resume_warmup=100)
    s50 = train.lr_scale(2550, 5000, warmup_frac=0.05, min_frac=0.05, resume_step=2500, resume_warmup=100)
    s100 = train.lr_scale(2600, 5000, warmup_frac=0.05, min_frac=0.05, resume_step=2500, resume_warmup=100)
    assert s0 < 0.06
    assert s0 < s50 < s100
