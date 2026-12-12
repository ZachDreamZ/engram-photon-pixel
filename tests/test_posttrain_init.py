import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import train
from scripts.stream_agentic_corpus import format_glaive, format_hermes, format_opc, format_smoltalk


def test_init_from_starts_fresh_posttrain_step_zero():
    with tempfile.TemporaryDirectory() as tmp:
        corpus_path = os.path.join(tmp, "tiny.txt")
        with open(corpus_path, "w", encoding="utf-8") as f:
            f.write(("Hello agentic world!\n<|im_start|>user\nhi\n<|im_end|>\n" * 80))

        pre_dir = os.path.join(tmp, "pretrain")
        train.main([
            "--data", corpus_path,
            "--preset", "l36",
            "--hidden-size", "64",
            "--layers", "2",
            "--heads", "2",
            "--ctx", "144",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--steps", "3",
            "--save-every", "3",
            "--eval-every", "0",
            "--device", "cpu",
            "--output-dir", pre_dir,
        ])
        assert os.path.isfile(os.path.join(pre_dir, "last", "model.safetensors"))

        post_dir = os.path.join(tmp, "posttrain")
        train.main([
            "--data", corpus_path,
            "--init-from", os.path.join(pre_dir, "last"),
            "--batch-size", "2",
            "--grad-accum", "1",
            "--steps", "2",
            "--lr-muon", "0.01",
            "--lr-adam", "0.001",
            "--save-every", "2",
            "--eval-every", "0",
            "--device", "cpu",
            "--output-dir", post_dir,
        ])
        state = train.read_checkpoint(os.path.join(post_dir, "last"))
        assert state["step"] == 2  # fresh step=0..2, NOT resumed 3+2


def test_cannot_pass_resume_and_init_from():
    with pytest.raises(ValueError, match="Cannot pass both"):
        train.main([
            "--data", "README.md",
            "--resume", "runs/a",
            "--init-from", "runs/b",
        ])


def test_agentic_formatters():
    h = format_hermes({
        "conversations": [
            {"from": "system", "value": "You are a tool agent."},
            {"from": "human", "value": "Check weather"},
            {"from": "gpt", "value": "<tool_call>{\"name\":\"weather\"}</tool_call>"},
            {"from": "tool", "value": "{\"temp\": 28}"},
            {"from": "gpt", "value": "It is 28C."},
        ]
    })
    assert h is not None and "<|im_start|>user" in h and "<tool_response>" in h

    g = format_glaive({
        "system": "SYSTEM: You have tools.",
        "chat": "USER: Calc 2+2\nASSISTANT: <functioncall> {\"name\":\"calc\"}\nFUNCTION RESPONSE: 4\nASSISTANT: The answer is 4.",
    })
    assert g is not None and "<tool_call>" in g and "<tool_response>" in g

    s = format_smoltalk({
        "messages": [
            {"role": "user", "content": "Write fib"},
            {"role": "assistant", "content": "def fib(n): ..."},
        ]
    })
    assert s is not None and "<|im_start|>assistant" in s

    o = format_opc({
        "instruction": "Return sum",
        "output": "def add(a,b): return a+b",
        "testcase": ["assert add(1,2)==3"],
    })
    assert o is not None and "Verification tests" in o
