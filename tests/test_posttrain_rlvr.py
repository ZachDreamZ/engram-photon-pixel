import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from pixel import (
    DrGRPOTrainer,
    HybridMuonAdamW,
    PixelConfig,
    PixelForCausalLM,
    RLVRTask,
    ToolCallByteFSM,
    compute_chatml_assistant_mask,
    compute_dr_grpo_advantages,
    encode_text,
    verify_code_rollout,
    verify_rollout,
    verify_tool_call_rollout,
)
from scripts.stream_agentic_corpus import format_kodcode, format_r2egym, format_toolace, format_xlam, format_xlam_irrelevance
from scripts.stream_multimodal_corpus import format_3d_multiview_qa, format_3d_procedural_code, format_cua_step


def _tiny_cfg():
    return PixelConfig(
        macro_patch=3,
        coarse_chunk=2,
        level3_chunk=1,
        hidden_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=96,
        local_hidden_size=24,
        local_num_layers=1,
        max_position_embeddings=64,
        coarse_loops=2,
        loop_rectified=True,
    )


def test_chatml_assistant_loss_masking_full_chunked_and_rlp():
    sample = (
        "<|im_start|>system\nTools: search\n<|im_end|>\n"
        "<|im_start|>user\nFind weather\n<|im_end|>\n"
        "<|im_start|>assistant\n<tool_call>\n{\"name\":\"search\",\"arguments\":{\"q\":\"Bohol\"}}\n</tool_call>\n<|im_end|>"
    )
    px = encode_text(sample).float().unsqueeze(0)
    # Pad to multiple of 6 pixels (18 bytes) for L/18 granularity
    pad_px = (-px.size(1)) % 6
    if pad_px:
        px = torch.cat([px, torch.full((1, pad_px, 3), 10.0)], dim=1)

    mask = compute_chatml_assistant_mask(px)
    assert mask.shape == (1, px.size(1) - 1, 3)
    assert mask[:, :10, :].sum().item() == 0.0  # system prompt bytes masked out
    assert mask.sum().item() > 20.0  # assistant bytes unmasked

    m = PixelForCausalLM(_tiny_cfg()).train()
    loss_full = m(pixel_values=px, labels=px, loss_mask=mask).loss
    loss_chunk = m(pixel_values=px, labels=px, chunked_loss_bytes=64, loss_mask=mask).loss
    loss_rlp = m.compute_rlp_loss(pixel_values=px, labels=px, loss_mask=mask)
    assert torch.isfinite(loss_full) and torch.isfinite(loss_chunk) and torch.isfinite(loss_rlp)
    assert abs(float(loss_full.detach()) - float(loss_chunk.detach())) < 1e-4
    loss_chunk.backward()


def test_tool_call_byte_fsm_and_constrained_generation():
    prefix = "<|im_start|>assistant\n<tool_call>\n"
    fsm = ToolCallByteFSM(list(prefix.encode("utf-8")))
    assert fsm.in_tool_call is True
    assert fsm.started_json is False

    scores = torch.zeros(1, 256)
    masked = fsm.mask_logits(scores)
    assert masked[0, ord("a")].item() == float("-inf")
    assert masked[0, ord("{")].item() == 0.0

    for ch in '{"name": "calc", "arguments": {"x": 1}}':
        fsm.advance(ord(ch))
    assert fsm.finished_json is True
    for ch in "</tool_call>":
        fsm.advance(ord(ch))
    assert fsm.in_tool_call is False

    m = PixelForCausalLM(_tiny_cfg()).eval()
    txt = m.generate_text(prefix, max_new_pixels=4, temperature=0.0, constrain_tool_call=True)
    assert isinstance(txt, str) and len(txt) > len(prefix)


def test_toolrl_verifier_dr_grpo_and_ngrpo():
    t_call = RLVRTask(prompt="u", expected_tool="get_weather", expected_args={"city": "Manila"})
    good = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Manila"}}\n</tool_call>'
    wrong_args = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n</tool_call>'
    bad_json = '<tool_call>\n{"name": "get_weather", "arguments": {bad}\n</tool_call>'

    assert verify_tool_call_rollout(good, t_call) == 1.0
    assert 0.5 < verify_tool_call_rollout(wrong_args, t_call) < 1.0
    assert verify_tool_call_rollout(bad_json, t_call) < 0.0

    t_irrel = RLVRTask(prompt="hi", expected_tool=None)
    assert verify_tool_call_rollout("Hello! How can I help?", t_irrel) == 1.0
    assert verify_tool_call_rollout(good, t_irrel) == -0.5

    # Dr. GRPO skips solved zero-variance, uses NGRPO on all-fail, and centers mixed rewards
    assert compute_dr_grpo_advantages([1.0, 1.0, 1.0]) is None
    assert compute_dr_grpo_advantages([-0.5, -0.5]) == [-0.25, -0.25]
    adv_mix = compute_dr_grpo_advantages([1.0, 0.0])
    assert adv_mix == [0.5, -0.5]


def test_dr_grpo_trainer_and_train_cli_rlvr(tmp_path):
    m = PixelForCausalLM(_tiny_cfg())
    opt = HybridMuonAdamW(m, muon_lr=1e-3, adam_lr=1e-3)
    trainer = DrGRPOTrainer(m, opt, group_size=2, max_new_pixels=4, constrain_tool_call=True)
    task = RLVRTask(
        prompt="<|im_start|>user\n2+2?\n<|im_end|>\n<|im_start|>assistant\n",
        expected_tool="calc",
        expected_args={"expr": "2+2"},
    )
    stats = trainer.step(task)
    assert "mean_reward" in stats and "loss" in stats

    # Also test train.py --rlvr-manifest CLI
    manifest = tmp_path / "rlvr.jsonl"
    manifest.write_text(json.dumps({"prompt": task.prompt, "expected_tool": "calc", "expected_args": {"expr": "2+2"}}) + "\n")
    out_dir = tmp_path / "rlvr_run"
    import train
    train.main([
        "--preset", "l18",
        "--hidden-size", "48",
        "--layers", "2",
        "--heads", "4",
        "--ctx", "108",
        "--rlvr-manifest", str(manifest),
        "--rlvr-group-size", "2",
        "--rlvr-max-pixels", "3",
        "--steps", "1",
        "--log-every", "1",
        "--output-dir", str(out_dir),
    ])
    assert (out_dir / "last" / "train_state.pt").is_file()


def test_new_agentic_and_cua_formatters():
    xlam_txt = format_xlam({
        "query": "Check weather in Cebu",
        "tools": '[{"name": "weather", "parameters": {"city": "str"}}]',
        "answers": '[{"name": "weather", "arguments": {"city": "Cebu"}}]',
    })
    assert xlam_txt and "<tool_call>" in xlam_txt and '"city": "Cebu"' in xlam_txt

    irrel_txt = format_xlam_irrelevance({"query": "Tell me a joke", "tools": "[]", "answers": "[]"})
    assert irrel_txt and "<tool_call>" not in irrel_txt

    tace_txt = format_toolace({
        "system": "Sys",
        "conversations": [{"from": "user", "value": "Hi"}, {"from": "tool", "value": "ok"}, {"from": "assistant", "value": "Done"}],
    })
    assert tace_txt and "<tool_response>" in tace_txt

    cua_txt = format_cua_step("Click Submit", "Button is at (500, 300).", "computer_use", {"action": "click", "x": 500, "y": 300}, ["step 1"])
    assert "<tool_call>" in cua_txt and '"x": 500' in cua_txt


def test_code_rlvr_execution_verifier_and_dr_grpo():
    t_code = RLVRTask(
        prompt="<|im_start|>user\nWrite add(a, b)\n<|im_end|>\n<|im_start|>assistant\n",
        task_type="code",
        test_code="assert add(2, 3) == 5\nassert add(-1, 1) == 0",
        timeout_s=2.0,
    )
    good = "```python\ndef add(a, b):\n    return a + b\n```"
    bad_logic = "```python\ndef add(a, b):\n    return a - b\n```"
    bad_syntax = "```python\ndef add(a, b):\n    return (\n```"
    infinite_loop = "```python\nwhile True: pass\n```"

    assert verify_rollout(good, t_code) == 1.0
    assert verify_code_rollout(bad_logic, t_code) == -0.10
    assert verify_code_rollout(bad_syntax, t_code) == -0.5
    assert verify_code_rollout(infinite_loop, RLVRTask(prompt="p", task_type="code", test_code="assert True", timeout_s=0.2)) == -0.35

    m = PixelForCausalLM(_tiny_cfg())
    opt = HybridMuonAdamW(m, muon_lr=1e-3, adam_lr=1e-3)
    trainer = DrGRPOTrainer(m, opt, group_size=2, max_new_pixels=4)
    stats = trainer.step(t_code)
    assert "mean_reward" in stats and "loss" in stats


def test_multiview_3d_vision_and_corpus(tmp_path):
    from PIL import Image
    import train

    cfg = _tiny_cfg()
    cfg.vision_enabled = True
    cfg.vision_hidden_size = 24
    cfg.vision_num_layers = 1
    cfg.vision_num_heads = 4
    cfg.vision_intermediate_size = 48
    cfg.vision_patch_size = 14
    cfg.vision_pool_size = 2
    cfg.vision_image_size = 28

    m = PixelForCausalLM(cfg).eval()
    mv_imgs = torch.rand(2, 3, 3, 28, 28) * 255.0
    vis_tokens = m.encode_images(mv_imgs)
    assert vis_tokens.ndim == 3 and vis_tokens.size(0) == 2 and vis_tokens.size(2) == cfg.hidden_size

    p0 = tmp_path / "v0.jpg"
    p1 = tmp_path / "v1.jpg"
    Image.new("RGB", (28, 28), (200, 50, 50)).save(p0)
    Image.new("RGB", (28, 28), (50, 50, 200)).save(p1)
    man = tmp_path / "mm3d.jsonl"
    rows = [
        {"images": [str(p0), str(p1)], "text": format_3d_multiview_qa("A red-blue cube.", "front + side")},
        {"image": str(p0), "text": format_3d_procedural_code("Make a cube OBJ", "print('v 0 0 0')")},
    ]
    man.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    corpus = train.MultimodalCorpus(str(man), ctx_bytes=108, image_size=28, val_frac=0.5, seed=7)
    pix_b, img_b = corpus.sample(2)
    assert pix_b.shape == (2, 36, 3)
    assert img_b.ndim == 5 and img_b.shape[0] == 2 and img_b.shape[2:] == (3, 28, 28)


def test_coding_and_3d_formatters():
    kc = format_kodcode({"question": "Return x*2", "solution": "def f(x): return x*2", "test": "assert f(3) == 6"})
    assert kc and "def f(x)" in kc and "assert f(3) == 6" in kc

    r2e = format_r2egym({"messages": [{"role": "user", "content": "Fix bug"}, {"role": "tool", "content": "1 failed"}, {"role": "assistant", "content": "Patched"}]})
    assert r2e and "<tool_response>" in r2e

    mv = format_3d_multiview_qa("A wooden chair.", "elevation 30")
    assert "wooden chair" in mv and "<|im_start|>assistant" in mv

    p3d = format_3d_procedural_code("Create a sphere", "import math")
    assert "```python" in p3d


def test_prompt_alignment_assistant_fsm_and_ref_kl():
    from pixel import PixelConfig, PixelForCausalLM, encode_prompt_aligned, ToolCallByteFSM
    from pixel.posttrain import DrGRPOTrainer

    # 1) ChatML prompt ending mod-3 != 0 aligns cleanly with ZERO trailing NUL bytes
    chat = "<|im_start|>system\nOnly emit <tool_call> when needed.\n<|im_end|>\n<|im_start|>user\nHi!\n<|im_end|>\n<|im_start|>assistant\n"
    assert len(chat.encode("utf-8")) % 3 != 0
    px, lpad = encode_prompt_aligned(chat)
    assert lpad == 0
    raw = bytes(px.reshape(-1).tolist())
    assert len(raw) % 3 == 0 and raw.endswith(b"<|im_start|>assistant\n") and b"\x00" not in raw

    # Plain unaligned text left-pads rather than right-padding NULs at the end
    px2, lpad2 = encode_prompt_aligned("hello")
    assert lpad2 == 1 and px2.shape == (2, 3) and int(px2[-1, -1]) == ord("o")

    # 2) ToolCallByteFSM must NOT latch onto <tool_call> mentioned in system prompt
    fsm = ToolCallByteFSM(list(raw))
    assert not fsm.in_tool_call
    for b in b"<tool_call>":
        fsm.advance(b)
    assert fsm.in_tool_call

    # 3) DrGRPOTrainer creates a frozen reference model when kl_beta > 0
    cfg = PixelConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64, max_position_embeddings=64, use_engram=False)
    m = PixelForCausalLM(cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    tr = DrGRPOTrainer(m, opt, kl_beta=0.05)
    assert tr.ref_model is not None
    assert all(not p.requires_grad for p in tr.ref_model.parameters())


def test_tir_calc_verifier_and_safe_eval():
    from pixel import RLVRTask, safe_eval_calc_expr, verify_tir_calc_rollout, verify_rollout

    assert safe_eval_calc_expr("(12 + 9) / (7 - 4)") == 7.0
    assert safe_eval_calc_expr("2 ** 100") is None  # bounded exponent guard
    assert safe_eval_calc_expr("__import__('os').system('id')") is None  # AST-safe guard

    task = RLVRTask(
        prompt="Solve 7x - 9 = 4x + 12",
        expected_tool="calc",
        expected_args={"required_nums": ["7", "4", "9", "12"]},
        task_type="tir_calc",
        expected_value=7.0,
    )
    good = '<think>3x = 21</think><tool_call>{"name": "calc", "arguments": {"expr": "(12 + 9) / (7 - 4)"}}</tool_call>'
    drift = '<think>3x = 21</think><tool_call>{"name": "calc", "arguments": {"expr": "(13 + 9) / (7 - 4)"}}</tool_call>'
    assert verify_rollout(good, task) == 1.0
    assert verify_tir_calc_rollout(drift, task) < 0.5
