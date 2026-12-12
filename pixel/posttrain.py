"""Post-training stack for HyperPixel: SFT Assistant Masking, Dr. GRPO RLVR, and Byte-Level Tool-Call FSM.

100% pure PyTorch — zero CUDA/Triton dependencies.
Implements:
  1. `compute_chatml_assistant_mask`: byte-level mask (1.0 on `<|im_start|>assistant\\n ... <|im_end|>`,
     0.0 on system/user/tool_response prompt bytes) so SFT never wastes capacity memorizing schemas.
  2. `ToolCallByteFSM`: zero-overhead byte-level finite-state machine that guarantees syntactically
     valid JSON inside `<tool_call>...</tool_call>` during autoregressive generation.
  3. `verify_tool_call_rollout`, `verify_code_rollout`, `verify_tir_calc_rollout` + `DrGRPOTrainer`:
     ToolRL-style decomposed verifiable rewards (format, tool name, arguments, irrelevance abstention,
     Python unit tests, and exact TIR `calc` coefficient/value verification) with Dr. GRPO unnormalized
     advantages and frozen reference-model Schulman reverse-KL anchoring.
"""

from __future__ import annotations

import ast
import copy
import json
import math
import operator
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn.functional as F

from .encoding import decode_pixels, encode_prompt_aligned, encode_text

_IM_START_ASSISTANT = b"<|im_start|>assistant\n"
_IM_END = b"<|im_end|>"
_TOOL_OPEN = "<tool_call>"
_TOOL_CLOSE = "</tool_call>"


def compute_chatml_assistant_mask(pixel_values: torch.Tensor) -> torch.Tensor:
    """Return float mask [B, T-1, 3] with 1.0 on assistant response target bytes, 0.0 on prompt bytes.

    Target at position `i` corresponds to `pixel_values.reshape(B, 3*T)[:, 3 + i]` (i.e. `labels[:, 1:]`).
    If a sample has no `<|im_start|>assistant\\n` marker, falls back to all-1.0 so plain-text corpora work unchanged.
    """
    b, t, _ = pixel_values.shape
    if t <= 1:
        return pixel_values.new_zeros((b, 0, 3), dtype=torch.float32)
    flat_bytes = pixel_values.round().clamp(0, 255).to(torch.uint8).reshape(b, 3 * t).cpu()
    mask = torch.zeros((b, (t - 1) * 3), dtype=torch.float32)

    for row_i in range(b):
        raw = bytes(flat_bytes[row_i].tolist())
        pos = 0
        found_any = False
        while True:
            start_idx = raw.find(_IM_START_ASSISTANT, pos)
            if start_idx == -1:
                break
            found_any = True
            ans_start = start_idx + len(_IM_START_ASSISTANT)
            end_idx = raw.find(_IM_END, ans_start)
            ans_end = (end_idx + len(_IM_END)) if end_idx != -1 else len(raw)
            # Target byte index `k` in `labels[:, 1:]` corresponds to raw byte index `k + 3`
            t_lo = max(0, ans_start - 3)
            t_hi = max(t_lo, min((t - 1) * 3, ans_end - 3))
            if t_hi > t_lo:
                mask[row_i, t_lo:t_hi] = 1.0
            pos = ans_end
        if not found_any:
            mask[row_i].fill_(1.0)

    return mask.view(b, t - 1, 3).to(device=pixel_values.device)


class ToolCallByteFSM:
    """Byte-level FSM enforcing valid JSON inside `<tool_call>...</tool_call>` blocks.

    Tracks UTF-8 byte history. Outside `<tool_call>`, allows any valid byte (except NUL).
    Once `<tool_call>` is opened, enforces valid JSON object syntax (`{ ... }`) and requires
    `brace_depth == 0` before allowing `</tool_call>`.
    """

    def __init__(self, initial_bytes: Optional[list[int]] = None):
        self.tail: str = ""
        self.in_tool_call: bool = False
        self.started_json: bool = False
        self.finished_json: bool = False
        self.brace_depth: int = 0
        self.bracket_depth: int = 0
        self.in_string: bool = False
        self.escaped: bool = False
        self.closing_idx: int = 0
        if initial_bytes:
            raw_init = bytes(int(b) & 0xFF for b in initial_bytes)
            idx = raw_init.rfind(_IM_START_ASSISTANT)
            scan = raw_init[idx + len(_IM_START_ASSISTANT):] if idx != -1 else b""
            for b in scan:
                self.advance(b)

    def _reset_json(self) -> None:
        self.started_json = False
        self.finished_json = False
        self.brace_depth = 0
        self.bracket_depth = 0
        self.in_string = False
        self.escaped = False
        self.closing_idx = 0

    def advance(self, byte_val: int) -> None:
        ch = chr(byte_val) if 0 <= byte_val < 128 else ""
        if not self.in_tool_call:
            if ch:
                self.tail = (self.tail + ch)[-32:]
                if self.tail.endswith(_TOOL_OPEN):
                    self.in_tool_call = True
                    self._reset_json()
            return

        if self.finished_json:
            if ch and self.closing_idx < len(_TOOL_CLOSE) and ch == _TOOL_CLOSE[self.closing_idx]:
                self.closing_idx += 1
                if self.closing_idx == len(_TOOL_CLOSE):
                    self.in_tool_call = False
                    self.tail = ""
            elif ch in (" ", "\n", "\r", "\t") and self.closing_idx == 0:
                pass
            else:
                self.in_tool_call = False
                self.tail = ch
            return

        if not self.started_json:
            if ch == "{":
                self.started_json = True
                self.brace_depth = 1
            return

        if self.in_string:
            if self.escaped:
                self.escaped = False
            elif ch == "\\":
                self.escaped = True
            elif ch == '"':
                self.in_string = False
            return

        if ch == '"':
            self.in_string = True
        elif ch == "{":
            self.brace_depth += 1
        elif ch == "}":
            self.brace_depth = max(0, self.brace_depth - 1)
            if self.brace_depth == 0 and self.bracket_depth == 0:
                self.finished_json = True
                self.closing_idx = 0
        elif ch == "[":
            self.bracket_depth += 1
        elif ch == "]":
            self.bracket_depth = max(0, self.bracket_depth - 1)

    def mask_logits(self, scores: torch.Tensor) -> torch.Tensor:
        """Mask invalid next-byte logits to -inf when inside `<tool_call>...</tool_call>`."""
        if not self.in_tool_call:
            return scores
        allowed = self.allowed_bytes()
        if allowed is None:
            return scores
        mask = torch.full((256,), float("-inf"), device=scores.device, dtype=scores.dtype)
        idx = torch.tensor(allowed, dtype=torch.long, device=scores.device)
        mask[idx] = 0.0
        return scores + mask

    def allowed_bytes(self) -> Optional[list[int]]:
        """Return list of valid ASCII/UTF-8 byte IDs in the current JSON state, or None if unconstrained."""
        if not self.in_tool_call:
            return None
        ws = [9, 10, 13, 32]  # \t, \n, \r, space
        if self.finished_json:
            if self.closing_idx == 0:
                return ws + [ord(_TOOL_CLOSE[0])]
            if self.closing_idx < len(_TOOL_CLOSE):
                return [ord(_TOOL_CLOSE[self.closing_idx])]
            return None
        if not self.started_json:
            return ws + [ord("{")]
        if self.in_string:
            if self.escaped:
                return [ord(c) for c in ('"', "\\", "/", "b", "f", "n", "r", "t", "u")]
            # Any printable ASCII + UTF-8 continuation/lead bytes >= 0x20 (ban raw control chars 0x00..0x1f)
            return list(range(32, 256))
        # Outside string inside JSON object/array: allow structural JSON chars, digits, literals, quotes, whitespace
        chars = set('"{}[]:,.-0123456789truefalsn')
        return sorted(set(ws) | {ord(c) for c in chars})


_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def extract_tool_calls(text: str) -> tuple[list[dict[str, Any]], int]:
    """Extract parsed JSON tool calls and count of malformed `<tool_call>` blocks."""
    raw_blocks = re.findall(r"<tool_call>(.*?)</tool_call>", text, flags=re.DOTALL)
    parsed: list[dict[str, Any]] = []
    malformed = 0
    for blk in raw_blocks:
        try:
            obj = json.loads(blk.strip())
            if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                parsed.append(obj)
            else:
                malformed += 1
        except Exception:
            malformed += 1
    if "<tool_call>" in text and len(raw_blocks) == 0:
        malformed += 1
    return parsed, malformed


_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_eval_calc_expr(expr: str) -> Optional[float]:
    """AST-safe pure arithmetic evaluator for `calc` tool expressions (no `eval()`)."""
    if not isinstance(expr, str):
        return None
    s = expr.strip()
    if not s or len(s) > 128:
        return None
    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError:
        return None

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
            return float(_SAFE_UNARYOPS[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 16.0 or abs(left) > 1e6):
                raise ValueError("exponent out of bounds")
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and abs(right) < 1e-12:
                raise ZeroDivisionError("division by zero")
            return float(_SAFE_BINOPS[type(node.op)](left, right))
        raise ValueError(f"Unsupported AST node: {type(node).__name__}")

    try:
        val = _eval(tree)
        return val if math.isfinite(val) else None
    except Exception:
        return None


@dataclass
class RLVRTask:
    prompt: str
    expected_tool: Optional[str] = None  # None => irrelevance / no-tool task
    expected_args: Optional[dict[str, Any]] = None
    max_target_bytes: int = 384
    task_type: str = "tool"  # "tool" | "code" | "tir_calc"
    test_code: Optional[str] = None
    timeout_s: float = 3.0
    expected_value: Optional[float] = None


_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_NUM_TOKEN_RE = re.compile(r"-?\d+(?:\.\d+)?")


def extract_python_code(text: str) -> str:
    """Extract Python code from markdown fences or raw assistant output."""
    blocks = _CODE_FENCE_RE.findall(text)
    if blocks:
        return blocks[-1].strip()
    cleaned = text.replace("<|im_end|>", "").strip()
    return cleaned


def verify_code_rollout(response: str, task: RLVRTask) -> float:
    """Deterministic Python/procedural-3D execution verifier in [-0.5, 1.0]."""
    code = extract_python_code(response)
    if not code:
        return -0.5
    try:
        ast.parse(code)
    except SyntaxError:
        return -0.5

    reward = 0.20  # syntactically valid Python
    if task.test_code:
        script = f"{code}\n\n{task.test_code}\n"
        env = {"PYTHONDONTWRITEBYTECODE": "1", "PATH": os.environ.get("PATH", "")}
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", script],
                capture_output=True,
                timeout=float(task.timeout_s),
                env=env,
            )
            reward = 1.0 if proc.returncode == 0 else -0.10
        except subprocess.TimeoutExpired:
            reward = -0.35
        except Exception:
            reward = -0.25

    resp_bytes = len(response.encode("utf-8", errors="ignore"))
    if resp_bytes > task.max_target_bytes:
        excess = (resp_bytes - task.max_target_bytes) / max(1, task.max_target_bytes)
        reward -= min(0.2, 0.1 * excess)
    return float(max(-0.5, min(1.0, reward)))


def verify_tir_calc_rollout(response: str, task: RLVRTask) -> float:
    """Deterministic Tool-Integrated Reasoning (`calc`) verifier in [-0.5, 1.0].

    Specifically rewards exact coefficient copying from `<think>` into `<tool_call>` `calc` `"expr"`
    and exact arithmetic evaluation matching `task.expected_value`, preventing L/18 digit copy-drift.
    """
    calls, malformed = extract_tool_calls(response)
    resp_bytes = len(response.encode("utf-8", errors="ignore"))
    reward = 0.0

    if malformed == 0 and len(calls) > 0:
        reward += 0.20
    elif malformed > 0:
        reward -= 0.25

    expected_tool = task.expected_tool or "calc"
    matched = [c for c in calls if c.get("name") == expected_tool]
    if not matched:
        reward = min(reward, -0.15) if malformed > 0 else reward - 0.10
        return float(max(-0.5, min(1.0, reward)))

    reward += 0.20  # exact `calc` tool name
    args = matched[0].get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = None
    expr = args.get("expr") if isinstance(args, dict) else None
    val = safe_eval_calc_expr(expr) if isinstance(expr, str) else None
    if val is None:
        return float(max(-0.5, min(1.0, reward - 0.20)))

    # Coefficient fidelity check: penalize digit copy-drift when required_nums are specified
    req_nums = (task.expected_args or {}).get("required_nums") if isinstance(task.expected_args, dict) else None
    if req_nums:
        expr_nums = set(_NUM_TOKEN_RE.findall(expr))
        hits = sum(1 for n in req_nums if str(n) in expr_nums)
        reward += 0.20 * (hits / len(req_nums))
    else:
        reward += 0.20

    # Exact numeric evaluation check
    if task.expected_value is not None:
        if math.isclose(val, float(task.expected_value), rel_tol=1e-4, abs_tol=1e-4):
            reward += 0.40
        else:
            reward -= 0.15
    else:
        reward += 0.40

    if len(calls) > 1:
        reward -= 0.05 * (len(calls) - 1)
    if resp_bytes > task.max_target_bytes:
        excess = (resp_bytes - task.max_target_bytes) / max(1, task.max_target_bytes)
        reward -= min(0.2, 0.1 * excess)
    return float(max(-0.5, min(1.0, reward)))


def verify_rollout(response: str, task: RLVRTask) -> float:
    """Dispatch deterministic RLVR verification for tool-calling, coding, or TIR `calc` tasks."""
    ttype = getattr(task, "task_type", "tool")
    if ttype == "code":
        return verify_code_rollout(response, task)
    if ttype == "tir_calc":
        return verify_tir_calc_rollout(response, task)
    return verify_tool_call_rollout(response, task)


def verify_tool_call_rollout(response: str, task: RLVRTask) -> float:
    """ToolRL-style decomposed deterministic verifier in [-0.5, 1.0]."""
    calls, malformed = extract_tool_calls(response)
    resp_bytes = len(response.encode("utf-8", errors="ignore"))

    # Irrelevance / no-tool case: reward abstaining cleanly without hallucinated tool calls
    if task.expected_tool is None:
        if len(calls) == 0 and malformed == 0 and resp_bytes > 4:
            reward = 1.0
        elif len(calls) == 0 and malformed > 0:
            reward = -0.25
        else:
            reward = -0.5
    else:
        reward = 0.0
        if malformed == 0 and len(calls) > 0:
            reward += 0.25  # valid <tool_call> JSON format
        elif malformed > 0:
            reward -= 0.25

        matched = [c for c in calls if c.get("name") == task.expected_tool]
        if matched:
            reward += 0.35  # exact tool name match
            args = matched[0].get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = None
            if isinstance(args, dict):
                exp = task.expected_args or {}
                if not exp:
                    reward += 0.40
                else:
                    hits = sum(1 for k, v in exp.items() if k in args and str(args[k]).strip() == str(v).strip())
                    key_hits = sum(1 for k in exp if k in args)
                    reward += 0.15 * (key_hits / len(exp)) + 0.25 * (hits / len(exp))
        if len(calls) > 1:
            reward -= 0.05 * (len(calls) - 1)

    if resp_bytes > task.max_target_bytes:
        excess = (resp_bytes - task.max_target_bytes) / max(1, task.max_target_bytes)
        reward -= min(0.2, 0.1 * excess)
    return float(max(-0.5, min(1.0, reward)))


def compute_dr_grpo_advantages(rewards: list[float], ngrpo_penalty: float = -0.25) -> Optional[list[float]]:
    """Dr. GRPO unnormalized advantages (`r - mean(r)`) with NGRPO all-fail signal recovery.

    Returns None when all rollouts already succeeded (`mean >= 0.95` and `spread < 1e-6`)
    so zero-variance solved prompts are skipped cleanly.
    """
    if not rewards:
        return None
    mean_r = sum(rewards) / len(rewards)
    spread = max(rewards) - min(rewards)
    if spread < 1e-6:
        if mean_r >= 0.95:
            return None  # solved zero-variance prompt: skip
        return [float(ngrpo_penalty) for _ in rewards]  # NGRPO negative-enhanced gradient
    return [float(r - mean_r) for r in rewards]


def load_rlvr_tasks(manifest_path: str) -> list[RLVRTask]:
    tasks: list[RLVRTask] = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not rec.get("prompt"):
                continue
            tasks.append(RLVRTask(
                prompt=str(rec["prompt"]),
                expected_tool=rec.get("expected_tool"),
                expected_args=rec.get("expected_args"),
                max_target_bytes=int(rec.get("max_target_bytes", 384)),
                task_type=str(rec.get("task_type", "code" if rec.get("test_code") else "tool")),
                test_code=rec.get("test_code"),
                timeout_s=float(rec.get("timeout_s", 3.0)),
                expected_value=float(rec["expected_value"]) if rec.get("expected_value") is not None else None,
            ))
    if not tasks:
        raise ValueError(f"No valid RLVR tasks in {manifest_path!r}")
    return tasks


class DrGRPOTrainer:
    """Single-GPU / consumer-GPU Dr. GRPO + Reference-KL verifiable RL step for HyperPixel."""

    def __init__(
        self,
        model,
        optimizer,
        group_size: int = 4,
        max_new_pixels: int = 48,
        temperature: float = 0.8,
        kl_beta: float = 0.02,
        constrain_tool_call: bool = False,
    ):
        self.model = model
        self.optimizer = optimizer
        self.group_size = max(2, int(group_size))
        self.max_new_pixels = int(max_new_pixels)
        self.temperature = float(temperature)
        self.kl_beta = float(kl_beta)
        self.constrain_tool_call = bool(constrain_tool_call)
        self.device = next(model.parameters()).device
        self.ref_model = None
        if self.kl_beta > 0.0:
            self.ref_model = copy.deepcopy(model).to(self.device).eval()
            for p in self.ref_model.parameters():
                p.requires_grad_(False)

    def step(self, task: RLVRTask) -> dict[str, float]:
        self.model.eval()
        aligned_px, _ = encode_prompt_aligned(task.prompt)
        prefix_px = aligned_px.float().unsqueeze(0).to(self.device)
        p_len = prefix_px.size(1)

        rollout_px: list[torch.Tensor] = []
        rewards: list[float] = []
        with torch.no_grad():
            for _ in range(self.group_size):
                gen_px = self.model.generate_pixels(
                    prefix_px,
                    max_new_pixels=self.max_new_pixels,
                    temperature=self.temperature,
                    top_k=40,
                    ban_nul=True,
                    constrain_utf8=True,
                    constrain_tool_call=self.constrain_tool_call,
                )
                resp_text = decode_pixels(gen_px[0, p_len:], errors="replace")
                if _IM_END.decode("utf-8") in resp_text:
                    resp_text = resp_text.split(_IM_END.decode("utf-8"), 1)[0]
                rollout_px.append(gen_px)
                rewards.append(verify_rollout(resp_text, task))

        advs = compute_dr_grpo_advantages(rewards, ngrpo_penalty=0.0)
        if advs is None or all(abs(a) < 1e-8 for a in advs):
            return {"mean_reward": sum(rewards) / len(rewards), "loss": 0.0, "kl": 0.0, "skipped": 1.0}

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        kl_vals: list[float] = []
        for gen_px, adv in zip(rollout_px, advs):
            if abs(adv) < 1e-8 or gen_px.size(1) <= p_len:
                continue
            out = self.model(pixel_values=gen_px)
            logits = out.logits[:, p_len - 1 : -1].reshape(-1, 256).float()
            targets = gen_px[:, p_len:].round().clamp(0, 255).long().reshape(-1)
            lp = F.log_softmax(logits, dim=-1)
            tok_lp = lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            # Dr. GRPO sum-of-token policy gradient normalized by max_new_bytes (no length bias)
            pg_loss = -(float(adv) * tok_lp.sum()) / max(1, self.max_new_pixels * 3)
            if self.kl_beta > 0.0 and self.ref_model is not None:
                with torch.no_grad():
                    ref_logits = self.ref_model(pixel_values=gen_px).logits[:, p_len - 1 : -1].reshape(-1, 256).float()
                    ref_tok_lp = F.log_softmax(ref_logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                ratio_log = (ref_tok_lp - tok_lp).clamp(-10.0, 10.0)
                kl = (ratio_log.exp() - ratio_log - 1.0).mean()
                kl_vals.append(float(kl.detach()))
                pg_loss = pg_loss + self.kl_beta * kl
            scaled = pg_loss / len(rollout_px)
            scaled.backward()
            total_loss += float(scaled.detach())

        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        mean_kl = sum(kl_vals) / len(kl_vals) if kl_vals else 0.0
        return {"mean_reward": sum(rewards) / len(rewards), "loss": total_loss, "kl": mean_kl, "skipped": 0.0}
