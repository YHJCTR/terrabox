"""Method-neutral rewards for true-tool Terrabox agentic RL."""
from __future__ import annotations

import json
import os
from typing import Any


def status_from_observation(text: str) -> str:
    raw = str(text or "")
    lowered = raw.lower()
    if not raw:
        return "empty"
    try:
        payload = json.loads(raw)
        if isinstance(payload, dict):
            structured_status = str(payload.get("status") or "").lower()
            if structured_status in {"error", "failed", "failure", "timeout"}:
                return "error"
            if structured_status in {"empty", "none"}:
                return "empty"
    except (TypeError, ValueError):
        pass
    error_markers = (
        "tool execution error",
        "tool execution timeout",
        "traceback",
        "error:",
        "exception",
        "missing required",
        "invalid argument",
        "file not found",
        "no such file",
    )
    if any(marker in lowered for marker in error_markers):
        return "error"
    return "success"


def step_reward(status: str, text: str) -> float:
    if status == "success":
        reward = 0.35
        lowered = str(text or "").lower()
        artifact_markers = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".gpkg", "artifact", "output_path")
        if any(marker in lowered for marker in artifact_markers):
            reward += 0.15
        return min(0.6, reward)
    if status == "empty":
        return -0.2
    return -0.6


def episode_reward(
    tool_calls: list[dict[str, Any]],
    num_turns: int,
    response_tokens: int,
    *,
    excluded_call_indices: set[int] | None = None,
    terminal_grounding: dict[str, Any] | None = None,
) -> tuple[float, dict[str, Any]]:
    excluded = excluded_call_indices or set()
    rewarded_calls = [
        call
        for index, call in enumerate(tool_calls)
        if index not in excluded
        and ("credit_signal" not in call or call.get("credit_signal") is not None)
    ]
    total_calls = len(rewarded_calls)
    unknown_calls = sum(
        1 for call in tool_calls if "credit_signal" in call and call.get("credit_signal") is None
    )
    decoupled_contract = os.environ.get("TERRABOX_DECOUPLED_CONTRACT_PENALTY", "0").strip() in {"1", "true", "yes"}
    contract_fail_calls = sum(
        1
        for call in rewarded_calls
        if str(call.get("credit_outcome_cause") or "") == "spatial_input_contract"
    )
    success_calls = sum(
        1
        for call in rewarded_calls
        if call.get("status") == "success"
        and (decoupled_contract or str(call.get("credit_outcome_cause") or "") != "spatial_input_contract")
    )
    error_calls = sum(1 for call in rewarded_calls if call.get("status") == "error")
    empty_calls = sum(1 for call in rewarded_calls if call.get("status") == "empty")
    artifact_calls = sum(
        1
        for call in rewarded_calls
        if any(
            marker in str(call.get("observation_preview") or "").lower()
            for marker in (".png", ".jpg", ".tif", ".gpkg", "artifact")
        )
    )

    if not tool_calls:
        # In OEA, tasks are tool-use tasks.  A no-tool final answer is normally
        # an early-stop failure, and in GRPO it must not become an attractive
        # local optimum compared with attempting tools.  This remains label-free:
        # it uses only observable behavior, not expected/gold tools.
        reward = -1.0
    elif total_calls == 0:
        # Every executed call was classified as unknown, such as a service or
        # harness failure. A neutral scalar prevents those calls from looking
        # like model errors in the episode reward.
        reward = 0.0
    else:
        success_rate = success_calls / total_calls
        contract_penalty_per_call = 0.20 if decoupled_contract else 0.45
        reward = (
            -0.15
            + 0.75 * success_rate
            - 0.45 * error_calls
            - contract_penalty_per_call * contract_fail_calls
            - 0.20 * empty_calls
        )
        reward += min(0.10, 0.05 * artifact_calls)
        if total_calls > 8:
            reward -= min(0.30, 0.04 * (total_calls - 8))
        if num_turns > 14:
            reward -= 0.10
        if response_tokens > 2500:
            reward -= min(0.10, (response_tokens - 2500) / 15000.0)
    grounding_signal = None if terminal_grounding is None else terminal_grounding.get("signal")
    grounding_confidence = 0.0 if terminal_grounding is None else float(terminal_grounding.get("confidence") or 0.0)
    if grounding_signal is not None and total_calls > 0:
        # Keep the evidence-linked termination signal subordinate to execution
        # credit. Unknown/unparseable observations do not change the reward.
        reward += 0.25 * float(grounding_signal) * grounding_confidence
    reward = max(-1.0, min(1.0, float(reward)))
    breakdown = {
        "score": reward,
        "tool_calls": len(tool_calls),
        "rewarded_tool_calls": total_calls,
        "unknown_tool_calls": unknown_calls,
        "excluded_redundant_calls": len(excluded),
        "reward_informative": total_calls > 0,
        "successful_tool_calls": success_calls,
        "contract_fail_calls": contract_fail_calls,
        "error_tool_calls": error_calls,
        "empty_tool_calls": empty_calls,
        "artifact_calls": artifact_calls,
        "num_turns": num_turns,
        "response_tokens": response_tokens,
        "answer_grounding": terminal_grounding or {
            "signal": None,
            "confidence": 0.0,
            "reason": "not_computed",
        },
    }
    return reward, breakdown
