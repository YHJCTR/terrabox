"""Terrabox online agent loop for veRL GRPO.

This loop subclasses veRL's generic ``ToolAgentLoop`` and adds two Terrabox-
specific pieces that the stock loop does not provide:

1. episode-level reward derived from real tool execution observations;
2. JSONL traces suitable for later plotting and audit.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

from terrabox.evolution.agent_rl.observability import append_jsonl, trim_process_memory
from terrabox.agent.eval_modes.common import _extract_first_json_object, parse_sft_actions
from terrabox.evolution.agent_rl.rewards import episode_reward
from terrabox.evolution.artifact_credit_rl.credit import redundant_tool_call_indices
from terrabox.evolution.artifact_credit_rl.credit import assess_answer_grounding, state_key
from verl.experimental.agent_loop.agent_loop import AgentLoopOutput, register
from verl.experimental.agent_loop.tool_agent_loop import AgentState, ToolAgentLoop
from verl.experimental.agent_loop.tool_parser import FunctionCall, ToolParser
from verl.utils.ray_utils import get_event_loop


def _validation_safe_reward_metrics(breakdown: dict[str, Any]) -> dict[str, Any]:
    """Keep veRL validation extras scalar while traces retain full detail.

    veRL's validation aggregator applies NumPy mean to non-string extras. Nested
    grounding dictionaries and lists therefore crash validation after a valid
    optimizer step. Preserve scalar metrics here and keep the complete reward
    breakdown in the JSONL episode traces.
    """
    metrics: dict[str, Any] = {}

    def visit(prefix: str, value: Any) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                visit(f"{prefix}.{key}" if prefix else str(key), child)
        elif value is None:
            # veRL batches reward extras by key across sibling rollouts. A
            # missing grounding signal is neutral, and omitting it makes the
            # batch schemas differ when one rollout had no usable observation.
            metrics[prefix] = 0.0
        elif isinstance(value, (bool, int, float, str)):
            metrics[prefix] = value

    visit("", breakdown)
    return metrics


@ToolParser.register("terrabox_sft_json")
class TerraboxSftJsonToolParser(ToolParser):
    """Parse the JSON-actions format used by the Terrabox SFT checkpoint."""

    async def extract_tool_calls(self, responses_ids: list[int], tools=None):
        text = await get_event_loop().run_in_executor(
            None,
            lambda: self.tokenizer.decode(responses_ids, skip_special_tokens=True),
        )
        calls = parse_sft_actions(text)
        if not calls:
            return text, []
        call = calls[0]
        return "", [FunctionCall(name=call["name"], arguments=json.dumps(call["args"], ensure_ascii=False))]


@register("terrabox_tool_agent")
class TerraboxToolAgentLoop(ToolAgentLoop):
    """veRL tool-agent loop with Terrabox episode reward and traces."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        parser_protocols = {"terrabox_sft_json": "sft-json", "hermes": "native"}
        self.tool_protocol = parser_protocols.get(self.tool_parser_name)
        if self.tool_protocol is None:
            raise ValueError(
                "Terrabox online agent loop requires multi_turn.format=terrabox_sft_json or hermes, "
                f"got {self.tool_parser_name}"
            )

    @staticmethod
    def _capture_terminal_action(agent_data) -> None:
        """Record the generated final-answer span and its observed public state."""
        mask = list(getattr(agent_data, "response_mask", []) or [])
        end = len(mask)
        start = end
        while start > 0 and mask[start - 1] == 1:
            start -= 1
        prior_calls = agent_data.extra_fields.get("terrabox_tool_calls") or []
        artifact_ledger = [
            {
                key: call.get(key)
                for key in ("slug", "arguments", "status", "output_artifacts", "artifact_records")
            }
            for call in prior_calls
        ]
        agent_data.extra_fields["terrabox_terminal_action_span"] = {
            "start": start,
            "end": end,
            "state_key": state_key(agent_data.messages, artifact_ledger),
        }

    async def apply_chat_template(self, messages, **kwargs):
        # The Terrabox SFT harness represents tool observations as user turns,
        # prefixed with OBSERVATION, rather than native chat-template tool roles.
        if self.tool_protocol == "sft-json":
            normalized = [
                {
                    **message,
                    "role": "user",
                    "content": f"OBSERVATION:\n{message.get('content', '')}",
                }
                if message.get("role") == "tool"
                else message
                for message in messages
            ]
        else:
            normalized = messages
        return await super().apply_chat_template(normalized, **kwargs)

    async def _handle_pending_state(self, agent_data, sampling_params):
        # This checkpoint learned text-JSON actions from the catalog in its
        # SFT system prompt. Rendering veRL function schemas here changes the
        # trained prompt protocol, so keep schemas available to execution but
        # out of the model input.
        if self.tool_protocol == "native":
            return await super()._handle_pending_state(agent_data, sampling_params)
        prompt_ids = await self.apply_chat_template(
            agent_data.messages,
            tools=None,
            images=agent_data.image_data,
            videos=agent_data.video_data,
            audios=agent_data.audio_data,
            mm_processor_kwargs=agent_data.mm_processor_kwargs,
        )
        agent_data.prompt_ids = prompt_ids
        return AgentState.GENERATING

    async def _handle_generating_state(self, agent_data, sampling_params, ignore_termination=False):
        per_turn_limit = int(os.environ.get("TERRABOX_ONLINE_MAX_COMPLETION_TOKENS", "4096"))
        remaining_budget = self.response_length - len(agent_data.response_mask)
        turn_sampling_params = dict(sampling_params)
        turn_sampling_params["max_tokens"] = max(1, min(per_turn_limit, remaining_budget))
        state = await super()._handle_generating_state(
            agent_data, turn_sampling_params, ignore_termination=ignore_termination
        )
        if state != AgentState.TERMINATED:
            return state

        response = self.tokenizer.decode(agent_data.response_ids, skip_special_tokens=True)
        if self.tool_protocol == "native":
            raw_response = self.tokenizer.decode(agent_data.response_ids, skip_special_tokens=False)
            active_tools = getattr(agent_data, "_active_tools", self.tools)
            schemas = [tool.tool_schema for tool in active_tools.values()]
            _, pending_calls = await self.tool_parser.extract_tool_calls(agent_data.response_ids, schemas)
            has_unparsed_tool_tag = "<tool_call>" in raw_response or "</tool_call>" in raw_response
            agent_data.extra_fields["terrabox_explicit_final"] = (
                bool(response.strip()) and not pending_calls and not has_unparsed_tool_tag
            )
            if agent_data.extra_fields["terrabox_explicit_final"]:
                agent_data.extra_fields["terrabox_final_answer"] = response.strip()
                self._capture_terminal_action(agent_data)
            return state

        payload = _extract_first_json_object(response)
        explicit_final = bool(
            payload and not payload.get("actions")
            and str(payload.get("final_answer") or payload.get("answer") or "").strip()
        )
        agent_data.extra_fields["terrabox_explicit_final"] = explicit_final
        if explicit_final:
            agent_data.extra_fields["terrabox_final_answer"] = str(
                payload.get("final_answer") or payload.get("answer") or ""
            ).strip()
            self._capture_terminal_action(agent_data)
        if (
            not payload
            or payload.get("actions")
            or "final_answer" in payload
            or "answer" in payload
            or parse_sft_actions(response)
            or len(agent_data.response_mask) >= self.response_length
            or (self.max_assistant_turns and agent_data.assistant_turns >= self.max_assistant_turns)
        ):
            return state

        original_question = next(
            (
                str(message.get("content") or "")
                for message in agent_data.messages
                if message.get("role") == "user"
            ),
            "",
        )
        if not original_question:
            return state

        followup = {"role": "user", "content": original_question}
        followup_ids = await self.apply_chat_template(
            [followup], tools=None, remove_system_prompt=True,
        )
        if len(agent_data.response_mask) + len(followup_ids) >= self.response_length:
            return state
        agent_data.messages.extend([{"role": "assistant", "content": response}, followup])
        agent_data.prompt_ids += followup_ids
        agent_data.response_mask.extend([0] * len(followup_ids))
        if agent_data.response_logprobs:
            agent_data.response_logprobs.extend([0.0] * len(followup_ids))
        return AgentState.GENERATING

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        started = time.time()
        output = await super().run(sampling_params, **kwargs)
        tool_calls = list(output.extra_fields.get("terrabox_tool_calls") or [])
        generated_tokens = sum(output.response_mask)
        redundant_indices = redundant_tool_call_indices(tool_calls)
        answer_grounding = assess_answer_grounding(
            str(output.extra_fields.get("terrabox_final_answer") or ""), tool_calls
        )
        terminal_span = output.extra_fields.get("terrabox_terminal_action_span") or {}
        if (
            terminal_span.get("state_key")
            and int(terminal_span.get("end", 0)) > int(terminal_span.get("start", 0))
            and answer_grounding.get("signal") is not None
            and float(answer_grounding.get("confidence") or 0.0) > 0
        ):
            outcome_class = "success" if float(answer_grounding["signal"]) > 0 else "model"
            terminal_event = {
                **terminal_span,
                "signal": float(answer_grounding["signal"]),
                "confidence": float(answer_grounding["confidence"]),
                "outcome_class": outcome_class,
                "outcome_cause": str(answer_grounding.get("reason") or "answer_grounding"),
                "artifact_roles": ["terminal"],
                "evidence_call_indices": answer_grounding.get("evidence_call_indices") or [],
                "input_artifact_ids": [
                    artifact_id
                    for call_index in answer_grounding.get("evidence_call_indices") or []
                    if 0 <= int(call_index) < len(tool_calls)
                    for artifact_id in tool_calls[int(call_index)].get("output_artifact_ids") or []
                ],
                "spatial_contracts": [],
            }
            output.extra_fields.setdefault("terrabox_action_events", []).append(terminal_event)
        reward, breakdown = episode_reward(
            tool_calls,
            output.num_turns,
            generated_tokens,
            excluded_call_indices=redundant_indices,
            terminal_grounding=answer_grounding,
        )
        explicit_final = bool(output.extra_fields.get("terrabox_explicit_final"))
        redundant_calls = len(redundant_indices)
        completion_bonus = (
            0.10
            if explicit_final
            and breakdown["successful_tool_calls"]
            and not breakdown.get("contract_fail_calls")
            else 0.0
        )
        reward = max(-1.0, min(1.0, reward + completion_bonus - min(0.36, 0.12 * redundant_calls)))
        breakdown.update(score=reward, explicit_final=explicit_final, redundant_calls=redundant_calls)
        output.reward_score = reward
        output.extra_fields["reward_extra_info"] = _validation_safe_reward_metrics(breakdown)
        output.extra_fields["terrabox_online_rl"] = {
            "elapsed_sec": round(time.time() - started, 3),
            "sample_index": (kwargs.get("extra_info") or {}).get("sample_index"),
            "strict_nolabel": (kwargs.get("extra_info") or {}).get("strict_nolabel"),
        }
        trace_path = os.environ.get("TERRABOX_ONLINE_RL_TRACE_PATH")
        trace_record = {
            "sample_index": (kwargs.get("extra_info") or {}).get("sample_index"),
            "reward": reward,
            "reward_breakdown": breakdown,
            "final_answer": str(output.extra_fields.get("terrabox_final_answer") or "")[:1200],
            "tool_calls": tool_calls,
            "action_events": list(output.extra_fields.get("terrabox_action_events") or []),
            "num_turns": output.num_turns,
            "response_tokens": len(output.response_ids),
            "elapsed_sec": round(time.time() - started, 3),
        }
        if os.environ.get("TERRABOX_ONLINE_RL_TRACE_RESPONSES") == "1":
            generated_ids = [
                token_id
                for token_id, mask in zip(output.response_ids, output.response_mask)
                if mask
            ]
            trace_record["response_preview"] = self.tokenizer.decode(generated_ids)[:1200]
        append_jsonl(
            trace_path,
            trace_record,
        )
        reward_trace_path = os.environ.get("TERRABOX_EXPEVO_RL_REWARD_TRACE_PATH")
        append_jsonl(
            reward_trace_path,
            {
                "sample_index": (kwargs.get("extra_info") or {}).get("sample_index"),
                "reward": reward,
                "reward_breakdown": breakdown,
                "elapsed_sec": round(time.time() - started, 3),
            },
        )
        # Tool observations can contain large JSON/artifact metadata.  The
        # loop process is long-lived, so explicitly collect after each episode
        # and trim libc arenas when available; this does not alter the output.
        trim_process_memory()
        return output
