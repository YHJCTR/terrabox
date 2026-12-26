"""veRL tool bridge for true Terrabox online agentic RL.

This module is intentionally scoped to ``experience_evo_rl``.  It does not
change the Terrabox core registry or the normal OEA rollout runner.  veRL loads
one ``TerraboxOeaTool`` instance per OEA tool schema; each instance maps the
OpenAI-compatible function name used by veRL back to the canonical Terrabox
tool slug and executes the real Terrabox handler through ``AgentToolExecutor``.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

_TOOL_EXECUTION_LOCK = threading.Lock()

from terrabox.agent.tool_executor import AgentToolExecutor
from terrabox.evolution.agent_rl.env import ensure_tools_loaded, scoped_env
from terrabox.evolution.agent_rl.observability import append_jsonl, compress_observation, preview
from terrabox.evolution.agent_rl.rewards import status_from_observation, step_reward
from terrabox.evolution.artifact_credit_rl.credit import (
    argument_input_paths,
    apply_path_resolutions,
    classify_observation,
    classify_observation_detail,
    extract_observed_facts,
    inspect_spatial_contract,
    inherited_failure_from_prior_calls,
    is_redundant_readonly_call,
    referenced_root_input_records,
    referenced_prior_artifact_records,
    root_input_artifact_records,
    state_key,
    unresolved_input_paths,
    verified_output_artifacts,
)

try:  # Imported only when veRL is on PYTHONPATH.
    from verl.tools.base_tool import BaseTool
    from verl.tools.schemas import ToolResponse
except Exception as exc:  # pragma: no cover - import-time guard for non-veRL paths.
    raise RuntimeError(
        "TerraboxOeaTool requires veRL on PYTHONPATH, e.g. "
        "PYTHONPATH=/data1/yuhongjie2/terrabox/src:/data1/yuhongjie2/verl"
    ) from exc


class TerraboxOeaTool(BaseTool):
    """Stateful veRL BaseTool wrapper around a real Terrabox tool."""

    def __init__(self, config: dict[str, Any], tool_schema: Any):
        super().__init__(config, tool_schema)
        self.slug = str(config.get("slug") or "")
        if not self.slug:
            raise ValueError("TerraboxOeaTool config requires canonical Terrabox 'slug'")
        self._instances: dict[str, dict[str, Any]] = {}

    async def create(self, instance_id: str | None = None, **kwargs) -> tuple[str, ToolResponse]:
        instance_id, response = await super().create(instance_id=instance_id)
        state = dict(kwargs.get("create_kwargs") or {})
        state["root_input_records"] = root_input_artifact_records(
            [*(state.get("data_files") or []), *(state.get("images") or [])]
        )
        self._instances[instance_id] = state
        return instance_id, response

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        ensure_tools_loaded()
        agent_data = kwargs.get("agent_data")
        state = dict(self._instances.get(instance_id) or {})
        request_id = getattr(agent_data, "request_id", instance_id) if agent_data is not None else instance_id
        sample_index = state.get("sample_index", "unknown")
        artifact_root = Path(state.get("artifact_root") or "tmp/experience_evo_rl/online_artifacts")
        artifact_dir = artifact_root / f"sample_{sample_index}" / str(request_id)
        artifact_dir.mkdir(parents=True, exist_ok=True)

        env_updates = {
            "TERRABOX_ARTIFACT_OUTPUT_DIR": str(artifact_dir),
            "TERRABOX_TASK_DATA_DIR": str(state.get("data_dir") or "") or None,
            "TERRABOX_TASK_DATA_FILES": json.dumps(state.get("data_files") or [], ensure_ascii=False)
            if state.get("data_files")
            else None,
            "no_proxy": "localhost,127.0.0.1",
        }
        started = time.time()
        # Serialize tool execution within the agent-loop worker so concurrent
        # rollouts never race on scoped environment variables or overload
        # GPU-backed perception services (cross-process service locks still
        # guard multi-worker/external processes).
        with _TOOL_EXECUTION_LOCK:
            with scoped_env(env_updates):
                observation = AgentToolExecutor.execute(self.slug, dict(parameters or {}), user=None)
        latency = time.time() - started
        raw_observation = str(observation or "")
        compressed_observation, compression = compress_observation(raw_observation)
        status = status_from_observation(raw_observation)
        reward = step_reward(status, raw_observation)
        path_resolutions = []
        try:
            response_payload = json.loads(raw_observation)
            for resolution in response_payload.get("_path_resolution", []):
                if resolution.get("requested") and resolution.get("resolved"):
                    path_resolutions.append((str(resolution["requested"]), str(resolution["resolved"])))
        except (TypeError, ValueError, AttributeError):
            pass
        resolved_parameters = apply_path_resolutions(
            parameters or {},
            [{"requested": requested, "resolved": resolved} for requested, resolved in path_resolutions],
        )
        prior_calls_for_contract = (
            agent_data.extra_fields.get("terrabox_tool_calls") or []
            if agent_data is not None
            else []
        )
        spatial_contracts = inspect_spatial_contract(
            self.slug, resolved_parameters, prior_calls=prior_calls_for_contract
        )
        redundant_readonly = (
            status == "success"
            and is_redundant_readonly_call(self.slug, resolved_parameters, prior_calls_for_contract)
        )
        raw_trace_path = os.environ.get("TERRABOX_ONLINE_RAW_OBSERVATION_TRACE_PATH")
        append_jsonl(
            raw_trace_path,
            {
                "request_id": str(request_id), "sample_index": sample_index,
                "function_name": self.name, "slug": self.slug,
                "arguments": parameters or {}, "status": status,
                "observation": raw_observation,
                "compression": compression,
            },
        )
        record = {
            "function_name": self.name,
            "slug": self.slug,
            "arguments": parameters or {},
            "status": status,
            "step_reward": reward,
            "latency_sec": round(latency, 3),
            "artifact_dir": str(artifact_dir),
            "observation_preview": preview(compressed_observation),
            "observation_sha256": hashlib.sha256(raw_observation.encode("utf-8")).hexdigest(),
            "observation_compression": compression,
            "observed_facts": extract_observed_facts(raw_observation),
            # Failed calls often echo the missing input path in their error.
            # Such paths are not artifacts created by this tool.
            "output_artifacts": [],
            "input_provenance": {"task_inputs": [], "prior_artifacts": [], "unresolved_paths": []},
        }
        if agent_data is not None:
            mask = list(getattr(agent_data, "response_mask", []) or [])
            end = len(mask)
            start = end
            while start > 0 and mask[start - 1] == 1:
                start -= 1
            prior_calls = agent_data.extra_fields.get("terrabox_tool_calls") or []
            prior_input_records = referenced_prior_artifact_records(parameters, prior_calls)
            root_input_records = state.get("root_input_records") or []
            referenced_roots = referenced_root_input_records(
                parameters, root_input_records, path_resolutions
            )
            input_records = [*prior_input_records, *referenced_roots]
            missing_inputs = unresolved_input_paths(parameters, root_input_records, prior_calls)
            inherited = inherited_failure_from_prior_calls(
                parameters,
                prior_calls,
                raw_observation,
            )
            outcome = classify_observation_detail(
                status,
                raw_observation,
                unresolved_input=bool(missing_inputs),
                task_input_reference=bool(referenced_roots),
                inherited=inherited,
            )
            signal = outcome["signal"]
            confidence = outcome["confidence"]
            input_artifacts = [str(item.get("path")) for item in input_records if item.get("path")]
            artifact_index_path = str(artifact_dir / "artifact_index.json")
            output_records = (
                verified_output_artifacts(artifact_index_path, str(artifact_dir), self.slug, started)
                if status == "success"
                else []
            )
            output_artifacts = [item["path"] for item in output_records]
            artifact_roles = []
            if output_artifacts:
                artifact_roles.append("producer")
            if input_artifacts:
                artifact_roles.append("consumer")
            known_contracts = [item for item in spatial_contracts if item.get("status") in {"pass", "fail"}]
            if any(item.get("status") == "fail" for item in known_contracts):
                signal, confidence = -1.0, 1.0
                outcome = {
                    **outcome,
                    "signal": signal,
                    "confidence": confidence,
                    "outcome_class": "model",
                    "cause": "spatial_input_contract",
                }
            elif redundant_readonly:
                signal, confidence = -0.5, 1.0
                outcome = {
                    **outcome,
                    "signal": signal,
                    "confidence": confidence,
                    "outcome_class": "model",
                    "cause": "redundant_readonly_call",
                }
            elif status == "success" and known_contracts and signal is not None:
                signal, confidence = 1.25, 1.0
                outcome = {
                    **outcome,
                    "signal": signal,
                    "confidence": confidence,
                    "outcome_class": "success",
                    "cause": "spatial_contract_pass",
                }
            artifact_ledger = [
                {key: call.get(key) for key in ("slug", "arguments", "status", "output_artifacts", "artifact_records")}
                for call in prior_calls
            ]
            event = {
                "state_key": state_key(agent_data.messages, artifact_ledger),
                "start": start,
                "end": end,
                "signal": signal,
                "confidence": confidence,
                "outcome_class": outcome["outcome_class"],
                "outcome_cause": outcome["cause"],
                "tool_slug": self.slug,
                "input_artifacts": input_artifacts,
                "input_artifact_records": input_records,
                "output_artifacts": output_artifacts,
                "input_artifact_ids": [
                    str(item.get("artifact_id") or os.path.realpath(str(item.get("path") or "")))
                    for item in input_records
                    if item.get("path")
                ],
                "output_artifact_ids": [
                    str(item.get("artifact_id") or os.path.realpath(str(item.get("path") or "")))
                    for item in output_records
                    if item.get("path")
                ],
                "artifact_roles": artifact_roles,
                "artifact_contracts": output_records,
                "spatial_contracts": spatial_contracts,
            }
            record["output_artifacts"] = output_artifacts
            record["input_provenance"] = {
                "task_inputs": [str(item.get("path")) for item in referenced_roots],
                "prior_artifacts": [str(item.get("path")) for item in prior_input_records],
                "unresolved_paths": missing_inputs,
                "argument_paths": argument_input_paths(parameters),
            }
            record["artifact_records"] = output_records
            record["artifact_contracts"] = output_records
            record["spatial_contracts"] = spatial_contracts
            record["credit_event"] = event
            record["credit_signal"] = signal
            record["credit_confidence"] = confidence
            record["credit_outcome_class"] = outcome["outcome_class"]
            record["credit_outcome_cause"] = outcome["cause"]
            agent_data.extra_fields.setdefault("terrabox_action_events", []).append(event)
            agent_data.extra_fields.setdefault("terrabox_tool_calls", []).append(record)
        return ToolResponse(text=compressed_observation), reward, record

    async def release(self, instance_id: str, **kwargs) -> None:
        self._instances.pop(instance_id, None)
