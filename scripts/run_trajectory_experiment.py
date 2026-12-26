#!/usr/bin/env python3
"""
统一轨迹实验脚本：批量跑真实 agent 轨迹，保存完整 trajectory。

子命令：
  rollout  — 跑真实 agent 轨迹，保存完整 trajectory
  stats    — 统计已保存轨迹的信息（工具覆盖、成功率等）

用法：
  cd /data1/yuhongjie2/terrabox

  # 在合并数据集上跑标准模式轨迹（前 10 条）
  python scripts/run_trajectory_experiment.py rollout \\
      --task-file data/merged/merged_train_tasks.json \\
      --experiment merged_standard \\
      --mode standard --limit 10

  # 断点续跑（自动跳过已有结果）
  python scripts/run_trajectory_experiment.py rollout \\
      --task-file data/merged/merged_train_tasks.json \\
      --experiment merged_standard \\
      --mode standard --resume

  # 带进化增强 prompt
  python scripts/run_trajectory_experiment.py rollout \\
      --task-file data/merged/merged_train_tasks.json \\
      --experiment merged_reflection \\
      --mode standard \\
      --evolution-method reflection \\
      --evolution-store evolution_store/reflection

  # 查看轨迹统计
  python scripts/run_trajectory_experiment.py stats \\
      --trajectory-dir tmp/trajectories/merged_standard
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import logging
import os
import re
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("no_proxy", "localhost,127.0.0.1")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

# 把工具产物(osm_gis gpkg / 各类 preview png 等相对输出路径)统一重定向到 tmp/artifacts,
# 避免散落到仓库根目录。这是 tool_executor 早有的重定向机制(会记 alias 供后续引用回查,
# 与 evolution/ReAct/runner.py 一致),仅在**实验入口**补设默认值,不改任何路径解析逻辑;
# setdefault → 已显式设置(如 runner 或手动 export)时尊重原值,不覆盖。
os.environ.setdefault("TERRABOX_ARTIFACT_OUTPUT_DIR", str(REPO_ROOT / "tmp" / "artifacts"))
os.environ.setdefault("TERRABOX_TOOL_TIMEOUT_OSM_GIS_GET_AREA_BOUNDARY", "240")
os.environ.setdefault("TERRABOX_TOOL_TIMEOUT_OSM_GIS_ADD_POIS_LAYER", "240")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

_ROLLOUT_WORKER_CTX: dict[str, Any] = {}

# The Qwen2.5-3B family (base, Swift SFT, and Swift RL merges) uses the same
# 32k native position limit, but a 24k vLLM window is the stable single-card
# setting used by the OEA harness.  The completion cap leaves room for the
# prompt/history instead of allowing one malformed response to consume the
# entire request context.
_QWEN25_ROLLOUT_CONTEXT = 24576
_QWEN25_ROLLOUT_COMPLETION = 4096

# ──────────────────────────────────────────────────────────────────────────────
# Tool filtering constants used by rollout task filtering.
# ──────────────────────────────────────────────────────────────────────────────

MOCK_TOOLS = {
    "geo_perception.mscn_classify",
    "geo_perception.sm3det_detect",
}

API_KEY_TOOLS = {"bing_search.search"}

OSM_TOOLS_PREFIX = "osm_gis."

VLM_TOOLS = {"geo_perception.vlm_analyze"}

# Perception tools that require a GPU docker service (RemoteSAM / vLLM / ChangeOS /
# strip-rcnn). Used by --gpu-class to split online tasks into a GPU-service batch
# (run on a dedicated card) and a fully GPU-free batch (safe for multi-card parallel).
# CPU-only "perception" tools (draw_bboxes, add_text) and compute.* are NOT here.
GPU_PERCEPTION_TOOLS = {
    "geo_perception.instructsam",
    "geo_perception.sam2_segment",
    "geo_perception.vlm_analyze",
    "geo_perception.change_os_detect",
    "geo_perception.strip_rcnn_detect",
    "geo_perception.region_attribute_description",
    "geo_perception.count_given_object",
    "geo_perception.ocr_extract",
    "geo_perception.mscn_classify",
    "geo_perception.sm3det_detect",
}

CHANGEOS_KEYWORDS = {"change_os", "changeos", "changedetection", "change detection"}

TOOL_ALIASES = {
    "ipython_code.execute": "ipython.execute",
    "Calculator": "ipython.execute",
    "Solver": "ipython.execute",
    "Plot": "ipython.execute",
    "TextToBbox": "geo_perception.instructsam",
    "InstructSAM": "geo_perception.instructsam",
    "DrawBox": "geo_perception.draw_bboxes",
    "AddText": "geo_perception.add_text",
    "OCR": "geo_perception.ocr_extract",
    "ObjectDetection": "geo_perception.strip_rcnn_detect",
    "SegmentObjectPixels": "geo_perception.sam2_segment",
}


def canonical_slug(slug: str) -> str:
    return TOOL_ALIASES.get(slug, slug)


def _load_sft_prompt_tool_catalog(prompt_path: str | Path) -> list[str]:
    """Read the exact tool catalog embedded in an SFT system prompt.

    Text-action SFT checkpoints are trained against the catalog serialized in
    their system prompt.  Restricting runtime tools to the union of a small
    eval shard's ``expected_tools`` silently creates a different protocol: the
    model can emit a tool name it was explicitly shown, while the executor
    reports that the tool does not exist.  Parse the prompt catalog once and
    use it as the runtime allow-list for ``sft-json`` rollouts.
    """
    path = Path(prompt_path).expanduser().resolve()
    text = path.read_text(encoding="utf-8")
    marker = "Tool catalog:"
    marker_pos = text.find(marker)
    if marker_pos < 0:
        raise ValueError(
            f"SFT system prompt does not contain '{marker}': {path}. "
            "Use the exact prompt saved with the SFT dataset."
        )
    payload = text[marker_pos + len(marker) :].lstrip()
    try:
        catalog, _ = json.JSONDecoder().raw_decode(payload)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Cannot parse the JSON tool catalog in SFT system prompt: {path}"
        ) from exc
    if not isinstance(catalog, list):
        raise ValueError(f"SFT tool catalog must be a JSON list: {path}")
    slugs: list[str] = []
    for entry in catalog:
        if not isinstance(entry, dict) or not isinstance(entry.get("slug"), str):
            raise ValueError(f"SFT tool catalog contains an invalid entry: {path}")
        slug = canonical_slug(entry["slug"].strip())
        if slug:
            slugs.append(slug)
    unique = sorted(set(slugs))
    if not unique:
        raise ValueError(f"SFT system prompt contains an empty tool catalog: {path}")
    return unique


def cleanup_gpu_memory():
    """Per-call Docker tool services are released by their managers.

    Do not stop all Docker containers here: parallel rollout workers keep their
    own agent LLM containers alive, and a global docker stop kills the sibling
    worker mid-run.
    """
    log.debug("GPU cleanup delegated to per-call Docker managers")


# ──────────────────────────────────────────────────────────────────────────────
# Transient-failure retry (experiment layer only — keeps the agent core untouched).
# A task that dies from network jitter / a flaky service connection is re-run from
# scratch and the failed attempt is DISCARDED (never written), so jitter-induced
# extra tool calls never pollute the trajectory or the metrics. Capped to avoid
# looping forever on a genuine outage. Reused by every module that drives rollout
# through this script (e.g. reflection, which calls it as a subprocess).
# ──────────────────────────────────────────────────────────────────────────────
_TRANSIENT_FAILURE_MARKERS = (
    "connection error",
    "connection reset",
    "connection aborted",
    "connection refused",
    "remote end closed",
    "max retries exceeded",
    "temporarily unavailable",
    "service unavailable",
    "bad gateway",
    "gateway timeout",
    "rate limit",
    "ratelimit",
    "too many requests",
    "too_many_requests",
    "request limit",
    "throttle",
    "throttled",
    "server overloaded",
    "overloaded",
    "apiconnectionerror",
    "apitimeouterror",
    "econnreset",
    "read timed out",
    "readtimeout",
    " 429",
    " 502",
    " 503",
    " 504",
    # infra/container hiccups (LLM or tool docker container died mid-run) — retryable
    "container exited unexpectedly",
    "no such container",
    "container exited",
    "tls connect error",
)
_TRANSIENT_TOOL_TIMEOUT_MARKERS = (
    "tool execution timeout",
    "timed out after",
    "timeout while",
)
# Deterministic LLM/model errors — re-running won't help, so never retry these
# (otherwise we'd burn the cap looping on the same context overflow / bad tool name).
_NONRETRYABLE_MARKERS = (
    "maximum context length",
    "context length",
    "payment required",
    "insufficient_quota",
    "quota exceeded",
    "billing",
    "balance",
    "credit exhausted",
    "token 额度不足",
    "额度不足",
    "error code: 402",
    "http error 402",
    "selected unavailable tool",
    "invalid action format",
    "missing required",
    "required parameter",
    "invalid parameter",
    "invalid argument",
    "invalid value",
    "schema validation",
    "validation error",
    "no such file",
    "does not exist",
    "missing artifact",
    "unknown layer",
    "layer not found",
    "file not found",
    "invalid geometry",
    "invalid bbox",
    "invalid expression",
    "max sequential tool turns reached",
)
_CONTEXT_OVERFLOW_MARKERS = (
    "maximum context length",
    "context length exceeded",
    "context window exceeded",
    "prompt is too long",
    "input token count exceeds",
    "number of tokens in the prompt",
    "exceeds the model's maximum",
    "exceed the model context",
    "max_model_len",
    "context_overflow",
)
_INFRA_ERROR_MARKERS = (
    "container exited unexpectedly",
    "failed to start instructsam",
    "failed to start sam2",
    "failed to start remotesam",
    "failed to start strip-rcnn",
    "failed to start changeos",
    "service failed to start",
    "docker create",
    "docker start",
)
_FATAL_INFRA_MARKERS = (
    "failed to start agent llm container",
    "agent llm container exited unexpectedly",
    "http/1.1 400 bad request",
)


def _is_fatal_infra_exception(exc: Exception) -> bool:
    """Abort whole eval on environment/model-service failures.

    These failures are run-wide configuration/service issues, not model task
    behavior. Writing them as per-task results can pollute hundreds of metrics.
    """
    text = str(exc).lower()
    return any(marker in text for marker in _FATAL_INFRA_MARKERS)


def _is_context_overflow_exception(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(marker in text for marker in _CONTEXT_OVERFLOW_MARKERS)


def _result_top_failure_text(result: dict) -> str:
    """Collect top-level failure/error text written by the rollout runner."""
    return " ".join(
        str(result.get(k, "") or "")
        for k in (
            "status",
            "final_answer_full",
            "final_answer_preview",
            "error",
            "exception",
        )
    ).lower()


def _result_trace_text(result: dict) -> str:
    """Collect tool-observation and conversation text from a saved result."""
    chunks = []
    for msg in result.get("conversation_history") or []:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            chunks.append(content)
        for call in msg.get("tool_calls") or []:
            if isinstance(call, dict):
                chunks.append(str(call.get("name", "")))
    for call in result.get("tool_calls") or []:
        chunks.append(str(call))
    return " ".join(chunks).lower()


def _result_failure_text(result: dict) -> str:
    """Collect failure/error text from both top-level fields and observations."""
    return f"{_result_top_failure_text(result)} {_result_trace_text(result)}".strip()


def _result_is_failed(result: dict) -> bool:
    status = str(result.get("status", "") or "").lower()
    if status in {"failed", "exception", "empty_final", "context_overflow", "infra_error"}:
        return True
    # Some older result files record a failed episode as success=False with a
    # completed-ish status. Only consider those for retry when an actual tool or
    # exception error is present; low F1 alone is a model behavior signal.
    return result.get("success") is False and bool(
        result.get("has_tool_error")
        or result.get("has_tool_oom")
        or result.get("has_context_overflow")
        or result.get("has_infra_error")
        or result.get("error")
    )


def is_transient_failure(result: dict) -> bool:
    """True if a result died from a transient network/service hiccup (retryable),
    not from a deterministic LLM/model error."""
    if not _result_is_failed(result):
        return False
    top_text = _result_top_failure_text(result)
    trace_text = _result_trace_text(result)
    text = f"{top_text} {trace_text}".strip()
    if any(m in text for m in _NONRETRYABLE_MARKERS):
        return False
    if any(m in top_text for m in _TRANSIENT_FAILURE_MARKERS):
        return True
    if str(result.get("status", "") or "").lower() == "exception" and any(
        m in top_text for m in _TRANSIENT_TOOL_TIMEOUT_MARKERS
    ):
        return True
    # Tool timeout observations inside a completed agent loop are often caused
    # by bad or over-broad tool arguments. Treat those as trajectory failures
    # once recorded, instead of burning many whole-episode repair attempts.
    if any(m in trace_text for m in _TRANSIENT_TOOL_TIMEOUT_MARKERS):
        return False
    return any(m in text for m in _TRANSIENT_FAILURE_MARKERS)


def transient_attempts_used(result: dict) -> int:
    """Return how many whole-episode attempts are already represented."""
    try:
        return max(1, int(result.get("transient_attempts") or 1))
    except (TypeError, ValueError):
        return 1


def should_retry_saved_transient(result: dict, max_transient_retries: int) -> bool:
    """Whether --resume should re-run an existing transient failure result."""
    if max_transient_retries <= 0:
        return False
    if not is_transient_failure(result):
        return False
    if result.get("transient_retry_exhausted"):
        return False
    if result.get("transient_retry_time_exhausted"):
        return False
    return transient_attempts_used(result) < max_transient_retries + 1


def should_skip_task(
    task: dict,
    *,
    skip_mock: bool = True,
    skip_bing: bool = True,
    skip_osm: bool = True,
    skip_vlm: bool = True,
    skip_changeos: bool = True,
    skip_online: bool = False,
    only_online: bool = False,
    gpu_class: str = "any",
) -> Optional[str]:
    """Return skip reason or None."""
    expected = [canonical_slug(t) for t in task.get("expected_tools", [])]
    is_online = any(t in API_KEY_TOOLS or t.startswith(OSM_TOOLS_PREFIX) for t in expected)
    needs_gpu = any(t in GPU_PERCEPTION_TOOLS for t in expected)
    # Two complementary switches for the two-pass workflow:
    #   --skip-online : run only OFFLINE tasks (no network).
    #   --only-online : run only ONLINE tasks (run during the forwarding window).
    if skip_online and is_online:
        return "online"
    if only_online and not is_online:
        return "not_online"
    # --gpu-class partitions further by whether a GPU docker service is needed,
    # so the GPU batch runs on a dedicated card and the rest parallelizes freely.
    if gpu_class == "gpu" and not needs_gpu:
        return "not_gpu"
    if gpu_class == "nogpu" and needs_gpu:
        return "needs_gpu"
    if skip_mock and any(t in MOCK_TOOLS for t in expected):
        return "mock"
    if skip_bing and any(t in API_KEY_TOOLS for t in expected):
        return "bing_api"
    if skip_osm and any(t.startswith(OSM_TOOLS_PREFIX) for t in expected):
        return "osm_online"
    if skip_vlm and any(t in VLM_TOOLS for t in expected):
        return "vlm"
    if skip_changeos:
        if any("change_os" in t for t in expected):
            return "changeos"
        question = task.get("question", "").lower()
        if any(kw in question for kw in CHANGEOS_KEYWORDS):
            return "changeos"
    return None


# ──────────────────────────────────────────────────────────────────────────────
# Task loading
# ──────────────────────────────────────────────────────────────────────────────

def load_tasks_from_file(path: str) -> list[dict]:
    """Load tasks from a JSON file (merged or OpenEarth task-file format)."""
    with open(path) as f:
        data = json.load(f)
    tasks = data.get("tasks", data) if isinstance(data, dict) else data
    if not isinstance(tasks, list):
        raise ValueError(f"Expected list or {{'tasks': [...]}}: {path}")
    # Normalize
    for i, task in enumerate(tasks):
        task.setdefault("task_id", task.get("id", f"task_{i}"))
        task.setdefault("id", task["task_id"])
        task.setdefault("question", task.get("prompt", ""))
        task.setdefault("images", [])
        task.setdefault("expected_tools", [])
        task["canonical_expected_tools"] = [canonical_slug(t) for t in task["expected_tools"]]
    return tasks


def load_saved_results(results_dir: Path, task_order: list[dict]) -> list[dict]:
    """Load all saved per-task results in task-file order.

    `results/<task_id>.json` is the source of truth for resumed/parallel runs.
    Derived files (report.json and trajectories*.jsonl) must be rebuilt from this
    directory instead of the current process' in-memory batch.
    """
    order = {
        str(task.get("task_id") or task.get("id") or f"task_{i}"): i
        for i, task in enumerate(task_order)
    }
    rows: list[dict] = []
    for path in results_dir.glob("*.json"):
        try:
            row = json.load(open(path))
        except Exception:
            log.warning("Skipping unreadable result file: %s", path)
            continue
        if isinstance(row, dict):
            row.setdefault("task_id", path.stem)
            # A results directory can be reused by multiple shards, but rows
            # from an older/different task manifest must not affect this run's
            # report or completion state.
            if str(row.get("task_id")) in order:
                rows.append(row)
    rows.sort(key=lambda r: (order.get(str(r.get("task_id")), len(order)), str(r.get("task_id"))))
    return rows


# ──────────────────────────────────────────────────────────────────────────────
# Agent setup (reuses core infra from test_single_task_3modes.py)
# ──────────────────────────────────────────────────────────────────────────────

def setup_agent(
    port: int = 9100,
    use_docker: bool = False,
    gpu_devices: str = "0",
    max_iterations: int = 15,
    llm_provider: str = "",
):
    """Load toolkits, return config and registry."""
    from terrabox.extensions import load_builtin_toolkits
    from terrabox.core.registry import registry
    from terrabox.agent.config import AgentConfig
    from terrabox.agent.llm_provider import resolve_provider

    provider = resolve_provider(llm_provider or None)

    if use_docker:
        os.environ["TERRABOX_USE_DOCKER"] = "true"
        if provider.is_local:
            # Set environment variables for Docker LLM manager. Remote API
            # providers still use Docker tools, but do not start a local agent
            # LLM or inherit its GPU/context constraints.
            os.environ["AGENT_LLM_PORT"] = str(port)
            agent_gpu_devices = os.environ.get("AGENT_LLM_GPU_DEVICES") or gpu_devices
            os.environ["AGENT_LLM_GPU_DEVICES"] = agent_gpu_devices
            gpu_devices = agent_gpu_devices
            # Ensure model path is set
            if "AGENT_LLM_MODEL_PATH" not in os.environ:
                os.environ["AGENT_LLM_MODEL_PATH"] = "/data1/yuhongjie2/Earth-Agent/llm/qwen/3_8B/"

    if not registry.list_toolkits():
        load_builtin_toolkits()

    log.info(f"Registry: {len(registry.list_toolkits())} toolkits, {len(registry.list_tools())} tools")
    if provider.is_local:
        log.info("Agent LLM provider: local")
    else:
        log.info("Agent LLM provider: %s (%s @ %s)", provider.name, provider.model, provider.base_url)

    local_llm_max_model_len = 0
    if provider.is_local:
        local_llm_max_model_len = int(
            os.environ.get(
                "AGENT_LLM_MAX_MODEL_LEN",
                os.environ.get("AGENT_LLM_MODEL_LEN", "24576"),
            )
        )

    config = AgentConfig(
        use_local_llm=provider.is_local,
        use_docker=use_docker,
        local_llm_port=port,
        local_llm_gpu_devices=gpu_devices,
        remote_llm_api_base=provider.base_url,
        remote_llm_api_key=provider.api_key,
        remote_llm_model=provider.model,
        # API providers do not use the local vLLM context cap; keep only the
        # existing ReAct turn cap below.
        local_llm_max_model_len=local_llm_max_model_len,
        max_iterations=max_iterations,
        max_retries_on_error=3,
        max_progressive_steps=10,
        max_category_expansions=2,
    )
    return config, registry


def build_llm(config):
    """Build LLM with token-tracking tracer, using AgentLLMDockerManager if Docker is enabled."""
    from langchain_core.callbacks import BaseCallbackHandler

    class TokenTracer(BaseCallbackHandler):
        def __init__(self):
            self.call_count = 0
            self.usages: list[dict[str, int]] = []

        def reset(self):
            self.call_count = 0
            self.usages = []

        def token_totals(self) -> dict[str, int]:
            return {
                "input_tokens": sum(u.get("input_tokens", 0) for u in self.usages),
                "output_tokens": sum(u.get("output_tokens", 0) for u in self.usages),
                "total_tokens": sum(u.get("total_tokens", 0) for u in self.usages),
            }

        def on_chat_model_start(self, serialized, messages, **kwargs):
            self.call_count += 1

        def on_llm_end(self, response, **kwargs):
            try:
                gen = response.generations[0][0]
                msg = gen.message if hasattr(gen, "message") else None
                usage = None
                if hasattr(msg, "usage_metadata") and msg.usage_metadata:
                    usage = msg.usage_metadata
                elif response.llm_output and "token_usage" in response.llm_output:
                    usage = response.llm_output["token_usage"]
                if usage:
                    data = dict(usage)
                    inp = data.get("input_tokens", data.get("prompt_tokens", 0)) or 0
                    out = data.get("output_tokens", data.get("completion_tokens", 0)) or 0
                    self.usages.append({
                        "input_tokens": int(inp),
                        "output_tokens": int(out),
                        "total_tokens": int(inp + out),
                    })
            except Exception:
                pass

    tracer = TokenTracer()

    # Use agent.llm.get_llm() which handles Docker container startup
    from terrabox.agent.llm import get_llm
    llm_base = get_llm(config)

    # Wrap with tracer. ChatOpenAI leaves callbacks as None by default, so
    # normalize it before appending; otherwise a batch rollout can instantly
    # mark every task as an exception before the LLM is even called.
    callbacks = list(getattr(llm_base, "callbacks", None) or [])
    callbacks.append(tracer)
    llm_base.callbacks = callbacks
    if hasattr(llm_base, "streaming"):
        llm_base.streaming = False

    return llm_base, tracer


# ──────────────────────────────────────────────────────────────────────────────
# Tool call extraction from agent messages
# ──────────────────────────────────────────────────────────────────────────────

def extract_tool_calls(messages: list) -> list[str]:
    """Extract tool slugs from agent messages.

    Native tool_calls come straight off the AIMessage. For SFT 'text ReAct'
    models (TERRABOX_SFT_JSON_ACTIONS=1) the tool calls live as JSON in the
    assistant content, so also parse those — otherwise metrics see zero tools
    even though the rollout actually executed them."""
    calls = []
    sft_parse = None
    if os.environ.get("TERRABOX_SFT_JSON_ACTIONS", "").strip().lower() in ("1", "true", "yes"):
        try:
            from terrabox.agent.eval_modes.common import parse_sft_actions as sft_parse
        except Exception:
            sft_parse = None
    for msg in messages:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                name = tc.get("name", "")
                calls.append(canonical_slug(name.replace("__", ".")))
        elif sft_parse is not None and getattr(msg, "type", "") == "ai":
            for tc in sft_parse(str(getattr(msg, "content", "") or "")):
                calls.append(canonical_slug(tc["name"].replace("__", ".")))
    return calls


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def classify_rollout_status(final: str, messages: list) -> dict[str, Any]:
    """Classify rollout status, keeping system-limit acknowledgements separate from real success."""
    final_clean = _strip_think(final)
    tool_error_markers = (
        'Tool execution error:',
        '"status": "error"',
        '"status":"error"',
        '"error_type": "tool_oom"',
        '"error_type":"tool_oom"',
    )
    oom_markers = ('"error_type": "tool_oom"', "CUDA out of memory", "OutOfMemoryError", "out of memory")

    message_texts = [
        msg.content
        for msg in messages
        if hasattr(msg, "content") and isinstance(msg.content, str)
    ]
    has_error = any(any(marker in text for marker in tool_error_markers) for text in message_texts)
    has_tool_oom = any(any(marker in text for marker in oom_markers) for text in message_texts)
    has_context_overflow = any(
        any(marker in text.lower() for marker in _CONTEXT_OVERFLOW_MARKERS)
        for text in message_texts
    )
    has_infra_error = any(
        any(marker in text.lower() for marker in _INFRA_ERROR_MARKERS)
        for text in message_texts
    )
    limitation_ack = bool(
        has_tool_oom
        and final_clean
        and re.search(
            r"out of memory|oom|cuda|gpu memory|显存|内存|system|technical|系统|技术限制|cannot be completed|无法完成",
            final_clean,
            flags=re.IGNORECASE,
        )
    )

    if has_context_overflow:
        status = "context_overflow"
    elif has_infra_error:
        status = "infra_error"
    elif limitation_ack:
        status = "system_limited"
    elif final.startswith("ERROR:"):
        status = "failed"
    elif has_error and not final_clean:
        status = "failed"
    elif "Sorry, need more steps" in final:
        status = "incomplete"
    elif not final_clean:
        status = "empty_final"
    else:
        status = "completed"

    return {
        "status": status,
        "has_tool_error": has_error,
        "has_tool_oom": has_tool_oom,
        "has_context_overflow": has_context_overflow,
        "has_infra_error": has_infra_error,
        "system_limitation_acknowledged": limitation_ack,
        "final_clean": final_clean,
    }


def _lcs_len(a: list[str], b: list[str]) -> int:
    """Length of the longest common subsequence (order-preserving)."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def compute_tool_metrics(called: list[str], expected: list[str]) -> dict:
    """Tool-match metrics at three granularities.

    - set-level (default `precision/recall/f1/exact_match`): ignores repetition
      and order. Kept as the primary fields for backward compatibility.
    - multiset-level (`multiset_*`): counts repeated calls (e.g. solver,solver).
      97.8% of fixdata tasks repeat tools, so set-F1 over-credits them.
    - order-level (`ordered_exact_match`, `lcs_ratio`): order-preserving via LCS.
    """
    called_set = set(called)
    expected_set = set(expected)
    if not expected_set:
        empty = not called
        return {
            "precision": 1.0, "recall": 1.0, "f1": 1.0, "exact_match": not called_set,
            "multiset_precision": 1.0, "multiset_recall": 1.0, "multiset_f1": 1.0,
            "ordered_exact_match": empty, "lcs_ratio": 1.0,
        }
    # set-level
    tp = len(called_set & expected_set)
    precision = tp / len(called_set) if called_set else 0.0
    recall = tp / len(expected_set) if expected_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    exact_match = called_set == expected_set
    # multiset-level (repetition-aware)
    from collections import Counter as _C
    inter = sum((_C(called) & _C(expected)).values())
    m_prec = inter / len(called) if called else 0.0
    m_rec = inter / len(expected) if expected else 0.0
    m_f1 = 2 * m_prec * m_rec / (m_prec + m_rec) if (m_prec + m_rec) > 0 else 0.0
    # order-level (LCS over ordered call lists with repetition)
    lcs = _lcs_len(called, expected)
    lcs_ratio = lcs / len(expected) if expected else 0.0
    ordered_exact_match = called == expected
    return {
        "precision": precision, "recall": recall, "f1": f1, "exact_match": exact_match,
        "multiset_precision": m_prec, "multiset_recall": m_rec, "multiset_f1": m_f1,
        "ordered_exact_match": ordered_exact_match, "lcs_ratio": lcs_ratio,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Single task rollout
# ──────────────────────────────────────────────────────────────────────────────

def _serialize_message(msg) -> dict:
    """Convert a message object to a serializable dict."""
    result = {"type": type(msg).__name__}

    if hasattr(msg, "content"):
        content = msg.content
        if isinstance(content, str):
            result["content"] = content[:2000]  # Truncate very long content
        elif isinstance(content, list):
            result["content"] = str(content)[:2000]
        else:
            result["content"] = str(content)[:2000]

    if hasattr(msg, "tool_calls") and msg.tool_calls:
        result["tool_calls"] = []
        for tc in msg.tool_calls:
            result["tool_calls"].append({
                "name": tc.get("name", ""),
                "args": tc.get("args", {}),
                "id": tc.get("id", ""),
            })

    if hasattr(msg, "response_metadata"):
        result["response_metadata"] = str(msg.response_metadata)[:500]

    return result


@contextmanager
def task_data_runtime_env(task: dict):
    """Expose the current task's input files to tool path resolution.

    Task images count as task input files, so they are merged into the same
    resolution scope as ``data_files``. Without this, a model that echoes a
    remembered training-set path (e.g. ``.../train_images/TG_70028.jpg``)
    never gets rewritten to the current task's real image, because the
    basename match in ``tool_executor._task_data_candidates`` had nothing to
    match against.
    """
    keys = ("TERRABOX_TASK_DATA_DIR", "TERRABOX_TASK_DATA_FILES")
    previous = {key: os.environ.get(key) for key in keys}

    data_dir = str(task.get("data_dir") or "").strip()
    resolved: list[str] = []
    for raw in list(task.get("data_files") or []) + list(task.get("images") or []):
        path = str(raw or "").strip()
        if path and path not in resolved:
            resolved.append(path)

    try:
        if data_dir:
            os.environ["TERRABOX_TASK_DATA_DIR"] = data_dir
        else:
            os.environ.pop("TERRABOX_TASK_DATA_DIR", None)
        if resolved:
            os.environ["TERRABOX_TASK_DATA_FILES"] = json.dumps(resolved, ensure_ascii=False)
        else:
            os.environ.pop("TERRABOX_TASK_DATA_FILES", None)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def run_single_task(
    task: dict,
    *,
    mode: str,
    config,
    llm,
    tracer,
    allowed_slugs: list[str] | None = None,
    evolution_prompt: str = "",
    evolution_augmenter=None,
) -> dict:
    """Run a single task through the agent, return result dict with complete conversation history."""
    from terrabox.agent.eval_modes import EvalModeContext, get_eval_mode_runner
    from terrabox.agent.eval_modes.common import render_task_question

    tracer.reset()

    images = task.get("images", [])
    data_files = task.get("data_files", [])
    question = render_task_question(task["question"], images, task.get("data_files", []), task.get("data_dir", ""))

    # Inject evolution prompt if provided
    if evolution_prompt:
        question = f"{evolution_prompt}\n\n{question}"

    runner = get_eval_mode_runner(mode)
    with task_data_runtime_env(task):
        result = runner.run(
            EvalModeContext(
                question=question,
                config=config,
                llm=llm,
                allowed_slugs=allowed_slugs,
                image_paths=images,
                sequential_tool_turns=True,
                evolution_augmenter=evolution_augmenter,
                task_metadata={
                    "question": task["question"],
                    "task_type": task.get("type") or task.get("task_type") or "unknown",
                    "images": images,
                    "data_files": data_files,
                    "available_tools": allowed_slugs,
                },
                user=None,
                verbose=False,
            )
        )

    tool_calls = extract_tool_calls(result.messages)
    expected = [canonical_slug(t) for t in task.get("expected_tools", [])]
    metrics = compute_tool_metrics(tool_calls, expected)
    status_info = classify_rollout_status(result.final, result.messages)
    final_clean = status_info["final_clean"]
    status = status_info["status"]
    has_error = status_info["has_tool_error"]
    has_tool_oom = status_info["has_tool_oom"]
    has_context_overflow = status_info["has_context_overflow"]
    has_infra_error = status_info["has_infra_error"]
    system_limitation_acknowledged = status_info["system_limitation_acknowledged"]

    # Serialize complete conversation history
    conversation_history = [_serialize_message(msg) for msg in result.messages]

    return {
        "task_id": task.get("task_id") or task.get("id"),
        "source": task.get("source", "unknown"),
        "question": task["question"],
        "expected_tools": expected,
        "allowed_slugs": allowed_slugs,
        "task_type": task.get("type") or task.get("task_type", "general"),
        "tool_calls": tool_calls,
        "tool_calls_deduped": list(dict.fromkeys(tool_calls)),
        "metrics": metrics,
        "status": status,
        "success": (
            status in {"completed", "completed_with_recovery"}
            and metrics["f1"] > 0
            and not has_tool_oom
            and not has_context_overflow
            and not has_infra_error
        ),
        "real_success": (
            status in {"completed", "completed_with_recovery"}
            and metrics["f1"] > 0
            and not has_tool_oom
            and not has_context_overflow
            and not has_infra_error
        ),
        "system_limitation_acknowledged": system_limitation_acknowledged,
        "llm_calls": tracer.call_count,
        "tokens": tracer.token_totals(),
        "time": result.elapsed,
        "rollout_contract": {
            "tool_protocol": (
                "sft-json"
                if os.environ.get("TERRABOX_SFT_JSON_ACTIONS", "").strip().lower()
                in ("1", "true", "yes")
                else "native"
            ),
            "agent_context_length": int(
                os.environ.get("AGENT_LLM_MAX_MODEL_LEN", "24576") or "24576"
            ),
            "max_completion_tokens": int(
                os.environ.get("TERRABOX_AGENT_LLM_MAX_TOKENS", "0") or "0"
            ),
        },
        "final_answer_preview": final_clean[:500] if final_clean else "",
        "final_answer_full": final_clean,
        "has_tool_error": has_error,
        "has_tool_oom": has_tool_oom,
        "has_context_overflow": has_context_overflow,
        "has_infra_error": has_infra_error,
        "evolution_trace": result.extra.get("evolution_trace", []),
        # Complete conversation history with parameters
        "conversation_history": conversation_history,
    }


def _get_evolution_prompt(task: dict, augmenter, *, allowed_slugs: list[str] | None = None) -> str:
    """Retrieve the method-specific prompt block for one task."""
    if augmenter is None:
        return ""
    try:
        question = task.get("question", "")
        kwargs = {
            "task_type": task.get("type") or task.get("task_type") or "unknown",
            "images": task.get("images") or [],
            "data_files": task.get("data_files") or [],
            "available_tools": allowed_slugs,
        }
        signature = inspect.signature(augmenter.augment)
        params = signature.parameters
        accepts_kwargs = any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        )
        if accepts_kwargs:
            return augmenter.augment(question, **kwargs)
        accepted = {
            key: value
            for key, value in kwargs.items()
            if key in params and value is not None
        }
        return augmenter.augment(question, **accepted)
    except Exception as e:
        log.warning("Evolution augment failed for %s: %s", task.get("task_id") or task.get("id"), e)
        if getattr(augmenter, "strict_augmentation", False):
            raise RuntimeError("Required evolution augmentation failed; refusing plain-base fallback") from e
        return ""


def _run_task_with_retries(
    task: dict,
    *,
    mode: str,
    config,
    allowed_slugs: list[str] | None,
    augmenter,
    max_transient: int,
    max_transient_retry_seconds: int,
    previous_transient_attempts: int,
    progress_label: str,
) -> dict:
    """Run one rollout task with whole-episode transient retry."""
    task_id = task.get("task_id") or task.get("id")
    evo_prompt = _get_evolution_prompt(task, augmenter, allowed_slugs=allowed_slugs)

    retry_started_at = time.monotonic()
    transient_retry_time_exhausted = False
    attempt = previous_transient_attempts

    while True:
        attempt += 1
        try:
            llm, tracer = build_llm(config)
            result = run_single_task(
                task,
                mode=mode,
                config=config,
                llm=llm,
                tracer=tracer,
                allowed_slugs=allowed_slugs,
                evolution_prompt=evo_prompt,
                evolution_augmenter=augmenter,
            )
            cleanup_gpu_memory()
        except Exception as e:
            log.error("Task %s failed with exception: %s", task_id, e)
            traceback.print_exc()
            cleanup_gpu_memory()
            if _is_fatal_infra_exception(e):
                raise
            result = {
                "task_id": task_id,
                "source": task.get("source", "unknown"),
                "question": task["question"],
                "expected_tools": task.get("expected_tools", []),
                "tool_calls": [],
                "tool_calls_deduped": [],
                "metrics": {"precision": 0, "recall": 0, "f1": 0, "exact_match": False},
                "status": "exception",
                "success": False,
                "error": str(e),
            }
            if _is_context_overflow_exception(e):
                result["status"] = "context_overflow"
                result["has_context_overflow"] = True

        retry_elapsed = time.monotonic() - retry_started_at
        retry_seconds = max(0, int(max_transient_retry_seconds or 0))
        if retry_seconds and is_transient_failure(result) and retry_elapsed >= retry_seconds:
            transient_retry_time_exhausted = True
            log.warning(
                "%s %s transient retry time budget exhausted after %.0fs; "
                "keeping this failed result and continuing.",
                progress_label,
                task_id,
                retry_elapsed,
            )
            break
        if is_transient_failure(result) and attempt <= max_transient:
            backoff = min(30, 3 * attempt)
            log.warning(
                "%s %s transient failure (attempt %s/%s, status=%s): "
                "discarding attempt and re-running whole task in %ss ...",
                progress_label,
                task_id,
                attempt,
                max_transient + 1,
                result.get("status"),
                backoff,
            )
            time.sleep(backoff)
            continue
        break

    result["transient_attempts"] = attempt
    result["max_transient_retries"] = max_transient
    result["transient_retried"] = attempt > 1
    result["transient_retry_exhausted"] = bool(
        is_transient_failure(result) and attempt >= max_transient + 1
    )
    result["transient_retry_time_exhausted"] = transient_retry_time_exhausted
    if previous_transient_attempts:
        result["resumed_from_transient_failure"] = True
    return result


def _write_result_atomic(result_path: Path, result: dict) -> None:
    """Write one result file via atomic rename so parallel writers never leave a partial JSON."""
    tmp_path = result_path.with_name(f".{result_path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    with open(tmp_path, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, result_path)


def _write_run_status(out_dir: Path, *, status: str, **fields: Any) -> None:
    """Write a small atomic lifecycle/heartbeat file for watchers.

    ``results/*.json`` remains the authoritative task output.  This file is
    only operational metadata so a watcher can distinguish a slow task from a
    dead runner without interpreting partial metrics as a completed run.
    """
    payload = {
        "status": status,
        "pid": os.getpid(),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        **fields,
    }
    path = out_dir / "run_status.json"
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def _configure_rollout_contract(args) -> dict[str, Any]:
    """Configure the explicit Qwen2.5-3B rollout contract.

    Native Base/RL checkpoints and JSON-actions SFT checkpoints speak two
    different tool protocols.  Keeping the switch in the unified runner makes
    it hard to accidentally evaluate a text-ReAct SFT model with the Hermes
    native parser (or to leak the SFT adapter into a native baseline).
    """
    protocol = str(getattr(args, "tool_protocol", "native") or "native").strip().lower()
    if protocol not in {"native", "sft-json"}:
        raise ValueError(f"Unsupported --tool-protocol: {protocol}")

    if protocol == "sft-json":
        prompt_file = str(
            getattr(args, "sft_system_prompt_file", "")
            or os.environ.get("TERRABOX_SFT_SYSTEM_PROMPT_FILE", "")
        ).strip()
        if not prompt_file:
            raise ValueError(
                "--tool-protocol sft-json requires --sft-system-prompt-file "
                "(the system prompt must match the SFT catalog)"
            )
        prompt_path = Path(prompt_file).expanduser().resolve()
        if not prompt_path.is_file():
            raise FileNotFoundError(f"SFT system prompt file does not exist: {prompt_path}")
        os.environ["TERRABOX_SFT_JSON_ACTIONS"] = "1"
        os.environ["TERRABOX_SFT_SYSTEM_PROMPT_FILE"] = str(prompt_path)
    else:
        # A native run must never inherit the text-ReAct adapter from a parent
        # shell or a previous in-process invocation.
        os.environ.pop("TERRABOX_SFT_JSON_ACTIONS", None)
        os.environ.pop("TERRABOX_SFT_SYSTEM_PROMPT_FILE", None)
        prompt_path = None

    system_prompt_file = str(
        getattr(args, "system_prompt_file", "")
        or os.environ.get("TERRABOX_REACT_SYSTEM_PROMPT_FILE", "")
    ).strip()
    if system_prompt_file:
        system_prompt_path = Path(system_prompt_file).expanduser().resolve()
        if not system_prompt_path.is_file():
            raise FileNotFoundError(f"System prompt file does not exist: {system_prompt_path}")
        if protocol == "sft-json" and prompt_path != system_prompt_path:
            raise ValueError(
                "For --tool-protocol sft-json, --system-prompt-file must match "
                "--sft-system-prompt-file"
            )
        os.environ["TERRABOX_REACT_SYSTEM_PROMPT_FILE"] = str(system_prompt_path)
    else:
        os.environ.pop("TERRABOX_REACT_SYSTEM_PROMPT_FILE", None)
        system_prompt_path = prompt_path

    context_raw = str(
        getattr(args, "agent_context_length", "")
        or os.environ.get("AGENT_LLM_MAX_MODEL_LEN", "")
        or _QWEN25_ROLLOUT_CONTEXT
    ).strip()
    try:
        context_length = int(context_raw)
    except ValueError as exc:
        raise ValueError(f"Invalid AGENT_LLM_MAX_MODEL_LEN={context_raw!r}") from exc
    if context_length <= 0:
        raise ValueError("Agent context length must be positive")
    os.environ["AGENT_LLM_MAX_MODEL_LEN"] = str(context_length)

    requested_completion = getattr(args, "max_completion_tokens", None)
    if requested_completion is None:
        requested_completion = os.environ.get(
            "TERRABOX_AGENT_LLM_MAX_TOKENS", str(_QWEN25_ROLLOUT_COMPLETION)
        )
    try:
        completion_tokens = int(requested_completion)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid TERRABOX_AGENT_LLM_MAX_TOKENS={requested_completion!r}"
        ) from exc
    if completion_tokens <= 0:
        raise ValueError("max completion tokens must be positive")
    if completion_tokens >= context_length:
        raise ValueError(
            "max completion tokens must be smaller than the agent context "
            f"({completion_tokens} >= {context_length}); otherwise the prompt "
            "would have no protected history budget"
        )
    os.environ["TERRABOX_AGENT_LLM_MAX_TOKENS"] = str(completion_tokens)

    # A single-card perception lane must use the light VLM profile.  The
    # repository-level agent_config.yaml intentionally keeps a two-card,
    # 16k-context profile for normal multimodal service use; inheriting that
    # profile in a Qwen2.5 rollout puts the ~16.6 GiB Qwen3-VL checkpoint on a
    # 24 GiB card with no KV-cache headroom and makes the container exit before
    # the first image task.  Apply the safe defaults only when the rollout
    # explicitly pins VLM to one card; explicit environment overrides remain
    # available for controlled diagnostics.
    if getattr(args, "use_docker", False):
        vlm_devices = [
            item.strip()
            for item in str(os.environ.get("VLM_GPU_DEVICES", "")).split(",")
            if item.strip()
        ]
        if len(vlm_devices) == 1:
            os.environ.setdefault("VLM_MAX_MODEL_LEN", "8192")
            os.environ.setdefault("VLM_MIN_IMAGE_MODEL_LEN", "8192")
            os.environ.setdefault("VLM_GPU_MEMORY_UTILIZATION", "0.95")
            os.environ.setdefault("VLM_MAX_NUM_SEQS", "1")
            os.environ.setdefault("TERRABOX_VLM_ANALYZE_DEFAULT_MAX_TOKENS", "4096")

    return {
        "contract_version": "qwen25_3b_rollout_v1",
        "tool_protocol": protocol,
        "sft_system_prompt_file": str(prompt_path) if prompt_path else "",
        "system_prompt_file": str(system_prompt_path) if system_prompt_path else "",
        "system_prompt_source": "file" if system_prompt_path else "runtime_default",
        "tool_catalog_source": "sft_system_prompt" if prompt_path else "runtime_task_union",
        "agent_context_length": context_length,
        "max_completion_tokens": completion_tokens,
    }


def _write_rollout_manifest(
    out_dir: Path,
    *,
    args,
    config,
    contract: dict[str, Any],
    allowed_slugs: list[str] | None,
    workers: int,
) -> Path:
    """Persist the model/protocol/context contract beside task results."""
    prompt_path = contract.get("system_prompt_file") or ""
    prompt_sha256 = ""
    if prompt_path:
        digest = hashlib.sha256()
        with open(prompt_path, "rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        prompt_sha256 = digest.hexdigest()

    provider = "local" if getattr(config, "use_local_llm", False) else str(
        getattr(args, "llm_provider", "") or os.environ.get("TERRABOX_LLM_PROVIDER", "remote")
    )
    payload = {
        **contract,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "task_file": str(Path(args.task_file).resolve()),
        "experiment": args.experiment,
        "mode": args.mode,
        "provider": provider,
        "model_path": str(getattr(config, "local_llm_model_path", ""))
        if getattr(config, "use_local_llm", False)
        else str(getattr(config, "remote_llm_model", "")),
        "agent_port": int(args.port),
        "agent_gpu_devices": str(getattr(config, "local_llm_gpu_devices", "")),
        "agent_tensor_parallel": int(getattr(config, "local_llm_tensor_parallel", 1)),
        "max_iterations": int(args.max_iterations),
        "workers": int(workers),
        "gpu_class": args.gpu_class,
        "use_docker": bool(args.use_docker),
        "tool_service_scope": os.environ.get("TERRABOX_TOOL_SERVICE_SCOPE", ""),
        "allowed_tools": sorted(allowed_slugs) if allowed_slugs is not None else "all_registered",
        "system_prompt_sha256": prompt_sha256,
        "sft_system_prompt_sha256": (
            prompt_sha256 if contract.get("tool_protocol") == "sft-json" else ""
        ),
        "relevant_environment": {
            key: os.environ.get(key, "")
            for key in (
                "AGENT_LLM_MAX_MODEL_LEN",
                "TERRABOX_AGENT_LLM_MAX_TOKENS",
                "TERRABOX_SFT_JSON_ACTIONS",
                "TERRABOX_SFT_SYSTEM_PROMPT_FILE",
                "TERRABOX_REACT_SYSTEM_PROMPT_FILE",
                "AGENT_LLM_GPU_DEVICES",
                "VLM_GPU_DEVICES",
                "VLM_TENSOR_PARALLEL_SIZE",
                "VLM_MAX_MODEL_LEN",
                "VLM_MIN_IMAGE_MODEL_LEN",
                "VLM_GPU_MEMORY_UTILIZATION",
                "VLM_MAX_NUM_SEQS",
                "TERRABOX_VLM_ANALYZE_DEFAULT_MAX_TOKENS",
                "INSTRUCTSAM_GPU_DEVICES",
                "INSTRUCTSAM_PORT",
                "TERRABOX_TOOL_SERVICE_SCOPE",
            )
        },
    }
    path = out_dir / "rollout_manifest.json"
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)
    return path


def _init_rollout_worker(ctx: dict[str, Any]) -> None:
    """Initialize one process worker with its own config/augmenter/registry."""
    global _ROLLOUT_WORKER_CTX
    if ctx["use_docker"]:
        os.environ.setdefault("TERRABOX_TOOL_SERVICE_SCOPE", "call")
        os.environ.setdefault("TERRABOX_TOOL_MAX_GPUS", "1")
    os.environ.setdefault("TERRABOX_OEA_EXPERIMENT_TOOL_DESCRIPTIONS", "1")

    config, _registry = setup_agent(
        port=ctx["port"],
        use_docker=ctx["use_docker"],
        gpu_devices=ctx["gpu_devices"],
        max_iterations=ctx["max_iterations"],
        llm_provider=ctx["llm_provider"],
    )
    augmenter = None
    if ctx["evolution_method"]:
        from terrabox.evolution import get_prompt_augmenter
        augmenter = get_prompt_augmenter(
            ctx["evolution_method"],
            store_dir=ctx["evolution_store"],
        )
        log.info("Evolution augmenter loaded in worker: %s", ctx["evolution_method"])

    _ROLLOUT_WORKER_CTX = dict(ctx)
    _ROLLOUT_WORKER_CTX["config"] = config
    _ROLLOUT_WORKER_CTX["augmenter"] = augmenter


def _rollout_worker_run(item: tuple[int, int, dict, int]) -> tuple[int, str, dict]:
    """Run one pending task inside a process-pool worker."""
    if not _ROLLOUT_WORKER_CTX:
        raise RuntimeError("rollout worker was not initialized")
    i, total, task, previous_transient_attempts = item
    task_id = task.get("task_id") or task.get("id", f"task_{i}")
    progress_label = f"[{i + 1}/{total}]"
    log.info("%s Running %s ...", progress_label, task_id)
    result = _run_task_with_retries(
        task,
        mode=_ROLLOUT_WORKER_CTX["mode"],
        config=_ROLLOUT_WORKER_CTX["config"],
        allowed_slugs=_ROLLOUT_WORKER_CTX["allowed_slugs"],
        augmenter=_ROLLOUT_WORKER_CTX["augmenter"],
        max_transient=_ROLLOUT_WORKER_CTX["max_transient_retries"],
        max_transient_retry_seconds=_ROLLOUT_WORKER_CTX["max_transient_retry_seconds"],
        previous_transient_attempts=previous_transient_attempts,
        progress_label=progress_label,
    )
    # Persist from the worker before returning to the parent.  The parent still
    # records the result for aggregation, but a late worker/service failure must
    # not discard tasks that already completed successfully.
    results_dir = _ROLLOUT_WORKER_CTX.get("results_dir")
    if results_dir:
        result_path = Path(results_dir) / f"{task_id}.json"
        _write_result_atomic(result_path, result)
    return i, task_id, result


# ──────────────────────────────────────────────────────────────────────────────
# Rollout subcommand
# ──────────────────────────────────────────────────────────────────────────────

def _cmd_rollout_impl(args):
    """Run batch rollout over a task file."""
    workers_requested = int(getattr(args, "workers", 1) or 1)
    if workers_requested < 1:
        raise ValueError("--workers must be >= 1")
    if workers_requested > 1:
        from terrabox.agent.llm_provider import resolve_provider

        provider = resolve_provider(getattr(args, "llm_provider", "") or None)
        if provider.is_local:
            raise ValueError(
                "Local agent LLM rollouts require --workers 1 because all workers would "
                "share one vLLM endpoint and race service initialization. Use workers > 1 "
                "only with an external provider and a lane-safe tool configuration."
            )

    contract = _configure_rollout_contract(args)

    # Load tasks
    all_tasks = load_tasks_from_file(args.task_file)
    log.info(f"Loaded {len(all_tasks)} tasks from {args.task_file}")

    # Filter
    filter_kwargs = dict(
        skip_mock=args.skip_mock,
        skip_bing=args.skip_bing,
        skip_osm=args.skip_osm,
        skip_vlm=args.skip_vlm,
        skip_changeos=args.skip_changeos,
        skip_online=args.skip_online,
        only_online=args.only_online,
        gpu_class=args.gpu_class,
    )
    skip_stats: Counter = Counter()
    tasks = []
    for task in all_tasks:
        reason = should_skip_task(task, **filter_kwargs)
        if reason:
            skip_stats[reason] += 1
        else:
            tasks.append(task)
    log.info(f"After filtering: {len(tasks)} tasks (skipped: {dict(skip_stats)})")

    # Apply index range
    start = args.start_index
    end = args.end_index if args.end_index is not None else len(tasks)
    end = min(end, len(tasks))
    if args.limit:
        end = min(start + args.limit, end)
    tasks = tasks[start:end]
    log.info(f"Running tasks [{start}:{end}] ({len(tasks)} tasks)")

    # Setup output
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    results_dir = out_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    selected_task_ids = [
        str(task.get("task_id") or task.get("id") or f"task_{i}")
        for i, task in enumerate(tasks)
    ]
    manifest_task_ids = {
        str(task.get("task_id") or task.get("id") or f"task_{i}")
        for i, task in enumerate(all_tasks)
    }

    _write_run_status(
        out_dir,
        status="running",
        experiment=args.experiment,
        task_file=str(Path(args.task_file).resolve()),
        manifest_total=len(all_tasks),
        eligible_total=len(all_tasks) - sum(skip_stats.values()),
        selected_total=len(tasks),
        selected_task_ids=selected_task_ids,
        completed_selected=0,
        completed_manifest=0,
        manifest_complete=False,
        gpu_class=args.gpu_class,
        workers_requested=workers_requested,
        contract_version=contract["contract_version"],
        tool_protocol=contract["tool_protocol"],
        agent_context_length=contract["agent_context_length"],
        max_completion_tokens=contract["max_completion_tokens"],
    )

    # Setup agent
    # Determine agent GPU explicitly. CUDA_VISIBLE_DEVICES may contain the
    # worker's full pair (agent GPU + tool GPU), so do not feed it directly
    # into the agent LLM Docker manager when AGENT_LLM_GPU_DEVICES is set.
    gpu_devices = os.environ.get("AGENT_LLM_GPU_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    if args.use_docker:
        os.environ.setdefault("TERRABOX_TOOL_SERVICE_SCOPE", "call")
        os.environ.setdefault("TERRABOX_TOOL_MAX_GPUS", "1")
    # OEA rollouts should expose tool descriptions close to the source
    # benchmark roles while leaving the live frontend/backend ToolSpecs richer.
    os.environ.setdefault("TERRABOX_OEA_EXPERIMENT_TOOL_DESCRIPTIONS", "1")
    config, registry = setup_agent(
        port=args.port,
        use_docker=args.use_docker,
        gpu_devices=gpu_devices,
        max_iterations=args.max_iterations,
        llm_provider=args.llm_provider,
    )

    # Determine allowed tools.  Native rollouts use the task-file union because
    # their system prompt is built from the live runtime catalog.  SFT
    # text-action rollouts must instead use the exact catalog serialized in the
    # training prompt; a small eval shard often contains only OSM gold calls,
    # which is not a valid runtime allow-list for a prompt that also exposes
    # perception and compute tools.
    all_expected = set()
    for task in all_tasks:  # Use all_tasks (before filtering) to get full tool set
        all_expected.update(canonical_slug(t) for t in task.get("expected_tools", []))
    registered = {spec.slug for spec in registry.list_tools()}
    sft_catalog = None
    if contract["tool_protocol"] == "sft-json":
        sft_catalog = set(
            _load_sft_prompt_tool_catalog(contract["sft_system_prompt_file"])
        )
        missing = sorted(sft_catalog - registered)
        if missing:
            raise ValueError(
                "SFT prompt/runtime tool catalog mismatch: the prompt exposes "
                f"unregistered tools {missing}. Check the checkpoint's system "
                "prompt and the active Terrabox registry."
            )

    if args.no_restrict_tools:
        allowed_slugs = None
        log.info("Tool restriction disabled: agent sees all %d registered tools", len(registered))
    else:
        if sft_catalog is not None:
            allowed_slugs_set = sft_catalog & registered
            log.info(
                "SFT tool catalog: %d tools loaded from %s",
                len(allowed_slugs_set),
                contract["sft_system_prompt_file"],
            )
        else:
            # Start with all tools that appear in the dataset.
            allowed_slugs_set = all_expected & registered

        # Remove blocked tool slugs based on skip flags
        excluded = set()
        if args.skip_mock:
            excluded |= MOCK_TOOLS
        # NOTE: --skip-online / --only-online only PARTITION TASKS (see
        # should_skip_task); they do NOT strip tools from the catalog, so the
        # agent always sees the full dataset tool list (matches the SFT catalog
        # for a fair base-vs-SFT comparison). Use --skip-bing/--skip-osm to also
        # hide those tools from the catalog.
        if args.skip_bing:
            excluded |= API_KEY_TOOLS
        if args.skip_osm:
            excluded |= {s for s in allowed_slugs_set if s.startswith(OSM_TOOLS_PREFIX)}
        if args.skip_vlm:
            excluded |= VLM_TOOLS
        if args.skip_changeos:
            excluded |= {s for s in allowed_slugs_set if "change_os" in s}
        if getattr(args, "exclude_tools", None):
            manual = {canonical_slug(t.strip()) for t in args.exclude_tools.split(",") if t.strip()}
            excluded |= manual

        allowed_slugs_set -= excluded
        allowed_slugs = sorted(allowed_slugs_set)
        log.info(
            "Task-gold tools: %d total; runtime exclusions: %d; runtime allowed: %d: %s",
            len(all_expected),
            len(excluded),
            len(allowed_slugs),
            allowed_slugs,
        )

    manifest_path = _write_rollout_manifest(
        out_dir,
        args=args,
        config=config,
        contract=contract,
        allowed_slugs=allowed_slugs,
        workers=workers_requested,
    )
    log.info("Rollout contract manifest: %s", manifest_path)

    # Load evolution augmenter if specified. In multi-worker mode each child
    # process loads its own augmenter to avoid shared DB/client state.
    augmenter = None
    if args.evolution_method and workers_requested == 1:
        from terrabox.evolution import get_prompt_augmenter
        augmenter = get_prompt_augmenter(
            args.evolution_method,
            store_dir=args.evolution_store,
        )
        log.info(f"Evolution augmenter loaded: {args.evolution_method}")
    elif args.evolution_method:
        log.info(
            "Evolution augmenter will be loaded separately in each worker: %s",
            args.evolution_method,
        )

    # Run rollouts. `pending_tasks` contains only tasks that really need this
    # invocation; existing clean results are loaded into `results` immediately.
    results = []
    completed_selected_ids: set[str] = set()
    success_count = 0
    total_tokens = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    pending_tasks: list[tuple[int, dict, int]] = []

    for i, task in enumerate(tasks):
        task_id = task.get("task_id") or task.get("id", f"task_{i}")
        result_path = results_dir / f"{task_id}.json"
        max_transient = getattr(args, "max_transient_retries", 5)
        previous_transient_attempts = 0

        # Resume: skip existing unless it is a saved transient failure that
        # still has retry budget. This lets a later repair pass put network/
        # service hiccups back at the end of the experiment without deleting
        # unrelated deterministic failures.
        if args.resume and result_path.exists() and result_path.stat().st_size > 0:
            try:
                with open(result_path) as f:
                    existing = json.load(f)
            except Exception:
                existing = None
            if existing is None:
                log.warning("Re-running unreadable result for %s", task_id)
            elif (
                existing is not None
                and getattr(args, "retry_existing_transient", True)
                and should_retry_saved_transient(existing, max_transient)
            ):
                previous_transient_attempts = transient_attempts_used(existing)
                log.warning(
                    f"[{i+1}/{len(tasks)}] Re-running existing transient failure "
                    f"{task_id} (attempts_used={previous_transient_attempts}, "
                    f"max_retries={max_transient})"
                )
            else:
                log.info(f"[{i+1}/{len(tasks)}] Skipping {task_id} (result exists)")
                if existing is not None:
                    results.append(existing)
                    completed_selected_ids.add(str(task_id))
                    if existing.get("success"):
                        success_count += 1
                continue

        pending_tasks.append((i, task, previous_transient_attempts))

    workers = workers_requested
    if workers > 1 and len(pending_tasks) > 1:
        log.info("Running %d pending tasks with %d process workers", len(pending_tasks), workers)
    else:
        workers = 1
        log.info("Running %d pending tasks sequentially", len(pending_tasks))

    def record_result(i: int, task: dict, result: dict) -> None:
        nonlocal success_count
        task_id = task.get("task_id") or task.get("id", f"task_{i}")
        result_path = results_dir / f"{task_id}.json"
        _write_result_atomic(result_path, result)
        results.append(result)
        if result.get("success"):
            success_count += 1
        completed_selected_ids.add(str(task_id))
        for k in total_tokens:
            total_tokens[k] += result.get("tokens", {}).get(k, 0)

        f1 = result.get("metrics", {}).get("f1", 0)
        log.info(
            "[%s/%s] %s -> %s | F1=%.2f | tools=%s | time=%.1fs",
            i + 1,
            len(tasks),
            task_id,
            result.get("status"),
            f1,
            result.get("tool_calls_deduped", []),
            result.get("time", 0),
        )
        _write_run_status(
            out_dir,
            status="running",
            experiment=args.experiment,
            task_file=str(Path(args.task_file).resolve()),
            manifest_total=len(all_tasks),
            eligible_total=len(all_tasks) - sum(skip_stats.values()),
            selected_total=len(tasks),
            selected_task_ids=selected_task_ids,
            completed=len(completed_selected_ids),
            completed_selected=len(completed_selected_ids),
            completed_manifest=len(completed_selected_ids & manifest_task_ids),
            manifest_complete=manifest_task_ids.issubset(completed_selected_ids),
            gpu_class=args.gpu_class,
            workers=workers,
        )

    if workers == 1:
        for i, task, previous_transient_attempts in pending_tasks:
            task_id = task.get("task_id") or task.get("id", f"task_{i}")
            progress_label = f"[{i + 1}/{len(tasks)}]"
            log.info("%s Running %s ...", progress_label, task_id)
            result = _run_task_with_retries(
                task,
                mode=args.mode,
                config=config,
                allowed_slugs=allowed_slugs,
                augmenter=augmenter,
                max_transient=getattr(args, "max_transient_retries", 5),
                max_transient_retry_seconds=getattr(args, "max_transient_retry_seconds", 1200),
                previous_transient_attempts=previous_transient_attempts,
                progress_label=progress_label,
            )
            record_result(i, task, result)
    else:
        worker_ctx = {
            "mode": args.mode,
            "port": args.port,
            "use_docker": args.use_docker,
            "gpu_devices": gpu_devices,
            "max_iterations": args.max_iterations,
            "llm_provider": args.llm_provider,
            "allowed_slugs": allowed_slugs,
            "evolution_method": args.evolution_method,
            "evolution_store": args.evolution_store,
            "max_transient_retries": getattr(args, "max_transient_retries", 5),
            "max_transient_retry_seconds": getattr(args, "max_transient_retry_seconds", 1200),
            "results_dir": str(results_dir),
        }
        future_to_task: dict[Any, tuple[int, dict]] = {}
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_rollout_worker,
            initargs=(worker_ctx,),
        ) as pool:
            for i, task, previous_transient_attempts in pending_tasks:
                future = pool.submit(
                    _rollout_worker_run,
                    (i, len(tasks), task, previous_transient_attempts),
                )
                future_to_task[future] = (i, task)
            for future in as_completed(future_to_task):
                i, task = future_to_task[future]
                task_id = task.get("task_id") or task.get("id", f"task_{i}")
                try:
                    _worker_i, _worker_task_id, result = future.result()
                except Exception as e:
                    log.error("Worker task %s failed with exception: %s", task_id, e)
                    traceback.print_exc()
                    if _is_fatal_infra_exception(e):
                        # A local model/container failure is a run-wide infra
                        # problem. Do not serialize it as a task result: doing
                        # so makes --resume skip the task and pollutes hundreds
                        # of eval metrics after one shared service failure.
                        raise
                    result = {
                        "task_id": task_id,
                        "source": task.get("source", "unknown"),
                        "question": task["question"],
                        "expected_tools": task.get("expected_tools", []),
                        "tool_calls": [],
                        "tool_calls_deduped": [],
                        "metrics": {"precision": 0, "recall": 0, "f1": 0, "exact_match": False},
                        "status": "exception",
                        "success": False,
                        "error": str(e),
                    }
                    if _is_context_overflow_exception(e):
                        result["status"] = "context_overflow"
                        result["has_context_overflow"] = True
                record_result(i, task, result)

    # Rebuild derived outputs from the complete results/ directory. This keeps
    # report.json and trajectories*.jsonl correct after --resume, sharded runs,
    # or partial backfills.
    derived_results = load_saved_results(results_dir, all_tasks)
    manifest_ids = manifest_task_ids
    selected_ids = set(selected_task_ids)
    derived_ids = {str(result.get("task_id")) for result in derived_results}
    completed_selected = len(derived_ids & selected_ids)
    completed_manifest = len(derived_ids & manifest_ids)
    invocation_complete = completed_selected >= len(selected_ids)
    manifest_complete = completed_manifest >= len(manifest_ids)
    derived_success_count = sum(1 for r in derived_results if r.get("success"))
    derived_total_tokens = {
        k: sum((r.get("tokens") or {}).get(k, 0) for r in derived_results)
        for k in total_tokens
    }

    # Write consolidated trajectory JSONL (compact version for evolution)
    traj_path = out_dir / "trajectories.jsonl"
    with open(traj_path, "w") as f:
        for r in derived_results:
            traj = {
                "task_id": r["task_id"],
                "source": r.get("source", "unknown"),
                "query": r.get("question", ""),
                "tool_sequence": r.get("tool_calls_deduped", []),
                "tools_called": r.get("tool_calls", []),
                "expected_tools": r.get("expected_tools", []),
                "f1": r.get("metrics", {}).get("f1", 0),
                "reward": 1.0 if r.get("success") else 0.0,
                "task_type": r.get("task_type", "general"),
                "status": r.get("status", "unknown"),
                "real_success": r.get("real_success", r.get("success", False)),
                "system_limitation_acknowledged": r.get("system_limitation_acknowledged", False),
                "has_tool_error": r.get("has_tool_error", False),
                "has_tool_oom": r.get("has_tool_oom", False),
                "has_context_overflow": r.get("has_context_overflow", False),
                "has_infra_error": r.get("has_infra_error", False),
            }
            f.write(json.dumps(traj, ensure_ascii=False) + "\n")

    # Write full trajectory JSONL (with complete conversation history)
    full_traj_path = out_dir / "trajectories_full.jsonl"
    with open(full_traj_path, "w") as f:
        for r in derived_results:
            traj = {
                "task_id": r["task_id"],
                "source": r.get("source", "unknown"),
                "question": r.get("question", ""),
                "expected_tools": r.get("expected_tools", []),
                "tool_sequence": r.get("tool_calls_deduped", []),
                "tools_called": r.get("tool_calls", []),
                "metrics": r.get("metrics", {}),
                "status": r.get("status", "unknown"),
                "success": r.get("success", False),
                "real_success": r.get("real_success", r.get("success", False)),
                "system_limitation_acknowledged": r.get("system_limitation_acknowledged", False),
                "has_tool_error": r.get("has_tool_error", False),
                "has_tool_oom": r.get("has_tool_oom", False),
                "has_context_overflow": r.get("has_context_overflow", False),
                "has_infra_error": r.get("has_infra_error", False),
                "tokens": r.get("tokens", {}),
                "llm_calls": r.get("llm_calls", 0),
                "time": r.get("time", 0),
                "final_answer": r.get("final_answer_full", ""),
                # Complete conversation with parameters
                "conversation_history": r.get("conversation_history", []),
            }
            f.write(json.dumps(traj, ensure_ascii=False) + "\n")

    # Write report
    report = {
        "experiment": args.experiment,
        "mode": args.mode,
        "task_file": args.task_file,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "total_tasks": len(derived_results),
        "manifest_total": len(all_tasks),
        "eligible_total": len(all_tasks) - sum(skip_stats.values()),
        "selected_total": len(tasks),
        "completed_selected": completed_selected,
        "completed_manifest": completed_manifest,
        "invocation_complete": invocation_complete,
        "manifest_complete": manifest_complete,
        "partial": not manifest_complete,
        "scope": args.gpu_class,
        "success_count": derived_success_count,
        "success_rate": derived_success_count / len(derived_results) if derived_results else 0,
        "total_tokens": derived_total_tokens,
        "avg_f1": sum(r.get("metrics", {}).get("f1", 0) for r in derived_results) / len(derived_results) if derived_results else 0,
        "status_distribution": dict(Counter(r.get("status", "unknown") for r in derived_results)),
        "unique_tools_called": sorted(set(
            t for r in derived_results for t in r.get("tool_calls_deduped", [])
        )),
        "filter_settings": filter_kwargs,
        "skip_stats": dict(skip_stats),
        "evolution_method": args.evolution_method or None,
        "workers": workers,
        "derived_from_results": True,
    }
    report_path = out_dir / "report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    metrics_doc_paths = None
    try:
        from terrabox.evolution.shared.rollout_report import write_metrics_artifacts

        metrics_doc_paths = write_metrics_artifacts(
            results_dir,
            scope="all",
            total=len(all_tasks),
            output_dir=out_dir,
            title=args.experiment,
        )
    except Exception as e:
        log.warning("Failed to write rollout metrics summary document: %s", e)

    _write_run_status(
        out_dir,
        status="complete" if invocation_complete else "partial",
        experiment=args.experiment,
        task_file=str(Path(args.task_file).resolve()),
        manifest_total=len(all_tasks),
        eligible_total=len(all_tasks) - sum(skip_stats.values()),
        selected_total=len(tasks),
        completed=completed_selected,
        completed_selected=completed_selected,
        completed_manifest=completed_manifest,
        invocation_complete=invocation_complete,
        manifest_complete=manifest_complete,
        selected_task_ids=selected_task_ids,
        gpu_class=args.gpu_class,
        workers=workers,
        report_path=str(report_path),
        metrics_summary=str((out_dir / "metrics_summary.json")),
    )

    # Print summary
    print(f"\n{'='*70}")
    print(f"  ROLLOUT COMPLETE: {args.experiment}")
    print(f"{'='*70}")
    print(f"  Tasks:       {len(derived_results)}")
    print(f"  Selected:    {completed_selected}/{len(selected_ids)}")
    print(f"  Manifest:    {completed_manifest}/{len(manifest_ids)}")
    print(f"  Success:     {derived_success_count} ({report['success_rate']:.1%})")
    print(f"  Avg F1:      {report['avg_f1']:.3f}")
    print(f"  Total tokens: {derived_total_tokens}")
    print(f"  Status: {report['status_distribution']}")
    print(f"  Unique tools called: {len(report['unique_tools_called'])}")
    print(f"\n  Output:")
    print(f"    Results:           {results_dir}/")
    print(f"    Trajectories:      {traj_path} (compact, for evolution)")
    print(f"    Trajectories Full: {full_traj_path} (complete with conversation history)")
    print(f"    Report:            {report_path}")


def cmd_rollout(args):
    """Run rollout and persist an explicit failed lifecycle state on exceptions."""
    try:
        return _cmd_rollout_impl(args)
    except BaseException as exc:
        out_dir = Path(getattr(args, "output_dir", "") or "")
        if not str(out_dir):
            out_dir = REPO_ROOT / "tmp" / "trajectories" / str(args.experiment) / str(args.mode)
        elif not out_dir.is_absolute():
            out_dir = REPO_ROOT / out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        previous: dict[str, Any] = {}
        status_path = out_dir / "run_status.json"
        if status_path.exists():
            try:
                previous = json.loads(status_path.read_text(encoding="utf-8"))
            except Exception:
                previous = {}
        selected_ids = set(str(value) for value in previous.get("selected_task_ids", []))
        completed_ids: set[str] = set()
        manifest_ids: set[str] = set()
        try:
            manifest_tasks = load_tasks_from_file(args.task_file)
            manifest_ids = {
                str(task.get("task_id") or task.get("id") or f"task_{i}")
                for i, task in enumerate(manifest_tasks)
            }
            if not selected_ids:
                selected_ids = manifest_ids
            results_dir = out_dir / "results"
            for result_path in results_dir.glob("*.json"):
                try:
                    row = json.loads(result_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if isinstance(row, dict):
                    task_id = str(row.get("task_id") or result_path.stem)
                    if task_id in selected_ids:
                        completed_ids.add(task_id)
        except Exception:
            pass
        fields = {
            key: value
            for key, value in previous.items()
            if key not in {"status", "pid", "updated_at", "error", "traceback", "failed_at"}
        }
        fields.update(
            {
                "experiment": str(getattr(args, "experiment", "")),
                "selected_total": int(previous.get("selected_total", len(selected_ids))),
                "completed": len(completed_ids),
                "completed_selected": len(completed_ids),
                "completed_manifest": len(completed_ids & manifest_ids),
                "manifest_complete": bool(manifest_ids) and manifest_ids.issubset(completed_ids),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "failed_at": datetime.now().isoformat(timespec="seconds"),
            }
        )
        try:
            _write_run_status(out_dir, status="failed", **fields)
        except Exception:
            log.exception("Could not persist failed rollout status in %s", out_dir)
        raise
    if metrics_doc_paths:
        print(f"    Metrics summary:   {metrics_doc_paths['markdown']}")
    print()


# ──────────────────────────────────────────────────────────────────────────────
# Stats subcommand
# ──────────────────────────────────────────────────────────────────────────────

_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def _extract_numbers(text: str) -> list[float]:
    """Pull numeric values out of a free-text answer."""
    out = []
    for m in _NUM_RE.findall(text or ""):
        s = m.replace(",", "")
        try:
            out.append(float(s))
        except ValueError:
            pass
    return out


def _numeric_match(gold: str, pred: str, rel_tol: float, abs_tol: float) -> bool | None:
    """True/False if gold has numbers and a pred number matches; None if undecidable."""
    gnums = _extract_numbers(gold)
    if not gnums:
        return None  # non-numeric gold → defer to LLM judge
    pnums = _extract_numbers(pred)
    if not pnums:
        return False
    for g in gnums:
        for p in pnums:
            tol = max(abs_tol, abs(g) * rel_tol)
            if abs(g - p) <= tol:
                return True
    return False


_JUDGE_SYSTEM = (
    "You are a strict grader for a geospatial question-answering agent. "
    "Decide if the model's final answer is consistent with the reference answer. "
    "Accept small numeric rounding differences and wording differences; reject wrong "
    "numbers, wrong objects, wrong units, or missing required values. "
    'Respond ONLY as JSON: {"correct": true|false, "reason": "<short>"}.'
)


def cmd_score_answers(args):
    """Score final-answer correctness against gold ground_truth.

    Joins saved rollout results (final_answer_full) with the strict dataset's
    `ground_truth` by task_id, scores each via numeric tolerance match (fast path)
    and an LLM judge (authoritative for non-numeric / borderline), then writes
    `answer_correct` back into the result rows and regenerates metrics.json.
    """
    import sys
    sys.path.insert(0, str(REPO_ROOT / "src"))

    exp_dir = Path(args.results_dir)
    if not exp_dir.is_absolute():
        exp_dir = REPO_ROOT / exp_dir

    # 1) ground_truth map by task id from the strict dataset
    strict = Path(args.strict_data)
    if not strict.is_absolute():
        strict = REPO_ROOT / strict
    gt_map: dict[str, str] = {}
    with strict.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            j = json.loads(line)
            tid = str(j.get("id") or j.get("task_id"))
            gt = j.get("ground_truth")
            if tid and gt:
                gt_map[tid] = str(gt)
    log.info(f"Loaded {len(gt_map)} ground_truth answers from {strict}")

    # 2) locate per-task result files (authoritative, one file per task)
    results_dir = exp_dir / "results"
    if not results_dir.exists():
        print(f"No results/ dir under {exp_dir}")
        return
    result_paths = sorted(results_dir.glob("*.json"))
    if not result_paths:
        print(f"No result json under {results_dir}")
        return

    # 3) optional LLM judge
    judge = None
    if not args.no_llm_judge:
        try:
            from terrabox.evolution.shared.llm_client import EvolutionLLMClient
            judge = EvolutionLLMClient(llm_url=args.llm_url)
        except Exception as e:
            log.warning(f"LLM judge unavailable ({e}); numeric-only scoring")

    n = correct = scored = numeric = judged = missing_gt = 0
    answer_status: dict[str, dict] = {}
    for p in result_paths:
        row = json.loads(p.read_text(encoding="utf-8"))
        tid = str(row.get("task_id"))
        gold = gt_map.get(tid)
        pred = row.get("final_answer_full") or row.get("final_answer") or ""
        n += 1
        if not gold:
            missing_gt += 1
            continue
        method = None
        verdict = _numeric_match(gold, pred, args.rel_tol, args.abs_tol)
        if verdict is not None:
            method = "numeric"
            numeric += 1
        elif judge is not None:
            prompt = (
                f"Question:\n{row.get('question','')}\n\n"
                f"Reference answer:\n{gold}\n\n"
                f"Model answer:\n{pred[:1500]}\n\n"
                'Is the model answer correct? Respond as JSON {"correct": true|false, "reason": "..."}.'
            )
            res = judge.call_json(prompt, system=_JUDGE_SYSTEM, max_tokens=256)
            if isinstance(res, dict) and "correct" in res:
                verdict = bool(res["correct"])
                method = "llm_judge"
                judged += 1
            else:
                verdict = None
        if verdict is None:
            continue
        scored += 1
        if verdict:
            correct += 1
        row["answer_correct"] = bool(verdict)
        row["answer_score_method"] = method
        p.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
        answer_status[tid] = {"correct": bool(verdict), "method": method}

    # 4) merge answer_correct into trajectories_full.jsonl (metrics.py reads it first)
    full = exp_dir / "trajectories_full.jsonl"
    if full.exists():
        rows = [json.loads(l) for l in full.read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in rows:
            st = answer_status.get(str(r.get("task_id")))
            if st:
                r["answer_correct"] = st["correct"]
                r["answer_score_method"] = st["method"]
        full.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    acc = correct / scored if scored else 0.0
    summary = {
        "total_results": n,
        "scored": scored,
        "correct": correct,
        "answer_accuracy": acc,
        "by_numeric": numeric,
        "by_llm_judge": judged,
        "missing_ground_truth": missing_gt,
        "rel_tol": args.rel_tol,
        "abs_tol": args.abs_tol,
        "llm_judge": judge is not None,
    }
    out = exp_dir / "metrics" / "answer_accuracy.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 5) regenerate metrics.json so answer_accuracy + type_breakdown pick it up
    try:
        from terrabox.evolution.ReAct.metrics import write_metrics
        write_metrics(exp_dir, exp_dir / "metrics" / "metrics.json")
    except Exception as e:
        log.warning(f"metrics regen skipped: {e}")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"  → {out}")


def cmd_stats(args):
    """Compute statistics from saved trajectory results."""
    traj_dir = Path(args.trajectory_dir)
    if not traj_dir.is_absolute():
        traj_dir = REPO_ROOT / traj_dir

    # Try reading trajectories.jsonl
    traj_path = traj_dir / "trajectories.jsonl"
    results = []
    if traj_path.exists():
        with open(traj_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    results.append(json.loads(line))
    else:
        # Fall back to reading individual result files
        results_dir = traj_dir / "results"
        if results_dir.exists():
            for p in sorted(results_dir.glob("*.json")):
                with open(p) as f:
                    results.append(json.load(f))

    if not results:
        print(f"No trajectories found in {traj_dir}")
        return

    # Compute stats
    all_called = set()
    all_expected = set()
    f1_scores = []
    status_counts: Counter = Counter()
    source_counts: Counter = Counter()
    tool_freq: Counter = Counter()

    for r in results:
        tools = r.get("tool_sequence") or r.get("tool_calls_deduped") or r.get("tool_calls", [])
        expected = r.get("expected_tools", [])
        all_called.update(tools)
        all_expected.update(expected)
        for t in tools:
            tool_freq[t] += 1
        f1 = r.get("f1") or r.get("metrics", {}).get("f1", 0)
        f1_scores.append(f1)
        status_counts[r.get("status", "unknown")] += 1
        source_counts[r.get("source", "unknown")] += 1

    avg_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0
    success = sum(1 for f in f1_scores if f > 0)

    print(f"\n{'='*70}")
    print(f"  TRAJECTORY STATISTICS: {traj_dir.name}")
    print(f"{'='*70}")
    print(f"\n  Total trajectories: {len(results)}")
    print(f"  Success (F1>0):     {success} ({success/len(results):.1%})")
    print(f"  Average F1:         {avg_f1:.3f}")
    print(f"\n  Source distribution: {dict(source_counts)}")
    print(f"  Status distribution: {dict(status_counts)}")
    print(f"\n  Unique tools called:    {len(all_called)}")
    print(f"  Unique tools expected:  {len(all_expected)}")
    print(f"\n  Tool frequency (called):")
    for tool, count in tool_freq.most_common():
        print(f"    {tool}: {count}")

    # Group by toolkit
    toolkit_groups: dict[str, list[str]] = {}
    for tool in sorted(all_called):
        prefix = tool.split(".")[0] if "." in tool else "other"
        toolkit_groups.setdefault(prefix, []).append(tool)

    print(f"\n  Tools by toolkit:")
    for toolkit, tools in sorted(toolkit_groups.items()):
        print(f"    {toolkit}: {len(tools)} tools — {tools}")
    print()


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="统一轨迹实验脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", help="子命令")

    # ── rollout ──
    p_rollout = subparsers.add_parser("rollout", help="批量跑真实 agent 轨迹")
    p_rollout.add_argument("--task-file", required=True, help="任务文件路径（JSON）")
    p_rollout.add_argument("--experiment", required=True, help="实验名")
    p_rollout.add_argument(
        "--mode", default="standard",
        choices=["standard", "progressive", "category_scoped"],
        help="Agent 模式",
    )
    p_rollout.add_argument(
        "--output-dir", default="",
        help="轨迹输出目录（默认 tmp/trajectories/{experiment}/{mode}）",
    )
    p_rollout.add_argument("--start-index", type=int, default=0, help="起始任务索引")
    p_rollout.add_argument("--end-index", type=int, default=None, help="结束任务索引")
    p_rollout.add_argument("--limit", type=int, default=None, help="最多跑 N 条")
    p_rollout.add_argument(
        "--workers",
        type=int,
        default=1,
        help="同一 rollout 进程内的任务级进程 worker 数；默认 1。适合外部 API + 慢工具等待的 online-nogpu 补跑。",
    )
    p_rollout.add_argument("--port", type=int, default=9100, help="LLM 端口")
    p_rollout.add_argument("--max-iterations", type=int, default=15, help="Agent 最大迭代次数")
    p_rollout.add_argument(
        "--tool-protocol",
        choices=["native", "sft-json"],
        default="native",
        help=(
            "模型工具协议：native 适用于 Base/RL 的原生 tool_calls；"
            "sft-json 适用于 Swift 文本 ReAct SFT（必须同时提供训练时 system prompt）"
        ),
    )
    p_rollout.add_argument(
        "--sft-system-prompt-file",
        default="",
        help="--tool-protocol sft-json 使用的训练 system prompt 文件",
    )
    p_rollout.add_argument(
        "--system-prompt-file",
        default="",
        help="显式固定本次 rollout 的 system prompt，并在 manifest 中记录文件与 SHA-256",
    )
    p_rollout.add_argument(
        "--agent-context-length",
        type=int,
        default=None,
        help=f"本地 agent vLLM context；Qwen2.5-3B 默认 {_QWEN25_ROLLOUT_CONTEXT}",
    )
    p_rollout.add_argument(
        "--max-completion-tokens",
        type=int,
        default=None,
        help=(
            f"每次 agent 请求的最大输出 token；默认 {_QWEN25_ROLLOUT_COMPLETION}，"
            "为 prompt/history 保留 context 空间"
        ),
    )
    p_rollout.add_argument("--max-transient-retries", type=int, default=5,
                           help="网络/服务抖动导致整条任务失败时,丢弃该次并重跑的最大次数"
                                "(只针对连接类瞬时错误;上下文超限/选错工具等确定性错误不重试)")
    p_rollout.add_argument("--max-transient-retry-seconds", type=int, default=1200,
                           help="单个任务用于整条 transient retry 的墙钟预算秒数;0 表示不限制。"
                                "预算耗尽时保留当前失败结果并继续后续任务")
    p_rollout.add_argument("--no-retry-existing-transient", dest="retry_existing_transient",
                           action="store_false", default=True,
                           help="配合 --resume 时,不要复跑已有的瞬时失败结果文件")
    p_rollout.add_argument("--resume", action="store_true", help="跳过已有结果的任务")
    p_rollout.add_argument("--use-docker", action="store_true", help="使用 Docker 感知服务")
    p_rollout.add_argument(
        "--llm-provider",
        default="",
        choices=["", "local", "deepseek", "longcat"],
        help="Agent LLM provider；默认 local/环境变量 TERRABOX_LLM_PROVIDER。外部 API 不启动本地 agent vLLM、不套本地上下文上限，但仍保留 max-iterations 轮次限制。",
    )

    # Filtering
    p_rollout.add_argument("--skip-mock", action="store_true", default=True)
    p_rollout.add_argument("--no-skip-mock", dest="skip_mock", action="store_false")
    p_rollout.add_argument("--skip-bing", action="store_true", default=True)
    p_rollout.add_argument("--no-skip-bing", dest="skip_bing", action="store_false")
    p_rollout.add_argument("--skip-osm", action="store_true", default=True)
    p_rollout.add_argument("--no-skip-osm", dest="skip_osm", action="store_false")
    p_rollout.add_argument("--skip-vlm", action="store_true", default=True)
    p_rollout.add_argument("--no-skip-vlm", dest="skip_vlm", action="store_false")
    p_rollout.add_argument("--skip-changeos", action="store_true", default=True)
    p_rollout.add_argument("--no-skip-changeos", dest="skip_changeos", action="store_false")
    # One explicit switch for all network-dependent tools (Serper web search +
    # the OSM/GeoPackage/STAC workflow). Off by default; opt in with --skip-online.
    p_rollout.add_argument("--skip-online", action="store_true", default=False,
                           help="Run only OFFLINE tasks: skip any using a network tool (bing_search + osm_gis.*)")
    p_rollout.add_argument("--no-skip-online", dest="skip_online", action="store_false")
    p_rollout.add_argument("--only-online", action="store_true", default=False,
                           help="Run only ONLINE tasks (bing_search + osm_gis.*) — for the forwarding window")
    p_rollout.add_argument("--gpu-class", choices=["any", "gpu", "nogpu"], default="any",
                           help="Partition by GPU need: 'gpu' = only tasks using a GPU perception "
                                "service (run on a dedicated card); 'nogpu' = only fully GPU-free "
                                "tasks (safe for multi-card parallel); 'any' = no partition (default).")
    p_rollout.add_argument(
        "--exclude-tools", default=None,
        help="逗号分隔的工具 slug，从 allowed 中额外剔除（如 ipython.execute）",
    )

    # Tool restriction (default: restrict to dataset tools)
    p_rollout.add_argument(
        "--no-restrict-tools", action="store_true",
        help="关闭工具限制，暴露全部注册工具（默认只暴露任务文件中出现的工具）",
    )

    # Evolution
    p_rollout.add_argument("--evolution-method", default="", help="进化方法名（如 reflection / experience_evo）")
    p_rollout.add_argument("--evolution-store", default="", help="进化知识库目录")

    # ── stats ──
    p_stats = subparsers.add_parser("stats", help="统计已保存轨迹")
    p_stats.add_argument("--trajectory-dir", required=True, help="轨迹目录")

    # ── score-answers ──
    p_score = subparsers.add_parser("score-answers", help="对最终答案打分（数值匹配 + LLM-judge），写回 answer_correct")
    p_score.add_argument("--results-dir", required=True, help="实验目录（含 results/ 与 trajectories_full.jsonl）")
    p_score.add_argument("--strict-data", default="data/fixdata/sft_train_strict.jsonl", help="提供 ground_truth 的 strict 数据集")
    p_score.add_argument("--llm-url", default="http://localhost:9100", help="LLM-judge 的 vLLM 地址")
    p_score.add_argument("--no-llm-judge", action="store_true", help="只用数值匹配，不用 LLM 裁判")
    p_score.add_argument("--rel-tol", type=float, default=0.05, help="数值相对容差")
    p_score.add_argument("--abs-tol", type=float, default=0.5, help="数值绝对容差（计数类）")

    args = parser.parse_args()

    if args.command == "rollout":
        if not args.output_dir:
            args.output_dir = str(REPO_ROOT / "tmp" / "trajectories" / args.experiment / args.mode)
        cmd_rollout(args)
    elif args.command == "stats":
        cmd_stats(args)
    elif args.command == "score-answers":
        cmd_score_answers(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
