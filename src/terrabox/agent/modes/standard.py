"""Standard full-tool ReAct agent mode."""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import os
from typing import Annotated, AsyncIterator

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from sqlalchemy.orm import Session
from typing_extensions import TypedDict

from ..events import drain_events_as_sse, to_sse
from ..harness import drain_events, emit_event, fail_run, finish_run, record_step
from ..human_approval import ConfigurableToolApprovalPolicy, require_human_approval_before_tool
from ..llm import get_llm
from ..prompt_blocks import PromptBlock, PromptRenderer
from ..session import (
    _REACT_SYSTEM_PROMPT,
    ThinkParser,
    finalize_session,
    get_io_logger,
    log_messages,
    log_session_start,
    prepare_history,
)
from ..tool_contracts import ToolContractValidator
from ..tools import build_langchain_tools
from ..trace_config import build_langchain_config
from .runtime import emit_failure_sse, ensure_run_context, finalize_stream_result

logger = logging.getLogger(__name__)


class StandardAgentState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    approval_decisions: dict[str, str]
    finalizing: bool


def _inject_rag_context(user_message: str, user, db: Session) -> str:
    try:
        from ...db.models import KnowledgeBase
        from ...rag.retriever import RAGRetriever

        kbs = db.query(KnowledgeBase).filter_by(owner_id=user.id).all()
        if not kbs:
            return ""
        retriever = RAGRetriever()
        kb_ids = [kb.id for kb in kbs]
        return retriever.retrieve_as_context(user_message, kb_ids)
    except Exception as exc:
        logger.warning("RAG retrieval failed, skipping: %s", exc)
        return ""


def _rewrite_query(user_message: str, history: list, llm) -> str:
    try:
        from ..query_rewriter import QueryRewriter

        rewriter = QueryRewriter()
        return rewriter.rewrite(user_message, history, llm)
    except Exception as exc:
        logger.warning("Query rewrite failed, skipping: %s", exc)
        return user_message


def _classify_intent(user_message: str, has_tools: bool = True, has_kbs: bool = False):
    try:
        from ..intent import IntentClassifier

        return IntentClassifier().classify(user_message, has_tools, has_kbs)
    except Exception:
        from ..intent import IntentType

        return IntentType.TOOL_CALL


def _record_decision_step(intent, rewritten: str, has_tools: bool, has_kbs: bool, prompt_blocks=None) -> None:
    from ..harness import current_context

    current = current_context()
    if current is None:
        return
    current.rewritten_message = rewritten
    step = record_step(
        "decision",
        title="Decide whether to use tools",
        content=f"intent={intent.value} has_tools={has_tools} has_kbs={has_kbs}",
        metadata={
            "intent": intent.value,
            "has_tools": has_tools,
            "has_kbs": has_kbs,
            "rewritten_query": rewritten,
            "prompt_blocks": PromptRenderer.describe(prompt_blocks or []),
        },
        output_data={"rewritten_query": rewritten},
    )
    emit_event(
        "decision",
        step_id=step.id if step else None,
        intent=intent.value,
        has_tools=has_tools,
        has_kbs=has_kbs,
        rewritten_query=rewritten,
    )


# --- SFT JSON-actions adapter ------------------------------------------------
# Models SFT'd on the OpenEarthAgent-style "text ReAct" format emit tool calls as
# a JSON object in the message *content* — {"thought": ..., "actions": [{"tool",
# "function_name", "arguments"}], "final_answer": ...} — instead of native
# OpenAI/Hermes tool_calls. The standard graph relies on response.tool_calls, so
# such a model produces tool_calls=[] and stops after one turn. Enabling
# TERRABOX_SFT_JSON_ACTIONS=1 makes the agent node (a) serve the model WITHOUT
# bind_tools (the SFT system prompt already carries the catalog) and (b) parse
# the content JSON into tool_calls so the existing tools/observation nodes run
# unchanged. Point TERRABOX_SFT_SYSTEM_PROMPT_FILE at the exact training system
# prompt so the model sees the catalog it was trained on. Default off → native
# behaviour is untouched.

def _sft_json_actions_enabled() -> bool:
    return os.environ.get("TERRABOX_SFT_JSON_ACTIONS", "").strip().lower() in ("1", "true", "yes")


def _load_sft_system_prompt() -> str | None:
    path = os.environ.get("TERRABOX_SFT_SYSTEM_PROMPT_FILE", "").strip()
    if path and os.path.isfile(path):
        try:
            return open(path, encoding="utf-8").read()
        except Exception:
            return None
    return None


def _extract_first_json_object(text: str) -> dict | None:
    """Return the first balanced {...} object in text parsed as JSON, or None."""
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except Exception:
                    return None
    return None


def _parse_sft_actions_to_tool_calls(content: str) -> list[dict]:
    """Parse SFT {thought, actions:[{tool, function_name, arguments}]} into
    LangChain tool_calls. Empty actions (final answer) → []."""
    obj = _extract_first_json_object(content or "")
    if not isinstance(obj, dict):
        return []
    actions = obj.get("actions")
    if actions is None and (obj.get("name") or obj.get("tool")) and "arguments" in obj:
        # Robustness: model emitted a bare {name/tool, arguments} call without the
        # {thought, actions:[...]} wrapper. Treat the object itself as one action.
        actions = [obj]
    actions = actions or []
    calls: list[dict] = []
    for idx, act in enumerate(actions):
        if not isinstance(act, dict):
            continue
        # Tool node looks up by LangChain name (toolkit__tool). Prefer the
        # explicit function_name; fall back to a bare "name" or the dotted slug.
        name = str(act.get("function_name") or act.get("name") or "").strip()
        if not name:
            name = str(act.get("tool") or "").replace(".", "__").strip()
        else:
            name = name.replace(".", "__")
        if not name:
            continue
        args = act.get("arguments")
        if not isinstance(args, dict):
            args = {}
        calls.append({"name": name, "args": args, "id": f"sftcall_{idx}", "type": "tool_call"})
    return calls


def _build_standard_prompt_blocks(rag_context: str = "") -> list[PromptBlock]:
    system_content = _REACT_SYSTEM_PROMPT
    if _sft_json_actions_enabled():
        sft_prompt = _load_sft_system_prompt()
        if sft_prompt:
            system_content = sft_prompt
    blocks = [
        PromptBlock(
            name="react_system",
            content=system_content,
            source="standard",
            cache_policy="static",
            version="v1",
        )
    ]
    if rag_context:
        blocks.append(
            PromptBlock(
                name="rag_context",
                content="## Relevant Knowledge Base Context\n\n" + rag_context,
                source="rag",
                cache_policy="dynamic",
            )
        )
    return blocks


def _build_standard_system_messages(rag_context: str = "") -> list[SystemMessage]:
    return PromptRenderer.render_system_messages(_build_standard_prompt_blocks(rag_context))


def _build_standard_tool_validator(config) -> ToolContractValidator:
    return ToolContractValidator(
        max_tool_calls_per_run=getattr(config, "max_tool_calls_per_run", 6),
        max_failed_tool_calls_per_run=getattr(config, "max_failed_tool_calls_per_run", 3),
        max_repeated_tool_failures=getattr(config, "max_repeated_tool_failures", 1),
    )


def _tool_name_to_slug(name: str) -> str:
    return name.replace("__", ".")


def _bucket_for_tool_slug(slug: str) -> str:
    if slug.startswith("geo_perception."):
        return "perception"
    if (
        slug.startswith("bash.")
        or slug.startswith("ipython.")
        or slug.startswith("ipython_code.")
        or slug.startswith("github.")
    ):
        return "risky"
    if slug.startswith("bing_search."):
        return "network"
    if slug.startswith("geo_raster.") or slug.startswith("georaster.") or slug.startswith("disaster_response."):
        return "compute"
    return "default"


def _last_tool_calls(state: dict) -> list[dict]:
    messages = state.get("messages") or []
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            return list(getattr(message, "tool_calls", []) or [])
    return []


def _tool_call_needs_human_approval(call: dict, config) -> bool:
    name = str(call.get("name") or "")
    if not name:
        return False
    slug = _tool_name_to_slug(name)
    return (
        ConfigurableToolApprovalPolicy.from_config(config).requirement_for(
            slug,
            call.get("args") or {},
            bucket=_bucket_for_tool_slug(slug),
        )
        is not None
    )


def _route_after_standard_agent(state: dict, config):
    calls = _last_tool_calls(state)
    if not calls:
        # Every completed tool loop passes through the final answer writer.
        # This also handles failed/insufficient tool evidence explicitly.
        return "finalize"
    if any(_tool_call_needs_human_approval(call, config) for call in calls):
        return "approval_gate"
    return "tools"


def _route_after_approval_gate(state: dict):
    # A denied call is returned to the model as a failed ToolMessage by the
    # tools node; it must not discard approved calls from the same AI turn.
    return "tools"


def _make_finalizer_node(llm):
    """Ask the model to summarize all accumulated tool evidence for the user."""
    def finalizer(state: StandardAgentState):
        messages = list(state.get("messages") or [])
        evidence: list[str] = []
        for message in messages:
            if not isinstance(message, ToolMessage):
                continue
            raw = message.content
            if isinstance(raw, dict):
                raw = raw.get("text") or raw.get("answer") or raw.get("output") or raw
            text = str(raw or "").replace("\\n", " ").strip()
            # Keep evidence bounded and remove protocol-only wrappers.
            if len(text) > 3000:
                text = text[:3000] + "..."
            evidence.append(f"{getattr(message, 'name', 'tool')}: {text}")
        prompt = SystemMessage(content=(
            "You are the final answer writer. The following is a normalized evidence "
            "summary from all tools in this run:\n\n" + "\n".join(evidence) +
            "\n\nAnswer the user's original question using ALL relevant evidence. "
            "Return only concise natural-language prose suitable for a chat answer. "
            "Never return JSON, key names such as text/output/answer, tool traces, "
            "tables, protocol fields, or analysis. If evidence is insufficient or "
            "a tool failed, clearly say that a reliable conclusion cannot be determined."
        ))
        try:
            response = llm.invoke([prompt])
            content = str(getattr(response, "content", "") or "").strip()
            suspicious = (
                '"text"' in content or '"output"' in content or
                "本次工具调用" in content or "Tool Execution Trace" in content or
                (content.startswith("{") and content.endswith("}")) or "| Distance" in content
            )
            if suspicious:
                response = AIMessage(content="已完成工具分析，但模型返回了不可直接展示的结构化结果，暂时无法生成简洁结论。")
        except Exception as exc:
            logger.warning("Final answer synthesis failed: %s", exc)
            response = AIMessage(content="无法可靠完成该任务：最终答案生成服务暂时不可用，请稍后重试。")
        return {"messages": [response], "finalizing": True}
    return finalizer


def _make_standard_agent_node(llm, tools: list):
    sft_mode = _sft_json_actions_enabled()
    # In SFT mode do NOT bind_tools: the SFT system prompt already carries the
    # catalog, and binding would inject a second (Hermes) tool schema that
    # confuses a model trained to emit JSON-in-content tool calls.
    model = llm if sft_mode else (llm.bind_tools(tools) if tools else llm)

    def agent_node(state: StandardAgentState):
        response = model.invoke(state.get("messages", []))
        if sft_mode and not (getattr(response, "tool_calls", None) or []):
            parsed = _parse_sft_actions_to_tool_calls(getattr(response, "content", "") or "")
            if parsed:
                response.tool_calls = parsed
        return {"messages": [response], "approval_decisions": {}}

    return agent_node


def _make_standard_approval_gate_node(config):
    def approval_gate_node(state: StandardAgentState):
        decisions: dict[str, str] = {}
        for call in _last_tool_calls(state):
            if not _tool_call_needs_human_approval(call, config):
                continue
            name = str(call.get("name") or "")
            slug = _tool_name_to_slug(name)
            call_id = str(call.get("id") or "")
            try:
                require_human_approval_before_tool(
                    tool_slug=slug,
                    arguments=call.get("args") or {},
                    bucket=_bucket_for_tool_slug(slug),
                    step_id=None,
                    config=config,
                )
                decisions[call_id] = "approved"
            except Exception as exc:
                decisions[call_id] = f"denied: {exc}"
        return {"approval_decisions": decisions}

    return approval_gate_node


def _make_standard_tools_node(tools: list):
    tools_by_name = {tool.name: tool for tool in tools}

    def tools_node(state: StandardAgentState):
        outputs: list[ToolMessage] = []
        approval_decisions = state.get("approval_decisions") or {}
        for call in _last_tool_calls(state):
            name = str(call.get("name") or "")
            call_id = str(call.get("id") or "")
            decision = approval_decisions.get(call_id, "")
            if decision.startswith("denied"):
                reason = decision.partition(":")[2].strip()
                result = "Tool execution error: Human approval denied"
                if reason:
                    result += f": {reason}"
            else:
                tool = tools_by_name.get(name)
                if tool is None:
                    result = f"Tool execution error: Tool not found: {name}"
                else:
                    try:
                        result = tool.invoke(call.get("args") or {})
                    except Exception as exc:
                        result = f"Tool execution error: {type(exc).__name__}: {exc}"
            outputs.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=call_id,
                    name=name,
                )
            )
        return {"messages": outputs, "approval_decisions": {}}

    return tools_node


def build_standard_graph(llm, tools: list, config):
    builder = StateGraph(StandardAgentState)
    builder.add_node("agent", _make_standard_agent_node(llm, tools))
    builder.add_node("approval_gate", _make_standard_approval_gate_node(config))
    builder.add_node("tools", _make_standard_tools_node(tools))
    builder.add_node("finalize", _make_finalizer_node(llm))

    builder.set_entry_point("agent")
    builder.add_conditional_edges(
        "agent",
        lambda state: _route_after_standard_agent(state, config),
        {"approval_gate": "approval_gate", "tools": "tools", "finalize": "finalize", END: "finalize"},
    )
    builder.add_conditional_edges(
        "approval_gate",
        _route_after_approval_gate,
        {"tools": "tools", "agent": "agent"},
    )
    builder.add_edge("tools", "agent")
    builder.add_edge("finalize", END)
    return builder.compile()


def _prepare_standard_prompt(history: list, user_message: str, user, db, llm, tools: list, *, include_prompt_blocks: bool = False):
    from ...db.models import KnowledgeBase

    has_kbs = db.query(KnowledgeBase).filter_by(owner_id=user.id).first() is not None
    intent = _classify_intent(user_message, has_tools=bool(tools), has_kbs=has_kbs)
    rewritten = _rewrite_query(user_message, history, llm)

    rag_context = ""
    if intent.value in ("knowledge_qa", "tool_call"):
        rag_context = _inject_rag_context(rewritten, user, db)
    prompt_blocks = _build_standard_prompt_blocks(rag_context)
    _record_decision_step(intent, rewritten, has_tools=bool(tools), has_kbs=has_kbs, prompt_blocks=prompt_blocks)
    history = PromptRenderer.render_system_messages(prompt_blocks) + history

    if include_prompt_blocks:
        return intent, history, prompt_blocks
    return intent, history


def _tool_result_failed(message: ToolMessage) -> bool:
    text = str(message.content).lower()
    return any(
        marker in text
        for marker in (
            "tool execution error",
            "tool contract validation failed",
            "tool execution timed out",
            "traceback",
        )
    )


def _tool_transparency_text(messages: list) -> str:
    tool_names_by_id: dict[str, str] = {}
    for message in messages:
        for call in getattr(message, "tool_calls", []) or []:
            call_id = call.get("id")
            name = call.get("name")
            if call_id and name:
                tool_names_by_id[call_id] = name

    rows: list[str] = []
    seen: set[str] = set()
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        call_id = getattr(message, "tool_call_id", "") or ""
        if call_id in seen:
            continue
        seen.add(call_id)
        name = tool_names_by_id.get(call_id) or getattr(message, "name", "") or "unknown_tool"
        status = "失败" if _tool_result_failed(message) else "成功"
        rows.append(f"- {name}: {status}")

    if not rows:
        return ""
    return "本次工具调用：\n" + "\n".join(rows)


def _append_tool_transparency_to_final(state: dict | None) -> str:
    if not state or "messages" not in state or not state["messages"]:
        return ""
    messages = state["messages"]
    final = messages[-1]
    if not isinstance(final, AIMessage):
        return ""
    current = str(final.content or "")
    if "本次工具调用" in current:
        return ""
    transparency = _tool_transparency_text(messages)
    if not transparency:
        return ""
    final.content = f"{current.rstrip()}\n\n{transparency}" if current.strip() else transparency
    return transparency


def _terminate_answer(state: dict | None) -> str:
    """Extract the answer submitted through the OEA-compatible terminate tool."""
    if not state or "messages" not in state:
        return ""
    for message in reversed(state["messages"]):
        if not isinstance(message, ToolMessage):
            continue
        name = str(getattr(message, "name", "") or "")
        if name not in {"terminate", "compute__terminate", "compute.terminate"}:
            continue
        content = message.content
        if isinstance(content, dict):
            value = content.get("answer") or content.get("ans") or content.get("output")
            if value:
                return str(value)
        text = str(content or "")
        if text:
            return text
    return ""


def _assistant_final_answer(state: dict | None) -> str:
    """Return the final natural-language assistant message, if present."""
    if not state:
        return ""
    messages = state.get("messages") or []
    if not messages:
        return ""
    final = messages[-1]
    if not isinstance(final, AIMessage) or getattr(final, "tool_calls", None):
        return ""
    content = final.content
    if isinstance(content, dict):
        content = content.get("answer") or content.get("output") or content.get("text") or ""
    return str(content or "").strip()


def _human_readable_answer(answer: str) -> str:
    """Keep the final response concise enough for the Agent conversation."""
    text = str(answer or "").strip()
    if not text:
        return ""
    # Prefer an explicit corrected/final answer line from verbose OEA reports.
    import re
    # Normalize leaked JSON/text wrapper before extracting the actual result.
    text = text.replace('\\n', ' ').replace('\\"', '"')
    text = re.sub(r'^[\s\"{}]*text\s*:\s*\"?', '', text, flags=re.IGNORECASE)
    leaked = re.search(
        r"([A-Z][^,\n]+?)\s*,?\s*(?:and\s+)?([A-Z][^,\n]+?)\s+(?:,\s*)?"
        r"(?:distance\s*=\s*|Road-network distance\s*:\s*)([\d,]+(?:\.\d+)?)\s*(?:m|meters?)",
        text,
        flags=re.IGNORECASE,
    )
    if leaked and ("Distances" in text or "Road-network" in text):
        return f"Closest pair: {leaked.group(1).strip()} and {leaked.group(2).strip()}\nRoad-network distance: {leaked.group(3)} meters"
    matches = re.findall(
        r"(?:corrected final answer|final answer)\s*:?\s*(.+?)(?:\n|$)",
        text,
        flags=re.IGNORECASE,
    )
    if matches:
        text = matches[-1].strip().strip("*")
    # If a report contains a clear closest-pair sentence, retain only that
    # sentence and its distance rather than the full table and trace.
    match = re.search(
        r"(?:closest pair is|closest pair:)\s*(.+?)(?:\.|\n).*?"
        r"(?:distance(?: of|:)?)\s*([\d,]+(?:\.\d+)?)\s*meters?",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match:
        return f"Closest pair: {match.group(1).strip()}\nRoad-network distance: {match.group(2)} meters"
    marker = text.find("本次工具调用：")
    if marker >= 0:
        text = text[:marker].strip()
    return text[:1200].strip()


def _evidence_fallback_answer(state: dict | None) -> str:
    """Produce a compact answer when the model stops after a tool result."""
    if not state:
        return ""
    import re
    texts: list[str] = []
    for message in reversed(state.get("messages") or []):
        if isinstance(message, ToolMessage):
            content = message.content
            if isinstance(content, dict):
                content = content.get("text") or content.get("output") or content.get("answer") or ""
            texts.append(str(content or ""))
    joined = "\n".join(texts)
    distances = re.findall(r"([^,\n]+?)\s*,\s*([^,\n]+?),\s*distance=([\d.]+)\s*m", joined)
    if distances:
        best = min(distances, key=lambda item: float(item[2]))
        return f"Closest pair: {best[0].strip()} and {best[1].strip()}\nRoad-network distance: {best[2]} meters"
    # Never expose arbitrary raw tool payloads as the final answer.
    if any(text.lower().startswith("tool execution error") for text in texts):
        return "无法可靠完成该任务：至少一个工具调用失败，请检查工具错误信息后重试。"
    return ""


def run_standard_agent(
    session_id: str,
    user_message: str,
    image_paths: list[str],
    user,
    db: Session,
    config,
) -> str:
    ensure_run_context(session_id, user_message, image_paths, user, db, config)
    llm = get_llm(config)
    tools = build_langchain_tools(user, pre_execute_validator=_build_standard_tool_validator(config))
    graph = build_standard_graph(llm, tools, config)

    record, history = prepare_history(session_id, user_message, image_paths, user, db, llm=llm)
    intent, history = _prepare_standard_prompt(history, user_message, user, db, llm, tools)

    io = get_io_logger()
    log_session_start(io, session_id, user_message, image_paths)

    try:
        timeout_s = config.agent_timeout_seconds if getattr(config, "agent_timeout_seconds", 0) > 0 else None
        if timeout_s:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(
                    graph.invoke,
                    {"messages": history},
                    config=build_langchain_config(
                        config,
                        recursion_limit=config.max_iterations,
                        metadata={"intent": intent.value, "image_count": len(image_paths)},
                    ),
                )
                try:
                    result = future.result(timeout=timeout_s)
                except concurrent.futures.TimeoutError:
                    raise TimeoutError(f"Agent timed out after {timeout_s}s")
        else:
            result = graph.invoke(
                {"messages": history},
                config=build_langchain_config(
                    config,
                    recursion_limit=config.max_iterations,
                    metadata={"intent": intent.value, "image_count": len(image_paths)},
                ),
            )
    except Exception as exc:
        io.error(f"[ERROR]    {type(exc).__name__}: {exc}")
        fail_run(str(exc), metadata_update={"intent": intent.value})
        raise

    _append_tool_transparency_to_final(result)
    log_messages(io, result["messages"][len(history):])
    final = finalize_session(record, result, db, io)
    finish_run("completed", final_response=final, metadata_update={"intent": intent.value})
    return final


async def stream_standard_agent(
    session_id: str,
    user_message: str,
    image_paths: list[str],
    user,
    db: Session,
    config,
) -> AsyncIterator[str]:
    yield ": keepalive\n\n"
    io = get_io_logger()

    try:
        loop = asyncio.get_running_loop()
        ensure_run_context(session_id, user_message, image_paths, user, db, config)
        for event in drain_events():
            yield to_sse(event)
        llm = await loop.run_in_executor(None, get_llm, config)
        tools = build_langchain_tools(user, pre_execute_validator=_build_standard_tool_validator(config))
        graph = build_standard_graph(llm, tools, config)
        record, history = prepare_history(session_id, user_message, image_paths, user, db, llm=llm)
        intent, history = _prepare_standard_prompt(history, user_message, user, db, llm, tools)
        for event in drain_events():
            yield to_sse(event)
    except Exception as exc:
        io.error(f"[SETUP ERROR] {type(exc).__name__}: {exc}")
        fail_run(str(exc))
        async for sse in emit_failure_sse(session_id, str(exc)):
            yield sse
        return

    log_session_start(io, session_id, user_message, image_paths, mode="stream")

    parser = ThinkParser()
    final_state: dict | None = None
    last_message_state: dict | None = None

    try:
        import asyncio as _asyncio

        keepalive_interval = 5.0
        aiter = graph.astream_events(
            {"messages": history},
            version="v2",
            config=build_langchain_config(
                config,
                recursion_limit=config.max_iterations,
                metadata={"intent": intent.value, "image_count": len(image_paths)},
            ),
        )
        loop = _asyncio.get_running_loop()
        next_event = loop.create_task(aiter.__anext__())
        timeout_s = getattr(config, "agent_timeout_seconds", 0)
        deadline = (loop.time() + timeout_s) if timeout_s > 0 else None

        try:
            while True:
                done, _ = await _asyncio.wait({next_event}, timeout=keepalive_interval)
                if deadline and loop.time() > deadline:
                    raise TimeoutError(f"Agent stream timed out after {timeout_s}s")
                if not done:
                    for sse in drain_events_as_sse(drain_events):
                        yield sse
                    yield ": keepalive\n\n"
                    continue

                try:
                    event = next_event.result()
                except StopAsyncIteration:
                    break

                next_event = loop.create_task(aiter.__anext__())
                etype = event["event"]

                if etype == "on_chat_model_stream":
                    chunk = event["data"]["chunk"]
                    token = chunk.content if isinstance(chunk.content, str) else ""
                    if token:
                        for ptype, text in parser.feed(token):
                            if text:
                                yield f"data: {json.dumps({'type': ptype, 'token': text}, ensure_ascii=False)}\n\n"

                elif etype == "on_chain_end":
                    output = event.get("data", {}).get("output") or {}
                    if isinstance(output, dict) and "messages" in output:
                        # LangGraph emits an on_chain_end event for every node.
                        # The last event is often the tools node, whose output
                        # ends in ToolMessage and has no user-facing answer.
                        # Keep only a terminal AI message (without pending
                        # tool calls) as the stream's final state.
                        messages = output.get("messages") or []
                        if messages:
                            last_message_state = output
                            last = messages[-1]
                            if isinstance(last, AIMessage) and not getattr(last, "tool_calls", None):
                                final_state = output

                for sse in drain_events_as_sse(drain_events):
                    yield sse
        finally:
            if not next_event.done():
                next_event.cancel()
                try:
                    await next_event
                except (_asyncio.CancelledError, StopAsyncIteration):
                    pass

    except Exception as exc:
        io.error(f"[ERROR]    {type(exc).__name__}: {exc}")
        fail_run(str(exc), metadata_update={"intent": intent.value})
        async for sse in emit_failure_sse(session_id, str(exc)):
            yield sse
        return

    for ptype, text in parser.flush():
        if text:
            yield f"data: {json.dumps({'type': ptype, 'token': text}, ensure_ascii=False)}\n\n"

    if final_state is None:
        final_state = last_message_state

    # OEA-compatible agents submit their final answer through compute.terminate.
    # That result is a ToolMessage, so it must be promoted to a normal response
    # even when no terminal AIMessage was emitted after the tool call.
    answer = _terminate_answer(final_state)
    terminal_tool_answer = bool(answer)
    if not answer:
        answer = _assistant_final_answer(final_state)
    if not answer:
        answer = _evidence_fallback_answer(final_state)
    if answer:
        answer = _human_readable_answer(answer)
    if answer and final_state is not None:
        messages = list(final_state.get("messages") or [])
        if terminal_tool_answer or not (messages and isinstance(messages[-1], AIMessage)):
            messages.append(AIMessage(content=answer))
        else:
            messages[-1].content = answer
        final_state = {**final_state, "messages": messages}
    transparency = _append_tool_transparency_to_final(final_state)
    if answer:
        yield f"data: {json.dumps({'type': 'response', 'token': answer}, ensure_ascii=False)}\n\n"
    if transparency:
        token = "\n\n" + transparency
        yield f"data: {json.dumps({'type': 'response', 'token': token}, ensure_ascii=False)}\n\n"

    finalize_stream_result(record, final_state, db, io, metadata_update={"intent": intent.value})
    for sse in drain_events_as_sse(drain_events):
        yield sse
