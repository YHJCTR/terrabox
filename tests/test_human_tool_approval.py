from __future__ import annotations

from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from terrabox.agent.human_approval import ConfigurableToolApprovalPolicy
from terrabox.agent.modes import standard
from terrabox.managers.gpu_status import _parse_nvidia_smi_gpu_status


def test_human_tool_approval_policy_matches_slug_and_prefix():
    config = SimpleNamespace(
        human_tool_approval={
            "enabled": True,
            "include_gpu_snapshot": True,
            "rules": [
                {
                    "name": "gpu_model_tools",
                    "match": {
                        "slugs": ["codegen.generate_and_run"],
                        "prefixes": ["geo_perception."],
                    },
                    "action": "require_approval",
                }
            ],
        }
    )

    policy = ConfigurableToolApprovalPolicy.from_config(config)

    codegen = policy.requirement_for("codegen.generate_and_run", {}, bucket="default")
    perception = policy.requirement_for("geo_perception.vlm_analyze", {}, bucket="perception")
    raster = policy.requirement_for("geo_raster.raster_diff", {}, bucket="compute")

    assert codegen is not None
    assert codegen.policy_name == "gpu_model_tools"
    assert codegen.include_gpu_snapshot is True
    assert perception is not None
    assert raster is None


def test_human_tool_approval_policy_can_be_disabled():
    config = SimpleNamespace(
        human_tool_approval={
            "enabled": False,
            "rules": [
                {
                    "name": "gpu_model_tools",
                    "match": {"slugs": ["codegen.generate_and_run"]},
                    "action": "require_approval",
                }
            ],
        }
    )

    policy = ConfigurableToolApprovalPolicy.from_config(config)

    assert policy.requirement_for("codegen.generate_and_run", {}, bucket="default") is None


def test_gpu_status_parser_returns_concise_free_memory_and_utilization():
    parsed = _parse_nvidia_smi_gpu_status("0, 18231, 4\n1, 9210, 0\n")

    assert parsed == [
        {"id": "0", "free_mib": 18231, "utilization_pct": 4},
        {"id": "1", "free_mib": 9210, "utilization_pct": 0},
    ]


def test_standard_dynamic_route_sends_matching_tool_calls_to_approval_gate():
    config = SimpleNamespace(
        human_tool_approval={
            "enabled": True,
            "rules": [
                {
                    "name": "gpu_model_tools",
                    "match": {"slugs": ["codegen.generate_and_run"]},
                    "action": "require_approval",
                }
            ],
        }
    )
    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call-1",
                        "name": "codegen__generate_and_run",
                        "args": {"description": "test"},
                    }
                ],
            )
        ]
    }

    assert standard._route_after_standard_agent(state, config) == "approval_gate"


def test_standard_dynamic_route_bypasses_approval_for_unmatched_tools():
    config = SimpleNamespace(
        human_tool_approval={
            "enabled": True,
            "rules": [
                {
                    "name": "gpu_model_tools",
                    "match": {"slugs": ["codegen.generate_and_run"]},
                    "action": "require_approval",
                }
            ],
        }
    )
    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call-1",
                        "name": "geo_raster__raster_info",
                        "args": {"path": "a.tif"},
                    }
                ],
            )
        ]
    }

    assert standard._route_after_standard_agent(state, config) == "tools"


def test_approval_gate_preserves_calls_and_executes_approved_call_when_sibling_denied(monkeypatch):
    """A denied call must not discard an approved call from the same AI turn."""
    config = SimpleNamespace(
        human_tool_approval={
            "enabled": True,
            "rules": [
                {
                    "name": "gpu_model_tools",
                    "match": {"prefixes": ["geo_perception."]},
                    "action": "require_approval",
                }
            ],
        }
    )
    calls = [
        {
            "id": "approved-call",
            "name": "geo_perception__vlm_analyze",
            "args": {"image_path": "before.png"},
        },
        {
            "id": "denied-call",
            "name": "geo_perception__change_os_detect",
            "args": {"pre_path": "before.png", "post_path": "after.png"},
        },
    ]
    state = {"messages": [AIMessage(content="", tool_calls=calls)]}

    def approve_or_deny(*, tool_slug, **_kwargs):
        if tool_slug == "geo_perception.change_os_detect":
            raise PermissionError("Human denied tool execution")
        return object()

    monkeypatch.setattr(standard, "require_human_approval_before_tool", approve_or_deny)
    gate = standard._make_standard_approval_gate_node(config)
    gated = gate(state)

    assert gated["approval_decisions"] == {
        "approved-call": "approved",
        "denied-call": "denied: Human denied tool execution",
    }
    assert gated.get("messages") is None
    assert standard._route_after_approval_gate(gated) == "tools"

    class FakeTool:
        name = "geo_perception__vlm_analyze"

        def __init__(self):
            self.invocations = []

        def invoke(self, args):
            self.invocations.append(args)
            return {"status": "success"}

    approved_tool = FakeTool()
    tools_node = standard._make_standard_tools_node([approved_tool])
    tool_result = tools_node({**state, **gated})

    assert approved_tool.invocations == [{"image_path": "before.png"}]
    assert [message.tool_call_id for message in tool_result["messages"]] == [
        "approved-call",
        "denied-call",
    ]
    assert "Human approval denied" not in tool_result["messages"][0].content
    assert "Human approval denied" in tool_result["messages"][1].content
    assert tool_result["approval_decisions"] == {}


def test_last_tool_calls_finds_ai_message_before_tool_observations():
    call = {"id": "call-1", "name": "geo_perception__vlm_analyze", "args": {}}
    state = {
        "messages": [
            AIMessage(content="", tool_calls=[call]),
            ToolMessage(content="result", tool_call_id="call-1", name=call["name"]),
        ]
    }

    recovered = standard._last_tool_calls(state)
    assert len(recovered) == 1
    assert recovered[0]["id"] == call["id"]
    assert recovered[0]["name"] == call["name"]


def test_standard_graph_executes_approved_perception_call_after_user_approval(monkeypatch):
    config = SimpleNamespace(
        human_tool_approval={
            "enabled": True,
            "rules": [
                {
                    "name": "gpu_model_tools",
                    "match": {"prefixes": ["geo_perception."]},
                    "action": "require_approval",
                }
            ],
        },
        max_tool_calls_per_run=6,
        max_failed_tool_calls_per_run=3,
        max_repeated_tool_failures=1,
    )
    calls = [
        {"id": "approved-call", "name": "geo_perception__vlm_analyze", "args": {"image_path": "pre.png"}},
        {"id": "denied-call", "name": "geo_perception__change_os_detect", "args": {"pre_path": "pre.png"}},
    ]

    class FakeLLM:
        def __init__(self):
            self.agent_turns = 0

        def bind_tools(self, _tools):
            return self

        def invoke(self, _messages):
            self.agent_turns += 1
            if self.agent_turns == 1:
                return AIMessage(content="", tool_calls=calls)
            return AIMessage(content="The approved analysis completed.")

    class FakeTool:
        def __init__(self, name):
            self.name = name
            self.invocations = []

        def invoke(self, args):
            self.invocations.append(args)
            return f"result from {self.name}"

    def approve_vlm_and_deny_changeos(*, tool_slug, **_kwargs):
        if tool_slug == "geo_perception.change_os_detect":
            raise PermissionError("Human denied tool execution")
        return object()

    monkeypatch.setattr(standard, "require_human_approval_before_tool", approve_vlm_and_deny_changeos)
    vlm = FakeTool("geo_perception__vlm_analyze")
    changeos = FakeTool("geo_perception__change_os_detect")
    graph = standard.build_standard_graph(FakeLLM(), [vlm, changeos], config)

    result = graph.invoke({"messages": [HumanMessage(content="Analyze the images.")]})

    assert vlm.invocations == [{"image_path": "pre.png"}]
    assert changeos.invocations == []
    tool_messages = [message for message in result["messages"] if isinstance(message, ToolMessage)]
    assert [message.tool_call_id for message in tool_messages] == ["approved-call", "denied-call"]
    assert "Human approval denied" in tool_messages[1].content
    assert result["messages"][-1].content == "The approved analysis completed."
