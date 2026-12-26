import asyncio
import json
from types import SimpleNamespace

from verl.experimental.agent_loop.tool_parser import ToolParser
from verl.tools.schemas import OpenAIFunctionToolSchema

from terrabox.evolution.experience_evo_rl.online_agent_loop import (
    TerraboxSftJsonToolParser,
    TerraboxToolAgentLoop,
    ToolAgentLoop,
    _validation_safe_reward_metrics,
)
from terrabox.evolution.experience_evo_rl.runner import _sanitize_openai_parameters
from terrabox.evolution.artifact_credit_rl.credit import redundant_tool_call


class FixedTokenizer:
    def decode(self, _response_ids, skip_special_tokens=False):
        text = json.dumps(
            {
                "actions": [
                    {
                        "tool": "geo_perception.vlm_analyze",
                        "arguments": {"image_path": "tmp/input.png"},
                    }
                ]
            }
        )
        return text if skip_special_tokens else f"{text}<|im_end|>"


def test_validation_reward_metrics_flatten_nested_values_and_drop_lists():
    metrics = _validation_safe_reward_metrics({
        "score": -0.5,
        "answer_grounding": {"signal": None, "confidence": 0.0, "reason": "no_evidence"},
        "evidence_call_indices": [1, 2],
    })

    assert metrics == {
        "score": -0.5,
        "answer_grounding.signal": 0.0,
        "answer_grounding.confidence": 0.0,
        "answer_grounding.reason": "no_evidence",
    }


def test_sft_json_parser_registers_and_maps_terrabox_tool_names():
    assert ToolParser._registry["terrabox_sft_json"] is TerraboxSftJsonToolParser

    parser = TerraboxSftJsonToolParser(FixedTokenizer())
    content, calls = asyncio.run(parser.extract_tool_calls([1, 2, 3]))

    assert content == ""
    assert len(calls) == 1
    assert calls[0].name == "geo_perception__vlm_analyze"
    assert json.loads(calls[0].arguments) == {"image_path": "tmp/input.png"}


def test_agent_loop_protocol_comes_from_verl_parser(monkeypatch):
    def set_parser(self, *args, **kwargs):
        self.tool_parser_name = "hermes"

    monkeypatch.setattr(ToolAgentLoop, "__init__", set_parser)
    loop = TerraboxToolAgentLoop(config={"tool_protocol": "sft-json"})

    assert loop.tool_protocol == "native"


def test_sft_tool_observation_matches_eval_user_turn(monkeypatch):
    async def capture_messages(self, messages, **kwargs):
        return messages

    monkeypatch.setattr(ToolAgentLoop, "apply_chat_template", capture_messages)
    loop = object.__new__(TerraboxToolAgentLoop)
    loop.tool_protocol = "sft-json"
    observation = {"role": "tool", "content": '{"status":"success"}'}

    messages = asyncio.run(loop.apply_chat_template([observation]))

    assert messages == [{"role": "user", "content": 'OBSERVATION:\n{"status":"success"}'}]


def test_native_tool_observation_keeps_tool_role(monkeypatch):
    async def capture_messages(self, messages, **kwargs):
        return messages

    monkeypatch.setattr(ToolAgentLoop, "apply_chat_template", capture_messages)
    loop = object.__new__(TerraboxToolAgentLoop)
    loop.tool_protocol = "native"
    observation = {"role": "tool", "content": '{"status":"success"}'}

    messages = asyncio.run(loop.apply_chat_template([observation]))

    assert messages == [observation]


def test_tool_schema_sanitizer_preserves_untyped_properties():
    schema = {
        "properties": {
            "query": {"description": "OSM tag dictionary"},
            "gpkg": {"type": "string"},
        }
    }
    assert _sanitize_openai_parameters(schema) == {
        "type": "object",
        "properties": {
            "query": {"description": "OSM tag dictionary"},
            "gpkg": {"type": "string"},
        },
    }


def test_oea_union_tool_parameters_keep_all_supported_input_types():
    cases = [
        ("osm_gis.add_pois_layer", "query", ["object", "string"]),
        ("osm_gis.display_on_geotiff", "layers", ["string", "array"]),
        ("osm_gis.display_on_map", "layers", ["string", "array"]),
    ]
    for slug, name, expected_types in cases:
        parameters = _sanitize_openai_parameters(
            {"properties": {name: {"description": "original input contract"}}},
            tool_slug=slug,
        )
        tool = OpenAIFunctionToolSchema.model_validate(
            {
                "type": "function",
                "function": {
                    "name": slug.replace(".", "__"),
                    "description": slug,
                    "parameters": parameters,
                },
            }
        )
        prop = tool.function.parameters.properties[name]
        assert prop.type == expected_types
        assert prop.description == "original input contract"

def test_terminal_answer_span_uses_final_generated_tokens_and_public_state():
    agent_data = SimpleNamespace(
        response_mask=[1, 1, 0, 1, 1, 1],
        extra_fields={"terrabox_tool_calls": []},
        messages=[{"role": "user", "content": "Summarize the raster statistics."}],
    )

    TerraboxToolAgentLoop._capture_terminal_action(agent_data)

    span = agent_data.extra_fields["terrabox_terminal_action_span"]
    assert (span["start"], span["end"]) == (3, 6)
    assert span["state_key"]


def test_repeated_identical_read_only_call_requires_matching_result():
    previous = {
        "slug": "compute.calculator",
        "arguments": {"expression": "1+1"},
        "status": "success",
        "observation_sha256": "same",
    }
    current = dict(previous)

    assert redundant_tool_call(previous, current)
    current["arguments"] = {"expression": "2+1"}
    assert not redundant_tool_call(previous, current)
    current = dict(previous, slug="osm_gis.add_index_layer")
    assert not redundant_tool_call(previous, current)
