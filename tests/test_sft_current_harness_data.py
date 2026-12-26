import json
import hashlib

from terrabox.evolution.sft.data_adapter import prepare_current_harness_swift_data


def test_current_harness_swift_data_keeps_tools_and_holds_out_train_rows(tmp_path):
    catalog = [
        {
            "slug": "compute.calculator",
            "function_name": "compute__calculator",
            "description": "Evaluate a numeric expression.",
            "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}},
        }
    ]
    source = tmp_path / "source.jsonl"
    with source.open("w", encoding="utf-8") as handle:
        for index in range(20):
            row = {
                "id": f"train_{index}",
                "messages": [{"role": "system", "content": "Use the provided tools."}],
                "tool_catalog": catalog,
                "ground_truth": "must not be copied",
            }
            handle.write(json.dumps(row) + "\n")

    result = prepare_current_harness_swift_data(source, tmp_path / "prepared", seed=7)
    train = [json.loads(line) for line in (tmp_path / "prepared/train.jsonl").read_text().splitlines()]
    validation = [json.loads(line) for line in (tmp_path / "prepared/val.jsonl").read_text().splitlines()]

    assert len(train) == 19
    assert len(validation) == 1
    assert result["test_split_used_for_validation"] is False
    assert result["system_prompt_sha256"] == hashlib.sha256(
        b"Use the provided tools."
    ).hexdigest()
    assert (tmp_path / "prepared/system_prompt.txt").read_text() == "Use the provided tools."
    assert all(set(row) == {"messages", "tools"} for row in train + validation)
    assert all(row["tools"][0]["function"]["name"] == "compute__calculator" for row in train + validation)


def test_current_harness_swift_data_removes_duplicate_initial_plan_turn(tmp_path):
    catalog = [{
        "slug": "compute.calculator",
        "function_name": "compute__calculator",
        "description": "Evaluate a numeric expression.",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}},
    }]
    question = "Calculate the area from the provided measurements."
    source = tmp_path / "source.jsonl"
    with source.open("w", encoding="utf-8") as handle:
        for index in range(2):
            row = {
                "id": f"train_{index}",
                "messages": [
                    {"role": "system", "content": "Use the provided tools."},
                    {"role": "user", "content": f"Question: {question}"},
                    {"role": "assistant", "content": "I will calculate the area."},
                    {"role": "user", "content": question},
                    {
                        "role": "assistant",
                        "tool_calls": [{"type": "function", "function": {"name": "compute__calculator"}}],
                    },
                ],
                "tool_catalog": catalog,
            }
            handle.write(json.dumps(row) + "\n")

    result = prepare_current_harness_swift_data(source, tmp_path / "prepared")
    prepared_rows = [
        json.loads(line)
        for line in (tmp_path / "prepared/train.jsonl").read_text().splitlines()
        + (tmp_path / "prepared/val.jsonl").read_text().splitlines()
    ]

    assert result["initial_prompt_normalization"]["rows_normalized"] == 2
    assert all([message["role"] for message in row["messages"][:3]] == ["system", "user", "assistant"] for row in prepared_rows)
    assert all(row["messages"][1]["content"] == question for row in prepared_rows)


def test_current_harness_swift_data_records_explicit_source_exclusions(tmp_path):
    catalog = [{
        "slug": "compute.calculator",
        "function_name": "compute__calculator",
        "description": "Evaluate a numeric expression.",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}},
    }]
    source = tmp_path / "source.jsonl"
    with source.open("w", encoding="utf-8") as handle:
        for source_id in ("keep-1", "exclude-me", "keep-2"):
            handle.write(json.dumps({
                "id": source_id,
                "messages": [{"role": "system", "content": "Use tools."}],
                "tool_catalog": catalog,
            }) + "\n")

    result = prepare_current_harness_swift_data(
        source, tmp_path / "prepared", exclude_source_ids={"exclude-me"}
    )

    assert result["prepared_rows"] == 2
    assert result["explicitly_excluded_rows"] == [{
        "source_id": "exclude-me",
        "reason": "explicitly_excluded_before_token_length_preflight",
    }]

