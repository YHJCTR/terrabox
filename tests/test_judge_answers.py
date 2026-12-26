from scripts.judge_answers import _score_gen_task


def test_generation_score_rejects_plain_text_tool_execution_error():
    row = {
        "status": "completed",
        "conversation_history": [
            {
                "type": "AIMessage",
                "tool_calls": [{"name": "osm_gis__show_index_layer", "args": {}}],
            },
            {
                "type": "ToolMessage",
                "content": "Tool execution error: [Errno 2] output directory is missing",
            },
        ],
    }

    assert _score_gen_task(row, ["osm_gis.show_index_layer"]) == (
        0.0,
        "osm_gis.show_index_layer",
        "error",
    )


def test_generation_score_keeps_legacy_plain_text_success_fallback():
    row = {
        "status": "completed",
        "conversation_history": [
            {
                "type": "AIMessage",
                "tool_calls": [{"name": "geo_perception__add_text", "args": {}}],
            },
            {"type": "ToolMessage", "content": "Saved annotated image to output.jpg"},
        ],
    }

    assert _score_gen_task(row, ["geo_perception.add_text"]) == (
        1.0,
        "geo_perception.add_text",
        None,
    )
