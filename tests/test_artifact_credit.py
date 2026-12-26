import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import torch
import pytest

from terrabox.evolution.artifact_credit_rl.credit import (
    build_local_advantages,
    artifact_references,
    assess_answer_grounding,
    classify_observation,
    classify_observation_detail,
    compare_raster_grids,
    extract_observed_facts,
    inherited_failure_from_prior_calls,
    inspect_gpkg_boundary_contract,
    inspect_spatial_contract,
    is_redundant_readonly_call,
    output_artifact_references,
    referenced_prior_artifacts,
    referenced_root_input_records,
    redundant_tool_call_indices,
    root_input_artifact_records,
    state_key,
    unresolved_input_paths,
    verified_output_artifacts,
)
from terrabox.evolution.agent_rl.rewards import episode_reward


def test_state_key_tracks_public_prefix_and_artifact_ledger():
    messages = [{"role": "tool", "content": "created /tmp/a.gpkg"}]
    assert state_key(messages, [{"path": "/tmp/a.gpkg"}]) == state_key(messages, [{"path": "/tmp/a.gpkg"}])
    assert state_key(messages) != state_key([{"role": "tool", "content": "different"}])


def test_state_key_groups_same_user_state_across_assistant_plans():
    first = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "Count baseball fields in image.jpg"},
        {"role": "assistant", "content": "I will inspect the image first."},
    ]
    second = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "Count baseball fields in image.jpg"},
        {"role": "assistant", "content": "Let's detect baseball fields."},
    ]
    assert state_key(first) == state_key(second)


def test_state_key_ignores_rollout_specific_tool_call_ids():
    first = [
        {"role": "user", "content": "Analyze this image"},
        {"role": "tool", "content": "Found two objects", "tool_call_id": "call-a"},
    ]
    second = [
        {"role": "user", "content": "Analyze this image"},
        {"role": "tool", "content": "Found two objects", "tool_call_id": "call-b"},
    ]
    assert state_key(first) == state_key(second)


def test_state_key_normalizes_episode_specific_artifact_directory():
    first = [{"role": "tool", "content": "created /tmp/run/artifacts/online_train/sample_2/0123456789abcdef0123456789abcdef/out.gpkg"}]
    second = [{"role": "tool", "content": "created /tmp/run/artifacts/online_train/sample_2/fedcba9876543210fedcba9876543210/out.gpkg"}]
    assert state_key(first) == state_key(second)


def test_input_image_echo_is_not_recorded_as_output_artifact():
    observation = '{"original_path":"/data/image.jpg","saved":"/tmp/result.png"}'
    assert output_artifact_references(observation, {"image": "/data/image.jpg"}) == ["/tmp/result.png"]


def test_external_failure_is_unknown_but_clear_contract_error_is_negative():
    assert classify_observation("error", "Overpass request timeout") == (None, 0.0)
    assert classify_observation("error", "Missing required argument: file_path") == (-1.0, 1.0)
    assert classify_observation("error", "Image not found: /missing/input.jpg") == (None, 0.0)
    assert classify_observation(
        "error", "Raster file not found: /missing/input.tif", unresolved_input=True
    ) == (-1.0, 1.0)
    assert classify_observation(
        "error", "Raster file not found: /data/task/input.tif", task_input_reference=True
    ) == (None, 0.0)
    assert classify_observation("error", "Could not save output directory") == (None, 0.0)
    assert classify_observation("error", "Layer not found: hospitals") == (None, 0.0)
    signal, confidence = classify_observation("success", "saved output.gpkg")
    assert signal == 1.0 and confidence > 0


def test_causal_classifier_distinguishes_inherited_layer_failure():
    prior = [{
        "status": "error",
        "credit_signal": None,
        "arguments": {"gpkg": "/tmp/area.gpkg"},
        "observation_preview": "Overpass request timeout while creating hospitals",
    }]
    assert inherited_failure_from_prior_calls(
        {"gpkg": "/tmp/area.gpkg", "layer_name": "hospitals"},
        prior,
        "Layer not found: hospitals",
    ) is True
    detail = classify_observation_detail(
        "error",
        "Layer not found: hospitals",
        inherited=True,
    )
    assert detail["outcome_class"] == "inherited"
    assert classify_observation_detail(
        "error", "Unsupported file format: scene.jpg"
    )["outcome_class"] == "model"


def test_missing_file_from_unknown_prior_output_is_inherited():
    prior = [{
        "status": "error",
        "credit_signal": None,
        "arguments": {"area": "Banff", "output_path": "/tmp/episode/boundary.gpkg"},
        "observation_preview": "Nominatim TLS connection failed",
    }]
    current = {"gpkg": "/tmp/episode/boundary.gpkg", "layer": "area_boundary"}
    message = "File not found: /tmp/episode/boundary.gpkg"

    assert inherited_failure_from_prior_calls(current, prior, message) is True
    detail = classify_observation_detail("error", message, inherited=True)
    assert detail["signal"] is None
    assert detail["outcome_class"] == "inherited"


def test_unrelated_missing_file_stays_model_attributable():
    prior = [{
        "status": "error",
        "credit_signal": None,
        "arguments": {"area": "Banff", "output_path": "/tmp/episode/boundary.gpkg"},
        "observation_preview": "Nominatim TLS connection failed",
    }]
    current = {"gpkg": "/tmp/episode/other.gpkg", "layer": "area_boundary"}

    assert inherited_failure_from_prior_calls(current, prior, "File not found: /tmp/episode/other.gpkg") is False
    assert classify_observation_detail(
        "error",
        "File not found: /tmp/episode/other.gpkg",
        unresolved_input=True,
    )["outcome_class"] == "model"


def test_unresolved_geopackage_path_is_model_attributable():
    detail = classify_observation_detail(
        "error",
        "GeoPackage not found: /tmp/episode/guessed.gpkg",
        unresolved_input=True,
    )
    assert detail["outcome_class"] == "model"
    assert detail["cause"] == "unresolved_input_path"


def test_task_inputs_are_recorded_as_root_producers(tmp_path):
    source = tmp_path / "scene.jpg"
    source.write_bytes(b"image")
    root_inputs = root_input_artifact_records([str(source)])

    referenced = referenced_root_input_records({"image_path": str(source)}, root_inputs)

    assert len(referenced) == 1
    assert referenced[0]["source"] == "task_input"
    assert referenced[0]["artifact_id"]
    assert unresolved_input_paths({"image_path": str(tmp_path / "missing.jpg")}, root_inputs, []) == [
        str(tmp_path / "missing.jpg")
    ]
    assert unresolved_input_paths({"output_path": str(tmp_path / "preview.png")}, root_inputs, []) == []
    assert unresolved_input_paths(
        {"gpkg": "/tmp/terrabox_runtime/outputs/episode/missing.gpkg"}, root_inputs, []
    ) == ["/tmp/terrabox_runtime/outputs/episode/missing.gpkg"]


def test_duplicate_model_failures_are_counted_across_read_only_calls_once():
    first_failure = {
        "slug": "osm_gis.add_pois_layer",
        "arguments": {"gpkg": "/data/scene.jpg"},
        "status": "error",
        "credit_signal": -1.0,
        "credit_confidence": 1.0,
        "observation_preview": "unsupported file format",
        "observation_sha256": "same-failure",
    }
    bbox = {
        "slug": "osm_gis.get_bbox_from_raster",
        "arguments": {"geotiff": "/data/scene.jpg"},
        "status": "success",
        "credit_signal": 1.0,
        "credit_confidence": 0.75,
    }
    calls = [first_failure, bbox, dict(first_failure)]

    excluded = redundant_tool_call_indices(calls)
    reward, breakdown = episode_reward(calls, 3, 100, excluded_call_indices=excluded)

    assert excluded == {2}
    assert breakdown["error_tool_calls"] == 1
    assert breakdown["excluded_redundant_calls"] == 1
    assert reward > -1.0


def test_infrastructure_only_episode_gets_neutral_reward():
    reward, breakdown = episode_reward(
        [{"status": "error", "credit_signal": None}], 2, 100
    )

    assert reward == 0.0
    assert breakdown["unknown_tool_calls"] == 1
    assert breakdown["reward_informative"] is False


def test_answer_grounding_rewards_values_from_successful_spatial_observation():
    calls = [{
        "status": "success",
        "observation_preview": '{"class_percentages": {"Moderate urban decrease": 0.93, "Stable": 80.17}}',
    }]
    grounded = assess_answer_grounding("Moderate urban decrease is 0.93% and stable is 80.17%.", calls)
    generic = assess_answer_grounding("Summarize the NDBI change results.", calls)

    assert grounded["signal"] > 0
    assert grounded["numeric_hits"] == 2
    assert generic["signal"] < 0
    assert generic["reason"] == "generic_terminal_text_without_evidence"


def test_answer_grounding_does_not_treat_matching_class_names_as_numeric_evidence():
    observation = (
        '{"diff_layer_name":"NDBI_Change","index_type":"NDBI",'
        '"class_percentages":{"Strong urban decrease":0.06,'
        '"Moderate urban decrease":0.93,"Stable / no significant change":80.17,'
        '"Moderate urban growth":18.59,"Strong urban growth":0.25},'
        '"summary":"NDBI Change Statistics"}'
    )
    summary = assess_answer_grounding(
        "Summarize the NDBI change results for moderate urban decrease and stable areas.",
        [{"status": "success", "observation_preview": observation}],
    )
    factual = assess_answer_grounding(
        "Moderate urban decrease was 0.93% and stable areas were 80.17%.",
        [{"status": "success", "observation_preview": observation}],
    )

    assert summary["signal"] < 0
    assert summary["reason"] == "generic_terminal_text_without_evidence"
    assert factual["signal"] > 0
    assert factual["numeric_hits"] == 2
    assert factual["evidence_call_indices"] == [0]


def test_answer_grounding_does_not_penalize_unknown_or_unparseable_observations():
    result = assess_answer_grounding("The analysis is complete.", [{
        "status": "error",
        "observation_preview": "Overpass request timeout",
    }])
    assert result["signal"] is None


def test_visible_artifact_paths_are_linked_to_later_tool_inputs():
    outputs = artifact_references("Saved /tmp/run/map.gpkg and ./results/preview.png")
    assert "/tmp/run/map.gpkg" in outputs
    prior = [{"artifact_dir": "/tmp/run", "output_artifacts": outputs}]
    assert referenced_prior_artifacts({"input_path": "/tmp/run/map.gpkg"}, prior) == ["/tmp/run/map.gpkg"]


def test_verified_outputs_require_current_tool_result_inside_episode_dir(tmp_path):
    episode_dir = tmp_path / "artifacts" / "sample_0" / "request"
    episode_dir.mkdir(parents=True)
    output = episode_dir / "map.gpkg"
    output.write_bytes(b"gpkg")
    index_path = episode_dir / "artifact_index.json"
    index_path.write_text(json.dumps({"artifacts": [
        {"tool": "osm_gis.create_map", "source": "tool_result", "path": str(output),
         "exists": True, "size_bytes": 4, "recorded_at": 20.0},
        {"tool": "osm_gis.create_map", "source": "task_data_file_resolution", "path": str(output),
         "exists": True, "size_bytes": 4, "recorded_at": 21.0},
        {"tool": "geo_perception.sam2_segment", "source": "tool_result", "path": str(output),
         "exists": True, "size_bytes": 4, "recorded_at": 22.0},
    ]}))

    actual = verified_output_artifacts(str(index_path), str(episode_dir), "osm_gis.create_map", 19.0)

    assert len(actual) == 1
    assert actual[0]["path"] == str(output)
    assert actual[0]["artifact_id"]
    assert actual[0]["metadata"]["metadata_readable"] is False


def test_local_credit_only_changes_matched_action_tokens_and_unknown_falls_back():
    key = "same-visible-state"
    events = [
        [{"state_key": key, "start": 1, "end": 3, "signal": 1.0, "confidence": 1.0}],
        [{"state_key": key, "start": 1, "end": 3, "signal": -1.0, "confidence": 1.0}],
        [{"state_key": key, "start": 1, "end": 3, "signal": None, "confidence": 0.0}],
    ]
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 0], [1, 1, 1, 0]])
    fallback = torch.full((3, 4), 0.25)
    actual, metrics = build_local_advantages(events, mask, fallback)
    assert torch.equal(actual[:, 0], fallback[:, 0])
    assert torch.equal(actual[:, 3], fallback[:, 3])
    assert actual[0, 1] > 0 and actual[1, 1] < 0
    assert torch.equal(actual[2], fallback[2])
    assert metrics["artifact_credit_tokens"] == 4
    assert metrics["artifact_credit_groups"] == 1


def test_insufficient_candidates_falls_back_episode_grpo():
    events = [[{"state_key": "one", "start": 0, "end": 2, "signal": 1.0, "confidence": 1.0}]]
    mask = torch.ones((1, 2), dtype=torch.long)
    fallback = torch.tensor([[0.2, 0.2]])
    actual, _ = build_local_advantages(events, mask, fallback)
    assert torch.equal(actual, fallback)


def test_repeated_state_events_in_one_rollout_do_not_form_comparison_group():
    events = [[
        {"state_key": "repeated", "start": 0, "end": 2, "signal": 1.0, "confidence": 1.0},
        {"state_key": "repeated", "start": 2, "end": 4, "signal": -1.0, "confidence": 1.0},
    ]]
    mask = torch.ones((1, 4), dtype=torch.long)
    fallback = torch.full((1, 4), 0.2)

    actual, metrics = build_local_advantages(events, mask, fallback)

    assert torch.equal(actual, fallback)
    assert metrics["artifact_credit_groups"] == 0
    assert metrics["artifact_credit_tokens"] == 0


def test_equal_local_outcomes_preserve_episode_advantage():
    events = [[{"state_key": "same", "start": 0, "end": 2, "signal": 1.0, "confidence": 1.0}],
              [{"state_key": "same", "start": 0, "end": 2, "signal": 1.0, "confidence": 1.0}]]
    mask = torch.ones((2, 2), dtype=torch.long)
    fallback = torch.tensor([[0.5, 0.5], [-0.5, -0.5]])
    actual, metrics = build_local_advantages(events, mask, fallback)
    assert torch.equal(actual, fallback)
    assert metrics["artifact_credit_groups"] == 0
    assert metrics["artifact_credit_tokens"] == 0


def test_raster_grid_contract_detects_crs_and_resolution_mismatch():
    first = {
        "crs": "EPSG:32648", "bounds": [0, 0, 100, 100],
        "width": 100, "height": 100, "resolution": [1, 1],
        "transform": [0, 1, 0, 100, 0, -1],
    }
    aligned = dict(first)
    mismatch = {**first, "crs": "EPSG:4326", "resolution": [2, 2]}

    assert compare_raster_grids(first, aligned)["status"] == "pass"
    result = compare_raster_grids(first, mismatch)
    assert result["status"] == "fail"
    assert result["checks"]["crs_match"] is False
    assert result["checks"]["resolution_match"] is False


def test_add_pois_requires_real_gpkg_area_boundary_contract(tmp_path):
    image = tmp_path / "scene.jpg"
    image.write_bytes(b"image")
    assert inspect_gpkg_boundary_contract(str(image))["status"] == "fail"

    gpkg = tmp_path / "scene.gpkg"
    with sqlite3.connect(gpkg) as connection:
        connection.execute("CREATE TABLE gpkg_contents (table_name TEXT)")
        connection.execute("INSERT INTO gpkg_contents VALUES ('other_layer')")
    missing_boundary = inspect_gpkg_boundary_contract(str(gpkg))
    assert missing_boundary["status"] == "fail"
    assert "area_boundary" in missing_boundary["reason"]

    with sqlite3.connect(gpkg) as connection:
        connection.execute("INSERT INTO gpkg_contents VALUES ('area_boundary')")
    assert inspect_gpkg_boundary_contract(str(gpkg))["status"] == "pass"


def test_add_pois_unavailable_gpkg_is_unknown_for_credit(tmp_path):
    result = inspect_gpkg_boundary_contract(str(tmp_path / "not_created.gpkg"))
    assert result["status"] == "unknown"


def test_downstream_failure_propagates_to_producer_action_tokens():
    shared_state = "same-producer-state"
    events = [
        [
            {"state_key": shared_state, "start": 0, "end": 2, "signal": 1.0, "confidence": 1.0,
             "artifact_roles": ["producer"], "output_artifact_ids": ["good-artifact"]},
            {"state_key": "consumer-good", "start": 2, "end": 4, "signal": 1.0, "confidence": 1.0,
             "outcome_class": "success", "outcome_cause": "tool_completed",
             "artifact_roles": ["consumer"], "input_artifact_ids": ["good-artifact"]},
        ],
        [
            {"state_key": shared_state, "start": 0, "end": 2, "signal": 1.0, "confidence": 1.0,
             "artifact_roles": ["producer"], "output_artifact_ids": ["bad-artifact"]},
            {"state_key": "consumer-bad", "start": 2, "end": 4, "signal": -1.0, "confidence": 1.0,
             "outcome_class": "model", "outcome_cause": "spatial_input_contract",
             "artifact_roles": ["consumer"], "input_artifact_ids": ["bad-artifact"]},
        ],
    ]
    mask = torch.ones((2, 4), dtype=torch.long)
    fallback = torch.zeros((2, 4))

    actual, metrics = build_local_advantages(events, mask, fallback)

    assert actual[0, 0] > actual[1, 0]
    assert torch.equal(actual[:, 2:], fallback[:, 2:])
    assert metrics["propagated_artifact_edges"] == 2


def test_non_local_lineage_routes_a_two_hop_consumer_signal():
    events = [
        [
            {"state_key": "producer", "start": 0, "end": 1, "signal": 1.0, "confidence": 1.0,
             "artifact_roles": ["producer"], "output_artifact_ids": ["a"]},
            {"state_key": "middle", "start": 1, "end": 2, "signal": 1.0, "confidence": 1.0,
             "outcome_class": "success", "outcome_cause": "tool_completed",
             "artifact_roles": ["producer", "consumer"], "input_artifact_ids": ["a"],
             "output_artifact_ids": ["b"]},
            {"state_key": "terminal", "start": 2, "end": 3, "signal": -1.0, "confidence": 1.0,
             "outcome_class": "model", "outcome_cause": "spatial_input_contract",
             "artifact_roles": ["consumer"], "input_artifact_ids": ["b"]},
        ],
        [
            {"state_key": "producer", "start": 0, "end": 1, "signal": 1.0, "confidence": 1.0,
             "artifact_roles": ["producer"], "output_artifact_ids": ["c"]},
            {"state_key": "middle", "start": 1, "end": 2, "signal": 1.0, "confidence": 1.0,
             "outcome_class": "success", "outcome_cause": "tool_completed",
             "artifact_roles": ["producer", "consumer"], "input_artifact_ids": ["c"],
             "output_artifact_ids": ["d"]},
            {"state_key": "terminal", "start": 2, "end": 3, "signal": 1.0, "confidence": 1.0,
             "outcome_class": "success", "outcome_cause": "tool_completed",
             "artifact_roles": ["consumer"], "input_artifact_ids": ["d"]},
        ],
    ]
    mask = torch.ones((2, 3), dtype=torch.long)
    fallback = torch.zeros((2, 3))
    actual, metrics = build_local_advantages(events, mask, fallback)
    assert actual[1, 0] > actual[0, 0]
    assert metrics["lineage_max_depth"] >= 2
    assert metrics["propagated_artifact_edges"] >= 4


def test_invalid_consumer_arguments_do_not_blame_a_valid_producer():
    events = [
        [
            {"state_key": "producer", "start": 0, "end": 1, "signal": 1.0, "confidence": 1.0,
             "artifact_roles": ["producer"], "output_artifact_ids": ["a"]},
            {"state_key": "consumer", "start": 1, "end": 2, "signal": 1.0, "confidence": 1.0,
             "outcome_class": "unknown", "outcome_cause": "unclassified_observation",
             "artifact_roles": ["consumer"], "input_artifact_ids": ["a"]},
        ],
        [
            {"state_key": "producer", "start": 0, "end": 1, "signal": 1.0, "confidence": 1.0,
             "artifact_roles": ["producer"], "output_artifact_ids": ["b"]},
            {"state_key": "consumer", "start": 1, "end": 2, "signal": -1.0, "confidence": 1.0,
             "outcome_class": "model", "outcome_cause": "invalid_argument",
             "artifact_roles": ["consumer"], "input_artifact_ids": ["b"]},
        ],
    ]
    mask = torch.ones((2, 2), dtype=torch.long)
    fallback = torch.zeros((2, 2))
    actual, metrics = build_local_advantages(events, mask, fallback)
    assert torch.equal(actual[:, 0], fallback[:, 0])
    assert metrics["propagated_artifact_edges"] == 0


def test_task_runner_installs_adapter_before_training(monkeypatch):
    pytest.importorskip("verl")
    from terrabox.evolution.artifact_credit_rl import train

    calls = []
    monkeypatch.setattr(train, "install_advantage_adapter", lambda: calls.append("install"))
    monkeypatch.setattr(train.TaskRunner, "run", lambda self, config: calls.append(("run", config)))

    config = object()
    train.ArtifactCreditTaskRunner().run(config)

    assert calls == ["install", ("run", config)]


def test_task_runner_is_wrapped_as_ray_remote_actor(monkeypatch):
    pytest.importorskip("verl")
    from terrabox.evolution.artifact_credit_rl import train

    calls = []

    class FakeRay:
        def remote(self, **options):
            calls.append(options)
            return lambda runner_class: ("remote", runner_class)

    remote_runner = train.make_remote_task_runner(FakeRay())

    assert calls == [{"num_cpus": 1}]
    assert remote_runner == ("remote", train.ArtifactCreditTaskRunner)


def test_advantage_adapter_writes_metrics_without_extending_batch_metadata(monkeypatch, tmp_path):
    pytest.importorskip("verl")
    from verl.trainer.ppo import ray_trainer
    from terrabox.evolution.artifact_credit_rl.verl_adapter import install_advantage_adapter

    events = np.empty(2, dtype=object)
    events[0] = [{"state_key": "shared", "start": 0, "end": 2, "signal": 1.0, "confidence": 1.0}]
    events[1] = [{"state_key": "shared", "start": 0, "end": 2, "signal": -1.0, "confidence": 1.0}]
    data = SimpleNamespace(
        batch={
            "response_mask": torch.ones((2, 3)),
            "advantages": torch.full((2, 3), 0.25),
        },
        non_tensor_batch={"terrabox_action_events": events},
    )
    monkeypatch.setattr(ray_trainer, "compute_advantage", lambda batch, *_args, **_kwargs: batch)
    trace_path = tmp_path / "artifact_credit_metrics.jsonl"
    monkeypatch.setenv("TERRABOX_ARTIFACT_CREDIT_TRACE_PATH", str(trace_path))

    install_advantage_adapter()
    result = ray_trainer.compute_advantage(data, "grpo")

    assert result is data
    assert result.batch["advantages"][0, 0] > 0
    assert result.batch["advantages"][1, 0] < 0
    assert set(result.non_tensor_batch) == {"terrabox_action_events"}
    metrics = json.loads(trace_path.read_text(encoding="utf-8"))
    assert metrics["artifact_credit_groups"] == 1


def test_bbox_and_solver_and_calculator_observation_grounding():
    det_obs = json.dumps({
        "status": "success",
        "count": 1,
        "objects": [
            {"area": 378641, "bbox": [0.0, 408.0, 705.0, 799.0], "label": "dam", "score": 0.92}
        ],
    })
    prior = [{
        "slug": "geo_perception.instructsam",
        "status": "success",
        "observation_preview": det_obs,
        "observed_facts": extract_observed_facts(det_obs),
    }]

    ok_draw = inspect_spatial_contract(
        "geo_perception.draw_bboxes",
        {"bbox": "(0.0, 408.0, 705.0, 799.0)", "image": "/tmp/a.jpg"},
        prior_calls=prior,
    )
    bad_draw = inspect_spatial_contract(
        "geo_perception.draw_bboxes",
        {"bbox": "(607.0, 172.0, 705.0, 589.0)", "image": "/tmp/a.jpg"},
        prior_calls=prior,
    )
    assert ok_draw[0]["status"] == "pass"
    assert bad_draw[0]["status"] == "fail"

    bad_solver = inspect_spatial_contract(
        "compute.solver",
        {"command": "x1, y1, x2, y2 = 80.0, 269.0, 160.0, 295.0\n"},
        prior_calls=prior,
    )
    assert bad_solver[0]["status"] == "fail"

    bad_self_dist = inspect_spatial_contract(
        "compute.calculator",
        {"expression": "round(sqrt((80.0 - 80.0)**2 + (269.0 - 269.0)**2) * 0.212, 2)"},
        prior_calls=prior,
    )
    assert any(c["name"] == "degenerate_geometry_calculation" and c["status"] == "fail" for c in bad_self_dist)

    ok_area = inspect_spatial_contract(
        "compute.calculator",
        {"expression": "round(378641 * (0.593**2), 2)"},
        prior_calls=prior,
    )
    bad_area = inspect_spatial_contract(
        "compute.calculator",
        {"expression": "184461 * (0.593**2)"},
        prior_calls=prior,
    )
    assert any(c["name"] == "calculator_area_grounding" and c["status"] == "pass" for c in ok_area)
    assert any(c["name"] == "calculator_area_grounding" and c["status"] == "fail" for c in bad_area)


def test_redundant_readonly_call_detection_and_indices():
    call1 = {
        "slug": "geo_perception.instructsam",
        "arguments": {"image": "/tmp/a.jpg", "text": "bridge", "top1": False},
        "status": "success",
        "observation_preview": '{"status":"success","count":1}',
    }
    call2 = dict(call1)
    assert is_redundant_readonly_call("geo_perception.instructsam", call1["arguments"], [call1]) is True
    assert redundant_tool_call_indices([call1, call2]) == {1}


def test_answer_grounding_visual_terminal_and_omitted_compute_value():
    good_visual = [{
        "slug": "geo_perception.draw_bboxes",
        "status": "success",
        "output_artifacts": ["/tmp/out.png"],
        "observation_preview": '{"status":"success","output_path":"/tmp/out.png"}',
        "spatial_contracts": [{"name": "bbox_observation_grounding", "status": "pass"}],
    }]
    bad_visual = [{
        "slug": "geo_perception.draw_bboxes",
        "status": "success",
        "output_artifacts": ["/tmp/out.png"],
        "observation_preview": '{"status":"success","output_path":"/tmp/out.png"}',
        "credit_outcome_cause": "spatial_input_contract",
        "spatial_contracts": [{"name": "bbox_observation_grounding", "status": "fail"}],
    }]
    assert assess_answer_grounding("<image>", good_visual)["reason"] == "verified_visual_artifact_terminal"
    assert assess_answer_grounding("<image>", good_visual)["signal"] > 0
    assert assess_answer_grounding("<image>", bad_visual)["reason"] == "visual_artifact_with_ungrounded_input"
    assert assess_answer_grounding("<image>", bad_visual)["signal"] < 0

    calc_calls = [{
        "slug": "compute.calculator",
        "status": "success",
        "observation_preview": "771.88",
    }]
    unit_grounded = assess_answer_grounding("The distance is 771.88m.", calc_calls)
    omitted = assess_answer_grounding("We computed the centroids and distance between bridges.", calc_calls)
    assert unit_grounded["signal"] > 0
    assert omitted["reason"] == "computed_value_omitted_from_answer"
    assert omitted["signal"] < 0


def test_advantage_adapter_gates_tiny_reward_noise_groups(monkeypatch):
    pytest.importorskip("verl")
    from verl.trainer.ppo import ray_trainer
    from terrabox.evolution.artifact_credit_rl.verl_adapter import install_advantage_adapter

    events = np.empty(2, dtype=object)
    events[0] = [{"state_key": "s", "start": 0, "end": 2, "signal": 1.0, "confidence": 1.0}]
    events[1] = [{"state_key": "s", "start": 0, "end": 2, "signal": 1.0, "confidence": 1.0}]
    data = SimpleNamespace(
        batch={
            "response_mask": torch.ones((2, 3)),
            "advantages": torch.tensor([[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]]),
            "token_level_rewards": torch.tensor([[0.0, 0.0, 0.9768], [0.0, 0.0, 0.9767]]),
        },
        non_tensor_batch={
            "terrabox_action_events": events,
            "uid": np.array(["prompt-1", "prompt-1"], dtype=object),
        },
    )
    monkeypatch.setattr(ray_trainer, "compute_advantage", lambda batch, *_args, **_kwargs: batch)
    monkeypatch.delenv("TERRABOX_ARTIFACT_CREDIT_TRACE_PATH", raising=False)
    install_advantage_adapter()
    result = ray_trainer.compute_advantage(data, "grpo")
    assert torch.all(result.batch["advantages"] == 0.0)


def test_gtpo_and_depgpo_advantage_modes():
    from terrabox.evolution.artifact_credit_rl.credit import (
        build_depgpo_advantages,
        build_gtpo_advantages,
    )

    events = [
        [
            {
                "state_key": "s0",
                "start": 0,
                "end": 2,
                "signal": 1.0,
                "confidence": 1.0,
                "outcome_class": "success",
                "output_artifact_ids": ["a1"],
                "input_artifact_ids": [],
            },
            {
                "state_key": "s1",
                "start": 2,
                "end": 4,
                "signal": -1.0,
                "confidence": 1.0,
                "outcome_class": "model",
                "outcome_cause": "spatial_input_contract",
                "output_artifact_ids": [],
                "input_artifact_ids": ["a1"],
            },
        ],
        [
            {
                "state_key": "s0",
                "start": 0,
                "end": 2,
                "signal": 1.0,
                "confidence": 1.0,
                "outcome_class": "success",
                "output_artifact_ids": ["a2"],
                "input_artifact_ids": [],
            },
            {
                "state_key": "s1",
                "start": 2,
                "end": 4,
                "signal": 1.0,
                "confidence": 1.0,
                "outcome_class": "success",
                "output_artifact_ids": [],
                "input_artifact_ids": ["a2"],
            },
        ],
    ]
    mask = torch.ones((2, 4))
    fallback = torch.zeros((2, 4))

    gtpo_adv, gtpo_m = build_gtpo_advantages(events, mask, fallback, local_weight=1.0, gamma=0.9)
    assert gtpo_m["credit_mode"] == "gtpo"
    assert gtpo_m["artifact_credit_groups"] == 2
    assert gtpo_adv[0, 0].item() < gtpo_adv[1, 0].item()

    # DepGPO ignores spatial_input_contract (treats both samples as execution success -> zero spread)
    dep_adv, dep_m = build_depgpo_advantages(events, mask, fallback, local_weight=1.0)
    assert dep_m["credit_mode"] == "depgpo"
    assert dep_m["propagated_artifact_edges"] == 2
    assert dep_m["artifact_credit_groups"] == 0
    assert torch.all(dep_adv == 0.0)


def test_decoupled_contract_penalty_softens_triple_whammy(monkeypatch):
    from terrabox.evolution.agent_rl.rewards import episode_reward

    calls = [
        {"status": "success", "credit_signal": 1.0, "observation_preview": "ok"},
        {
            "status": "success",
            "credit_signal": -1.0,
            "credit_outcome_cause": "spatial_input_contract",
            "observation_preview": "out.png",
        },
    ]
    monkeypatch.setenv("TERRABOX_DECOUPLED_CONTRACT_PENALTY", "0")
    r_strict, _ = episode_reward(calls, num_turns=2, response_tokens=200)
    monkeypatch.setenv("TERRABOX_DECOUPLED_CONTRACT_PENALTY", "1")
    r_decoupled, _ = episode_reward(calls, num_turns=2, response_tokens=200)
    assert r_decoupled > r_strict + 0.5


def test_gigpo_anchor_state_grouping_without_spatial_contract():
    from terrabox.evolution.artifact_credit_rl.credit import build_gigpo_advantages

    # Sample 0 fails at turn 1 (runtime error); Sample 1 succeeds at the same anchor state s_shared
    # even though Sample 1 reaches s_shared at turn 2 (shifted turn index).
    events = [
        [
            {"state_key": "s_shared", "start": 0, "end": 2, "outcome_class": "model", "outcome_cause": "runtime_error"},
        ],
        [
            {"state_key": "s_other", "start": 0, "end": 1, "outcome_class": "success"},
            {"state_key": "s_shared", "start": 1, "end": 3, "outcome_class": "success", "outcome_cause": "spatial_input_contract"},
        ],
    ]
    mask = torch.ones((2, 4))
    fallback = torch.zeros((2, 4))

    gigpo_adv, gigpo_m = build_gigpo_advantages(events, mask, fallback, local_weight=1.0, gamma=0.9)
    assert gigpo_m["credit_mode"] == "gigpo"
    assert gigpo_m["artifact_credit_groups"] == 1
    assert gigpo_adv[0, 0].item() < 0.0
    assert gigpo_adv[1, 1].item() > 0.0
    assert gigpo_adv[1, 0].item() == 0.0  # s_other had only 1 candidate -> unchanged


def test_verl_adapter_dr_grpo_backbone_orthogonal_with_salc(monkeypatch, tmp_path):
    pytest.importorskip("verl")
    from verl.trainer.ppo import ray_trainer
    from terrabox.evolution.artifact_credit_rl.verl_adapter import install_advantage_adapter

    events = np.empty(2, dtype=object)
    events[0] = [{"state_key": "shared", "start": 0, "end": 2, "signal": 1.0, "confidence": 1.0}]
    events[1] = [{"state_key": "shared", "start": 0, "end": 2, "signal": -1.0, "confidence": 1.0}]
    # Rewards [0.8, 0.2] -> mean=0.5 -> Dr.GRPO centered global adv = [+0.3, -0.3] (no /std!)
    rewards = torch.tensor([[0.0, 0.0, 0.8], [0.0, 0.0, 0.2]])
    data = SimpleNamespace(
        batch={
            "response_mask": torch.ones((2, 3)),
            "advantages": torch.tensor([[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]]),
            "token_level_rewards": rewards,
        },
        non_tensor_batch={"terrabox_action_events": events, "uid": np.array(["u0", "u0"])},
    )
    monkeypatch.setattr(ray_trainer, "compute_advantage", lambda batch, *_args, **_kwargs: batch)
    trace_path = tmp_path / "dr_grpo_salc_metrics.jsonl"
    monkeypatch.setenv("TERRABOX_ARTIFACT_CREDIT_TRACE_PATH", str(trace_path))
    monkeypatch.setenv("TERRABOX_ADV_BASE", "dr_grpo")
    monkeypatch.setenv("TERRABOX_CREDIT_MODE", "salc")
    monkeypatch.setenv("TERRABOX_ARTIFACT_CREDIT_WEIGHT", "0.35")

    install_advantage_adapter()
    result = ray_trainer.compute_advantage(data, "grpo")

    # Token 2 is outside local span -> pure Dr.GRPO (+0.3 / -0.3, NOT +/-1.0)
    assert abs(result.batch["advantages"][0, 2].item() - 0.3) < 1e-5
    assert abs(result.batch["advantages"][1, 2].item() - (-0.3)) < 1e-5
    # Token 0 is inside SALC local span -> (1 - 0.35)*0.3 + 0.35*(+1.0) = 0.545
    assert abs(result.batch["advantages"][0, 0].item() - 0.545) < 1e-5
    assert abs(result.batch["advantages"][1, 0].item() - (-0.545)) < 1e-5
    metrics = json.loads(trace_path.read_text(encoding="utf-8"))
    assert metrics["adv_base"] == "dr_grpo"
    assert metrics["credit_mode"] == "salc"
