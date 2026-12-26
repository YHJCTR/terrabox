import json
import os

from terrabox.agent import tool_executor


def test_inject_gpkg_skips_get_bbox_raster_mode(tmp_path):
    gpkg = tmp_path / "boundary.gpkg"
    gpkg.write_bytes(b"gpkg")
    tool_executor._gpkg_by_scope.clear()
    tool_executor._set_current_gpkg(str(gpkg))

    prepared = tool_executor._inject_gpkg(
        "osm_gis.get_bbox_from_raster",
        {"geotiff": "/tmp/source.tif"},
    )

    assert prepared == {"geotiff": "/tmp/source.tif"}


def test_inject_gpkg_supports_get_bbox_vector_mode(tmp_path):
    gpkg = tmp_path / "boundary.gpkg"
    gpkg.write_bytes(b"gpkg")
    tool_executor._gpkg_by_scope.clear()
    tool_executor._set_current_gpkg(str(gpkg))

    prepared = tool_executor._inject_gpkg(
        "osm_gis.get_bbox_from_raster",
        {"layer": "area_boundary"},
    )

    assert prepared == {"layer": "area_boundary", "gpkg": str(gpkg)}


def test_prepare_artifact_paths_resolves_task_data_file_basename(monkeypatch, tmp_path):
    monkeypatch.setenv("TERRABOX_ARTIFACT_INDEX_PATH", str(tmp_path / "artifact_index.json"))
    data_dir = tmp_path / "question45"
    data_dir.mkdir()
    raster = data_dir / "2022_08_01_1925_BT_31_Day.tif"
    raster.write_bytes(b"placeholder")

    monkeypatch.delenv("TERRABOX_ARTIFACT_OUTPUT_DIR", raising=False)
    monkeypatch.delenv("TERRABOX_TOKEN_ARTIFACT_DIR", raising=False)
    monkeypatch.setenv("TERRABOX_TASK_DATA_DIR", str(data_dir))
    monkeypatch.setenv("TERRABOX_TASK_DATA_FILES", json.dumps([str(raster)]))

    prepared, resolutions = tool_executor._prepare_artifact_paths(
        "geo_statistics.batch_raster_stats",
        {
            "input_paths": ["2022_08_01_1925_BT_31_Day.tif"],
            "output_path": "stats.json",
        },
    )

    assert prepared["input_paths"] == [str(raster)]
    assert prepared["output_path"].endswith("/artifacts/data/stats.json")
    assert os.path.isabs(prepared["output_path"])
    assert resolutions == [
        {
            "param": "input_paths[0]",
            "requested": "2022_08_01_1925_BT_31_Day.tif",
            "resolved": str(raster),
            "kind": "task_data_file_resolution",
        },
        {
            "param": "output_path",
            "requested": "stats.json",
            "resolved": prepared["output_path"],
            "kind": "output_redirect",
        },
    ]


def test_prepare_artifact_paths_repairs_duplicate_question_data_segment(monkeypatch, tmp_path):
    monkeypatch.setenv("TERRABOX_ARTIFACT_INDEX_PATH", str(tmp_path / "artifact_index.json"))
    monkeypatch.delenv("TERRABOX_ARTIFACT_OUTPUT_DIR", raising=False)
    monkeypatch.delenv("TERRABOX_TOKEN_ARTIFACT_DIR", raising=False)
    real = tmp_path / "data" / "earthbench" / "question_data" / "question3" / "B02.tif"
    real.parent.mkdir(parents=True)
    real.write_bytes(b"placeholder")
    bad = str(real).replace("/question_data/", "/question_data/question_data/")

    prepared, resolutions = tool_executor._prepare_artifact_paths(
        "earth_sci.calculate_pwv",
        {"b02": bad},
    )

    assert prepared["b02"] == str(real)
    assert resolutions[0]["kind"] == "path_normalization"


def test_prepare_artifact_paths_normalizes_local_file_uri(monkeypatch, tmp_path):
    monkeypatch.setenv("TERRABOX_ARTIFACT_INDEX_PATH", str(tmp_path / "artifact_index.json"))
    image = tmp_path / "scene image.tif"
    image.write_bytes(b"placeholder")
    monkeypatch.delenv("TERRABOX_TASK_DATA_DIR", raising=False)
    monkeypatch.setenv("TERRABOX_TASK_DATA_FILES", json.dumps([str(image)]))
    requested = image.as_uri()

    prepared, resolutions = tool_executor._prepare_artifact_paths(
        "geo_statistics.batch_raster_stats",
        {"input_paths": [requested]},
    )

    assert prepared["input_paths"] == [str(image)]
    assert resolutions == [
        {
            "param": "input_paths[0]",
            "requested": requested,
            "resolved": str(image),
            "kind": "local_path_normalization",
        }
    ]


def test_prepare_artifact_paths_ignores_query_and_fragment_for_task_file(monkeypatch, tmp_path):
    monkeypatch.setenv("TERRABOX_ARTIFACT_INDEX_PATH", str(tmp_path / "artifact_index.json"))
    image = tmp_path / "scene.tif"
    image.write_bytes(b"placeholder")
    monkeypatch.delenv("TERRABOX_TASK_DATA_DIR", raising=False)
    monkeypatch.setenv("TERRABOX_TASK_DATA_FILES", json.dumps([str(image)]))
    requested = f"/wrong/root/{image.name}?y=5000#band-1"

    prepared, resolutions = tool_executor._prepare_artifact_paths(
        "geo_statistics.batch_raster_stats",
        {"input_paths": [requested]},
    )

    assert prepared["input_paths"] == [str(image)]
    assert resolutions[0]["requested"] == requested
    assert resolutions[0]["resolved"] == str(image)
    assert resolutions[0]["kind"] == "task_data_file_resolution"


def test_prepare_artifact_paths_casefolds_only_unique_task_file(monkeypatch, tmp_path):
    monkeypatch.setenv("TERRABOX_ARTIFACT_INDEX_PATH", str(tmp_path / "artifact_index.json"))
    data_dir = tmp_path / "task"
    data_dir.mkdir()
    image = data_dir / "Scene.TIF"
    image.write_bytes(b"placeholder")
    monkeypatch.delenv("TERRABOX_TASK_DATA_DIR", raising=False)
    monkeypatch.setenv("TERRABOX_TASK_DATA_FILES", json.dumps([str(image)]))

    prepared, resolutions = tool_executor._prepare_artifact_paths(
        "geo_statistics.batch_raster_stats",
        {"input_paths": ["scene.tif"]},
    )

    assert prepared["input_paths"] == [str(image)]
    assert resolutions[0]["kind"] == "task_data_file_casefold_resolution"


def test_prepare_artifact_paths_does_not_casefold_ambiguous_task_files(monkeypatch, tmp_path):
    monkeypatch.setenv("TERRABOX_ARTIFACT_INDEX_PATH", str(tmp_path / "artifact_index.json"))
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    first = first_dir / "Scene.TIF"
    second = second_dir / "SCENE.tif"
    first.write_bytes(b"one")
    second.write_bytes(b"two")
    monkeypatch.delenv("TERRABOX_TASK_DATA_DIR", raising=False)
    monkeypatch.setenv("TERRABOX_TASK_DATA_FILES", json.dumps([str(first), str(second)]))

    prepared, resolutions = tool_executor._prepare_artifact_paths(
        "geo_statistics.batch_raster_stats",
        {"input_paths": ["scene.tif"]},
    )

    assert prepared["input_paths"] == ["scene.tif"]
    assert resolutions == []
