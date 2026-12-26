"""Conservative, label-free action credit utilities for artifact-producing tools."""
from __future__ import annotations

import hashlib
import json
import os
import re
from functools import lru_cache
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class ActionEvent:
    state_key: str
    start: int
    end: int
    signal: float | None
    confidence: float = 1.0


def state_key(messages: Iterable[dict[str, Any]], artifacts: Iterable[dict[str, Any]] = ()) -> str:
    """Hash the shared environment state, excluding rollout-specific assistant prose.

    Assistant plans and tool-call wording vary across sampled rollouts even when
    they face the same user request. System/user messages and observed tool
    results define the comparable public state. The artifact ledger captures
    which earlier outputs and calls have become part of that state.
    """
    public_messages = [
        _canonical_public_value({key: message.get(key) for key in ("role", "content", "name")})
        for message in messages
        if message.get("role") in {"system", "user", "tool"}
    ]
    payload = json.dumps({"messages": public_messages, "artifacts": _canonical_public_value(list(artifacts))}, sort_keys=True,
                         ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


_ARTIFACT_PATH = re.compile(r"(?:/|\./|[\w.-]+/)[^\s\"'<>]+\.(?:gpkg|tif|tiff|png|jpg|jpeg|geojson|json|csv|shp)\b", re.I)
_EPISODE_ARTIFACT_DIR = re.compile(r"(/artifacts/(?:[^/]+/)*sample_\d+/)[0-9a-f]{32}(?=/|$)", re.I)
_ANONYMOUS_RUNTIME_DIR = re.compile(
    r"(/terrabox_runtime/outputs/anonymous/)[0-9a-f-]{36}(?=/|$)", re.I
)
_NUMBER_TOKEN = re.compile(
    r"(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?"
    r"(?=\s*%|\s*(?:m|km|cm|mm|px|ha|sq|m2|km2|m²|km²|°|deg|degrees|meters?|kilometers?|pixels?|hectares?|percent)\b|(?![A-Za-z0-9_]))"
)
_WORD_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_-]{3,}")
_VISUAL_TERMINAL_SLUGS = {
    "geo_perception.draw_bboxes",
    "geo_perception.add_text",
    "image_ops.draw_bboxes",
    "image_ops.add_text",
    "compute.plot",
    "osm_gis.display_on_map",
    "osm_gis.display_on_geotiff",
    "osm_gis.show_index_layer",
}
_PRIMARY_COMPUTE_SLUGS = {
    "compute.calculator",
    "compute.solver",
    "geo_perception.count_given_object",
    "osm_gis.compute_index_change",
    "osm_gis.compute_route_dist",
}
_DETECTION_SOURCE_SLUGS = {
    "geo_perception.instructsam",
    "geo_perception.strip_rcnn_detect",
    "geo_perception.count_given_object",
    "geo_perception.sam2_segment",
    "geo_perception.change_os_detect",
}
_READONLY_SLUGS = {
    "compute.calculator",
    "compute.solver",
    "geo_perception.instructsam",
    "geo_perception.strip_rcnn_detect",
    "geo_perception.count_given_object",
    "geo_perception.sam2_segment",
    "geo_perception.region_attribute_description",
    "geo_perception.vlm_analyze",
    "geo_perception.ocr_extract",
    "osm_gis.get_bbox_from_raster",
    "bing_search.search",
}


def _salient_numbers(text: str) -> list[str]:
    """Extract answer-sized values while ignoring dates and path identifiers."""
    cleaned = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", str(text or ""))
    values: list[str] = []
    for match in _NUMBER_TOKEN.findall(cleaned):
        token = re.sub(r"\s+", "", match)
        bare = token.rstrip("%")
        try:
            value = float(bare)
        except ValueError:
            continue
        if not token.endswith("%") and 1900 <= abs(value) <= 2100:
            continue
        if abs(value) > 1e8:
            continue
        # JSON observations often expose 0.93 while a natural-language
        # answer writes 0.93%.  Keep the value comparable and treat the
        # percent sign as presentation rather than a separate answer fact.
        canonical = format(value, ".12g")
        if canonical not in values:
            values.append(canonical)
    return values


def _approx_number_in_set(
    value: str | float,
    candidates: Iterable[str | float],
    *,
    rel_tol: float = 0.015,
    abs_tol: float = 0.05,
) -> bool:
    try:
        target = float(value)
    except (TypeError, ValueError):
        return False
    for candidate in candidates:
        try:
            other = float(candidate)
        except (TypeError, ValueError):
            continue
        if abs(target - other) <= max(abs_tol, rel_tol * max(abs(target), abs(other))):
            return True
    return False


def _coerce_bbox_tuple(raw: Any) -> tuple[float, float, float, float] | None:
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        try:
            x1, y1, x2, y2 = (float(v) for v in raw)
            return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        except (TypeError, ValueError):
            return None
    if isinstance(raw, dict):
        if all(k in raw for k in ("x1", "y1", "x2", "y2")):
            try:
                x1, y1, x2, y2 = (float(raw[k]) for k in ("x1", "y1", "x2", "y2"))
                return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
            except (TypeError, ValueError):
                return None
        if "bbox" in raw:
            return _coerce_bbox_tuple(raw["bbox"])
    if isinstance(raw, str):
        nums = re.findall(r"[-+]?\d+(?:\.\d+)?", raw)
        if len(nums) == 4:
            try:
                x1, y1, x2, y2 = (float(v) for v in nums)
                return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
            except ValueError:
                return None
    return None


def _parse_bboxes(value: Any) -> list[tuple[float, float, float, float]]:
    if value is None:
        return []
    single = _coerce_bbox_tuple(value)
    if single is not None:
        return [single]
    bboxes: list[tuple[float, float, float, float]] = []
    if isinstance(value, (list, tuple)):
        for item in value:
            box = _coerce_bbox_tuple(item)
            if box is not None:
                bboxes.append(box)
        return bboxes
    if isinstance(value, str):
        for match in re.findall(
            r"[\[\(]\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*[\]\)]",
            value,
        ):
            box = _coerce_bbox_tuple(list(match))
            if box is not None:
                bboxes.append(box)
    return bboxes


def extract_observed_facts(raw_observation: str) -> dict[str, Any]:
    """Extract compact, untruncated facts (bboxes, areas, numbers) from a tool output."""
    text = str(raw_observation or "")
    bboxes: list[list[float]] = []
    seen_boxes: set[tuple[float, float, float, float]] = set()
    areas: list[float] = []
    count: int | None = None
    has_image_output = False

    def add_box(box: tuple[float, float, float, float] | None) -> None:
        if box is None or box in seen_boxes:
            return
        seen_boxes.add(box)
        bboxes.append([box[0], box[1], box[2], box[3]])

    def add_area(val: Any) -> None:
        try:
            area_f = float(val)
        except (TypeError, ValueError):
            return
        if area_f > 0 and area_f not in areas:
            areas.append(area_f)

    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        payload = None

    if isinstance(payload, dict):
        if "count" in payload:
            try:
                count = int(payload["count"])
            except (TypeError, ValueError):
                pass
        for key in ("image_path", "output_path", "out_file", "saved_path"):
            path_val = str(payload.get(key) or "").strip().lower()
            if path_val.endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
                has_image_output = True
        for list_key in ("objects", "detections", "bboxes", "boxes"):
            items = payload.get(list_key)
            if isinstance(items, list):
                for item in items:
                    add_box(_coerce_bbox_tuple(item))
                    if isinstance(item, dict) and "area" in item:
                        add_area(item["area"])
        if "bbox" in payload:
            add_box(_coerce_bbox_tuple(payload["bbox"]))
        for area_key in ("area", "positive_pixels"):
            if area_key in payload:
                add_area(payload[area_key])
        pixel_counts = payload.get("pixel_counts")
        if isinstance(pixel_counts, dict):
            for val in pixel_counts.values():
                add_area(val)
    else:
        for match in re.findall(
            r'"bbox"\s*:\s*\[\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\]',
            text,
        ):
            add_box(_coerce_bbox_tuple(list(match)))
        for match in re.findall(r'"area"\s*:\s*(\d+(?:\.\d+)?)', text):
            add_area(match)
        if re.search(r'"(?:image_path|output_path|out_file)"\s*:\s*"[^"]+\.(?:png|jpg|jpeg|tif|tiff)"', text, re.I):
            has_image_output = True
        count_match = re.search(r'"count"\s*:\s*(\d+)', text)
        if count_match:
            count = int(count_match.group(1))

    return {
        "bboxes": bboxes[:128],
        "areas": areas[:128],
        "count": count,
        "has_image_output": has_image_output,
        "numbers": _salient_numbers(text)[:64],
    }


def _call_observed_facts(call: dict[str, Any]) -> dict[str, Any]:
    facts = call.get("observed_facts")
    if isinstance(facts, dict):
        return facts
    return extract_observed_facts(str(call.get("observation_preview") or ""))


def _call_has_failed_contract(call: dict[str, Any]) -> bool:
    if str(call.get("credit_outcome_cause") or "") == "spatial_input_contract":
        return True
    return any(
        isinstance(item, dict) and str(item.get("status") or "") == "fail"
        for item in (call.get("spatial_contracts") or [])
    )


def assess_answer_grounding(answer: str, tool_calls: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Score whether a terminal answer is grounded in real tool observations or verified artifacts.

    This is a label-free termination signal. It never reads a gold answer or
    expected-tool label. Visual/plotting tasks verify that a real visual output
    artifact was produced without spatial-contract violations. Numeric compute
    tasks verify that the terminal answer reports observed numeric outputs
    rather than generic placeholder prose. Unknown observations leave the
    signal neutral so network and service failures are not attributed to the
    policy.
    """
    successful_calls = [
        (index, call) for index, call in enumerate(tool_calls)
        if str(call.get("status") or "") == "success"
        and str(call.get("observation_preview") or "").strip()
    ]
    successes = [call for _, call in successful_calls]
    if not successes:
        return {
            "signal": None,
            "confidence": 0.0,
            "score": None,
            "numeric_hits": 0,
            "evidence_values": 0,
            "evidence_entities": 0,
            "evidence_call_indices": [],
            "reason": "no_parseable_success_observation",
        }
    answer_text = str(answer or "").strip()
    last_idx, last_call = successful_calls[-1]
    last_slug = str(last_call.get("slug") or "")
    last_facts = _call_observed_facts(last_call)
    has_visual_output = bool(last_call.get("output_artifacts")) or bool(last_facts.get("has_image_output"))
    if last_slug in _VISUAL_TERMINAL_SLUGS and has_visual_output and answer_text:
        any_contract_fail = any(_call_has_failed_contract(call) for _, call in successful_calls)
        if any_contract_fail:
            return {
                "signal": -0.8,
                "confidence": 1.0,
                "score": 0.0,
                "numeric_hits": 0,
                "evidence_values": 0,
                "evidence_entities": 0,
                "evidence_call_indices": [last_idx],
                "reason": "visual_artifact_with_ungrounded_input",
            }
        return {
            "signal": 1.0,
            "confidence": 0.9,
            "score": 1.0,
            "numeric_hits": 0,
            "evidence_values": 0,
            "evidence_entities": 0,
            "evidence_call_indices": [last_idx],
            "reason": "verified_visual_artifact_terminal",
        }

    evidence = "\n".join(str(call.get("observation_preview") or "") for call in successes)
    evidence_numbers: list[str] = []
    for _, call in successful_calls:
        for num in _call_observed_facts(call).get("numbers") or []:
            if num not in evidence_numbers:
                evidence_numbers.append(num)
    answer_numbers = _salient_numbers(answer_text)
    numeric_hits = sum(
        _approx_number_in_set(value, answer_numbers) for value in evidence_numbers
    )
    matched_call_indices = [
        index for index, call in successful_calls
        if any(
            _approx_number_in_set(value, answer_numbers)
            for value in (_call_observed_facts(call).get("numbers") or [])
        )
    ]
    evidence_words = {
        word.lower()
        for word in _WORD_TOKEN.findall(evidence)
        if word.lower() not in {"status", "success", "message", "summary", "results", "saved"}
    }
    answer_words = {word.lower() for word in _WORD_TOKEN.findall(answer_text)}
    entity_hits = len(evidence_words & answer_words)
    generic_only = bool(
        re.match(
            r"^(summarize|summarise|summary|provide a summary|assess|compute|filter|report)\b",
            answer_text,
            re.I,
        )
    ) and numeric_hits == 0
    if not answer_text:
        return {
            "signal": -1.0,
            "confidence": 0.75,
            "score": 0.0,
            "numeric_hits": 0,
            "evidence_values": len(evidence_numbers),
            "evidence_entities": len(evidence_words),
            "evidence_call_indices": [index for index, _ in successful_calls],
            "reason": "successful_observation_without_terminal_answer",
        }
    if numeric_hits > 0:
        score = min(1.0, numeric_hits / max(1, min(2, len(evidence_numbers))))
        return {
            "signal": score,
            "confidence": 1.0,
            "score": score,
            "numeric_hits": numeric_hits,
            "evidence_values": len(evidence_numbers),
            "evidence_entities": len(evidence_words),
            "evidence_call_indices": matched_call_indices,
            "reason": "answer_contains_observed_values",
        }
    if generic_only and (evidence_numbers or evidence_words):
        return {
            "signal": -1.0,
            "confidence": 1.0,
            "score": 0.0,
            "numeric_hits": 0,
            "evidence_values": len(evidence_numbers),
            "evidence_entities": len(evidence_words),
            "evidence_call_indices": [index for index, _ in successful_calls],
            "reason": "generic_terminal_text_without_evidence",
        }
    primary_compute_indices = [
        index for index, call in successful_calls
        if str(call.get("slug") or "") in _PRIMARY_COMPUTE_SLUGS
        and bool(_call_observed_facts(call).get("numbers"))
    ]
    if primary_compute_indices and evidence_numbers:
        return {
            "signal": -0.75,
            "confidence": 0.85,
            "score": 0.0,
            "numeric_hits": 0,
            "evidence_values": len(evidence_numbers),
            "evidence_entities": entity_hits,
            "evidence_call_indices": primary_compute_indices,
            "reason": "computed_value_omitted_from_answer",
        }
    if evidence_numbers:
        return {
            "signal": 0.0,
            "confidence": 0.0,
            "score": None,
            "numeric_hits": 0,
            "evidence_values": len(evidence_numbers),
            "evidence_entities": entity_hits,
            "evidence_call_indices": [],
            "reason": "no_comparable_numeric_evidence_in_answer",
        }
    return {
        "signal": 0.0,
        "confidence": 0.35,
        "score": 0.5,
        "numeric_hits": 0,
        "evidence_values": len(evidence_numbers),
        "evidence_entities": len(evidence_words),
        "evidence_call_indices": [],
        "reason": "observation_is_not_safely_parseable_for_grounding",
    }


def _canonical_public_value(value: Any) -> Any:
    if isinstance(value, str):
        value = _EPISODE_ARTIFACT_DIR.sub(r"\1<episode>", value)
        return _ANONYMOUS_RUNTIME_DIR.sub(r"\1<episode>", value)
    if isinstance(value, list):
        return [_canonical_public_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _canonical_public_value(item) for key, item in value.items()}
    return value


def artifact_references(text: str) -> list[str]:
    """Extract file-like artifact references explicitly visible in text."""
    return sorted(set(match.rstrip(".,:;)]}") for match in _ARTIFACT_PATH.findall(str(text or ""))))


def output_artifact_references(text: str, arguments: Any) -> list[str]:
    """Return visible file references excluding paths supplied as tool inputs."""
    input_paths = set(artifact_references(json.dumps(arguments or {}, ensure_ascii=False, default=str)))
    return [path for path in artifact_references(text) if path not in input_paths]


def verified_output_artifacts(
    artifact_index_path: str,
    artifact_dir: str,
    tool_slug: str,
    since: float,
) -> list[dict[str, Any]]:
    """Read non-empty files registered by the executor as tool-result artifacts."""
    if not artifact_index_path or not os.path.isfile(artifact_index_path):
        return []
    try:
        with open(artifact_index_path, encoding="utf-8") as stream:
            records = json.load(stream).get("artifacts", [])
    except (OSError, ValueError, AttributeError):
        return []

    root = os.path.realpath(artifact_dir)
    verified = []
    for record in records:
        if (
            not isinstance(record, dict)
            or record.get("source") != "tool_result"
            or record.get("tool") != tool_slug
            or float(record.get("recorded_at") or 0.0) < since
        ):
            continue
        path = os.path.realpath(str(record.get("path") or ""))
        try:
            inside_episode_dir = os.path.commonpath((root, path)) == root
        except ValueError:
            inside_episode_dir = False
        if not inside_episode_dir or not os.path.isfile(path) or os.path.getsize(path) <= 0:
            continue
        verified.append({
            "path": path,
            "suffix": os.path.splitext(path)[1].lower(),
            "size_bytes": os.path.getsize(path),
            "exists": True,
            "artifact_id": file_sha256(path),
            "metadata": inspect_artifact_metadata(path),
        })
    return verified


def file_sha256(path: str, *, max_bytes: int = 256 * 1024 * 1024) -> str | None:
    """Hash ordinary artifacts without letting huge rasters stall online rollout."""
    try:
        if os.path.getsize(path) > max_bytes:
            return None
        digest = hashlib.sha256()
        with open(path, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


@lru_cache(maxsize=4096)
def _root_input_record(path: str, modified_ns: int, size: int) -> dict[str, Any]:
    exists = os.path.isfile(path)
    artifact_id = (file_sha256(path) if exists else None) or (
        path if exists else f"missing-input:{path}"
    )
    return {
        "path": path,
        "suffix": os.path.splitext(path)[1].lower(),
        "size_bytes": size if exists else None,
        "exists": exists,
        "artifact_id": artifact_id,
        "metadata": inspect_artifact_metadata(path) if exists else {"kind": "unknown", "metadata_readable": False},
        "source": "task_input",
    }


def root_input_artifact_records(paths: Iterable[str]) -> list[dict[str, Any]]:
    """Describe task-provided files as episode root inputs, not generated outputs."""
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for value in paths:
        path = str(value or "").strip()
        if not path or path.startswith(("http://", "https://")):
            continue
        resolved = os.path.realpath(path)
        exists = os.path.isfile(resolved)
        modified_ns = os.stat(resolved).st_mtime_ns if exists else 0
        size = os.path.getsize(resolved) if exists else 0
        record = _root_input_record(resolved, modified_ns, size)
        artifact_id = str(record["artifact_id"])
        if artifact_id in seen:
            continue
        seen.add(artifact_id)
        records.append(record)
    return records


def referenced_root_input_records(
    arguments: Any,
    root_inputs: Iterable[dict[str, Any]],
    resolved_aliases: Iterable[tuple[str, str]] = (),
) -> list[dict[str, Any]]:
    """Find task inputs explicitly used by a tool, including executor-resolved aliases."""
    args_text = json.dumps(arguments or {}, ensure_ascii=False, sort_keys=True, default=str)
    argument_paths = argument_input_paths(arguments)
    aliases = [(str(requested), os.path.realpath(str(resolved))) for requested, resolved in resolved_aliases]
    records = []
    for record in root_inputs:
        path = os.path.realpath(str(record.get("path") or ""))
        visible_paths = [path, *(requested for requested, resolved in aliases if resolved == path)]
        exact_reference = any(candidate and candidate in args_text for candidate in visible_paths)
        same_content = any(
            os.path.isfile(candidate)
            and record.get("artifact_id")
            and file_sha256(candidate) == record.get("artifact_id")
            for candidate in argument_paths
        )
        if exact_reference or same_content:
            records.append(record)
    return records


def argument_input_paths(arguments: Any) -> list[str]:
    """Extract local-looking argument paths while excluding declared output fields."""
    paths: set[str] = set()
    output_markers = ("output", "out_file", "out_path", "save_path", "result_path", "destination")

    def visit(value: Any, key: str = "") -> None:
        lowered_key = key.lower()
        if any(marker in lowered_key for marker in output_markers):
            return
        if isinstance(value, dict):
            for child_key, child_value in value.items():
                visit(child_value, str(child_key))
        elif isinstance(value, list):
            for child in value:
                visit(child, key)
        elif isinstance(value, str):
            candidate = value.strip()
            if candidate.startswith(("http://", "https://")) or "<" in candidate or ">" in candidate:
                return
            if os.path.isabs(candidate) or "/" in candidate or "\\" in candidate or Path(candidate).suffix:
                paths.add(candidate)

    visit(arguments)
    return sorted(paths)


def unresolved_input_paths(
    arguments: Any,
    root_inputs: Iterable[dict[str, Any]],
    prior_calls: Iterable[dict[str, Any]],
) -> list[str]:
    """Return missing local inputs not supplied by the task or an earlier producer."""
    known_paths = {
        os.path.realpath(str(record.get("path") or ""))
        for record in root_inputs
        if record.get("path")
    }
    for call in prior_calls:
        known_paths.update(
            os.path.realpath(str(path))
            for path in call.get("output_artifacts") or []
            if path
        )
    unresolved = []
    for value in argument_input_paths(arguments):
        normalized = os.path.realpath(value) if os.path.exists(value) else os.path.normpath(value)
        if normalized in known_paths or os.path.exists(value):
            continue
        unresolved.append(value)
    return unresolved


def inspect_artifact_metadata(path: str) -> dict[str, Any]:
    """Read lightweight raster/vector headers, returning unknown on unsupported files."""
    suffix = Path(path).suffix.lower()
    if suffix in {".tif", ".tiff", ".gpkg"}:
        try:
            import rasterio

            with rasterio.open(path) as dataset:
                return {
                    "kind": "raster",
                    "crs": dataset.crs.to_string() if dataset.crs else None,
                    "bounds": [float(value) for value in dataset.bounds],
                    "width": int(dataset.width),
                    "height": int(dataset.height),
                    "resolution": [float(value) for value in dataset.res],
                    "transform": [float(value) for value in tuple(dataset.transform)[:6]],
                    "bands": int(dataset.count),
                    "metadata_readable": True,
                }
        except Exception:
            pass
    if suffix in {".gpkg", ".geojson", ".json", ".shp"}:
        try:
            import fiona

            with fiona.open(path) as dataset:
                return {
                    "kind": "vector",
                    "crs": dataset.crs_wkt or dataset.crs or None,
                    "bounds": [float(value) for value in dataset.bounds],
                    "geometry_type": dataset.schema.get("geometry"),
                    "metadata_readable": True,
                }
        except Exception:
            pass
    if suffix in {".png", ".jpg", ".jpeg"}:
        try:
            from PIL import Image

            with Image.open(path) as image:
                return {
                    "kind": "image",
                    "width": int(image.width),
                    "height": int(image.height),
                    "metadata_readable": True,
                    "spatial_reference": "unknown",
                }
        except Exception:
            pass
    return {"kind": "unknown", "metadata_readable": False}


def inspect_gpkg_raster_grid(path: str, layer: str) -> dict[str, Any]:
    """Read a raster subdataset's grid from a GeoPackage without loading its pixels."""
    try:
        from osgeo import gdal, osr

        dataset = gdal.Open(f"GPKG:{path}:{layer}", gdal.GA_ReadOnly)
        if dataset is None:
            return {"kind": "unknown", "metadata_readable": False}
        transform = [float(value) for value in dataset.GetGeoTransform()]
        width, height = int(dataset.RasterXSize), int(dataset.RasterYSize)
        corners = [
            (transform[0], transform[3]),
            (transform[0] + width * transform[1], transform[3] + width * transform[4]),
            (transform[0] + height * transform[2], transform[3] + height * transform[5]),
            (transform[0] + width * transform[1] + height * transform[2],
             transform[3] + width * transform[4] + height * transform[5]),
        ]
        projection = dataset.GetProjection()
        spatial_ref = osr.SpatialReference()
        if projection:
            spatial_ref.ImportFromWkt(projection)
        crs = spatial_ref.GetAuthorityCode(None)
        if crs and spatial_ref.GetAuthorityName(None):
            crs = f"{spatial_ref.GetAuthorityName(None)}:{crs}"
        else:
            crs = projection or None
        return {
            "kind": "raster",
            "crs": crs,
            "bounds": [
                min(point[0] for point in corners), min(point[1] for point in corners),
                max(point[0] for point in corners), max(point[1] for point in corners),
            ],
            "width": width,
            "height": height,
            "resolution": [abs(transform[1]), abs(transform[5])],
            "transform": transform[:6],
            "metadata_readable": True,
        }
    except Exception:
        return {"kind": "unknown", "metadata_readable": False}


def compare_raster_grids(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    """Compare georeferenced raster grids when all required header fields exist."""
    fields = ("crs", "bounds", "width", "height", "resolution", "transform")
    if any(first.get(field) is None or second.get(field) is None for field in fields):
        return {"status": "unknown", "reason": "raster grid metadata is incomplete"}
    checks = {
        "crs_match": first["crs"] == second["crs"],
        "bounds_match": all(abs(a - b) <= 1e-9 for a, b in zip(first["bounds"], second["bounds"], strict=True)),
        "shape_match": (first["width"], first["height"]) == (second["width"], second["height"]),
        "resolution_match": all(abs(a - b) <= 1e-9 for a, b in zip(first["resolution"], second["resolution"], strict=True)),
        "transform_match": all(abs(a - b) <= 1e-9 for a, b in zip(first["transform"], second["transform"], strict=True)),
    }
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "first_crs": first["crs"],
        "second_crs": second["crs"],
    }


def inspect_gpkg_boundary_contract(path: str) -> dict[str, Any]:
    """Check the GeoPackage contract required by ``add_pois_layer``.

    This check deliberately distinguishes a known format/layer mismatch from
    an unavailable path.  A missing path can be caused by task-data resolution
    or an earlier producer failure, so it remains ``unknown`` for credit
    purposes.  SQLite catalog inspection avoids opening the file with a second
    spatial stack during the online tool call.
    """
    candidate = str(path or "").strip()
    if not candidate:
        return {"status": "fail", "reason": "missing GeoPackage input"}
    if not os.path.exists(candidate):
        return {"status": "unknown", "reason": "GeoPackage path is not available"}
    if not os.path.isfile(candidate):
        return {"status": "fail", "reason": "GeoPackage input is not a file"}
    if Path(candidate).suffix.lower() != ".gpkg":
        return {"status": "fail", "reason": "add_pois_layer requires a .gpkg input"}

    import sqlite3

    try:
        with sqlite3.connect(candidate) as connection:
            catalog = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='gpkg_contents'"
            ).fetchone()
            if catalog is None:
                return {"status": "unknown", "reason": "GeoPackage catalog is unreadable"}
            rows = connection.execute(
                "SELECT table_name FROM gpkg_contents"
            ).fetchall()
    except (OSError, sqlite3.Error):
        return {"status": "unknown", "reason": "GeoPackage catalog could not be inspected"}

    layer_names = [str(row[0]) for row in rows if row and row[0] is not None]
    has_boundary = any(name.lower() == "area_boundary" for name in layer_names)
    if not has_boundary:
        return {
            "status": "fail",
            "reason": "GeoPackage does not contain the required area_boundary layer",
            "layers": layer_names[:64],
        }
    return {
        "status": "pass",
        "reason": "GeoPackage contains area_boundary",
        "layers": layer_names[:64],
    }


def apply_path_resolutions(arguments: Any, resolutions: Iterable[dict[str, Any]]) -> Any:
    """Apply executor-reported aliases before checking a tool contract."""
    aliases = {
        str(item.get("requested")): str(item.get("resolved"))
        for item in resolutions
        if isinstance(item, dict) and item.get("requested") and item.get("resolved")
    }

    def replace(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: replace(child) for key, child in value.items()}
        if isinstance(value, list):
            return [replace(child) for child in value]
        if isinstance(value, str):
            return aliases.get(value, value)
        return value

    return replace(arguments)


def _bbox_matches_any(
    box: tuple[float, float, float, float],
    observed: Iterable[tuple[float, float, float, float]],
    *,
    tol: float = 2.0,
) -> bool:
    for ref in observed:
        if all(abs(a - b) <= tol for a, b in zip(box, ref, strict=True)):
            return True
    return False


def _observed_detection_facts(
    prior_calls: Iterable[dict[str, Any]],
) -> tuple[bool, list[tuple[float, float, float, float]], list[float], bool]:
    has_detection = False
    bboxes: list[tuple[float, float, float, float]] = []
    areas: list[float] = []
    counts: list[int] = []
    for call in prior_calls:
        if str(call.get("status") or "") != "success":
            continue
        if str(call.get("slug") or "") not in _DETECTION_SOURCE_SLUGS:
            continue
        has_detection = True
        facts = _call_observed_facts(call)
        for raw_box in facts.get("bboxes") or []:
            box = _coerce_bbox_tuple(raw_box)
            if box is not None and box not in bboxes:
                bboxes.append(box)
        for area in facts.get("areas") or []:
            try:
                area_f = float(area)
                if area_f > 0 and area_f not in areas:
                    areas.append(area_f)
            except (TypeError, ValueError):
                pass
        if facts.get("count") is not None:
            counts.append(int(facts["count"]))
    explicit_zero_only = has_detection and not bboxes and bool(counts) and all(c == 0 for c in counts)
    return has_detection, bboxes, areas, explicit_zero_only


def _prior_observed_numbers(prior_calls: Iterable[dict[str, Any]], *, slugs: set[str] | None = None) -> list[str]:
    numbers: list[str] = []
    for call in prior_calls:
        if str(call.get("status") or "") != "success":
            continue
        if slugs is not None and str(call.get("slug") or "") not in slugs:
            continue
        for num in _call_observed_facts(call).get("numbers") or []:
            if num not in numbers:
                numbers.append(num)
    return numbers


def _extract_solver_bboxes(command: str) -> list[tuple[float, float, float, float]]:
    text = str(command or "")
    boxes: list[tuple[float, float, float, float]] = []
    pattern = re.compile(
        r"x1\s*,\s*y1\s*,\s*x2\s*,\s*y2\s*=\s*[\(\[]?\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*[\)\]]?"
    )
    for match in pattern.findall(text):
        box = _coerce_bbox_tuple(list(match))
        if box is not None:
            boxes.append(box)
    bbox_assign = re.compile(
        r"\bbbox\w*\s*=\s*[\(\[]\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*[\)\]]"
    )
    for match in bbox_assign.findall(text):
        box = _coerce_bbox_tuple(list(match))
        if box is not None and box not in boxes:
            boxes.append(box)
    return boxes


def _extract_plot_data_values(command: str) -> list[float]:
    text = str(command or "")
    values: list[float] = []
    pattern = re.compile(
        r"\b(?:areas|values|counts|heights|distances|percentages|scores|data|y_values|bars)\s*=\s*\[([^\]]+)\]"
    )
    for body in pattern.findall(text):
        for token in re.findall(r"[-+]?\d+(?:\.\d+)?", body):
            try:
                values.append(float(token))
            except ValueError:
                pass
    return values


def inspect_spatial_contract(
    tool_slug: str,
    arguments: dict[str, Any],
    prior_calls: Iterable[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Check deterministic spatial and observation-to-argument lineage contracts."""
    prior_list = list(prior_calls or ())
    if tool_slug == "osm_gis.add_pois_layer":
        gpkg = arguments.get("gpkg")
        if not gpkg:
            # The handler intentionally supports the public OEA shorthand
            # ``area``/``place_name`` and creates the boundary itself.
            if arguments.get("area") or arguments.get("place_name"):
                return [{
                    "name": "add_pois_boundary_input",
                    "status": "pass",
                    "reason": "handler will materialize area_boundary from area/place_name",
                    "mode": "boundary_bootstrap",
                }]
            return [{
                "name": "add_pois_boundary_input",
                "status": "fail",
                "reason": "missing gpkg, area, or place_name",
            }]
        return [{
            "name": "add_pois_boundary_input",
            **inspect_gpkg_boundary_contract(str(gpkg)),
        }]

    if tool_slug == "osm_gis.add_index_layer":
        first_path = arguments.get("band_a_path") or arguments.get("nir_path")
        second_path = (
            arguments.get("band_b_path") or arguments.get("red_path") or arguments.get("swir_path")
        )
        if not first_path or not second_path:
            return []  # STAC mode has no local pair to compare.
        first = inspect_artifact_metadata(str(first_path))
        second = inspect_artifact_metadata(str(second_path))
        if first.get("kind") != "raster" or second.get("kind") != "raster":
            comparison = {"status": "unknown", "reason": "input raster headers unavailable"}
        else:
            comparison = compare_raster_grids(first, second)
        return [{"name": "input_band_grid_alignment", **comparison}]

    if tool_slug == "osm_gis.compute_index_change":
        gpkg = arguments.get("gpkg")
        first_layer = arguments.get("layer1_name")
        second_layer = arguments.get("layer2_name")
        if not gpkg or not first_layer or not second_layer:
            return []
        first = inspect_gpkg_raster_grid(str(gpkg), str(first_layer))
        second = inspect_gpkg_raster_grid(str(gpkg), str(second_layer))
        if first.get("kind") != "raster" or second.get("kind") != "raster":
            comparison = {"status": "unknown", "reason": "GeoPackage raster layer metadata unavailable"}
        else:
            comparison = compare_raster_grids(first, second)
        return [{"name": "change_detection_layer_alignment", **comparison}]

    if tool_slug in {"geo_perception.draw_bboxes", "image_ops.draw_bboxes", "geo_perception.region_attribute_description"}:
        input_boxes = _parse_bboxes(arguments.get("bboxes")) + _parse_bboxes(arguments.get("bbox"))
        if not input_boxes:
            return []
        has_det, observed_boxes, _, explicit_zero = _observed_detection_facts(prior_list)
        if not has_det:
            return []
        if not observed_boxes:
            if explicit_zero:
                return [{
                    "name": "bbox_observation_grounding",
                    "status": "fail",
                    "reason": "bbox argument supplied after detection returned zero objects",
                }]
            return [{"name": "bbox_observation_grounding", "status": "unknown", "reason": "no parseable prior bboxes"}]
        unmatched = [box for box in input_boxes if not _bbox_matches_any(box, observed_boxes)]
        if unmatched:
            return [{
                "name": "bbox_observation_grounding",
                "status": "fail",
                "reason": f"bbox {unmatched[0]} does not match any prior observed detection",
            }]
        return [{
            "name": "bbox_observation_grounding",
            "status": "pass",
            "reason": "all bbox arguments match prior observed detections",
        }]

    if tool_slug == "compute.solver":
        solver_boxes = _extract_solver_bboxes(str(arguments.get("command") or ""))
        if not solver_boxes:
            return []
        has_det, observed_boxes, _, explicit_zero = _observed_detection_facts(prior_list)
        if not has_det:
            return []
        if not observed_boxes:
            if explicit_zero:
                return [{
                    "name": "solver_bbox_grounding",
                    "status": "fail",
                    "reason": "solver bbox coordinates supplied after detection returned zero objects",
                }]
            return []
        unmatched = [box for box in solver_boxes if not _bbox_matches_any(box, observed_boxes)]
        if unmatched:
            return [{
                "name": "solver_bbox_grounding",
                "status": "fail",
                "reason": f"solver bbox {unmatched[0]} does not match any prior observed detection",
            }]
        return [{
            "name": "solver_bbox_grounding",
            "status": "pass",
            "reason": "solver bbox coordinates match prior observed detections",
        }]

    if tool_slug == "compute.calculator":
        expr = str(arguments.get("expression") or "").strip()
        if not expr:
            return []
        contracts: list[dict[str, Any]] = []
        dist_match = re.search(
            r"sqrt\s*\(\s*\(\s*([-+]?\d+(?:\.\d+)?)\s*-\s*([-+]?\d+(?:\.\d+)?)\s*\)\s*\*\*\s*2\s*\+\s*\(\s*([-+]?\d+(?:\.\d+)?)\s*-\s*([-+]?\d+(?:\.\d+)?)\s*\)\s*\*\*\s*2",
            expr,
        )
        if dist_match:
            x1, x2, y1, y2 = (float(v) for v in dist_match.groups())
            if abs(x1 - x2) <= 1e-6 and abs(y1 - y2) <= 1e-6:
                contracts.append({
                    "name": "degenerate_geometry_calculation",
                    "status": "fail",
                    "reason": "degenerate self-distance calculation between identical points",
                })
        has_det, observed_boxes, observed_areas, explicit_zero = _observed_detection_facts(prior_list)
        if has_det:
            bbox_area_match = re.search(
                r"\(\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*\)\s*\*\s*\(\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*\)",
                expr,
            )
            if bbox_area_match and (observed_boxes or explicit_zero):
                a, b, c, d = (float(v) for v in bbox_area_match.groups())
                if max(a, b, c, d) >= 10.0 and abs(a - b) > 1e-6 and abs(c - d) > 1e-6:
                    box_xy = (min(a, b), min(c, d), max(a, b), max(c, d))
                    box_yx = (min(c, d), min(a, b), max(c, d), max(a, b))
                    if _bbox_matches_any(box_xy, observed_boxes) or _bbox_matches_any(box_yx, observed_boxes):
                        contracts.append({
                            "name": "calculator_bbox_grounding",
                            "status": "pass",
                            "reason": "calculator bbox dimensions match prior observed detection",
                        })
                    else:
                        contracts.append({
                            "name": "calculator_bbox_grounding",
                            "status": "fail",
                            "reason": f"calculator bbox {box_xy} does not match any prior observed detection",
                        })
            gsd_area_match = re.search(
                r"(?:^|[\s(,])(\d+(?:\.\d+)?)\s*\*\s*(?:\(?\s*(\d+(?:\.\d+)?)\s*\*\*\s*2\s*\)?|(\d+(?:\.\d+)?)\s*\*\s*(\d+(?:\.\d+)?))",
                expr,
            )
            if gsd_area_match and observed_areas and not bbox_area_match:
                lead = float(gsd_area_match.group(1))
                g1 = float(gsd_area_match.group(2) or gsd_area_match.group(3) or 0.0)
                g2 = float(gsd_area_match.group(2) or gsd_area_match.group(4) or 0.0)
                if lead >= 10.0 and 0.0 < g1 < 20.0 and abs(g1 - g2) <= 1e-6:
                    bbox_pixel_areas = [
                        (box[2] - box[0]) * (box[3] - box[1]) for box in observed_boxes
                    ]
                    prior_compute_nums = _prior_observed_numbers(prior_list, slugs=_PRIMARY_COMPUTE_SLUGS)
                    allowed_areas = [*observed_areas, *bbox_pixel_areas, *prior_compute_nums]
                    if _approx_number_in_set(lead, allowed_areas, rel_tol=0.02, abs_tol=2.0):
                        contracts.append({
                            "name": "calculator_area_grounding",
                            "status": "pass",
                            "reason": "calculator pixel-area operand matches prior observed area",
                        })
                    else:
                        contracts.append({
                            "name": "calculator_area_grounding",
                            "status": "fail",
                            "reason": f"calculator pixel-area operand {lead} does not match any prior observed area",
                        })
        return contracts

    if tool_slug == "compute.plot":
        plot_values = _extract_plot_data_values(str(arguments.get("command") or ""))
        if not plot_values:
            return []
        prior_nums = _prior_observed_numbers(prior_list)
        if not prior_nums:
            return []
        unmatched = [val for val in plot_values if not _approx_number_in_set(val, prior_nums)]
        if unmatched:
            return [{
                "name": "plot_value_grounding",
                "status": "fail",
                "reason": f"plot data value {unmatched[0]} does not match any prior tool observation",
            }]
        return [{
            "name": "plot_value_grounding",
            "status": "pass",
            "reason": "all plotted data values match prior tool observations",
        }]

    return []


def _canonical_call_signature(slug: str, arguments: Any) -> str:
    return json.dumps(
        [str(slug or ""), _canonical_public_value(arguments or {})],
        sort_keys=True,
        ensure_ascii=False,
        default=str,
        separators=(",", ":"),
    )


def is_redundant_readonly_call(
    tool_slug: str,
    arguments: Any,
    prior_calls: Iterable[dict[str, Any]],
) -> bool:
    """Return True when a read-only tool repeats an identical prior successful call."""
    slug = str(tool_slug or "")
    if slug not in _READONLY_SLUGS:
        return False
    target = _canonical_call_signature(slug, arguments)
    for call in prior_calls:
        if str(call.get("status") or "") != "success":
            continue
        if str(call.get("slug") or "") != slug:
            continue
        if _canonical_call_signature(slug, call.get("arguments") or {}) == target:
            return True
    return False


def referenced_prior_artifacts(arguments: Any, prior_calls: Iterable[dict[str, Any]]) -> list[str]:
    """Find prior output paths literally passed in the current tool arguments."""
    args_text = json.dumps(arguments or {}, ensure_ascii=False, sort_keys=True, default=str)
    refs: set[str] = set()
    for call in prior_calls:
        candidates = list(call.get("output_artifacts") or [])
        artifact_dir = str(call.get("artifact_dir") or "")
        if artifact_dir:
            candidates.append(artifact_dir)
        for candidate in candidates:
            candidate = str(candidate)
            if candidate and candidate in args_text:
                refs.add(candidate)
    # Prefer the most specific path when both a per-sample artifact directory
    # and a file inside it match the serialized arguments.
    return sorted(ref for ref in refs if not any(other.startswith(ref.rstrip("/") + "/") for other in refs))


def referenced_prior_artifact_records(
    arguments: Any, prior_calls: Iterable[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Return producer records whose paths are passed to this later tool call."""
    args_text = json.dumps(arguments or {}, ensure_ascii=False, sort_keys=True, default=str)
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for call in prior_calls:
        for artifact in call.get("artifact_records") or []:
            path = str(artifact.get("path") or "")
            if not path or path not in args_text:
                continue
            artifact_id = str(artifact.get("artifact_id") or os.path.realpath(path))
            if artifact_id not in seen:
                records.append(artifact)
                seen.add(artifact_id)
    return records


def classify_observation(
    status: str,
    text: str,
    *,
    unresolved_input: bool = False,
    task_input_reference: bool = False,
) -> tuple[float | None, float]:
    """Return a conservative outcome signal, keeping execution faults unknown.

    ``classify_observation_detail`` is the structured form used by SALC.  This
    two-value wrapper remains for callers that only need the legacy signal.
    """
    detail = classify_observation_detail(
        status,
        text,
        unresolved_input=unresolved_input,
        task_input_reference=task_input_reference,
    )
    return detail["signal"], detail["confidence"]


_MISSING_LAYER_MARKERS = ("layer not found", "no such layer", "table not found", "missing layer")


def _argument_path_set(arguments: Any) -> set[str]:
    """Return normalized input paths for matching a failed producer to a consumer."""
    paths: set[str] = set()
    for value in argument_input_paths(arguments):
        path = str(value).strip()
        if path:
            paths.add(os.path.realpath(path) if os.path.exists(path) else os.path.normpath(path))
    return paths


def inherited_failure_from_prior_calls(
    arguments: Any,
    prior_calls: Iterable[dict[str, Any]],
    text: str,
) -> bool:
    """Detect a missing-layer error caused by an earlier unknown producer.

    The check is intentionally narrow.  A missing layer is marked inherited
    only when an earlier unknown/error call refers to the same input container
    or explicitly mentions the missing layer.  An unrelated earlier failure
    must not erase a model-attributable error.
    """
    lowered = str(text or "").lower()
    missing_layer = any(marker in lowered for marker in _MISSING_LAYER_MARKERS)
    missing_file = any(marker in lowered for marker in ("file not found", "no such file", "does not exist"))
    if not missing_layer and not missing_file:
        return False
    current_paths = _argument_path_set(arguments)
    current_layer_names = {
        str(arguments.get(key) or "").lower()
        for key in ("layer", "layer_name", "layer1_name", "layer2_name")
        if isinstance(arguments, dict) and arguments.get(key)
    }
    for call in prior_calls:
        if str(call.get("status") or "") != "error":
            continue
        prior_signal = call.get("credit_signal", "__missing__")
        if prior_signal not in (None, "__missing__"):
            continue
        prior_paths = _argument_path_set(call.get("arguments") or {})
        same_container = bool(current_paths and prior_paths and current_paths & prior_paths)
        if missing_file and current_paths:
            prior_arguments = call.get("arguments") or {}
            prior_argument_text = json.dumps(prior_arguments, ensure_ascii=False, default=str)
            output_paths = {
                os.path.normpath(path)
                for path in artifact_references(prior_argument_text)
                if path not in argument_input_paths(prior_arguments)
            }
            prior_observation = str(call.get("observation_preview") or "")
            output_paths.update(
                os.path.normpath(path)
                for path in output_artifact_references(prior_observation, prior_arguments)
            )
            if current_paths & output_paths:
                return True
        prior_observation = str(call.get("observation_preview") or "").lower()
        mentions_layer = bool(current_layer_names) and any(
            layer_name and layer_name in prior_observation for layer_name in current_layer_names
        )
        if missing_layer and (same_container or mentions_layer):
            return True
    return False


def classify_observation_detail(
    status: str,
    text: str,
    *,
    unresolved_input: bool = False,
    task_input_reference: bool = False,
    inherited: bool = False,
) -> dict[str, Any]:
    """Classify an observation for causal credit without using gold labels.

    ``outcome_class`` is one of ``model``, ``success``, ``unknown`` or
    ``inherited``.  Unknown and inherited events retain their trace but do not
    create policy negative credit.  The detail record makes this distinction
    auditable instead of hiding it inside a scalar reward.
    """
    lowered = str(text or "").lower()
    if status == "empty":
        return {
            "signal": -0.25,
            "confidence": 0.5,
            "outcome_class": "model",
            "cause": "empty_observation",
        }
    if inherited and (
        any(marker in lowered for marker in _MISSING_LAYER_MARKERS)
        or any(marker in lowered for marker in ("file not found", "no such file", "does not exist"))
    ):
        return {
            "signal": None,
            "confidence": 0.0,
            "outcome_class": "inherited",
            "cause": "upstream_unknown_or_failed_producer",
        }
    external = (
        "timeout", "overpass", "nominatim", "not enough credits", "quota", "rate limit",
        "connection error", "connection reset", "connection refused", "service unavailable",
        "http 502", "http 503", "502 bad gateway", "503 service unavailable", "tls",
        "docker", "cuda out of memory", "permission denied", "output directory",
        "failed to create", "failed to save",
    )
    if any(marker in lowered for marker in external):
        return {
            "signal": None,
            "confidence": 0.0,
            "outcome_class": "unknown",
            "cause": "external_or_infrastructure_failure",
        }
    if any(marker in lowered for marker in _MISSING_LAYER_MARKERS):
        # A missing intermediate layer can be downstream of a service or producer failure.
        return {
            "signal": None,
            "confidence": 0.0,
            "outcome_class": "unknown",
            "cause": "missing_intermediate_layer",
        }
    model_error = (
        "missing required", "invalid argument", "invalid type", "unknown parameter", "tool not found",
        "not recognized as being in a supported file format", "unsupported file format",
        "requires 'gpkg'", "requires gpkg",
    )
    if status == "error" and any(marker in lowered for marker in model_error):
        return {
            "signal": -1.0,
            "confidence": 1.0,
            "outcome_class": "model",
            "cause": "input_or_argument_contract",
        }
    if status == "error" and any(marker in lowered for marker in (
        "file not found", "image not found", "raster file not found", "geopackage not found",
        "gpkg not found", "no such file",
    )):
        if unresolved_input and not task_input_reference:
            return {
                "signal": -1.0,
                "confidence": 1.0,
                "outcome_class": "model",
                "cause": "unresolved_input_path",
            }
        return {
            "signal": None,
            "confidence": 0.0,
            "outcome_class": "unknown",
            "cause": "task_input_or_runtime_path_unavailable",
        }
    if status == "success":
        return {
            "signal": 1.0,
            "confidence": 0.75,
            "outcome_class": "success",
            "cause": "tool_completed",
        }
    return {
        "signal": None,
        "confidence": 0.0,
        "outcome_class": "unknown",
        "cause": "unclassified_observation",
    }


def redundant_tool_call(previous: dict[str, Any], current: dict[str, Any]) -> bool:
    """Identify consecutive identical, unchanged read-only/compute results."""
    if current.get("slug") != previous.get("slug") or current.get("arguments") != previous.get("arguments"):
        return False
    observation_hash = current.get("observation_sha256")
    if not observation_hash or observation_hash != previous.get("observation_sha256"):
        return False
    if current.get("status") == previous.get("status") == "success":
        return current.get("slug") in _READONLY_SLUGS
    return (
        current.get("status") == previous.get("status") == "error"
        and classify_observation("error", current.get("observation_preview", "")) == (-1.0, 1.0)
    )


def count_redundant_tool_calls(tool_calls: Iterable[dict[str, Any]]) -> int:
    """Count repeated deterministic failures and duplicate read-only successes."""
    return len(redundant_tool_call_indices(tool_calls))


def redundant_tool_call_indices(tool_calls: Iterable[dict[str, Any]]) -> set[int]:
    """Return duplicate deterministic-failure and duplicate read-only-success positions."""
    failed_signatures: set[str] = set()
    readonly_success_signatures: set[str] = set()
    redundant: set[int] = set()
    for index, call in enumerate(tool_calls):
        slug = str(call.get("slug") or "")
        status = str(call.get("status") or "")
        observation = str(call.get("observation_preview") or "")
        if status == "success":
            if slug in _READONLY_SLUGS:
                ro_sig = _canonical_call_signature(slug, call.get("arguments") or {})
                if ro_sig in readonly_success_signatures:
                    redundant.add(index)
                else:
                    readonly_success_signatures.add(ro_sig)
            else:
                failed_signatures.clear()
            continue
        signal, confidence = (
            (call.get("credit_signal"), float(call.get("credit_confidence", 0.0)))
            if "credit_signal" in call
            else classify_observation(status, observation)
        )
        if signal is None or confidence <= 0:
            continue
        signature = json.dumps(
            [slug, call.get("arguments") or {}, call.get("observation_sha256") or observation],
            sort_keys=True,
            ensure_ascii=False,
            default=str,
            separators=(",", ":"),
        )
        if signature in failed_signatures:
            redundant.add(index)
        else:
            failed_signatures.add(signature)
    return redundant


def _lineage_effective_signals(
    events: list[dict[str, Any]],
    *,
    discount: float = 0.5,
) -> tuple[list[float | None], int, int]:
    """Route reliable downstream signals over the episode artifact graph.

    A producer can be several turns away from the consumer that validates its
    output.  This graph walk therefore replaces the old adjacent-call rule.
    Only an exact output-artifact/input-artifact match creates an edge.  An
    unknown or inherited child contributes no signal and cannot contaminate its
    producer.
    """
    consumers_by_artifact: dict[str, list[int]] = {}
    for index, event in enumerate(events):
        for artifact_id in event.get("input_artifact_ids") or []:
            consumers_by_artifact.setdefault(str(artifact_id), []).append(index)

    def own_signal(event: dict[str, Any]) -> float | None:
        signal = event.get("signal")
        if signal is None or float(event.get("confidence", 0.0)) <= 0:
            return None
        if str(event.get("outcome_class") or "") in {"unknown", "inherited"}:
            return None
        return float(signal)

    memo: dict[int, float | None] = {}
    active: set[int] = set()
    used_edges: set[tuple[int, int, str]] = set()
    max_depth = 0

    def visit(index: int, depth: int = 0) -> float | None:
        nonlocal max_depth
        if index in memo:
            return memo[index]
        base = own_signal(events[index])
        if base is None:
            memo[index] = None
            return None
        if index in active:
            return base
        active.add(index)
        descendants: list[float] = []
        for artifact_id in events[index].get("output_artifact_ids") or []:
            for child in consumers_by_artifact.get(str(artifact_id), []):
                if child == index:
                    continue
                child_event = events[child]
                child_class = str(child_event.get("outcome_class") or "")
                child_cause = str(child_event.get("outcome_cause") or "")
                # A downstream model mistake such as an invalid layer name is
                # credit for the consumer action alone. Route only verified
                # success or a failure explicitly tied to a spatial contract
                # back to the artifact producer.
                if child_class != "success" and child_cause != "spatial_input_contract":
                    continue
                child_signal = visit(child, depth + 1)
                if child_signal is None:
                    continue
                used_edges.add((index, child, str(artifact_id)))
                max_depth = max(max_depth, depth + 1)
                descendants.append(child_signal)
        if descendants:
            base += float(discount) * sum(descendants) / len(descendants)
        active.remove(index)
        memo[index] = base
        return base

    effective = [visit(index) for index in range(len(events))]
    return effective, len(used_edges), max_depth


def build_local_advantages(events_by_sample: list[list[dict[str, Any]]], response_mask,
                           fallback_advantages, min_candidates: int = 2, local_weight: float = 0.5):
    """Overlay SALC local advantages while preserving episode GRPO elsewhere.

    Same-state candidates are compared using their own reliable outcome plus
    discounted signals from verified downstream artifact consumers.  The graph
    walk is non-local and can cross multiple tool turns.  Unknown/inherited
    events and groups without outcome spread fall back to the baseline.
    """
    import torch

    result = fallback_advantages.clone()
    local_weight = min(1.0, max(0.0, float(local_weight)))
    groups: dict[str, dict[int, list[tuple[int, dict[str, Any]]]]] = {}
    spatial_contract_counts = {"pass": 0, "fail": 0, "unknown": 0}
    outcome_class_counts = {"model": 0, "success": 0, "unknown": 0, "inherited": 0}
    producer_events_total = 0
    consumer_events_total = 0
    lineage_signals: list[list[float | None]] = []
    lineage_edges_total = 0
    lineage_max_depth = 0

    for sample_idx, events in enumerate(events_by_sample):
        effective, edge_count, depth = _lineage_effective_signals(events or [])
        lineage_signals.append(effective)
        lineage_edges_total += edge_count
        lineage_max_depth = max(lineage_max_depth, depth)
        for event_idx, event in enumerate(events or []):
            roles = set(event.get("artifact_roles") or [])
            producer_events_total += int("producer" in roles)
            consumer_events_total += int("consumer" in roles)
            outcome_class = str(event.get("outcome_class") or "")
            if outcome_class in outcome_class_counts:
                outcome_class_counts[outcome_class] += 1
            for contract in event.get("spatial_contracts") or []:
                status = str(contract.get("status") or "unknown")
                spatial_contract_counts[status if status in spatial_contract_counts else "unknown"] += 1
            if effective[event_idx] is None:
                continue
            key = str(event.get("state_key") or "")
            if key:
                groups.setdefault(key, {}).setdefault(sample_idx, []).append((event_idx, event))

    used = 0
    used_groups = 0
    producer_events = 0
    consumer_events = 0
    for key, candidates_by_sample in groups.items():
        if len(candidates_by_sample) < min_candidates:
            continue
        effective_signals = []
        candidate_events = []
        for sample_idx, indexed_events in candidates_by_sample.items():
            sample_signals = [lineage_signals[sample_idx][event_idx] for event_idx, _ in indexed_events]
            sample_signals = [signal for signal in sample_signals if signal is not None]
            if not sample_signals:
                continue
            effective_signals.append(sum(sample_signals) / len(sample_signals))
            candidate_events.append((sample_idx, indexed_events))
        if len(candidate_events) < min_candidates:
            continue
        vals = torch.tensor(effective_signals, device=result.device, dtype=result.dtype)
        spread = vals.std(unbiased=False)
        if spread.item() <= 1e-6:
            continue
        used_groups += 1
        local = (vals - vals.mean()) / spread
        for (sample_idx, indexed_events), value in zip(candidate_events, local, strict=True):
            for event_idx, event in indexed_events:
                roles = set(event.get("artifact_roles") or [])
                producer_events += int("producer" in roles)
                consumer_events += int("consumer" in roles)
                start, end = int(event["start"]), int(event["end"])
                start, end = max(0, start), min(result.shape[1], end)
                if end <= start:
                    continue
                valid = response_mask[sample_idx, start:end].bool()
                blended = (1.0 - local_weight) * result[sample_idx, start:end] + local_weight * value
                result[sample_idx, start:end] = torch.where(valid, blended, result[sample_idx, start:end])
                used += int(valid.sum().item())
    return result, {
        "artifact_credit_groups": used_groups,
        "artifact_credit_tokens": used,
        "producer_events_in_compared_groups": producer_events,
        "consumer_events_in_compared_groups": consumer_events,
        "producer_events_total": producer_events_total,
        "consumer_events_total": consumer_events_total,
        "spatial_contracts": spatial_contract_counts,
        "outcome_classes": outcome_class_counts,
        "propagated_artifact_edges": lineage_edges_total,
        "lineage_max_depth": lineage_max_depth,
    }


def build_gtpo_advantages(
    events_by_sample: list[list[dict[str, Any]]],
    response_mask,
    fallback_advantages,
    *,
    min_candidates: int = 2,
    local_weight: float = 0.5,
    gamma: float = 0.9,
):
    """Adapted GTPO (Group Turn Policy Optimization) turn-level advantage overlay.

    Computes temporal discounted turn returns G_t = r_t + gamma * G_{t+1} without
    using any artifact dependency graph or spatial contract routing, then normalizes
    within each temporal turn index t across the GRPO group.
    """
    import torch

    result = fallback_advantages.clone()
    local_weight = min(1.0, max(0.0, float(local_weight)))
    turn_groups: dict[int, list[tuple[int, dict[str, Any], float]]] = {}

    for sample_idx, events in enumerate(events_by_sample):
        ev_list = list(events or [])
        if not ev_list:
            continue
        raw_r: list[float] = []
        for ev in ev_list:
            sig = ev.get("signal")
            if sig is not None:
                raw_r.append(float(sig))
            elif str(ev.get("outcome_class") or "") == "success":
                raw_r.append(1.0)
            else:
                raw_r.append(-1.0)
        returns = [0.0] * len(ev_list)
        running = 0.0
        for idx in range(len(ev_list) - 1, -1, -1):
            running = raw_r[idx] + float(gamma) * running
            returns[idx] = running
        for turn_idx, (ev, g_val) in enumerate(zip(ev_list, returns)):
            turn_groups.setdefault(turn_idx, []).append((sample_idx, ev, g_val))

    used = 0
    used_groups = 0
    for turn_idx, items in turn_groups.items():
        if len(items) < min_candidates:
            continue
        vals = torch.tensor([x[2] for x in items], device=result.device, dtype=result.dtype)
        spread = vals.std(unbiased=False)
        if spread.item() <= 1e-6:
            continue
        used_groups += 1
        local = (vals - vals.mean()) / spread
        for (sample_idx, ev, _), value in zip(items, local, strict=True):
            start, end = int(ev["start"]), int(ev["end"])
            start, end = max(0, start), min(result.shape[1], end)
            if end <= start:
                continue
            valid = response_mask[sample_idx, start:end].bool()
            blended = (1.0 - local_weight) * result[sample_idx, start:end] + local_weight * value
            result[sample_idx, start:end] = torch.where(valid, blended, result[sample_idx, start:end])
            used += int(valid.sum().item())

    return result, {
        "credit_mode": "gtpo",
        "artifact_credit_groups": used_groups,
        "artifact_credit_tokens": used,
        "gtpo_gamma": gamma,
    }


def _depgpo_effective_signals(
    events: list[dict[str, Any]],
    *,
    discount: float = 0.5,
) -> tuple[list[float], int, int]:
    """Generic resource-dependency backpropagation (DepGPO adapted).

    Uses raw execution success/error (+1/-1) over read-write artifact edges,
    WITHOUT spatial contract checks and WITHOUT causal root-cause gating.
    """
    consumers_by_artifact: dict[str, list[int]] = {}
    for index, event in enumerate(events):
        for artifact_id in event.get("input_artifact_ids") or []:
            consumers_by_artifact.setdefault(str(artifact_id), []).append(index)

    def raw_exec_signal(event: dict[str, Any]) -> float:
        oc = str(event.get("outcome_class") or "")
        cause = str(event.get("outcome_cause") or "")
        # Ignore spatial_input_contract (treat executed tool without runtime error as +1.0)
        if oc == "success" or cause == "spatial_input_contract":
            return 1.0
        return -1.0

    memo: dict[int, float] = {}
    active: set[int] = set()
    used_edges: set[tuple[int, int, str]] = set()
    max_depth = 0

    def visit(index: int, depth: int = 0) -> float:
        nonlocal max_depth
        if index in memo:
            return memo[index]
        base = raw_exec_signal(events[index])
        if index in active:
            return base
        active.add(index)
        descendants: list[float] = []
        for artifact_id in events[index].get("output_artifact_ids") or []:
            for child in consumers_by_artifact.get(str(artifact_id), []):
                if child == index:
                    continue
                used_edges.add((index, child, str(artifact_id)))
                max_depth = max(max_depth, depth + 1)
                descendants.append(visit(child, depth + 1))
        if descendants:
            base += float(discount) * sum(descendants) / len(descendants)
        active.remove(index)
        memo[index] = base
        return base

    effective = [visit(i) for i in range(len(events))]
    return effective, len(used_edges), max_depth


def build_depgpo_advantages(
    events_by_sample: list[list[dict[str, Any]]],
    response_mask,
    fallback_advantages,
    *,
    min_candidates: int = 2,
    local_weight: float = 0.5,
):
    """Adapted DepGPO (Dependency-Guided Policy Optimization) advantage overlay.

    Propagates generic execution outcomes along file/resource read-write edges
    without remote-sensing spatial contract validation or causal root-cause gating.
    """
    import torch

    result = fallback_advantages.clone()
    local_weight = min(1.0, max(0.0, float(local_weight)))
    groups: dict[str, dict[int, list[tuple[int, dict[str, Any]]]]] = {}
    dep_signals: list[list[float]] = []
    edges_total = 0
    max_depth = 0

    for sample_idx, events in enumerate(events_by_sample):
        eff, edge_count, depth = _depgpo_effective_signals(events or [])
        dep_signals.append(eff)
        edges_total += edge_count
        max_depth = max(max_depth, depth)
        for event_idx, event in enumerate(events or []):
            key = str(event.get("state_key") or "")
            if key:
                groups.setdefault(key, {}).setdefault(sample_idx, []).append((event_idx, event))

    used = 0
    used_groups = 0
    for key, candidates_by_sample in groups.items():
        if len(candidates_by_sample) < min_candidates:
            continue
        effective_signals = []
        candidate_events = []
        for sample_idx, indexed_events in candidates_by_sample.items():
            sigs = [dep_signals[sample_idx][event_idx] for event_idx, _ in indexed_events]
            effective_signals.append(sum(sigs) / len(sigs))
            candidate_events.append((sample_idx, indexed_events))
        vals = torch.tensor(effective_signals, device=result.device, dtype=result.dtype)
        spread = vals.std(unbiased=False)
        if spread.item() <= 1e-6:
            continue
        used_groups += 1
        local = (vals - vals.mean()) / spread
        for (sample_idx, indexed_events), value in zip(candidate_events, local, strict=True):
            for event_idx, event in indexed_events:
                start, end = int(event["start"]), int(event["end"])
                start, end = max(0, start), min(result.shape[1], end)
                if end <= start:
                    continue
                valid = response_mask[sample_idx, start:end].bool()
                blended = (1.0 - local_weight) * result[sample_idx, start:end] + local_weight * value
                result[sample_idx, start:end] = torch.where(valid, blended, result[sample_idx, start:end])
                used += int(valid.sum().item())

    return result, {
        "credit_mode": "depgpo",
        "artifact_credit_groups": used_groups,
        "artifact_credit_tokens": used,
        "propagated_artifact_edges": edges_total,
        "lineage_max_depth": max_depth,
    }


def build_gigpo_advantages(
    events_by_sample: list[list[dict[str, Any]]],
    response_mask,
    fallback_advantages,
    *,
    min_candidates: int = 2,
    local_weight: float = 0.5,
    gamma: float = 0.9,
):
    """Adapted GiGPO (Group-in-Group Policy Optimization) anchor-state advantage overlay.

    Groups actions across rollouts by identical environment anchor state (`state_key`)
    and normalizes temporal discounted step returns G_t = r_t + gamma * G_{t+1} using
    raw tool execution status (+1/-1, ignoring remote-sensing spatial contracts),
    WITHOUT artifact dependency graphs and WITHOUT causal root-cause gating.
    """
    import torch

    result = fallback_advantages.clone()
    local_weight = min(1.0, max(0.0, float(local_weight)))
    groups: dict[str, dict[int, list[tuple[int, dict[str, Any]]]]] = {}
    step_returns_by_sample: list[list[float]] = []

    def raw_exec_signal(event: dict[str, Any]) -> float:
        oc = str(event.get("outcome_class") or "")
        cause = str(event.get("outcome_cause") or "")
        if oc == "success" or cause == "spatial_input_contract":
            return 1.0
        return -1.0

    for sample_idx, events in enumerate(events_by_sample):
        ev_list = list(events or [])
        returns = [0.0] * len(ev_list)
        running = 0.0
        for idx in range(len(ev_list) - 1, -1, -1):
            running = raw_exec_signal(ev_list[idx]) + float(gamma) * running
            returns[idx] = running
        step_returns_by_sample.append(returns)
        for event_idx, event in enumerate(ev_list):
            key = str(event.get("state_key") or "")
            if key:
                groups.setdefault(key, {}).setdefault(sample_idx, []).append((event_idx, event))

    used = 0
    used_groups = 0
    for key, candidates_by_sample in groups.items():
        if len(candidates_by_sample) < min_candidates:
            continue
        effective_signals = []
        candidate_events = []
        for sample_idx, indexed_events in candidates_by_sample.items():
            sigs = [step_returns_by_sample[sample_idx][event_idx] for event_idx, _ in indexed_events]
            effective_signals.append(sum(sigs) / len(sigs))
            candidate_events.append((sample_idx, indexed_events))
        vals = torch.tensor(effective_signals, device=result.device, dtype=result.dtype)
        spread = vals.std(unbiased=False)
        if spread.item() <= 1e-6:
            continue
        used_groups += 1
        local = (vals - vals.mean()) / spread
        for (sample_idx, indexed_events), value in zip(candidate_events, local, strict=True):
            for _event_idx, event in indexed_events:
                start, end = int(event["start"]), int(event["end"])
                start, end = max(0, start), min(result.shape[1], end)
                if end <= start:
                    continue
                valid = response_mask[sample_idx, start:end].bool()
                blended = (1.0 - local_weight) * result[sample_idx, start:end] + local_weight * value
                result[sample_idx, start:end] = torch.where(valid, blended, result[sample_idx, start:end])
                used += int(valid.sum().item())

    return result, {
        "credit_mode": "gigpo",
        "artifact_credit_groups": used_groups,
        "artifact_credit_tokens": used,
        "gigpo_gamma": gamma,
    }


def event_dict(event: ActionEvent) -> dict[str, Any]:
    return asdict(event)
