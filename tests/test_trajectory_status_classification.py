import types
import hashlib
from pathlib import Path
from types import SimpleNamespace

import scripts.run_trajectory_experiment as rte


def test_classifies_tool_oom_acknowledgement_as_system_limited():
    messages = [
        types.SimpleNamespace(
            content='{"status":"error","error_type":"tool_oom","message":"CUDA out of memory"}'
        )
    ]

    status = rte.classify_rollout_status(
        "The task cannot be completed because the tool hit CUDA out of memory.",
        messages,
    )

    assert status["status"] == "system_limited"
    assert status["has_tool_error"] is True
    assert status["has_tool_oom"] is True
    assert status["system_limitation_acknowledged"] is True


def test_classifies_normal_final_as_completed():
    status = rte.classify_rollout_status("Final answer: 42", [])

    assert status["status"] == "completed"
    assert status["has_tool_error"] is False
    assert status["has_tool_oom"] is False
    assert status["system_limitation_acknowledged"] is False


def test_quota_402_saved_result_is_not_transient_retryable():
    result = {
        "status": "failed",
        "success": False,
        "final_answer_full": (
            "ERROR: Error code: 402 - {'error': {'code': 'too_many_requests', "
            "'message': '调用失败：Token 额度不足。', 'type': 'rate_limit_error'}}"
        ),
        "tool_calls": [],
        "transient_attempts": 6,
        "max_transient_retries": 5,
    }

    assert not rte.is_transient_failure(result)
    assert not rte.should_retry_saved_transient(result, 5)


def test_native_rollout_manifest_records_explicit_system_prompt_hash(tmp_path, monkeypatch):
    prompt_file = tmp_path / "system_prompt.txt"
    prompt_file.write_text("frozen prompt", encoding="utf-8")
    monkeypatch.delenv("TERRABOX_REACT_SYSTEM_PROMPT_FILE", raising=False)
    monkeypatch.delenv("TERRABOX_SFT_JSON_ACTIONS", raising=False)
    monkeypatch.delenv("TERRABOX_SFT_SYSTEM_PROMPT_FILE", raising=False)
    args = SimpleNamespace(
        tool_protocol="native",
        system_prompt_file=str(prompt_file),
        sft_system_prompt_file="",
        agent_context_length=24576,
        max_completion_tokens=4096,
        use_docker=False,
        task_file=str(tmp_path / "tasks.json"),
        experiment="prompt-contract-test",
        mode="standard",
        port=9100,
        max_iterations=15,
        gpu_class="any",
        llm_provider="local",
    )
    contract = rte._configure_rollout_contract(args)
    manifest_path = rte._write_rollout_manifest(
        tmp_path,
        args=args,
        config=SimpleNamespace(
            use_local_llm=True,
            local_llm_model_path="/models/qwen",
            local_llm_gpu_devices="2",
            local_llm_tensor_parallel=1,
        ),
        contract=contract,
        allowed_slugs=["compute.calculator"],
        workers=1,
    )

    manifest = __import__("json").loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["system_prompt_file"] == str(prompt_file.resolve())
    assert manifest["system_prompt_sha256"] == hashlib.sha256(b"frozen prompt").hexdigest()
    assert manifest["sft_system_prompt_sha256"] == ""
