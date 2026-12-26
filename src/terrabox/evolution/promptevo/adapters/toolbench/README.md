# ToolBench adapter

2026-12-08 的无 GPU 正式队列在六个组内固定 30/24/48 条 evolution/dev/test，使用 `paper-split-chain --agent-provider longcat --provider longcat --gpus "" --split-limits 5 4 8 --gepa-metric-budget 84 --semantic-judge` 运行 Base、GEPA 和 PromptEvo。最终摘要分别记录结构成功率，以及 LongCat 对模拟工具轨迹的任务完成度。

Static instruction slot:

- ToolBench prompts are usually assembled by its inference pipeline and method
  configuration rather than a single constant. Treat the selected system/task
  instruction as the prompt version and keep dynamic API documentation,
  retrieved tools, user query, and rollout history out of the saved prompt.

Local data:

- ToolBench source checkout: `/data1/yuhongjie2/ToolBench`
- StableToolBench / StepTool checkout: `/data1/yuhongjie2/StepTool/stabletoolbench`
- Typical result files are JSON outputs from ToolBench inference/evaluation
  runs, for example files produced by `toolbench/inference/qa_pipeline.py`.

What this adapter currently does:

- Provides `make_toolbench_components(...)` for the standard
  prompt/trace/metric adapter trio.
- Provides `StableToolBenchRolloutRunner` for running StableToolBench's
  official `qa_pipeline_multithread.py` with an experiment-local static prompt
  override.
- Provides `pipeline.py` for formal Base -> Stage1 -> Stage2 runs on all six
  StableToolBench solvable query groups.
- Reads result JSON files without importing ToolBench.
- Converts CoT/DFS/DFSDT traces into generic promptevo `Trace` objects.
- Reports task success, pass/fail flags, tool-call counts, error-code buckets,
  transient-error rates, and final-answer availability from saved result files.

Static prompt override:

- The optimized slot is only `Prompts/ReAct_prompts.py`'s
  `FORMAT_INSTRUCTIONS_SYSTEM_FUNCTION`.
- The runner does **not** rewrite ToolBench/StableToolBench source. It starts a
  Python wrapper that preloads `Prompts.ReAct_prompts`, replaces that constant
  for the current process, and then imports StableToolBench's official pipeline.
- Dynamic tool descriptions, retrieved tools, user query, rollout history, API
  server behavior, and ToolEval judging remain outside promptevo's prompt slot.

Minimal usage:

```bash
PYTHONPATH=src python - <<'PY'
from terrabox.evolution.promptevo.adapters.toolbench import (
    make_toolbench_components,
)

results = "/path/to/toolbench/results"
prompts, traces, metrics = make_toolbench_components(
    results_dir=results,
    # Optional: ToolEval pass labels from JSON/CSV/TSV.
    tool_eval_labels="",
    # Optional: plain-text static prompt extracted from a prior result.
    base_prompt_path="",
)

print(metrics.aggregate("existing_run"))
print(next(iter(traces.traces("existing_run")), None))
PY
```

StableToolBench dry-run command construction:

```bash
PYTHONPATH=src python - <<'PY'
from terrabox.evolution.promptevo.adapters.toolbench import (
    StableToolBenchRolloutRunner,
    StableToolBenchRunConfig,
)

runner = StableToolBenchRolloutRunner(
    run_config=StableToolBenchRunConfig(
        group="G1_instruction",
        backbone_model="qwen2",
        model_path="qwen2",              # served model name in vLLM
        vllm_api_base="http://127.0.0.1:8084/v1/",
        service_url="http://localhost:8081/virtual",
        method="DFS_woFilter_w2",
        num_thread=4,
    )
)
exp_dir = runner.run_version("base", "promptevo_stabletoolbench_base_smoke", dry_run=True)
print(exp_dir)
PY
```

Preflight before real runs:

```bash
conda run -n unsloth bash -lc 'cd /data1/yuhongjie2/terrabox && PYTHONPATH=src python - <<"PY"
from terrabox.evolution.promptevo.adapters.toolbench import stable_toolbench_has_core_dependencies
print(stable_toolbench_has_core_dependencies())
PY'
```

On this machine, the adapter preflight passes in `unsloth` after installing the
small missing official dependency `termcolor`. The local StableToolBench source
also imports several optional LLM/retrieval wrappers unconditionally; the runner
adds process-local compatibility aliases/stubs for wrappers that are not used by
the qwen2/llama3/ToolLLaMA_vllm path. Selecting one of those unavailable
backbones still fails explicitly rather than silently falling back.

Actual StableToolBench rollout prerequisites:

1. Either start services manually, or use `pipeline.py` below. The formal
   pipeline starts the StableToolBench cached tool server, records logs/metadata,
   and stops resources it started. The local-Qwen profile also starts per-GPU
   vLLM lanes; `--agent-provider longcat` does not use local agent GPUs.
2. If using `StableToolBenchRolloutRunner` directly, start a vLLM
   OpenAI-compatible server whose served model name matches
   `StableToolBenchRunConfig.model_path`; for Qwen-style runs the official
   wrapper uses `--backbone_model qwen2` and `VLLM_API_BASE`.
3. Run `StableToolBenchRolloutRunner.run_version(...)`. Outputs are saved under
   `tmp/promptevo_toolbench_experiments/<experiment>/answers/<group>/`.
4. For official pass-rate/preference metrics, use StableToolBench's own
   `toolbench/tooleval` conversion and evaluation scripts on the generated
   answer directory. The adapter's `ToolBenchMetricProvider` can read raw JSON
   immediately, but raw structural success is not a replacement for ToolEval
   semantic pass-rate.

For upstream ToolBench, the adapter can still be used read-only: run ToolBench
with its official pipeline, then point promptevo at the saved results. The
included runner is specifically for the local StableToolBench/StepTool checkout
and mirrors that project's official evaluation command.

Local notes:

- `/data1/yuhongjie2/ToolBench` is present but appears to contain the upstream
  source checkout plus demo data, not the full benchmark data dump.
- `/data1/yuhongjie2/StepTool/stabletoolbench` is also present and includes a
  StableToolBench-style cached tool-response server.

Formal three-stage pipeline:

```bash
conda run -n unsloth bash -lc 'cd /data1/yuhongjie2/terrabox && PYTHONPATH=src \
python -m terrabox.evolution.promptevo.adapters.toolbench.pipeline preflight'
```

```bash
conda run -n unsloth bash -lc 'cd /data1/yuhongjie2/terrabox && PYTHONPATH=src \
python -m terrabox.evolution.promptevo.adapters.toolbench.pipeline full-chain \
  --base-experiment promptevo_stabletoolbench_longcat_agent_YYYYMMDD_HHMMSS_base \
  --stage1-experiment promptevo_stabletoolbench_longcat_agent_YYYYMMDD_HHMMSS_stage1 \
  --stage2-experiment promptevo_stabletoolbench_longcat_agent_YYYYMMDD_HHMMSS_stage2 \
  --stage1-version promptevo_stabletoolbench_longcat_agent_YYYYMMDD_HHMMSS_stage1 \
  --stage2-version promptevo_stabletoolbench_longcat_agent_YYYYMMDD_HHMMSS_stage2 \
  --provider longcat --optimizer-version v2 --agent-provider longcat --api-workers 4'
```

The default profile:

- uses all six stable groups:
  `G1_instruction,G1_category,G1_tool,G2_instruction,G2_category,G3_instruction`;
- schedules those groups dynamically across GPU lanes `0,1,2,3` on ports
  `9300..9303`;
- serves the local Qwen3 8B checkpoint as model name `qwen2` so the upstream
  `Qwen2Model` wrapper can keep using its official completion prompt path;
- mirrors StepTool's official `qwen2` script: `DFS_woFilter_w2`,
  `max_observation_length=1024`, `max_query_count=30`, `num_thread=4`.

Paper-style split-isolated chain:

```bash
conda run -n unsloth bash -lc 'cd /data1/yuhongjie2/terrabox && \
PYTHONPATH=src python -m terrabox.evolution.promptevo.adapters.toolbench.pipeline \
  paper-split-chain \
  --experiment-stem promptevo_stabletoolbench_longcat_paper_YYYYMMDD_HHMMSS \
  --provider longcat --optimizer-version v2 --agent-provider longcat --api-workers 4'
```

This command writes a deterministic group-stratified manifest with a 60/20/20
evolution/dev/test partition under
`tmp/promptevo_toolbench_experiments/<stem>_paper_split/split_manifest.json`. Stage1 and Stage2 each
generate typed protocol-patch candidates only from evolution trajectories,
select them on the held-out dev split, and then evaluate Base/Stage1/Stage2 on
the held-out test split. Stage2 is contrastive regression repair: it preserves
Stage1 gains over Base while patching repeated Stage1 regressions. The protected
dev gate rejects candidates that degrade success beyond tolerance or raise
give-up, no-finish, tool-error, repeated-call, over-calling, or average-tool-call
metrics. The chain is resumable and does not overwrite prior experiments.

For the LongCat-agent profile, `--agent-provider longcat` instead selects the
official `chatgpt_function` route and sends agent completions to LongCat. It
does not start vLLM containers or occupy local GPUs. Requests use the shared
`pace_remote_llm_request` provider limiter. By default ToolBench does not set a
workload label, so multiple ToolBench workers share the single provider pacing
lock without entering cross-workload fair rotation. Set
`TERRABOX_REMOTE_LLM_WORKLOAD=toolbench` only when ToolBench must fairly rotate
with other LongCat consumers; do not configure a separate ToolBench lock to
bypass the global provider limit. Restart the parent pipeline after changing any
LongCat pacing environment variable.
The pipeline starts StableToolBench's cached tool server with an experiment-local
runtime `config.yml` under `tmp/toolbench_server_runtime/`. This keeps the
upstream checkout unchanged, avoids blank upstream `toolbench_url` / LongCat API
settings turning cache misses into server 500s, and redacts the LongCat key from
server logs.
The official StableToolBench import preflight may be slow on a cold environment;
`TERRABOX_TOOLBENCH_PREFLIGHT_TIMEOUT_SECONDS` controls that timeout and
defaults to 300 seconds.

Progress/status:

```bash
conda run -n unsloth bash -lc 'cd /data1/yuhongjie2/terrabox && PYTHONPATH=src \
python -m terrabox.evolution.promptevo.adapters.toolbench.pipeline status \
  --experiment promptevo_stabletoolbench_base_qwen3_YYYYMMDD_HHMMSS'
```

Outputs:

- answer JSONs:
  `tmp/promptevo_toolbench_experiments/<experiment>/answers/<stable_group>/`
- group statuses:
  `tmp/promptevo_toolbench_experiments/<experiment>/status/<stable_group>.json`
- stage metadata and aggregate structural metrics:
  `pipeline_status.json`, `metrics_summary.json`, `run_meta_<stable_group>.json`
- generated prompts:
  `evolution_store/promptevo/toolbench/versions/<version>.txt`

Important metric note:

- `metrics_summary.json` is an immediate structural metric over rollout JSONs
  (the official `win` flag when present, parsed DFS/ChatGPT `Finish` actions,
  and error buckets). `valid_data` alone is not a task win because it may also
  be true for a `give_up` termination. It is useful for PromptEvo sampling and
  quick diagnosis.
- For DFS/DFSDT outputs without `train_messages`, metrics use the whole nested
  action tree, while PromptEvo diagnosis uses one representative root-to-leaf
  path so mutually exclusive sibling branches are not fabricated into one
  conversation. Static candidate selection is not rollout validation; an
  unvalidated or protected-gate-failing Stage1/Stage2 candidate is rejected
  before formal rollout.
- Paper-style semantic pass-rate should still be produced with StableToolBench's
  official `toolbench/tooleval` conversion and pass-rate scripts when reporting
  final results.
# 2026-09-18 冷启动修复

服务 wrapper 的内层异常消息曾被外层 f-string 提前求值，导致服务启动前出现
`NameError: name 'exc' is not defined`。已改为延迟到子进程求值，并使用脱敏日志。
回归验证覆盖无现成服务时的 wrapper 生成和异常分支；已有健康服务会绕过该分支，
所以热启动成功不能替代冷启动验证。续跑仍使用原冻结 split，保留已完成阶段。
