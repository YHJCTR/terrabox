# ToolBench / StableToolBench adapter instructions

This adapter targets the local StableToolBench checkout at
`/data1/yuhongjie2/StepTool/stabletoolbench` and the upstream ToolBench source
checkout at `/data1/yuhongjie2/ToolBench`.

## Scope

- Optimize only the static ReAct system prompt slot:
  `toolbench/inference/Prompts/ReAct_prompts.py::FORMAT_INSTRUCTIONS_SYSTEM_FUNCTION`.
- Do not edit StableToolBench source files for experiments. Apply prompt
  versions by process-local override before importing the official pipeline.
- Do not optimize dynamic API documentation, retrieved tools, user query,
  rollout history, observations, cached API responses, or ToolEval labels.

## Official rollout口径

- Use StableToolBench's official `qa_pipeline_multithread.py` path through
  `runner.py` / `pipeline.py`.
- Default local profile mirrors StepTool's qwen2 script:
  `backbone_model=qwen2`, `method=DFS_woFilter_w2`,
  `max_observation_length=1024`, `max_query_count=30`, `num_thread=4`.
- The local pipeline serves `/data1/yuhongjie2/Earth-Agent/llm/qwen/3_8B` as
  model name `qwen2` so the upstream qwen2 completion wrapper remains unchanged.
- For LongCat agent experiments, pass `--agent-provider longcat`. This uses
  StableToolBench's official `chatgpt_function` path against LongCat's
  OpenAI-compatible endpoint, does not start local vLLM/GPU lanes, and still
  uses the shared Terrabox LongCat provider limiter. Do not set
  `TERRABOX_REMOTE_LLM_WORKLOAD` for ToolBench-only runs; set
  `TERRABOX_REMOTE_LLM_WORKLOAD=toolbench` only when this run must fairly rotate
  with other LongCat workloads.
- Experiment outputs live under
  `tmp/promptevo_toolbench_experiments/<experiment>/`.
- Generated prompt versions live under
  `evolution_store/promptevo/toolbench/versions/`.

## Services

- 冷启动服务 wrapper 是动态生成的 Python：内层 f-string 的花括号必须转义，
  防止父进程提前求值子进程的异常变量。验证必须覆盖实际 wrapper 生成、编译和
  子进程异常分支；仅对 pipeline 做 `py_compile` 不足。异常日志使用脱敏 print。

- `pipeline.py` may explicitly start the StableToolBench cached tool server
  (`server/main.py`, port 8081) and per-GPU vLLM lanes.
- Record service logs and per-group metadata. Stop only resources started by the
  current pipeline run.
- Do not silently fall back to another benchmark implementation, another prompt
  slot, or synthetic metrics if the official pipeline fails.
- 正式队列用 `TERRABOX_TOOLBENCH_PORT` 配独立 CPU 工具服务。启用 LongCat token 账本后，缓存未命中交由 LongCat 虚拟工具模拟，禁止写回上游缓存。调用失败时，`TERRABOX_TOOLBENCH_PROVIDER_FAILURE` 记录失败并使阶段退出。
- 模拟服务的 LongCat 瞬时错误沿用 `TERRABOX_REMOTE_LLM_MAX_RETRIES`，每次尝试独立入账。若批次仍以 provider 错误退出，本次新增答案移入 `provider_failed_answers/`，原有答案可继续用于续跑。语义判分遇到格式错误最多请求三次，只保存带布尔判定的结果。
- `paper-split-chain --split-limits TRAIN DEV TEST` 在每个组的既有划分内固定正式样本。`--gepa-metric-budget` 启用官方 GEPA 搜索与结构化反馈适配。没有候选通过 dev 时保留此前的 prompt，完全相同的冻结 prompt 复用已完成的评估。
- `--agent-provider` 与 `--provider` 均支持 `longcat` 和 `deepseek`（同样走官方 `chatgpt_function` 远程路径、禁用 CUDA、不启本地 vLLM，支持 `TERRABOX_TOOLBENCH_READONLY_CACHE=1` 禁止写回上游缓存）；`paper-split-chain --include-test-stage1` 可在启用 GEPA 时额外保留 `test_stage1` 评测与语义判分。

## Metrics

- Adapter `metrics_summary.json` is structural: it reflects saved rollout JSONs,
  the official top-level `win` flag when present, DFS `Finish` actions, and
  error buckets. `answer_generation.valid_data` alone is not treated as a task
  win because it may also be true for a `give_up` termination.
- For DFS/DFSDT outputs without `train_messages`, metrics may consume the whole
  nested tree, but PromptEvo diagnosis must select one representative path and
  must not concatenate sibling branches. Static selection is not rollout validation.
  Both Stage1 and Stage2 candidates must pass real rollout validation before a
  formal rollout. `paper-split-chain` writes a deterministic, group-stratified
  `split_manifest.json`: evolution trajectories generate candidates, held-out
  dev rollouts choose them, and test rollouts are only run after the versions are
  frozen. Split selection always uses `query_id`, never row indexes. Validation
  outputs under `validation/` must not be mixed into formal metrics. Current
  ToolBench paper-split runs use typed protocol patches for Stage1 and Stage2;
  Stage2 is contrastive regression repair, so it compares Base/Stage1 paired
  traces and only accepts a candidate if the held-out dev gate protects success,
  give-up, no-finish, tool-error, repeated calls, over-calling, and average tool
  calls.
- For paper-style final reporting, use StableToolBench's official
  `toolbench/tooleval` conversion and pass-rate scripts on generated answers.
- 启用 `--semantic-judge` 时，同一 LongCat 判分模板读取冻结测试轨迹，单独报告 LongCat-adapted semantic success。
