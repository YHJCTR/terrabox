# ExperienceEvo-guided RL（strict no-label）

## 自主 RL 与 ExperienceEvo 消融边界

论文自主 RL 创新方法使用在线真实工具 GRPO 与 artifact-credit。纯 RL 对照必须设置
`--prompt-top-k 0 --reward-top-k 0`，不检索、不注入 ExperienceEvo 经验，也不使用其策略奖励。
训练需显式使用起点 checkpoint 对应的 `system_prompt.txt` 和完整工具 catalog。current-harness
PiSSA/DoRA 使用 Qwen `qwen2_5` chat template 与 Hermes 原生工具调用，veRL loop 在模型输入中渲染
训练/eval 同一套函数 schema，tool observation 保持 `role=tool`；JSON-actions 格式的旧 SFT
checkpoint 则使用 `sft-json` parser 和 `OBSERVATION:` 用户轮次。两种协议必须分别与对应 checkpoint
匹配。current-harness 模型若先生成无工具调用的计划文本，loop 会按标准工具循环继续生成，不能把
空调用当作完成答案。

`prepare-data` 的 `dataset_stats.json` 会记录实际使用的 `system_prompt_file`。更换 SFT
checkpoint 时，应同时传入该 checkpoint 训练时的 system prompt 文件。

该模块包含两条口径不同的实验链路：

1. **离线首动作 GRPO 诊断**：只训练/评测单步 JSON action，不执行 Terrabox 工具。该链路只用于格式、显存和 reward 工程诊断，不能作为正式 OEA agent RL 主结果。
2. **online veRL 真实工具 RL**：通过 veRL multi-turn `ToolAgentLoop` 接入真实 Terrabox 工具，模型生成动作后执行工具、回填 observation，并由完整 episode 的可观察事件计算 reward。这是后续 Qwen 3B/4B RL 的正式主线。

Swift / veRL 双框架适配不属于 ExperienceEvo 专属逻辑，后续统一放在 `src/terrabox/evolution/agent_rl/` 公共层。`experience_evo_rl` 只保留 ExperienceEvo 如何进入 prompt、reward 与消融实验的具体方法逻辑。

## 口径

- 训练 prompt 只包含任务公开文本、公开输入文件和公开工具目录；可选注入 ExperienceEvo 的 rollout-derived 过程经验摘要。
- 离线 reward 只使用工具名合法性、参数 schema 合法性、单 action 约束、ExperienceEvo 高 Q/低 risk 工具策略匹配和重复/高风险惩罚。
- online reward 由真实工具 episode 的可观察事件组成：工具调用合法性、工具执行状态、artifact 产出、空输出/错误/超时、轮数和 token 长度；ExperienceEvo prior 只能作为显式消融项加入，不得静默混入 pure baseline。
- 不读取或序列化 `task_id`、`task_type`、`expected_tools`、`gold_tool_calls`、`ground_truth`、gold-derived `metrics/F1/reward`。
- 不设置 `TERRABOX_TOOL_GPU_DEVICES`，避免覆盖仓库约定的 per-service GPU 钉卡。

## 当前主线

正式主线已切到 online veRL：

- 工具包装：`online_tools.py` 中的 `TerraboxOeaTool`，把 veRL function name 映射回 Terrabox canonical slug，并通过 `AgentToolExecutor.execute()` 执行真实工具。
- Agent loop：`online_agent_loop.py` 中的 `TerraboxToolAgentLoop`，继承 veRL `ToolAgentLoop`，在 episode 结束时写入 `rm_scores` 和 `metrics/online_episode_traces.jsonl`。
- 数据生成：`data_builder.py --online` 生成 veRL multi-turn rows；prompt 只含公开任务、公开文件和公开工具 schema，不含 test/train gold 字段。
- 提示词对齐：训练 SFT checkpoint 时必须显式传入该 checkpoint 对应的 `system_prompt.txt`；数据构建会拒绝空 prompt，并将 `system_prompt_sha256` 写入 `verl_data/dataset_stats.json`。比较 RL 方法时应核对该哈希、工具 catalog 和 chat/action protocol 一致。
- 配置生成：`runner.py write-online-configs` 生成 `configs/terrabox_oea_tool_config.yaml` 和 `configs/terrabox_agent_loop_config.json`。
- Schema 对齐：配置生成保留 `tools_catalog.json` 中已声明的参数类型；对 veRL/Pydantic 必须有类型、但 catalog 未写 `type` 的三个联合输入，按其原始说明显式补为 `query: object|string`、`layers: string|array`。这不缩窄 Terrabox 执行器接受的参数。veRL 当前只保留参数的 `type`、`description` 和 `enum`，因此嵌套 JSON Schema 约束可能不会传到模型侧；`online_config_manifest.json` 同时记录完整 catalog 哈希、veRL schema 投影哈希、协议及类型适配清单。
- 训练命令：`runner.py train-grpo --online` 默认只写 `run_grpo_command.sh`；只有显式 `--launch` 才启动 veRL。
- SFT action 协议：real-replayed ckpt-148 按 JSON `actions` 输出，须使用 `--online-tool-protocol sft-json`、`terrabox_sft_json` parser 和训练版本 system prompt。current-harness checkpoint 按 Qwen native/Hermes tool-call 输出，须使用 `--online-tool-protocol native`、`hermes` parser、训练数据中的 system prompt，并在模型输入中渲染同一套工具 schema；工具 observation 保留 `role=tool`，不加 JSON-actions 前缀。两种 checkpoint 不得混用 prompt、parser 或 observation 格式。veRL 当前通过 Hydra `instantiate(config=...)` 加载 agent-loop 配置时，不会把配置文件中的任意键传给 loop 构造器；adapter 因此以 `multi_turn.format` 实际创建的 parser 名称确定协议。启动 manifest 和命令仍须记录并核对 `tool_protocol` 与 parser 的对应关系。
- native 协议准备数据时，`--system-prompt-file` 必须指向 `data/oea_current_harness_sft/swift_train_messages.jsonl` 中的 system message 原文导出文件，并设 `--prompt-top-k 0 --reward-top-k 0`，避免叠加 ExperienceEvo 文本改变监督 prompt。manifest 需记录模型路径、prompt 哈希、协议和 chat-template parser。
- 显存策略：online LoRA 训练启用 veRL 的 `layered_summon=True`。它在 actor 向 colocated vLLM 同步 adapter 时逐层 materialize FSDP 参数，避免为了导出 LoRA 而构造完整模型 state dict；这是 24GB GPU 下保持 10,240 token 多轮上下文的必要配置。
- 长上下文显存策略：pure online GRPO 的 `entropy_coeff=0` 且 `calculate_entropy=False`。本地 veRL 的 old-log-prob 路径已修正为遵循该配置，因而不会在系数为零时无意义地构造完整词表 entropy；这不改变 reward、GRPO 损失或 agent 行为。若后续实验启用 entropy 正则，则可改为 `calculate_entropy=True` 并使用 chunking/checkpointing 控制峰值显存。
- 服务并发策略：online OEA 固定 `agent.num_workers=1`，因为 GPU 感知服务以跨进程锁串行。感知工具使用 420 秒超时，避免将服务冷启动或同 lane 等待错误写成负奖励；每个 GRPO group 内的多个 rollout 仍会完整执行。
- validation 安全策略：online OEA 不依赖 veRL 默认的全量同批 validation。默认应显式设置 `data.val_batch_size`、`data.val_max_samples` 和 `data.dataloader_num_workers`；在 24GB GPU + 126GiB CPU 内存机器上，2000 条训练的安全起点是 `val_max_samples=8`、`val_batch_size=1`、`dataloader_num_workers=0`、`val_before_train=False`。这只限制训练期健康检查，不改变完整 1900 条 train 数据，也不替代最终 OEA test 全量评测。
- 记忆压缩：工具原始 observation 先完整写入 `metrics/raw_tool_observations.jsonl`，再由 `online_tools.py` 的确定性压缩器送回模型。压缩器保留头部、尾部以及错误、artifact 路径、统计值和图层等关键行，默认上下文预算为 8192 字符（可用 `TERRABOX_ONLINE_TOOL_CONTEXT_MAX_CHARS` 调整）。`metrics/online_episode_traces.jsonl` 记录每次调用的原始/压缩字符数和保留行数。训练与评测必须使用同一预算；改变预算后旧 online 结果不可直接混合。
- 服务故障口径：SFT rollout 对整条任务级的瞬时网络/服务异常有限重试（默认最多 5 次、总预算 1200 秒）；online RL 保留工具循环里的错误观察，让策略按实际反馈继续决策，不伪造工具成功，也不在单个工具内部偷偷重放任务。TLS、OSM/Overpass、超时或服务不可用直接记为 unknown/中性，不当作策略错误。若下游缺文件能与先前未知服务失败的明确输出路径对应，也标为 inherited/中性；无关的缺失路径、错误参数和工具选择错误仍按可归因模型错误处理。原始工具观察和奖励分类都写入 metrics，便于审计。
- Artifact 输出目录：online 数据构建会把 `artifact_root` 解析成绝对路径并写入每个样本的 `tools_kwargs`。veRL 从自身仓库目录启动时仍应把正式实验产物留在 Terrabox 实验目录，避免相对路径被解析到 `/data1/yuhongjie2/verl`。
- Online 指标记录：`online_episode_traces.jsonl` 保存真实工具轨迹与 episode reward，`reward_traces.jsonl` 逐 episode 保存 reward 和分项，`artifact_credit_metrics.jsonl` 按训练更新步保存 SALC 局部比较组/有效 token 统计。online agent loop 已直接提供 episode reward，因此不会调用离线 `reward_fn.py`，reward trace 由 agent loop 写出。
- 解析诊断：默认 trace 只记录 token 数、工具事件和 reward。排查模型是否按 SFT JSON action 输出时，可在启动命令前设置 `TERRABOX_ONLINE_RL_TRACE_RESPONSES=1`，在 `online_episode_traces.jsonl` 写入最多 1200 字符的 assistant response 预览；结束诊断后移除该变量，避免长期保存回答文本。
- 空间产物谱系信用仍待真实 batch 验收：需同时传 `--online --artifact-credit`。执行器 artifact index 登记且位于 episode 目录内的非空输出文件记录内容 SHA-256（文件超过 256 MiB 时改用 episode 路径关联）及可读取元数据；下游参数显式引用此前文件时形成 consumer 边。`osm_gis.add_index_layer` 本地双波段模式核验 CRS、范围、尺寸、分辨率和仿射变换，`osm_gis.compute_index_change` 核验两个 GeoPackage 栅格层的网格一致性；不支持或缺失元数据保留 unknown。可归因 consumer 信号按 0.5 系数回传到 producer outcome，局部优势默认以 0.5 权重混入 episode GRPO advantage。工具成功/失败只有在同一公开状态出现不同可信 outcome 时才提供有效局部比较。代码已加入这些机制，仍需真实工具 rollout 证明 producer/consumer、contract 和非零 token 信号都通过 Ray driver 进入更新。
- 显存配置：pure online GRPO 关闭 actor KL/entropy 分支（`use_kl_loss=False`）。实验不使用 KL reward，因此不改变 reward；关闭它可避免 24GB 卡在 old-logprob 阶段为全词表 entropy 额外申请数 GB 显存。online 训练默认将 `actor_ppo_max_token_len_per_gpu`、`rollout_log_prob_max_token_len_per_gpu` 和 `ref_log_prob_max_token_len_per_gpu` 设为 8192；如果再次在 old-logprob 或 actor update 阶段 OOM，优先降低这些训练侧 token 上限，不要先降低任务 prompt、response 或工具 observation 的语义预算。
- CPU 内存稳定性：online runner 默认给 Ray `--ray-num-cpus 8` 个调度令牌。veRL 默认每张 GPU placement bundle 需要 3 个令牌，双卡 actor 加 TaskRunner 至少需要 7；这不是预留 CPU 内存。将 `--ray-object-store-memory-gib` 固定为 4 GiB，并把超出的可序列化对象落盘到实验目录 `ray_spill/`；禁止 actor 参数卸载到 CPU。每个 episode trace 写入后执行 Python GC 与 libc arena trim，降低长寿命 agent worker 保留大 observation 的风险。生成的启动脚本会在可用 CPU 内存不足 `--min-available-memory-gib`（默认 64 GiB）时等待，不会与其他训练/批处理作业竞争资源后再由 Ray 强制杀 worker；正式恢复训练建议保留 `--save-freq 50` 和 `--resume-mode resume_path`。
- 长序列配置：如果真实 rollout 序列超过训练侧 token 上限，veRL 会在 old-logprob 动态切 batch 前直接断言失败；此时应把训练侧 token 上限升到覆盖实际序列长度（当前 3B online 安全值 10240），并同步降低 `train_batch_size` 到 1 控制显存。不要用低于实际序列长度的 max-token 上限伪装“降并发”。
- 不要给 online veRL/vLLM 路径设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`；当前 colocated vLLM 会走 V1 memory pool，该配置会让 engine core 初始化失败。
- RemoteSAM：online runner 默认将 `/data1/yuhongjie2/RemoteSAM/pretrained_weights` 作为 `REMOTESAM_CHECKPOINT_HOST` 挂载，并关闭 EPOC，保证离线加载本地 BERT 权重；若路径不存在，应先中止实验而不是让服务错误进入 reward。

当前已生成的 pure online GRPO 数据/配置：

```text
tmp/experience_evo_rl/qwen25_3b_online_grpo_train2000_true_tools_20260905/
  verl_data/train.jsonl          # 1900 条
  verl_data/val.jsonl            # 100 条
  verl_data/train.parquet
  verl_data/val.parquet
  configs/terrabox_oea_tool_config.yaml      # 23 个 OEA 工具
  configs/terrabox_agent_loop_config.json
  metrics/online_episode_traces.jsonl        # 训练启动后追加
  run_grpo_command.sh                         # veRL online GRPO 命令
```

启动前必须确认至少一张训练卡和一条工具/感知 lane 可用。若 GPU0--2 被其它实验占用，只允许在 GPU3 做不含感知的工程检查；不能把这种检查写成完整 OEA online RL 结果。

## 历史离线链路

历史 Qwen2.5-3B 离线诊断使用 TRL + PEFT + bitsandbytes 的单卡 QLoRA GRPO，不走 veRL colocated vLLM/FSDP。它可以稳定完成 QLoRA forward/backward，但不执行真实工具，因此不再作为正式主线。

资源约束：训练固定 `CUDA_VISIBLE_DEVICES=3`，GPU0/1/2 保留给 Terrabox 工具和感知服务；训练不启动 vLLM、不执行 Terrabox 工具、不调用 LongCat/DeepSeek。

已完成的 20-step pilot 显示：

| Variant | Eval-50 parse | Eval-50 first-tool acc. | Eval-50 set F1 | 结论 |
|---|---:|---:|---:|---|
| 3B base schema | 32.0% | 24.0% | 0.163 | 未训练基线 |
| Pure GRPO 20-step | 38.0% | 30.0% | 0.191 | 有小幅正向 |
| ExperienceEvo prompt only | 14.0% | 8.0% | 0.064 | 长经验 prompt 明显伤格式 |
| ExperienceEvo GRPO no prompt | 42.0% | 28.0% | 0.184 | parse/reward 更稳，工具命中略弱于 pure |
| ExperienceEvo GRPO + prompt | 18.0% | 10.0% | 0.083 | 不适合直接放大 |

因此当前优先路线是 `ExperienceEvo reward-only / no-prompt`：prompt 不注入检索经验，reward policy 使用 top-1 ExperienceEvo 推荐工具。这样保留经验作为训练信号，同时避免长上下文扰乱 3B 小模型的 JSON 格式遵循。

```bash
PYTHONPATH=src /home/yuhongjie/miniconda3/envs/unsloth/bin/python -m terrabox.evolution.experience_evo_rl.runner prepare-data \
  --experiment qwen25_3b_expevo_reward_noprompt_grpo_qlora_s100_20260901 \
  --limit 500 \
  --top-k 0 \
  --prompt-top-k 0 \
  --reward-top-k 1

tmux new -d -s expevo_rl_qwen25_3b_reward_noprompt_s100_20260901 \
  "cd /data1/yuhongjie2/terrabox && \
   export CUDA_VISIBLE_DEVICES=3 && \
   export PYTHONPATH=src && \
   export TOKENIZERS_PARALLELISM=false && \
   export WANDB_DISABLED=true && \
   export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && \
   /home/yuhongjie/miniconda3/envs/unsloth/bin/python \
     -m terrabox.evolution.experience_evo_rl.train_qlora_grpo \
     --experiment qwen25_3b_expevo_reward_noprompt_grpo_qlora_s100_20260901 \
     --model-path /data1/yuhongjie2/Earth-Agent/llm/qwen/2.5_3B_Instruct \
     --max-steps 100 \
     --num-generations 2 \
     --per-device-train-batch-size 2 \
     --gradient-accumulation-steps 4 \
     --max-completion-length 192 \
     --learning-rate 1e-5 \
     --lora-rank 8 \
     --lora-alpha 16 \
     --logging-steps 1 \
     --save-steps 25 \
     2>&1 | tee tmp/experience_evo_rl/qwen25_3b_expevo_reward_noprompt_grpo_qlora_s100_20260901/train_tmux.log"
```

评测入口为离线 action 评测：

```bash
PYTHONPATH=src /home/yuhongjie/miniconda3/envs/unsloth/bin/python \
  -m terrabox.evolution.experience_evo_rl.eval_actions \
  --experiment qwen25_3b_eval50_20260901 \
  --limit 50 \
  --max-new-tokens 192 \
  --temperature 0
```

该评测只在 held-out test 上生成第一步 action，并在生成后才使用 gold 工具序列计算离线指标；gold 不进入 prompt/reward。

## veRL smoke 与显存配置

当前环境中 `flash_attn` 未安装，因此 runner 默认关闭 veRL 的
`actor_rollout_ref.model.use_remove_padding`。1.5B 是当前最稳的闭环模型。
3B/4B 可完成数据构建和 FSDP 初始化，但 24GB 3090 上的峰值取决于 colocated
vLLM 与 actor 权重同步方式，应先用单步 smoke 验证。

2026-12-07 的早期 3B artifact-credit online smoke 曾在 `update_weights → wake_up` 阶段因
vLLM CuMem allocator OOM 退出。该次使用 TP=1、`gpu_memory_utilization=0.40`、
`max_model_len=12288`。随后使用 TP=2、显存占比 0.20、10,240 上下文完成单步更新并
保存 `global_step_1`，本机仍实际启动 vLLM V1。runner 写出的 `VLLM_USE_V1=0` 在当前
安装版本没有切换 engine 版本，因此资源配置对比才是已验证的有效变化。原 OOM 发生于
vLLM V1 的权重唤醒映射阶段，显存占比、TP 和上下文长度的组合差异是直接的运行差异。
重试使用独立实验目录，保留原目录中的 step 1 checkpoint 与失败日志作诊断记录。

首次无 OOM smoke 还暴露了 SFT JSON action 解析问题：Qwen completion 末尾含
`<|im_end|>`，按普通文本解码会使整个 JSON 无法解析。parser 现跳过特殊 token。
该次测试完成了 GRPO 更新，但预览响应显示模型生成空 `actions` 或虚构的工具名及影像路径，
因此不能将该次更新视作有效工具学习。下一步先用有效 OEA 工具 action 样本确认工具调用、
输入错误分类及 artifact-credit 事件均落盘，再扩大训练。

该次任务的 `images` 字段为空，模型随后生成了数据集中不存在的影像路径。
数据目录虽含有大量影像文件，但任务级输入没有提供影像路径，因此不能将这些虚构路径
当作任务输入或训练证据。`Image not found` 和 `Raster file not found` 现在归类为
明确的工具输入契约错误；只有成功工具 observation 中出现的文件路径才会登记为输出产物。

注意：`top-k` 建议先设为 1，避免 ExperienceEvo 经验块过长导致 veRL prompt
过滤把训练集清空。正式 pure online GRPO baseline 应使用 `--prompt-top-k 0 --reward-top-k 0`，避免经验进入 prompt 或 reward。24GB 3090 上优先使用双卡 TP=2、`--rollout-gpu-memory-utilization 0.15`、`--rollout-max-model-len 8192`、`--train-batch-size 1` 和 `--rollout-n 2` 跑通单步闭环。prompt 与 response 长度之和必须不超过 vLLM 上下文上限；再依据真实 episode 长度提升上下文和训练侧 token 限制。

```bash
PYTHONPATH=src /home/yuhongjie/miniconda3/envs/unsloth/bin/python -m terrabox.evolution.experience_evo_rl.runner prepare-data \
  --experiment qwen25_15b_expevo_rl_smoke_b8_20260831 \
  --limit 100 \
  --top-k 1

PYTHONPATH=src /home/yuhongjie/miniconda3/envs/unsloth/bin/python -m terrabox.evolution.experience_evo_rl.runner reward-dry-run \
  --experiment qwen25_15b_expevo_rl_smoke_b8_20260831 \
  --limit 5

PYTHONPATH=src /home/yuhongjie/miniconda3/envs/unsloth/bin/python -m terrabox.evolution.experience_evo_rl.runner train-grpo \
  --experiment qwen25_15b_expevo_rl_smoke_b8_20260831 \
  --model-path /data1/yuhongjie2/Earth-Agent/llm/qwen/2.5_1.5B_Instruct \
  --n-gpus 4 \
  --cuda-visible-devices 0,1,2,3 \
  --max-steps 3 \
  --rollout-backend vllm \
  --train-batch-size 8 \
  --max-prompt-length 2048 \
  --max-response-length 128 \
  --rollout-n 1 \
  --rollout-gpu-memory-utilization 0.35 \
  --rollout-max-model-len 2048 \
  --rollout-max-num-batched-tokens 2048 \
  --rollout-max-num-seqs 1 \
  --lora-rank 8 \
  --lora-alpha 16
```

最后一步默认只写 `tmp/experience_evo_rl/<experiment>/run_grpo_command.sh`，不会自动启动。确认 GPU 空闲后再追加 `--launch` 或手动用 tmux 启动脚本。
