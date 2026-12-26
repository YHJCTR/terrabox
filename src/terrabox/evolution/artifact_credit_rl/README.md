# SALC：空间产物谱系与因果信用 RL

逐步流程、当前奖励公式、实现范围、相近论文与实验状态见[方法说明小白版](方法说明_小白版_20261208.md)。

当前正式实验设计、代码审计、奖励定义、主对照与消融见 `../Qwen2.5-3B_遥感产物谱系信用RL正式实验计划_20261208.md`。本目录目前是 veRL 接线原型，不能据此声称完整的空间产物谱系信用方法已实现。

本目录承载 online veRL GRPO 的 SALC 实验。SALC 的主问题来自 PiSSA 真实轨迹中四种混淆：输入来源/文件类型错配、公开状态不变时的重复失败、上游服务失败造成的级联缺层，以及工具链已经得到统计值却没有落到最终答案。DepGPO 已纳入必需近邻对照，因为它也沿执行依赖关系回溯信用。SALC 要检验的增量在于空间文件/图层契约、错误根因门控，以及这些信息在真实 GIS 产物链中的信用路由。GTPO/Turn-PPO 提供 turn 级过程信号，不能概括成只使用相邻回合，具体差异以复现的论文机制为准。

当前文档冻结的是修订后的研究定义，代码仍是原型。已有 root/producer/consumer、部分工具契约、重复失败识别和终止证据信号，完整 `inherited` 级联门控与真实 batch 的有效非局部 credit 仍需验收。

SALC 保留 GRPO 的组内相对优化，但增加三层结构。

1. **Typed artifact lineage** 登记 root input、producer、consumer、文件/图层类型和可读取空间元数据。
2. **Causal outcome gating** 将 observation 分为模型可控、成功、unknown、上游级联，只将可归因结果用于模型信用。
3. **Non-local credit routing** 沿已验证的产物边把 consumer 结果回传到 producer，并以低权重的 evidence-grounded termination 信号处理“只输出总结指令”的终止错误。

重复确定性失败抑制是辅助正则。空间 CRS、bounds、分辨率检查是契约的可验证子集，不单独作为主创新。

## 当前原型的信号与安全边界

- 状态键由 system/user 请求、已观察工具结果和此前可见调用/产物账本哈希生成，忽略 assistant 计划文本和随机 `tool_call_id`，并规范化 episode 随机目录。工具观察、参数或输出引用仍可能因不同的临时路径拆分语义相同的状态。事件从执行器 artifact index 读取文件，并排除调用参数已有的输入文件。不读取 task id、task type、expected tools、gold answer 或 gold metrics。
- 工具调用记录 assistant 生成 span、真实输出文件、内容哈希、可读取的栅格/矢量头元数据，以及 producer/consumer 关系。大于 256 MiB 的产物不计算内容哈希，使用本 episode 的规范化路径作为关联键。
- 对 `osm_gis.add_pois_layer` 先检查输入是否为可读 GeoPackage 且 `gpkg_contents` 中存在 `area_boundary`。如果调用使用公开的 `area`/`place_name` 简写，则记录为由 handler 创建边界的 bootstrap 合同。缺失路径、损坏 catalog 或无法读取的输入返回 unknown 或明确契约失败，不把上游产物失败伪装成模型错误。对 `osm_gis.add_index_layer` 的本地双波段模式检查 CRS、bounds、shape、resolution 和 affine transform 是否对齐。对 `osm_gis.compute_index_change` 检查 GeoPackage 两个栅格层的相同网格前提。STAC、无元数据文件或不可读取的层返回 unknown，不猜测。
- 若同一 rollout 中下游 consumer 有可归因的执行信号，该信号按 0.5 系数回传到对应 producer 的比较 outcome。只有局部比较组有效时，局部优势才按 `TERRABOX_ARTIFACT_CREDIT_WEIGHT` 与 episode GRPO 优势混合，默认权重为 0.5。
- 网络、Overpass/Nominatim、timeout、quota、CUDA/服务故障以及无法明确归因的观察为 unknown，不进入局部比较。
- 同一状态按 rollout sample 分组。同一条 rollout 重复访问该状态时，先聚合其有信号事件 outcome，再作为一个候选参与比较，避免一条轨迹重复计权。只有至少两个不同 rollout sample 且 outcome 存在差异时才计算组内标准化 outcome；无差异候选、单候选或未知候选都保留原 episode GRPO。
- 混合后的局部结果只作用于动作 span 内 `response_mask=1` 的 token，工具 observation token 与其他生成 token 保留原 advantage。

## 当前接线

使用既有 online 数据和配置，显式添加 `--artifact-credit`：

```bash
PYTHONPATH=src python -m terrabox.evolution.experience_evo_rl.runner train-grpo \
  --experiment <experiment> --model-path <model> --online --artifact-credit
```

命令生成器会使用本目录的 Hydra 入口。入口以 `ray.remote(num_cpus=1)` 包装自定义 `TaskRunner`，在 veRL 的 Ray driver actor 内 patch `ray_trainer.compute_advantage`，不改外部 veRL 源码。默认 `train-grpo --online` 仍走原始 pure GRPO 路径。

训练会在 `metrics/artifact_credit_metrics.jsonl` 记录局部优势有效组数/token 数、producer/consumer 数、空间契约 pass/fail/unknown 数和回传边数。若局部比较 outcome 没有差异，该步局部计数为零并保留 episode GRPO，不能据此声称该方法已提供有效局部监督。入口以 Ray remote actor 包装自定义 `TaskRunner`。

2026-12-07 的 10-step 运行中，每步 `artifact_credit_groups` 与 `artifact_credit_tokens` 均为 0，且没有记录到 consumer。12 月 8 日的对齐闭环曾记录 3 个 producer，但仍没有 consumer、有效比较组或局部 token。2026-12-12 已补上 `add_pois_layer` 的 GeoPackage/`area_boundary` 工具级 catalog 检查，并通过相关测试。

2026-12-13 在真实 31 步（62 条 `rollout_n=2`）轨迹审计基础上，进一步升级了无标签确定性验证与优势门控：
- **跨工具观察→参数一致性契约（`inspect_spatial_contract` + `extract_observed_facts`）**：从完整未截断观察提取 `bboxes`/`areas`/`numbers`/`has_image_output`，验证 `draw_bboxes`/`region_attribute_description` 的 bbox、`compute.solver` 的 `x1,y1,x2,y2`、`compute.calculator` 的 bbox 面积与 `area * gsd**2` 操作数以及退化自距离（`0.0`）、`compute.plot` 绘图数据数组是否真实来源于上游工具观察；
- **冗余只读调用识别（`is_redundant_readonly_call` / `redundant_tool_call_indices`）**：同一只读/计算/检测工具的重复成功调用给局部负信号 `-0.5` 并计入冗余惩罚；
- **终止证据升级（`assess_answer_grounding`）**：支持单位后缀数字与约等容差，对可视化/绘图终止工具区分 `verified_visual_artifact_terminal`（`+1.0`）与 `visual_artifact_with_ungrounded_input`（`-0.8`），对主计算工具遗漏数值结果的占位回复给 `computed_value_omitted_from_answer`（`-0.75`）；
- **组内噪声门控（`verl_adapter.py`）**：`TERRABOX_GRPO_MIN_REWARD_SPREAD`（默认 `0.05`）屏蔽仅由微小长度抖动导致的伪方差放大，并在 `artifact_credit_metrics.jsonl` 记录 `gated_noise_groups`、`episode_reward_spread_max` 与 `nonzero_advantage_tokens`；
- **采样与更新配置**：`runner.py` 新增 `--rollout-temperature` 与 `--clip-ratio-high`（正式在线 RL 推荐 `rollout_n=4`、`clip_ratio_high=0.28`）。执行门槛、完整方案和论文图表清单以正式计划为准。
- **多信用模式对照、正交底座与去连坐开关（2026-12-17 / 12-26 新增）**：
  - `verl_adapter.py` 支持通过 `TERRABOX_CREDIT_MODE` 切换 5 种同环境信用算子：`salc`（默认，空间契约+因果根因门控+产物谱系回传）、`grpo`（轨迹级基线）、`gtpo`（adapted，时间回合折扣回报 `TERRABOX_GTPO_GAMMA=0.9` + 回合内相对优势，无产物依赖图）、`gigpo`（adapted，相同 `state_key` 锚点状态分组 + 原始执行信号折扣回报 `TERRABOX_GIGPO_GAMMA=0.9`，无产物依赖图/无空间契约）、`depgpo`（adapted，通用文件读写依赖回传，关闭空间契约与因果根因门控）。
  - `verl_adapter.py` 支持通过 `TERRABOX_ADV_BASE` 切换全局轨迹优势底座：`grpo`（默认，组内均值-标准差归一化）或 `dr_grpo`（Dr.GRPO 无偏去标准差除法底座 $R_i - \mu$，用于验证 SALC 与全局优势底座的正交即插即用泛化）。
  - `rewards.py` 支持 `TERRABOX_DECOUPLED_CONTRACT_PENALTY=1`（默认 `0` 保持兼容）：取消空间契约失败时的三重连坐惩罚，将 episode 级契约扣分收敛为 `-0.20` 且不剥夺工具成功计数，由 SALC 局部信用精准归因到出错步。
