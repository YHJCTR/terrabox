# Qwen2.5-3B RL 研究与实验仓库治理总计划

更新时间：2026-12-10

> 本文是 Qwen2.5-3B SFT、Swift RL、ExperienceEvo 和产物来源感知信用分配工作的跨阶段执行计划，也记录与这些实验直接相关的数据和代码治理任务。各算法的实现细节继续以对应 README/计划为准；本文负责排序、依赖、验收和当前状态。

## 1. 研究目标与证据边界

主线是在同一个 Terrabox/OEA 真实工具环境中，逐步回答四个问题：

1. 当前 harness 格式 SFT 与真实工具 replay SFT，分别能否让 Qwen2.5-3B 学会稳定调用工具？
2. 在同一数据、rollout budget、reward 和测试集上，GRPO、RLOO、REINFORCE++ 等 Swift 机制是否有可靠差异？
3. ExperienceEvo 的经验提示或 reward prior 能否提高任务完成率、降低工具错误，并能否与参数更新方法公平结合？
4. 产物来源感知的 action-level credit assignment 是否能比序列级 GRPO 更准确地把收益分配给正确的工具动作？

当前不得把“运行时加入 ExperienceEvo 经验”描述为已完成的新 RL 算法。空间产物谱系信用（SALC）已有 veRL 接线原型，但有效局部信用进入训练更新及完整方法效果仍待验收；论文或简历中的方法主张必须对应可复现实现、独立对照和消融结果。

## 2. 当前状态快照

状态会随实验推进而变化；正式汇报前应重新读取对应 manifest、`metrics_summary.json`、watcher 状态和 checkpoint 路径。

### 2.1 数据与 SFT

| 项目 | 当前证据 | 状态与后续 |
|---|---|---|
| Current-harness SFT 数据 | `data/oea_current_harness_sft/`；14,538 train / 1,162 eval | 已用于 Swift SFT；数据只代表原 harness 监督，不是当前工具的真实执行 observation |
| Current-harness SFT 训练 | `tmp/agent_rl_runs/sft/qwen25_3b_current_harness_sft_swift_coldstart_20260916/`；checkpoint-1817 已保存并 merge | 训练完成；OEA standard eval 已完成，工具调用能力较弱，不能当作成功冷启动结论 |
| Current-harness SFT OEA eval | `tmp/agent_rl_runs/sft/qwen25_3b_sft_coldstart_ckpt1817_oea_standard_eval_tok24576_20260917/` | 1162 条；success 24.61%、Set-F1 0.1688、tools/task 0.79。后续保留为负结果和数据流程参照 |
| Real-replayed SFT 准备 | `tmp/agent_rl_runs/sft/qwen25_3b_real_replayed_sft_20260929/`；静态审计曾记录 2,000 个来源样本、9,915 个 gold tool calls、23 个工具，schema 和序列静态问题为 0 | 当前重点数据线；真实 teacher-forced replay 完成后才可定可用样本数 |
| Real gold replay | 输出 `tmp/agent_rl_runs/sft/qwen25_3b_real_replayed_sft_20260929/gold_replay/results/` | 2026-10-04 已完成 offline scope 全部 1,310 条（GPU 1,306 + nogpu 4），全部 completed；剩余 690/2,000 条属于 online scope，未纳入本次 SFT 数据 |
| Real-replayed SFT 数据 | `tmp/agent_rl_runs/sft/qwen25_3b_real_replayed_sft_20261004/replayed_sft_offline_full_20261004/` | 1,179 train / 131 val；结构、assistant 字段和 split 去重通过；Qwen tokenizer 下长度中位数约 6.1k，100% 超过旧配置 max_length=4096，正式训练前必须解决长度截断问题 |
| Real-replayed SFT 全量 OEA rollout | `tmp/agent_rl_runs/sft/qwen25_3b_replayed_sft_oea_full_safe_unsloth_20261005/` | 2026-10-07 完成 1,162/1,162；`sft-json`、24576 context、4096 completion、15 turns；runner success 37.95%、Set-F1 0.282、MultiSet-F1 0.215、AnyOrder 11.96%；local answer accuracy 15.37%、含生成类任务口径 35.21%（judge 1,020 条、生成类 142 条、0 error）。309 条（26.6%）撞 max-turn，594 条有同工具连续调用≥4；OOM/context/infra 桶均为 0。失败审计发现 228 条调用了不存在的图片路径，其中 220 条测试任务没有图片输入；另有 6 条调用了无效工具名。local judge 仅作诊断，不能直接与历史 LongCat 主表比较。该结果说明 rollout 稳定、模型工具行为仍弱，不能据此声称 SFT 有效或直接开始 artifact-credit 主实验。状态文件已按 1,162 个 manifest task id 补齐完成审计字段。

### 2.1.1 Catalog-fixed real-replayed SFT 正式基线（2026-10-08）

- 输出：`tmp/agent_rl_runs/sft/qwen25_3b_replayed_sft_oea_full_catalog_fixed_20261008/`。
- 1,162/1,162 完成；完整 23 工具 catalog、`sft-json`、context 24576、completion 4096、15 turns、GPU/nogpu 各 1 worker。
- success 37.52%；Set-F1 0.2851；MultiSet-F1 0.2180；AnyOrder 13.08%；Exact 10.84%；854 completed、308 failed。
- OOM、context overflow、infra error 均为 0；604 条连续重复工具调用、26.33% 达 max-turn、工具错误 47.93%。在上下文和工具契约正确的前提下，重复调用按模型自主行为计入正常 rollout 统计，不归因于 runner 故障。
- 该目录是当前 real-replayed SFT 的正式基线；local judge 仅作诊断，跨方法比较统一使用 DeepSeek judge。

### 2.1.2 答案 judge 统一口径（2026-10-10）

- 统一使用 `scripts/judge_answers.py --provider deepseek`，模型为配置中的 `deepseek-v4-flash`；agent rollout 使用 LongCat 或本地模型不影响答案 judge 的统一性。
- 所有后续 Base、SFT、GRPO、RLOO、REINFORCE++、ExperienceEvo 及 artifact-credit RL 结果，均使用同一 DeepSeek judge prompt、任务文件、普通答案与生成类答案口径、缓存和续跑规则。
- 每个实验单独保存 `answer_acc_deepseek.jsonl`、`answer_acc_deepseek.json` 和 `judge_cache/deepseek/`；记录 provider、model、task-file、judge prompt 版本和运行时间。
- 不再把 local judge 或历史 LongCat judge 数值直接并入新的跨方法主表；它们仅作为历史诊断口径保留。

#### 已完成的统一 DeepSeek judge（2026-10-11）

| 实验 | DeepSeek answer_acc | answer_acc_w_gen | 送 judge / 生成类 / error | 结果目录 |
|---|---:|---:|---:|---|
| Real-replayed SFT catalog-fixed | 13.16% | 38.73% | 743 / 142 / 0 | `tmp/agent_rl_runs/sft/qwen25_3b_replayed_sft_oea_full_catalog_fixed_20261008/` |
| Swift GRPO ckpt-1900 | 10.48% | 38.73% | 996 / 142 / 0 | `tmp/agent_rl_runs/rl_grpo/qwen25_3b_swift_grpo_ckpt1900_oea_standard_eval_tok24576_stable3_20260914/` |
| Swift GRPO + ExperienceEvo v4-clean | 7.90% | 21.83% | 1,003 / 142 / 0 | `tmp/agent_rl_runs/rl_grpo/qwen25_3b_swift_grpo_ckpt1900_experience_evo_v4clean_eval_tok24576_20260915/` |
| Swift RLOO ckpt-1900 | 10.14% | 33.10% | 997 / 142 / 0 | `tmp/agent_rl_runs/rl_grpo/qwen25_3b_swift_rloo_ckpt1900_oea_standard_eval_tok24576_20260923/` |
| Swift REINFORCE++ ckpt-1900 | 9.35% | 38.73% | 1,001 / 142 / 0 | `tmp/agent_rl_runs/rl_grpo/qwen25_3b_swift_reinforcepp_ckpt1900_oea_standard_eval_tok24576_20260928/` |
| Base + ExperienceEvo v4-clean | 8.68% | 24.65% | 998 / 142 / 0 | `tmp/agent_rl_runs/base_expevo/qwen25_3b_base_experience_evo_v4clean_eval_tok24576_after_sft_20260917/` |

以上均为 1,162 个任务、1,020 条普通答案判分、142 条生成类规则判分，judge error 为 0，模型为 `deepseek-v4-flash`。Base + ExperienceEvo 目录名带 `after_sft`，其模型身份仍须以 manifest/checkpoint 审计为准；本表先作为统一 judge 结果快照，不单独据此作 Base 因果结论。各方法 rollout manifest 的可比性仍按第 7 节审计后再做强比较。

### 2.2 已有 RL / ExperienceEvo 结果

以下是各自 `metrics_summary.json` 中的 1162 条 OEA test 结果快照。success 和 Set-F1 的计分口径仍须结合 manifest 统一审计；结果目录不能仅凭指标接近就视作完全公平对照。

| 方法 / checkpoint | success | Set-F1 | 有工具错误任务 | 当前解释 |
|---|---:|---:|---:|---|
| Pure GRPO ckpt-1900 | 70.65% | 0.5102 | 49.74% | 相较已知 Base 快照没有明显增益 |
| Swift GRPO-RLOO ckpt-1900 | 72.72% | 0.5191 | 48.19% | 训练与全量 OEA rollout 已完成 |
| Swift GRPO-REINFORCE++ ckpt-1900 | 72.03% | 0.5197 | 48.11% | 已完成；比较时需报告 KL/reward 与 rollout 配置 |
| Pure GRPO + ExperienceEvo v4-clean | 73.75% | 0.5137 | 34.17% | success 和工具错误任务较好；这属于运行时经验增强评测，不是新的 RL trainer |
| Base + ExperienceEvo v4-clean（独立评测目录） | 74.44% | 0.5156 | 37.69% | 命名含 `after_sft`，须先查 model path 和 eval manifest，不能直接作为 Base 纯模型结果 |

Pure GRPO、RLOO、REINFORCE++ 的路径：

- `tmp/agent_rl_runs/rl_grpo/qwen25_3b_swift_grpo_ckpt1900_oea_standard_eval_tok24576_stable3_20260914/`
- `tmp/agent_rl_runs/rl_grpo/qwen25_3b_swift_rloo_ckpt1900_oea_standard_eval_tok24576_20260923/`
- `tmp/agent_rl_runs/rl_grpo/qwen25_3b_swift_reinforcepp_ckpt1900_oea_standard_eval_tok24576_20260928/`
- ExperienceEvo eval：`tmp/agent_rl_runs/rl_grpo/qwen25_3b_swift_grpo_ckpt1900_experience_evo_v4clean_eval_tok24576_20260915/`

当前尚未确认所有实验都完成答案 judge；工具选择指标不能替代自然语言答案正确性。主表前应生成同 provider、同 prompt、同 judge cache policy 的 answer accuracy，并报告 infrastructure/system-limited 桶。

### 2.3 2026-12-07 实验优先级与论文工作量判断

目前三项创新都在 OEA 上验证，**单一主数据集本身不等于工作量不足**。真正的风险是三个方法只给出同一套总体分数，缺少机制消融、遥感特有失效分析和外部迁移证据。实验应围绕不同研究问题展开，分开报告各 benchmark 的指标，不拼成一个总分。

近期执行顺序调整如下。

| 优先级 | 实验线 | 最小可交付结果 | 作用与停止条件 |
|---|---|---|---|
| P0 | 产物来源感知 action-level RL | **先修复并验证训练侧指标链路**：逐批确认在线轨迹 action events 到达 veRL driver、局部组构造成功、token span 对齐、局部优势与原 GRPO 优势有差异；再用 1–5 update smoke、50–100 update pilot，最后跑固定预算正式训练和 OEA 配对评测 | 2026-12-07 state-fixed 续训从 step 3 跑到 step 6，真实工具 rollout、非零 actor 梯度和 checkpoint 均正常，验证分数 0.78235；但 `artifact_credit_metrics.jsonl` 未生成。另一次 smoke 在 Ray 启动前因自定义 `TaskRunner` 未封装为 remote actor 而失败。当前入口已加入 `ray.remote(num_cpus=1)` 包装和回归测试，尚待重新执行 actor smoke。数据样本已核实使用 SFT 配套完整 system prompt，SHA-256 为 `e843c8d43f58a98eabcac0e5da1d124e9c764494d5d130de252d63d82e8eef31`，parquet 中 system 消息与 prompt 文件逐字符一致。需确认非零局部组/token 覆盖及有效对照差异后再扩大训练 |
| P1 | RL 机制消融 | Pure GRPO、仅工具执行局部信用、产物来源约束信用、打乱来源关系；固定模型、rollout 数、训练 token/step 预算和 test task。优先完成可区分“来源关系是否贡献收益”的三组比较 | 证明改进来自遥感工具链中跨文件、图层、对象、时间和单位的证据绑定，而非奖励总量或额外采样。若完整四组成本过高，先保留 Pure GRPO、完整方法和打乱来源三组 |
| P1 | 遥感痛点分层分析 | 在 OEA test 上按任务可见属性或人工审计标签分析多源文件选择、时空/图层绑定、面积/单位换算、长工具链、工具失败恢复和无影像任务；标签只用于评测，不进入训练、经验检索或 reward | 正面回应“只在遥感数据集上用、方法未针对遥感痛点”的中期意见。报告样本数与标注规则，少量人工审计即可，不需要额外训练数据集 |
| P2 | ExperienceEvo 跨模型验证 | 固定同一 ExperienceEvo store 和 OEA 子集，选第二种可实际访问的 backbone，与 Qwen2.5-3B 做无经验/经验增强成对评测；优先 100–300 个任务 smoke/paired set，再按效果扩大 | 检查经验收益是否依赖当前模型。第二模型需记录权重、协议、上下文、API/推理配置；若只用外部 API，结论写为跨模型推理迁移，不写为跨模型 RL |
| P2 | Earth-Bench 外部 API 泛化 | 冻结 ESA EVE 的 upstream revision 与依赖，先用 OpenAI-compatible **LLM API** 跑官方 `spectrum` 5-task smoke（AP、IF 分开），同时按需下载所需影像；工具由 EVE/MCP 所配置的执行环境本地或独立部署运行。连通与协议核验后扩到 spectrum 100 题，再考虑 products/RGB | API 示例只证明外部模型服务接入，不代表 Earth-Bench 地理工具托管在远程 API。记录工具服务/数据来源、模型快照、成本、失败重试和官方 port 差异；EVE port 与原版分开标注，Earth-Bench 指标单列，不与 OEA tool-F1 合并。全量数据下载上限约 16.6 GB，先做小样本验证 |
| P3 | PromptEvo / ExperienceEvo 稳健性扩展 | 补 PromptEvo 的多个随机种子或任务子集稳定性；ExperienceEvo 做检索关闭、错误经验干扰和不同 backbone 的成对对照 | 优先复用已完成的 OEA 数据与模型，不再为表格数量重复跑整套全量评测 |
| 可选 | UnivEARTH 或 GeoMMBench | 仅在 P0/P1 稳定后选择一个：UnivEARTH 测 Earth Engine 代码/API 执行，GeoMMBench 测跨传感器视觉问答 | 两者与工具调用闭环或 OEA 的指标不同，作为外部补充分析；不作为 RL 主结论的前置条件 |

Earth-Bench 当前归一化数据已在仓库中，统计为 train 808、test 202 行；这只是 Terrabox 数据准备产物，不代表已完成 Earth-Bench 官方协议评测。官方 Earth-Agent 将 benchmark 分成 RGB、光谱和地球产品任务，并分别提供工具调用及端到端评测；ESA EVE 支持经 API 配置模型、MCP 工具和按需下载任务数据，已有五题光谱配置。接入前应按 EVE 的 benchmark change log 核对与原始 Earth-Agent 的任务、工具和指标差异。([Earth-Agent benchmark](https://opendatalab.github.io/Earth-Agent/), [Earth-Agent implementation](https://github.com/opendatalab/Earth-Agent), [ESA EVE evaluation harness](https://github.com/eve-esa/agents-evals))

UnivEARTH 评估基于 NASA Earth Observatory 问题生成并执行 Google Earth Engine 代码，适合验证外部地理 API 的执行能力；GeoMMBench 是覆盖六类传感器模态的多选题基准，适合做跨模态问答补充。两者都不能直接替代工具轨迹评测。([UnivEARTH / Towards LLM Agents for Earth Observation](https://aclanthology.org/2026.findings-acl.124/), [GeoMMBench](https://geo-mm-agi.github.io/))

**工作量建议以“一个完整主基准 + 一个外部 benchmark + 可复现机制消融 + 遥感痛点分层结果”为目标，不追求堆多个数据集。** 三个创新点共用 OEA 不会自动导致论文单薄，风险来自仅有总体分数、缺少方法机制对照和遥感痛点证据。执行顺序为：先让 artifact-credit credit 信号真实进入 RL 更新并完成 GRPO 对照，再完成来源关系消融和 OEA 痛点分层，随后补 ExperienceEvo 第二 backbone 成对迁移，最后跑 Earth-Bench spectrum 外部 API 实验。外部 benchmark 的任务、工具、指标与 OEA 不同，分表报告，不拼接总分。

### 2.3.1 ExperienceEvo：跨模型与机制补实验（P1）

答辩要求补第二模型有明确研究价值：LongCat 单模型结果只能支持该 backbone 上的经验增强，不能验证经验是否具有跨模型可复用性。第二模型不要求重做所有历史 baseline，先完成以下可归因的最小矩阵。已有 Qwen RL+经验结果属于另一训练/协议线，不能替代此处匹配对照。

| 编号 | 比较与控制 | 数据与指标 | 优先级与验收 |
|---|---|---|---|
| E1 | 固定 LongCat train rollout 构建的严格无标签经验库；第二模型 Base vs 同一模型+ExperienceEvo。第二模型候选为已有 DeepSeek 接口，具体 model ID、版本和 thinking 状态待运行前健康检查冻结 | 在任何结果产生前冻结 OEA test 200–300 条配对任务；固定工具目录、轮次、输出预算、缓存和 judge。报告答案正确率/生成任务口径、工具 F1、工具错误、完成率、调用数、token 与费用；与 LongCat 同一子集并列表 | P1 必补。先做兼容性 smoke，再做固定子集；不能依据子集提升决定是否隐藏负结果。是否扩至 1162 条按资源预先决定，不按收益挑样本 |
| E2 | 第二模型 Base、普通轨迹/经验检索、完整 ExperienceEvo；相同经验来源和近似注入 token 预算 | 同一配对子集；报告产物绑定错误、重复调用和答案正确率 | P1。区分收益来自额外上下文还是产物转移经验；现有可比 baseline 优先复用 |
| E3 | 完整方法 vs 关闭逐步检索、关闭 Quse、关闭 verifier；一次仅关一个机制 | 先审计 LongCat 现有消融；缺项才补。固定 store 和任务，记录有效检索率、提示长度、错误恢复率 | P1。主消融放在已有强证据模型上，第二模型只补完整/无经验与一个关键消融即可 |
| E4 | 第二模型自己 train rollout 建库 vs LongCat 建库后直接迁移 | train-only、同来源任务和建库预算；测试集不建库不更新 | P2。区分跨模型迁移与模型专属经验学习，时间不足可不做 |

统计按任务配对报告差值和 95% bootstrap CI；二值答案可补 McNemar，不能把不同任务子集或不同 judge 的分数直接相减。任务语义/影像来源相近的样本按来源组抽样，避免把变体当独立重复。经验库、模型、prompt 和工具协议均保存哈希；工具基础设施失败与模型错误分桶，报告所有任务口径和失败数量。

### 2.3.2 PromptEvo：已做对照核查与补实验（P1）

2026-12-07 只读核查确认：**已存在 GEPA、SCOPE、AHO、EvoTool 的 API-Bank 实验结果**，不能再写成“从未做过第三方方法对比”。以下来自实际 `summary.json`，是单划分 adapted 场景快照，正式引用前仍需审计上游版本、预算、split 和候选选择日志。

| 方法 | API-Bank next-call：79 条，正确数 | API-Bank tool-search v2：26 条，正确数 |
|---|---:|---:|
| Base | 64 | 14 |
| GEPA | 64 | 15 |
| SCOPE | 64 | 12 |
| AHO | 64 | 12 |
| EvoTool | 57 | 13 |
| PromptEvo | 64 | 14 |

证据目录分别为 `tmp/promptevo_api_bank_experiments/api_bank_external_longcat_grouped_20260919/` 和 `tmp/promptevo_api_bank_experiments/api_bank_toolsearch_external_longcat_grouped_20260919_v2/`。79 条实验中 Base、GEPA、AHO 和 PromptEvo 的最终 prompt SHA-256 相同，说明实际测试 prompt 相同；是否保留 Base、gate 拒绝或其他原因须查优化日志，不能把分数相等当作独立改写效果。26 条实验中各方法 prompt 哈希不同，GEPA 仅多答对一题，不能据此作稳定优劣结论。含 train/dev 的 full-set 汇总不替代 held-out test。

| 编号 | 补充工作 | 设计与验收 |
|---|---|---|
| P1 | 既有对比审计与论文入表 | 逐方法核实官方源码 commit、official/adapted 边界、相同 actor、反馈权限、train/dev/test 对话分组、优化 metric calls/token/费用和最终 prompt 选择。保留负结果，说明哪些方法最终保留 Base；不为重复已有表重新跑 |
| P2 | 遥感 OEA 方法对照 | 最小组为 Base、官方源码适配 GEPA、完整 PromptEvo；预算允许加 free rewrite/SCOPE。使用同一 train/dev/test、工具协议、反馈权限和优化预算；若 PromptEvo 不用标签反馈，GEPA 使用官方监督反馈则明确单列该差异。test 冻结，仅 dev 选 prompt。报告答案、工具错误、重复调用、未完成、成本及遥感绑定错误 |
| P3 | 机制消融 | 完整方法 vs 无 protected gate vs 自由文本更新；尽可能复用同一候选提案以隔离 gate 的贡献。接受/拒绝由 dev 决定，同时记录收益、回归、拒绝原因和候选数，不根据 test 反选候选 |
| P4 | 稳定性与成本 | 优先在 API-Bank 或 OEA dev 上补 3 个独立优化种子/来源分组划分，记录优化成本和各次冻结 prompt 的 test 表现；若预算不足，仅做固定 prompt 的配对 CI，明确这不等价于优化过程多种子稳定性 |

PromptEvo 的近期重点是“整理已做第三方对照 + 补遥感同协议对照 + gate/结构化更新消融”；ExperienceEvo 的近期重点是“第二模型迁移 + 关键机制对照”。两者均为论文必要证据，不再统一降为 P3 可选项。全局先后顺序：RL 信用链路验收（P0），上述两项 P1 与 RL 主对照按资源分批安排，再做 Earth-Bench 和可选稳健性扩展。本轮只规划和文档更新，不启动任何实验。

### 2.3.3 2026-12-07 本轮 RL 运行结论与解锁条件

- 实验：`tmp/experience_evo_rl/qwen25_3b_pure_artifact_credit_statefixed_smoke_20261207/`，real-replayed SFT checkpoint-148，pure prompt/reward（`top_k=0`），双卡 TP=2，rollout n=4，从 step 3 恢复至 step 6。
- 结果：训练 6/6 step 完成，保存 `model/global_step_6/`；在线真实工具轨迹写入 `metrics/online_episode_traces.jsonl`；最终单样本 validation reward 0.78235；actor 梯度非零；无 OOM，GPU 2/3 已释放。
- 缺口：预期的 `metrics/artifact_credit_metrics.jsonl` 不存在；虽在线轨迹含 action events，当前证据不能确认局部优势改写了 GRPO token advantage。原因已定位为 patch 只在启动进程，未进入独立 Ray `TaskRunner` actor。
- 下一步：自定义 TaskRunner 在 actor 的 `run()` 中安装 adapter，并由 `ray.remote(num_cpus=1)` 包装，需重新进行 Ray actor smoke，确认 metadata 字段、response token span 和每 update 指标文件完整闭环。状态键已排除随机 tool-call ID并规范化 episode 随机目录，仍需检查工具观察中的其它临时路径是否造成同状态候选拆组。训练 prompt 固定为 SFT checkpoint 配套文件，当前 smoke 的 SHA-256 为 `e843c8d43f58a98eabcac0e5da1d124e9c764494d5d130de252d63d82e8eef31`。链路验证前不启动长跑，也不把已有分数写成方法效果。
- 训练可恢复 checkpoint 仅保留策略 sharded checkpoint；不要使用它与无训练的纯 GRPO 直接作效果结论，正式比较须固定同一初始化和 rollout/test 预算。

## 3. 执行总顺序与验收门

### 阶段 A：收尾并审计 gold replay（已完成）

**动作**

1. 监控既有 tmux、进程、日志与 result 文件数；以 result JSON 为任务粒度证据，日志进度行为批量汇总。
2. 原 GPU lane 的 1,306 条已完成；随后按 CLI 默认 resume 语义补跑 offline nogpu lane，新增 4 条。注意 runner 没有 `--resume` 参数，默认续跑，`--no-resume` 才会关闭续跑。
3. replay 完成后统计 completed/failed/OOM/system limitation、工具错误、精确工具序列匹配、每任务 observation 数、重试与遗漏结果。对可用轨迹做抽样人工核查，但不要打印或复制大段 gold 内容。

**验收**：offline scope 1,310 条均有 completed 结果且无工具错误 observation；online scope 的 690 条未跑，本次 SFT 明确排除。整理派生报告时注意它按结果目录重建全量指标，但 `expected_total_tasks` 取当前调用筛选数，不能据此判断历史批次总量。

**输出**：保留原始 replay；后续 SFT 数据另写新目录，生成含输入路径、数据哈希、split seed、usable/rejected 数量和原因的 manifest。

### 阶段 B：建立可复现的 real-replayed SFT 版本（数据已生成，长度审计未通过）

1. 用 `terrabox.evolution.sft.runner prepare-replayed-data` 生成新的、唯一的输出目录。当前代码默认拒绝覆盖已有文件；除非明确要重建同一版本，否则不要使用 `--overwrite`。
2. 审核输出仅含 `messages`，训练侧不含 `ground_truth`、`expected_tools`、gold tool calls 或任务标签；gold answer 只可按当前 adapter 设计作为 final-answer supervision，不能进入 rollout prompt/test 输入。
3. 已核验 train/validation 内容无交集、JSON schema 无额外 gold 字段、系统 prompt 哈希与旧版本一致；采用 Qwen2.5-3B tokenizer 统计 train 中位长度 6,136 / val 6,164，p95 分别 7,134 / 7,035，最大分别 9,478 / 9,463，全部超过旧 `max_length=4096`。下一步必须做 Swift tokenizer/template 与 assistant loss mask 的实际预处理审计，并在 8k/10k 长度策略间评估显存和截断位置；不得直接沿用 4096 训练。
4. 对数据文件生成 SHA-256 和行数记录，冻结版本后再训练；改任何过滤或 observation 规则都创建新数据版本。

**验收**：预检无 schema/tokenization 错误；Swift 实际模板下的长度截断和 assistant loss mask audit 通过；超长样本的保留/过滤策略有记录；manifest 能从原始 source、scope 和 replay 目录追溯到最终行数；测试集与训练来源隔离。

### 阶段 C：训练并评估 real-replayed SFT

1. 以已记录的 Qwen2.5-3B base checkpoint、Swift 训练配置和固定 1 epoch 作为首个正式版本；先 preflight，再启动训练。禁止与 gold replay 或其他感知任务争用相同 GPU lane。
2. 保存 checkpoint、训练配置、tokenizer、数据哈希、训练日志、合并模型 manifest；确认完整性后释放本次启动的训练服务/进程。
3. 用 `data/oea_full_sft/openearth_test_tasks.json` 的 1162 条 prompt-only test 做 OEA `standard` 真实工具 rollout。模型、prompt、工具目录、max iterations、上下文长度、GPU lane、timeout、缓存策略和 judge 设置应与主对照固定。首轮 rollout 已完成，详见状态表；当前应先定位重复工具/不终止问题并完成 answer judge，再决定是否修改协议后补一组隔离 smoke。
4. 复用标准 rollout 的 gpu/nogpu 分 lane 策略；检查 watcher、结果数量、遗漏/失败桶、answer judge 和完整资源清理。

**验收**：SFT 至少与 Base、Pure GRPO 处于同一有效 eval manifest；报告 success、Set/Multiset F1、exact/ordered、tool error、tools/task、answer accuracy、system-limited 和成本/时延。若 real-replayed SFT 没有改善，不以训练 loss 或 token accuracy 宣称成功。2026-10-07 修复前，公共 `rollout_report` 未能从 `sft-json` 的顶层规范化 `tool_calls` 还原序列，曾输出虚假的全零工具指标；修复后重新生成的 `metrics_summary.json/md` 才是本次 SFT 工具匹配结果权威报告。

### 阶段 C0：冻结 Qwen2.5-3B rollout 合同（2026-10-05 起执行）

旧 Base/RL 结果使用 vLLM Hermes 原生 `tool_calls`；real-replayed SFT 的训练目标则是
OpenEarthAgent 风格的 assistant JSON `actions` + `OBSERVATION` 用户消息。两者不能共用
parser 或 system prompt。统一入口 `scripts/run_trajectory_experiment.py` 已加入显式
`--tool-protocol native|sft-json`、训练 system prompt 校验、每次请求的 completion 上限和
`rollout_manifest.json`。固定约定为：

1. Base、GRPO、RLOO、REINFORCE++ 及其它原生 tool-call checkpoint 使用 `native`；Swift
   文本 ReAct SFT（包括 real-replayed SFT）使用 `sft-json`，并传同一数据版本产生的
   `system_prompt.txt`。
2. 本地 Qwen2.5-3B rollout 使用 `AGENT_LLM_MAX_MODEL_LEN=24576`、每次请求最多
   `TERRABOX_AGENT_LLM_MAX_TOKENS=4096`、`max_iterations=15`。输入历史不主动截断；如果
   vLLM 仍报告 context overflow，对应结果必须保留为 `status=context_overflow`、
   `has_context_overflow=true` 的基础设施失败，并跳过瞬时错误重试，不能把不完整上下文计作完成。
   runner 会把任务 `images` 与 `data_files` 合并到当前任务输入解析范围，修复模型复述训练集绝对
   图片路径时的 basename 解析；无当前任务输入的幻觉路径仍按工具错误统计。
   工具服务容器启动失败或中途退出时，结果记录为 `status=infra_error`、
   `has_infra_error=true`，按有限瞬时重试处理；后续 calculator/solver 不能覆盖这类基础设施失败。
3. 感知任务使用单独 GPU lane、`workers=1`、服务锁和 `TERRABOX_TOOL_SERVICE_SCOPE=call`；
   agent LLM 与 VLM/感知服务不得共卡。先跑 3–10 条 smoke，核对 `tool_calls`、每次 token
   使用、finish/context 错误和 manifest，再以同一目录 `--resume` 做全量。
4. 结果目录必须包含模型路径、协议、system prompt 哈希、context、completion budget、
   工具目录、端口/GPU 和 provider；主表只比较 contract 一致的结果。

详细命令与排障见 `src/terrabox/evolution/sft/README.md` 的“Qwen2.5-3B rollout 固定合同”。

### 阶段 D：核实并冻结 Swift RL 公平对照表

1. 审核 GRPO、RLOO、REINFORCE++ 的 canonical train manifest、训练 step、采样数量、reward、KL、generation budget、base model、merge checkpoint 和 OEA eval manifest。
2. 确认三者是否同一 train subset、相同 rollout 数量和 token budget；如有差异，在结果表标成不同预算/诊断对照，不重跑已经完成的训练来追求形式整齐。
3. 读取 Pure GRPO 其他稳定性评测，报告均值/方差或 task-level paired bootstrap；处理 eval manifest 的 worker 数差异和 system-limited 样本，确定主分析口径。
4. 核实 Base+ExperienceEvo 目录的模型身份；分别保留 Base-only、ExperienceEvo-only、RL-only、ExperienceEvo+RL 的清晰命名。
5. 完成所有待处理的答案 judge，并锁定统一缓存与判分配置。

**决策门**：如果已有方法训练配置或评测条件无法公平对照，先补 manifest/统计与小规模审计。只有问题会实质影响主结论时才补跑；不重跑纯粹重复的 RLOO/REINFORCE++ 全量实验。

### 阶段 E：选择 Swift 额外 RL 对照（条件执行）

1. 首选候选为 DAPO loss：研究问题是 OEA 长短轨迹差异是否让 token-level loss weighting 更稳；保持同一 Swift GRPO trainer、数据、reward、rollout 数和训练预算，只改变 loss normalization。
2. GDPO 只有在 reward 保持为分量（成功、工具契约、格式、证据等）并记录分量日志时才有意义；先实现/审计 reward trace，再决定是否训练。
3. GSPO-style sequence importance sampling 是 loss/importance sampling 消融；不能写成已使用独立 GSPO trainer。
4. DPO/ORPO/KTO 属离线 preference baseline，只有完成 chosen/rejected 轨迹构造、任务配对和数据污染检查后再立项；PPO 暂缓。

**验收**：冻结配置与 command manifest；记录训练异常、KL、clip fraction、reward components、有效 token、吞吐和 checkpoint；结果与同预算 GRPO 配对分析。

### 阶段 F：ExperienceEvo 引导 RL 与消融

1. 固定经验库来源、版本、可见性和 train/test 边界；actor/store 不得读取测试 gold、`expected_tools`、`ground_truth`、task id 或数据集标签。
2. 至少区分：纯 RL、ExperienceEvo prompt-only、reward-only/ECPR、prompt+reward；每种都用同一 base、rollout budget、reward 基础项和 eval。
3. 报告经验命中/使用、工具错误桶、成功率、answer accuracy、token/time/cost，并作 task-level 配对统计。
4. 先审计已有 v4-clean 和 QNR/ECPR 代码及结果，再决定是补消融还是推进新的 reward 版本。

**验收**：ExperienceEvo 增益不能仅由不同评测配置、筛选或模型来源解释；负结果、经验未命中和基础设施错误如实保留。

### 阶段 G：遥感空间产物谱系信用 SALC（当前 P0，先完成解锁验收）

这是当前研究创新 P0。方法定义、近期对照筛选和消融矩阵以[正式实验计划](Qwen2.5-3B_遥感产物谱系信用RL正式实验计划_20261208.md)为准。当前 harness 对齐 SFT `checkpoint-1727` 是候选初始化模型，必须先通过全量 test eval、统一答案 judge 和固定 dev 真实工具链验收，再解锁正式训练。已有 Swift GRPO/RLOO/REINFORCE++、real-replayed SFT 及 ExperienceEvo 结果仅作历史参照，不能替代共同初始化、共同 harness 下的在线对照。实现保持在独立 `artifact_credit_rl/`；不得为方便而改公共 `agent_rl/rewards.py`、Pure GRPO reward 或旧 baseline。

1. 定义 tool action、artifact、consumer edge、tool contract、来源/时空/对象绑定和局部结果的结构化 trace schema。
2. 先做离线 trace parser 与确定性审计：验证 artifact parent-child 链、相同前缀动作对照、错误绑定/无效消费、跨 episode 隔离；不把数据集 gold 序列当作训练期 credit 信号。
3. 构造不依赖 gold 的 action-level advantage：先用 `model/success/unknown/inherited` 根因门控实际工具返回，再结合 schema/contract 校验、artifact 依赖图和后续实际消费；gold 仅用于离线评估诊断。核心是非相邻 producer→consumer 信用路由，不是简单增加一个 success bonus。
4. 明确 token-span 到 action 的映射、缺失 observation、并行/重复工具调用、无 artifact 工具、工具报错、截断轨迹和 credit normalization 的行为。
5. 用小样本 CPU/模拟 trace 测试公式与边界，再跑少量真实工具 pilot；检查梯度、KL、NaN、方差、动作覆盖和额外开销。
6. 主矩阵先锁定 SFT-only、Online GRPO 与 SALC。核心消融优先为无因果门控、无非局部回传、无空间/类型契约和无终止证据，另加无重复抑制验证长轨迹退化。预算允许时加入打乱谱系边、无动作 token 定位及 producer 回传对照。GTPO-style turn-level baseline 是较新高级对照候选，必须先通过原文/代码和 veRL 适配审计；未通过则评估 Turn-PPO 或 Flow-GRPO 中一种，不把未经核实的 adapted 版本称为官方复现。各组使用相同初始化模型、真实工具环境、提示词、预算和配对任务。

**验收**：实现、trace schema、公式、日志和消融结果均可复现；相对 GRPO 的增益不能仅来自额外 reward 总量或更大采样预算。当前候选模型为 `tmp/agent_rl_runs/sft/qwen25_3b_current_harness_aligned_sft_20261209/merged_hf/checkpoint-1727`，在完成正式计划中的解锁门前不启动长预算 RL。没有实际验证前不得把 checkpoint 路径、适配器接线或 smoke 结果等同于方法实验完成。

#### 2026-12-07 历史方法修订记录：遥感产物契约与来源感知局部信用

本段记录方法从早期 action-level GRPO 设计演进到当前 SALC 方案时的研究依据。现行方法定义、主对照、SFT 候选与解锁门以[正式实验计划](Qwen2.5-3B_遥感产物谱系信用RL正式实验计划_20261208.md)为准；SALC 是局部信用分配机制，不限定底层优化器。

现有 `artifact_credit_rl` smoke 证明了 veRL 在线 rollout、工具执行、梯度和 checkpoint 的工程链路，但同状态候选的局部结果相同或未知，且没有证明局部信用进入了有效更新。因此它不是方法效果实验。实现也需要继续审计：当前局部 advantage 主要按工具 observation 的 success/error 信号分组，尚未用产物 parent-consumer 关系直接判断一个成功产物是否有效、兼容并支撑后续分析。

研究问题聚焦于多步遥感分析中，上游影像、栅格、矢量图层、统计结果等产物的来源和地理语义契约未被显式验证时，错误输入、无效产物及失败重试如何传播到下游工具链。现有轨迹已观察到重复完全相同的失败调用、缺失输入文件和前序图层未生成后继续消费等现象；这些轨迹尚不足以证明 CRS、分辨率或时间错配的发生率，必须先做分层审计，不能把未核实的错配写成既定事实。

方法在序列级 GRPO 回报之外，对每个 action span 生成保守的局部信用信号：

1. **输入与工具契约**：检查输入是否来自当前任务或本 episode 已生成的产物，文件/图层/几何类型是否存在，参数是否满足工具 schema。
2. **遥感地理语义契约**：在工具声明了相应语义时，验证 AOI/空间范围、CRS、分辨率、传感器/波段、观测时间、图层类型及测量单位等属性是否兼容；合法重投影、裁剪或重采样按工具契约判断，不要求元数据机械相同。
3. **来源链与下游消费**：把真实 observation 中的产物登记为节点，把工具输入和输出登记为有向边；只有有效产物被后续步骤正确消费，或支撑当前任务答案时，才把信用回传到相关生成动作。上游调用失败或产物不存在时，不把下游级联错误当作独立空间语义错误。
4. **失败恢复与效率**：相同工具和参数在明确失败后再次调用，记为重复失败动作并施加局部负信用；改变参数或工具后的合理恢复单独评估。网络、限流、超时、容器和 GPU 等外部基础设施故障记为 unknown，不作为模型负奖励。

局部信号不读取评测集 `expected_tools`、gold tool sequence、task id 或测试答案。训练集可用的任务答案监督必须与在线工具局部信用分开记录。全局 GRPO 回报、局部信用和最终答案判分分开报告，避免成功工具调用本身替代任务完成质量。空间元数据检查只作用于能够获取元数据、且工具契约定义了应保持或允许转换的字段。

正式训练前增加以下解锁门：

1. 对 Qwen GRPO/RLOO/REINFORCE++、LongCat2 和 SFT 轨迹做自动全量分类，并人工复核分层样本，分别统计路径幻觉、任务缺少输入、路径 alias 未解析、空结果/缺失图层级联、完全相同失败调用、可确认的空间语义不兼容和外部基础设施错误。
2. 修复或明确记录路径 alias 与任务输入清单契约；对每条工具调用记录解析前参数、解析后参数、命中的 task input/artifact alias 和解析来源，使历史与新实验可审计。
3. 给 action event 增加产物节点/边、contract checks、重复失败指纹及 unknown 原因。单元和小型真实工具集成验证必须证明这些字段进入 veRL driver batch，action token span 对齐，局部优势确实非零并被 actor 更新消费。
4. 先跑有限 pilot，确认局部信用覆盖率、有效分歧率、训练稳定性及错误类别变化。若 OEA 轨迹里空间语义错配样本过少，论文主张收窄为“多步遥感产物来源与工具契约”，不要声称解决 CRS/分辨率/时间错配。

当前主对照和消融矩阵见正式实验计划。训练资源允许时增加至少 3 个随机种子；时间不足时先对每组做等预算 pilot 和固定配对评测，再据方差决定正式规模。所有模型用同一 OEA test manifest 和 DeepSeek answer judge。主指标包括答案准确率、任务完成率、工具错误率、重复完全相同失败调用率、无效产物消费率和可审计产物链比例；按影像/栅格/GPKG、多时相变化、空间测量等任务子组报告样本数及置信区间。已有 Swift RL 结果作为历史参照，不能替代同一 veRL 训练入口下的因果对照。

相关工作已经评估遥感任务中的逐步工具执行与最终答案，也有工作用模拟器检查工具 schema、工具依赖及传感器兼容性。因此论文贡献不应写成“首次把工具调用用于遥感”或泛称“文件 provenance”；可检验的差异点应限定在**真实在线工具执行中，将遥感产物的来源链和地理语义契约转化为 action-level RL 信号，并验证其是否减少下游无效消费和失败重试**。([ThinkGeo](https://arxiv.org/abs/2505.23752), [OpenEarthAgent](https://arxiv.org/abs/2602.17665), [SimCRAFT](https://aclanthology.org/2026.emnlp-main.2674/))

### 阶段 H：论文/汇报结果冻结

1. 用一个机器可读索引汇总每个 run 的 model/data/config/eval manifest、commit、指标 JSON 和 answer judge。
2. 主表与附表标明官方复现、adapted/reimplemented、数据/训练/评测预算差异；不能把诊断结果与正式主结果混在一起。
3. 完成 success、tool matching、answer correctness、工具错误、资源和配对统计的统一口径；报告置信区间和 system-limited 处理方式。
4. 对外写作只陈述已完成证据；“设计中”“已实现未验证”“完成对照”分开描述。

## 4. 数据与仓库整理计划

### 4.1 数据目录分类

| 类别 | 例子 | 处理策略 |
|---|---|---|
| 当前主力原始/派生输入 | `data/oea_full_sft/`、`data/oea_current_harness_sft/` | 保留；固定 manifest、生成命令、split 和 SHA-256；绝不因 mtime 老就删 |
| OpenEarth 兼容数据与影像 | `data/openearth/`、`data/openearth/images/`、`data/openearth/geo/` | 多个 runner/方法仍引用；保留，逐步在目录索引中标明主要消费者 |
| Disaster/旧方法训练数据 | `data/disaster_*`、mapping、`drone_video_sft_dataset.json` | 当前旧 runner、转换器仍有默认引用；确认方法是否退役及代码默认路径迁移后再评估归档 |
| 可再生成的报告/缓存 | `batch_test_report.json` 等 | 只在无消费者、已知生成命令且有归档/哈希时移动到 archive；默认不永久删除 |
| 已归档本地文件 | `data/archive/legacy_20261003/` | 保留来源路径、理由、大小、哈希；不参与训练或评测 |
| 大型模型/rollout/checkpoint | `tmp/agent_rl_runs/`、`tmp/trajectories/` | 不纳入源码树；按实验 manifest 和资源状态管理，运行中不可清理 |

“几个月没更新”只能触发引用审计，不能作为删除条件。任何候选删除必须同时满足：代码/文档/配置零引用、不是唯一原始来源、结果已有备份或可再生成、哈希和变更清单已留存。

### 4.2 代码与文档审计优先级

| 优先级 | 检查/改进 | 验收 |
|---|---|---|
| P0 | 数据生成输出不静默覆盖；replayed SFT 已加拒绝覆盖及显式 `--overwrite` | CLI 与隔离目录 smoke 通过 |
| P0 | 训练/测试数据隔离、system prompt 与 JSON-actions loss mask、来源哈希 | manifest + audit 输出能够复核 |
| P1 | `sft.runner` 的旧 strict/TRL、Swift、veRL 入口和默认值容易混淆 | README 明确当前默认和 legacy/debug，不改下游接口 |
| P1 | 数据目录目录索引过时或被 `.gitignore` 忽略 | 在受版本管理的 evolution 文档中维护当前数据目录索引；说明被忽略的 `data/DATA_README.md` 不是权威入口 |
| P1 | OEA rollout manifest 的 worker、端口、模型、token 长度和 provider 口径差异 | 汇总表明确可比/不可比项；不得用不同口径数字做直接优劣结论 |
| P2 | 各旧方法转换器、batch script、历史 runner 的消费者清点 | 仅对确认退役入口加 deprecation/迁移说明；不批量删除脚本 |
| P2 | 实验结果与代码树边界 | 模型、轨迹、judge cache、临时产物只放 `tmp/` 或明确 archive |

新增脚本仍须先向用户说明用途、命名、参数和输出位置并取得确认；优先在现有 runner 增强检查。修改数据契约、rollout flag、GPU/service 配置后同步对应 README、实验 manifest 与就近 `AGENTS.md`。

## 5. 当前已完成的治理改动

- `sft.data_adapter.build_replayed_sft_dataset()` 增加输出覆盖保护；已有四个受管文件时默认报错，API 和 CLI 显式 `overwrite` 才允许重建。
- `sft/README.md` 已把当前 Qwen2.5-3B Swift 主线放到开头，并标注旧 Qwen3-8B / strict 数据内容为历史记录。
- `data/batch_test_report.json` 与两份字节相同的 mapping 备份移入 `data/archive/legacy_20261003/`；文件未删除，`archive_manifest.json` 保存来源、大小和 SHA-256。`scripts/run_sft_batch.py` 仍可在需要时重新生成默认报告。
- 验证已完成：目标 Python 文件 `py_compile`、`prepare-replayed-data --help`、防覆盖临时目录 smoke、`git diff --check`。

## 6. 执行约束与停止条件

- 当前 gold replay 已完成；GPU0 上仍有来源属于既有环境的常驻服务，本次未停止。新的训练启动前继续核实 GPU/CPU 和服务资源，并只清理本次启动的资源。
- 使用 `unsloth` 环境；RL/SFT 正式训练前同时检查 GPU、CPU 内存、数据版本和 manifest。长训练默认周期保存 checkpoint、支持 resume；实验结束核实并释放本次启动的资源。
- 不隐藏工具目录、不基于测试 gold 改 prompt、经验、reward 或训练数据；测试 gold 只用于隔离的离线评估与诊断。
- watcher/rollout 共享输出时用 `--resume` 和 task id 独立结果；外部 API 按仓库 AGENTS 的 provider 节流与多 lane 规则运行。
- 任何比较若出现数据集交叉、base model 错配、服务失败、answer judge 口径不同或 checkpoint 不能复现，先标为诊断并暂停主结论，不通过删样本或改口径“修好”指标。
- 当前工作区已有大量用户未提交修改/删除；不 reset、不 checkout、不批量格式化，也不覆盖已有计划/实验记录。仅提交与本总计划明确相关的窄范围变更。

## 7. 下一步操作清单

1. 用统一 DeepSeek judge 完成 real-replayed SFT、Base、current-harness SFT 和已有 RL/ExperienceEvo 结果的答案判分；逐条缓存并支持中断续跑。
2. 审计 228 条错误图片路径的轨迹与输入分布，区分“测试任务无图却调用感知工具”和“有图但模型复用了训练路径”；通过独立小规模 prompt/数据诊断评估通用修正，不改写本次正式结果。
3. 按统一 OEA manifest、checkpoint、tool protocol 和 judge provider 核对 Base、current-harness SFT、real-replayed SFT、GRPO、RLOO、REINFORCE++ 与 ExperienceEvo 的可比性，并生成 paired 结果表。
4. 另行决定是否生成 online scope teacher-forced replay 数据；它包含网络/在线工具任务，不得把本次 offline SFT 误称为完整 2,000 条覆盖。
5. 立即推进阶段 G 的 artifact-credit smoke/pilot；与之并行完成公平对照 manifest 审计。只有 smoke 证实动作事件能够序列化、span 能对齐且局部信用确实被训练器消费，才增加训练步数。
6. 依据公平对照结果决定是否跑 DAPO/GDPO 消融；优先级低于 artifact-credit 主方法及必要消融。
7. 在 RL 主方法与最小消融稳定后，执行 ExperienceEvo 跨 backbone paired set 和 Earth-Bench/EVE API smoke，再依据资源与收益决定是否扩大全 split。
8. 完成当前 RL 主线后，按引用图逐类清理或归档旧数据/脚本，所有归档可追溯且不破坏兼容入口。

### 2026-10-07 状态更新与紧接着的动作

1. Real-replayed SFT 全量 rollout 已完成且结果目录与 1,162 个 task id 完整一致；run_status 中补写了旧 runner 未记录的 `completed_selected`、`completed_manifest`、`invocation_complete`、`manifest_complete` 和 `partial` 字段。GPU1 的本实验 vLLM、rollout tmux 已退出，GPU1–3 空闲；保留既有 GPU0 常驻 `terrabox-vllm-9000`。
2. 公共 `rollout_metrics.reconstruct()` 现在在 native conversation history 没有调用记录时回退到 SFT/RL 结果顶层 `tool_calls`；对应单测覆盖 `sft-json`。不能再使用修复前 `metrics_summary` 的全零工具指标。
3. SFT rollout 指标与 answer judge 均已完成：runner success 37.95%、Set-F1 0.282、MultiSet-F1 0.215、local answer_acc 15.37%、answer_acc_w_gen 35.21%；judge 1,020 条、生成类 142 条、0 error，已并入 `report.json`。本地 judge 和历史 LongCat judge 口径不同，暂不并入跨方法主表。
4. 失败审计中 309 条均到 max-turn；其中 228 条出现 `Image not found`（220 条对应测试任务 `images=[]`，8 条任务有图但模型路径未匹配），6 条有无效工具名，78 条没有这两类错误但仍到轮数上限。stop-loop fake LLM smoke 已通过，说明 action/observation 配对与停止逻辑可工作；正式轨迹暴露的是模型重复和输入选择问题，不支持通过降低轮数或加 gold 特判修复。
5. watcher 生成器 `agent_rl.runner write-oea-eval-command` 现在支持显式 `--tool-protocol native|sft-json`；SFT 必须同时传同一训练版本的 `system_prompt.txt`，生成器会把协议、prompt 路径、SHA-256、24576 context/4096 completion 写入 manifest 并传给两条 lane。`tmp/watcher_validation2/configs/run_oea_eval.sh` 仅做过静态 `bash -n` 验证，且使用 SFT checkpoint 却走 native protocol，**不得启动**；已生成并验证的修正版只位于 `tmp/watcher_validation2_fixed/`，本轮也没有启动它。正式 RL/SFT watcher 都应从生成器重新生成；生成器已有 lane 后状态门（要求 `status=complete` 且 `invocation_complete=true`），两 lane 显式 `workers=1`、全程 `--resume`。
6. 本地 Evolution LLM/judge 已支持未固定地址时探测 `EVOLUTION_LLM_URLS` 或 `9100`–`9103`、`9000`；正式 watcher 仍应在 manifest/日志记录实际端口，显式 `--llm-url` 可关闭自动探测。
7. 2026-10-08 诊断 smoke 发现 SFT 分片的工具目录契约问题：任务文件只含 5 个 OSM gold 工具时，旧 runner 会把 runtime allow-list 错缩成 5 个，而 SFT system prompt 仍展示完整 23 工具目录，导致 `geo_perception`/`compute` 被判为不存在并触发 max-turn。已修复 `scripts/run_trajectory_experiment.py`：`sft-json` 从训练版本 prompt 的 `Tool catalog` 解析并校验 registry，native 仍按任务文件并集；README、模块 AGENTS 和测试已同步。旧正式 1,162 条结果不覆盖，需用修复后的隔离 smoke 验证后再决定是否补跑正式 SFT rollout。

## 8. 相关详细文档

- 真实 SFT 流程：`sft/README.md`、`sft/Qwen3B_CurrentHarness_SFT_冷启动流程_20260916.md`
- Swift/veRL 公共适配：`agent_rl/README.md`、`agent_rl/Swift_veRL_双框架适配计划_20260911.md`
- Swift 算法候选与公平对照：`agent_rl/Swift_其他RL算法实验规划_20260923.md`
- Qwen2.5-3B 遥感产物谱系信用 RL 的当前实验设计见 `Qwen2.5-3B_遥感产物谱系信用RL正式实验计划_20261208.md`。早期 GRPO / QLoRA 矩阵已归档至 `文档归档/20261208_旧Qwen与AgentRL方案/`。
- artifact-provenance 方法设计：`ExperienceEvo_产物来源感知GRPO_小白说明与简历写法_20260920.md`
- 仓库运行与资源规则：`AGENTS.md`、仓库根目录 `AGENTS.md`
