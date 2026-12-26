# Qwen2.5-3B 遥感产物谱系信用强化学习正式实验计划

版本更新于 2026-12-12，含 PiSSA 轨迹复核、判分修正及 DepGPO 近邻对照。

### 进度总览

| 状态 | 工作项 | 当前证据 |
|---|---|---|
| 已完成 | checkpoint-1727 的 LoRA SFT、全量 eval 和 DeepSeek judge | 1162/1162，Set-F1 0.6353，普通答案 20.50%，生成/展示 43.662% |
| 已完成 | PiSSA 全量 eval 和 DeepSeek judge | 1162/1162，Set-F1 0.764，普通答案 30.498%；生成/展示指标经判分修正为 34.507% |
| 进行中 | DoRA 全量 eval | 当前结果目录 872/1162，GPU lane 已完成 509 条；DeepSeek judge 尚待 eval 收尾 |
| 已修订 | SALC 研究问题、局部信号和错误归因 | 已将输入来源/类型错配、重复确定性失败、上游级联和答案证据脱落作为主痛点；空间网格检查降为可验证契约子集 |
| 待验收 | SALC 有效信用与空间契约 | 历史运行中有效局部组/token 与 consumer 为零，12 月 8 日出现 vLLM wake-up OOM |
| 待执行 | 当前 SFT 起点的正式 online GRPO/SALC 对照与消融 | 单步更新和 sharded 保存已有验证，长程有效训练仍待完成 |
| 已纳入计划 | DepGPO 依赖感知信用对照 | 与 SALC 直接相关的 2026 方法，须核对原文机制、代码与许可；当前未安装或实现 |

DoRA/PiSSA watcher 为 `dora_pissa_eval_watch_20261211`，负责两种微调方法的 eval/judge。SALC 还需独立训练衔接。方法的代码对应流程、实际奖励与记录缺口见[小白版方法说明](artifact_credit_rl/方法说明_小白版_20261208.md)。

多 lane 运行的累计完成数以 `results/` 实际文件数及各 lane 日志为准。PiSSA 轨迹中观测到的错误不能直接统称为模型错误；必须区分模型可控的参数/来源/格式错误、上游失败造成的下游错误，以及服务或输出路径等 harness 错误。

## 1. 研究问题与论文主张（修订版）

### 研究问题

遥感智能体不是只选择一个工具，而是把用户提供的影像、栅格、矢量、图层和统计结果串成带空间语义的多步工具链。当前 PiSSA 轨迹暴露的核心问题不是“某个工具调用失败”这一单一现象，而是四类不同事件被普通 RL 混成同一个标量：把 JPEG 或未提供的路径当作 GeoPackage 输入，导致来源和类型错配；在公开状态没有变化时反复调用同一个失败动作；上游 OSM/Overpass 故障后继续消费没有生成的图层；工具链已经得到统计结果却没有把证据落到最终答案。前两类是模型可控的策略问题，第三类主要是外部故障传播，第四类是终止决策问题。端到端轨迹奖励无法对这四类事件作出不同归因。

本研究检验一个具体问题：**在真实遥感/GIS 工具在线交互中，把输入来源和空间数据契约组织成运行时产物图，先做模型/环境/级联根因门控，再沿非相邻的 producer→consumer 依赖和最终证据链路分配信用，能否降低模型可控的工具链错误并提升任务完成质量？**

### 暂定方法名

**SALC：Spatial Artifact Lineage and Causal Credit，空间产物谱系与因果信用强化学习**。SALC 以 GRPO 的组内相对优化为底座，但创新点不在于重新发明组采样，而在于把遥感工具链的可验证依赖和失败因果变成动作级信用路由。底层优化器可以替换为 GTPO/Turn-PPO 等，主方法的比较对象是信用构造，而不是某个特定 PPO 实现。

### 可检验的贡献主张

1. **Typed artifact lineage。**在线 rollout 登记 root input、producer、consumer 和终止证据，形成带文件类型、图层名、空间元数据和来源边的运行时产物图。它解决遥感中“文件存在但来源或空间角色不对”的问题，区别于只按工具名称或相邻回合分配信用。
2. **Causal outcome gating。**依据工具级契约和 observation，把事件分为模型可控、环境未知、上游级联和可验证成功。只有模型可归因的错误进入负信用，unknown 和继承自上游的失败不再重复惩罚策略。
3. **Non-local credit routing。**下游 consumer 的可验证结果沿产物依赖边回传到较早的 producer，并把成功工具 observation 到最终答案的证据落地作为轻量终止信号。这样，产生正确中间结果但被轨迹级奖励稀释的动作，能够得到与其实际贡献相符的局部优势。
4. **State-preserving retry regularization。**同一公开状态、相同参数和相同失败 observation 的重复调用只产生一次主要负信用，后续重复仍保留审计记录但不线性放大损失。状态已经改变后的合理重试不归入该项。
5. 通过真实 Terrabox 工具调用、同提示词、同训练数据和同评测集的对照与消融，分别检验来源契约、根因门控、非局部回传和证据终止信号的独立贡献。

PiSSA 的当前证据支持把“输入来源/类型错配、重复确定性失败、上游级联和答案证据脱落”作为主假设；尚不足以称 CRS/分辨率错配是最高频痛点，因此它们只作为可验证契约的一部分，不再承担全部创新叙事。论文创新性应限定为“面向真实空间数据工具链，把 typed artifact lineage 与 causal outcome gating 结合起来，并沿非相邻产物依赖做在线动作级信用分配”。不能把日志记录、普通 turn reward 或单纯的答案 judge 作为创新本身，也不能仅凭方法名称主张首创。

### 1.2 现有 RL 方法的具体盲点与 SALC 的可检验差异

下表描述的是在同一真实工具环境中**不额外加入 SALC 机制时**的盲点，不是否定这些方法本身的研究目标。每个盲点都对应可统计的指标，避免把“我们的方法更复杂”当作贡献。

| 方法 | 主要信用单位 | 在本场景中的盲点 | 需要验证的差异 |
|---|---|---|---|
| Online GRPO | 同一任务多条完整轨迹的单一终局标量 | 一个 JPEG→GeoPackage 错误、后续 10 个正确动作和一次答案脱落被压成同一轨迹优势；网络故障也可能把整条轨迹拉低 | 模型可控契约错误率、重复失败率、答案证据覆盖率、有效动作 token |
| RLOO | leave-one-out 的轨迹回报 | 降低组内基线偏差，但仍没有 producer→consumer 边，也不能区分级联失败与策略失败 | 同预算下的局部信用覆盖和错误归因准确率 |
| REINFORCE++/轨迹回报类方法 | Monte-Carlo return 或 token 级回报 | 长轨迹的回报仍沿时间位置扩散，遥感中相隔多回合的产物依赖无法表达 | producer 与 consumer 的信用相关性、长链任务 F1 |
| GTPO/Turn-PPO | turn-level reward/advantage 与回报估计 | 能提供多轮过程信号，但 turn 粒度本身不编码 Terrabox 文件、图层及空间契约的实际读写关系；具体实现需按论文核实 | 与依赖图方法分开比较，测量空间契约错误和跨多轮产物消费任务 |
| DepGPO | 从终局验证器涉及的资源沿命令读写依赖回溯信用 | 已显式建模命令依赖和验证相关操作，是 SALC 的直接近邻；其通用资源依赖图是否表达栅格/矢量类型、CRS/网格兼容及外部故障根因，需按论文和实现核实 | 同一环境、轨迹和 verifier 下比较依赖回溯，再测 SALC 空间契约与根因门控的增量 |
| Checklist/过程奖励 | 固定步骤或模型/规则 checklist | 可检查“调用了工具”，但若不读运行时文件来源和空间契约，无法发现未提供路径、错误格式和网格不兼容 | 来源/类型错误召回率与未知故障误罚率 |
| 离线 replay/经验沉淀 | 固定历史轨迹或文本经验 | 不在当前策略分布下重新执行工具，无法观察状态改变后的产物和真实服务结果；容易把失败示例当作可复用经验 | 真实在线执行率、分布外输入错误率 |
| Reflection/Prompt/Skill retrieval | 生成规则、经验或提示增强 | 改善模型上下文，但不改变多步动作的信用归因；错误路径可能被重复检索 | 在相同 prompt 预算下的重复调用和证据脱落 |

SALC 的核心对照需要覆盖 DepGPO 这类依赖感知信用方法，不能只与 GRPO 或 turn-level 方法比较。可检验差异是：**空间数据类型与契约检查能否发现通用读写依赖未表达的地理语义错误，因果门控能否区分模型错误、外部故障和级联失败，基于验证过的空间产物边回传能否改善相关动作的信用分配**。终止证据和重复抑制是针对已观测缺陷的辅助组件，必须单独消融。DepGPO 的具体资源、verifier 和回溯规则需按原论文/官方代码复现；代码、许可证及其与在线 OEA 的适配尚未核实，因此目前列为 P0 近邻基线，不声称已复现。

### 1.3 PiSSA 轨迹证据复核（2026-12-12）

数据来自 `qwen25_3b_current_harness_pissa_20261211/oea_test_eval_full/results/` 的 1,162 条真实工具轨迹。test 仅用于提出和复核假设，不能用于奖励调参、阈值选择或训练样本选择。错误计数按 observation 事件统计，包含同一任务中的重复调用，不等于独立失败任务数。

| 任务 | 轨迹证据 | 当前判断 | 对方法的含义 |
|---|---|---|---|
| `oea_test_1000` | 任务输入为 `TG_40010.jpg`。模型把该 JPEG 路径传给要求 GeoPackage 的 `osm_gis.add_pois_layer`；同一错误调用重复 7 次，并与 bbox 查询交替，最终达到 15 轮上限。全量轨迹共发现 47 条相同“unsupported file format”错误 observation，分布在 18 个任务 | 输入媒体类型与工具输入契约不匹配；重复行为不是相邻调用去重能覆盖的简单情况 | 需要登记任务输入、校验工具输入类型，并按“相同公开状态+相同失败参数+未变化 observation”处理重复失败信用 |
| `oea_test_479` | 正确地对任务给出的 `/data/test/000758.jpg` 执行了一次 InstructSAM；随后又把不存在的 `/data/train_images/ssdd_000758.jpg` 传给变化检测工具，收到明确文件不存在错误，最后仍执行了预期的 `add_text` 生成工具 | 任务输入来源错误与额外工具调用；最后生成工具成功不代表最终图片内容正确 | 需要区分已声明输入、先前产物和未溯源路径；额外错误需要归因，但不能仅凭其存在断言最终任务失败 |
| `oea_test_654` | NDVI 2018/2025 图层和变化计算均成功；随后 `show_index_layer` 对位于不存在 `public_images/` 子目录的输出路径重复失败 | 工具 handler 没创建用户指定输出路径的父目录，是 harness/tool 输出问题 | 不可把此类失败作为模型负奖励。已修复 `show_index_layer_handler` 自动创建父目录；旧轨迹没有重跑 |
| `oea_test_1144` | Overpass 查询因 502/服务容量失败；之后模型继续对未生成的医院图层计算路线，出现缺层错误并最终答错 | 首因是外部服务故障，下游错误是级联结果 | 信用分配必须传播并排除上游基础设施失败造成的下游失败，不能逐条把 error observation 都惩罚给模型 |

PiSSA 的 1,020 条普通答案判分中，129 条轨迹带 `has_tool_error`；DeepSeek 判分的答案质量与错误标记有相关性，但这不能确定根因，也不能据此把所有工具错误当作模型错误。142 条生成/展示任务中，旧判分器把 3 条纯文本 `Tool execution error` 当成状态缺失并按成功兜底，涉及 `oea_test_233`、`oea_test_654`、`oea_test_807`。判分器已修复并重算已有逐条结果，`answer_acc_w_gen` 从 36.6197% 修正为 **34.507%（49/142）**；普通答案 `answer_acc` 仍为 **30.498%**。生成/展示指标只检查预期的最终生成工具是否成功，不评价图像内容质量。

这些 test 轨迹能证明存在上述错误类型，不能证明其在训练分布中的发生频率。冻结奖励前必须在独立 train/dev 轨迹上做人工抽检和频率统计，并保持 test 隔离。

## 2. 方法具体定义

### 2.1 在线训练闭环

```text
Qwen2.5-3B SFT 策略
  → 对同一训练任务采样 K 条完整多轮轨迹
  → 每个工具动作由 Terrabox 执行真实工具
  → 工具 observation 返回模型，模型继续决策
  → 记录动作 span、工具结果、产物来源和可验证空间元数据
  → 计算基线轨迹/回合优势与产物谱系动作级优势
  → veRL 更新策略并继续在线采样
  → 固定 OEA test 真实工具评测与独立答案判分
```

任务重复采样只用于训练 sampler 内部组成 GRPO 比较组。task id 不进入模型 prompt、检索文本或奖励特征；固定测试集及其答案、expected tools 和指标不得参与训练或调参。

### 2.2 运行时产物谱系

每次工具调用至少记录以下字段：

| 字段 | 记录内容 |
|---|---|
| 动作 | 工具 slug、规范化参数、assistant token span、调用前公开状态哈希 |
| 执行 | 成功/模型可控错误/基础设施错误/unknown、耗时、简化后的 observation |
| 输入产物 | 从参数中识别出的路径、内容哈希、格式、来源动作 ID |
| 输出产物 | executor artifact index 中确认存在的文件、内容哈希、格式、生成动作 ID |
| 空间元数据 | 可读取时记录 CRS、bounds、宽高、分辨率、波段数、几何类型、时间属性 |
| 契约 | 输入输出角色、确定性检查项、检查值、通过/失败/unknown 和失败原因 |

产物身份优先用内容哈希，路径作为审计元数据。不得仅凭文件后缀推断空间语义。元数据适配器应复用已有 rasterio、GDAL、GeoPandas 等依赖，并对依赖缺失或格式不支持返回 unknown。输入影像/数据集不当作本 episode 的生成产物，但必须登记为 root input，记录公开任务输入路径、内容标识和可读取类型；后续调用引用 root input 时建立 source edge。

契约只检查可从公开工具 schema、工具调用参数、工具返回和产物元数据确定的事实。例如，`add_pois_layer.gpkg` 收到 JPEG、`show_index_layer` 请求的图层未由上游产生、影像工具使用任务未提供且无 producer 的路径，都可形成可审计来源/类型证据。栅格 CRS、bounds、分辨率或时间比较只在工具前提明确时检查；系统没有可验证的 AOI/时间基准时，不构造惩罚。

### 2.3 奖励与信用分配（SALC-CR）

训练奖励分为“执行、因果、证据”三层，并写入独立日志以便做消融。三层不是三个互相独立的 bonus，而是先对事件做根因门控，再沿产物图路由到动作。

- **执行层 $r_i^{exec}$**：工具动作的参数能被解析、输入来源可追溯、工具前提满足且输出产物真实存在时为正；明确的来源/格式/必需图层错误为负。仅仅返回 `status=success` 不足以得到完整正信号。
- **因果门控 $g_i$**：事件分为 `model`、`success`、`unknown`、`inherited`。网络、Overpass、TLS、timeout、CUDA、输出目录和无法归因的事件为 `unknown`。由上游 unknown 或上游未生成产物引起的缺层错误为 `inherited`。`unknown` 与 `inherited` 不产生模型负信用，避免一条基础设施故障沿下游链重复扣分。
- **证据层 $r^{evidence}$**：仅在成功 observation 含有可解析数值/实体/产物证据时，检查终止答案是否落地这些证据。它是低权重信号，不使用 test gold 或 DeepSeek/LongCat judge，无法解析时为 neutral。它只解决“工具链成功但最终只输出 Summarize...”这一类已观测缺陷，不宣称等价于答案正确率。

对同一公开状态的候选动作事件 $i$，先计算直接结果，再计算沿 verified lineage 的后继结果：

```text
d_i = gate_i × r_i^exec
l_i = Σ_{j∈Desc(i)} γ^(depth(i,j)) × edge_ok(i,j) × d_j
e_i = evidence_signal(i)          # 只沿最终答案证据边接入
q_i = w_d d_i + w_l l_i + w_e e_i
```

其中 `gate_i=0` 对应 unknown/inherited，`edge_ok=1` 只有当 producer 输出确实被 consumer 参数或图层引用且 consumer 契约可验证时成立。`Desc(i)` 不按相邻 turn 近似，而按 artifact graph 的实际依赖边计算。默认先在 train/dev 冻结 `γ=0.5`、`w_d=1`、`w_l=0.5`、`w_e=0.2`，并通过权重消融验证结论；这些数值不是由 test 结果调出来的。

对每个可比较组，令状态为 $s$、候选动作事件为 $i$，将确定性 outcome 合成为 $q_i$，按组计算标准化局部优势：

```text
A_artifact(i) = normalize({q_j : state(j) = s})[i]
A_total(token) = (1 - λ) A_baseline(token) + λ A_artifact(i)
```

只有同一公开状态至少有两个有效候选且 $q_i$ 存在差异时，才生成局部优势。未知信号、同分组或单候选回退至基线。无效重复调用不能在一次 rollout 内被重复计权：第一次明确模型错误提供主要负信用，后续相同状态/参数/observation 的重复只记录一次有界的 stagnation penalty，并把该 penalty 定位到重复动作 span。状态已变化或上游已生成新产物后再次调用不适用该规则。上游调用若因网络/服务失败而未产生产物，下游缺层错误不能回传为 producer 的模型惩罚。具体 $q_i$ 分量、权重和裁剪范围必须先在 train/dev 冻结，写入 manifest，并通过消融检验。

**主实验不能继续只用当前 `classify_observation()` 的 success/error 二值信号冒充产物信用。**有效性指标必须有非零且可人工审计的 producer/consumer 事件、兼容性检查与写回 token 数。

### 2.4 不使用模型猜测空间元数据

核心信号应由程序读取文件头、数据集元数据和已声明的工具输入输出契约生成。额外 LLM 可以用于离线错误归因或答案评测，但不负责主方法的 CRS、AOI、时间、分辨率判定。只有工具输出本身缺少可解析元数据时，才标 unknown；未来若试验 LLM 评判，应作为单独实验并披露其提示词、模型及一致性抽检。

## 3. 当前代码进度与已知缺口

### 已有实现

- `experience_evo_rl/online_agent_loop.py` 与 `online_tools.py` 已把 veRL tool loop 接到真实 Terrabox `AgentToolExecutor`，工具 observation 会返回模型，属于在线交互训练。
- `artifact_credit_rl/credit.py` 已记录 action span、公开状态哈希、文件内容哈希与可读取的栅格/矢量元数据；当前对 `add_index_layer` 本地波段及 `compute_index_change` 栅格层实现网格一致性检查。
- `artifact_credit_rl/verl_adapter.py` 与 `train.py` 已有 veRL driver 侧 GRPO advantage 接线，不改 veRL 源码；在 `PYTHONPATH=src:/data1/yuhongjie2/verl` 的真实 veRL 环境下，adapter/Ray runner 集成测试通过。
- `online_tools.py` 已把真实输出文件关联为 producer，把后续参数引用关联为 consumer，并把可归因下游信号按 0.5 系数传回 producer 的候选 outcome。局部优势默认与轨迹 GRPO 优势按 0.5 权重混合。
- 同一 rollout 中若重复出现相同公开状态，当前实现按 sample 聚合其有信号事件 outcome，再作为一个候选参加比较，避免单条轨迹重复计权；测试覆盖单 sample 重复状态不能单独形成比较组。
- 日志和 raw observation 已写到 run 目录，可支持后续复核。上述新增空间契约与回传机制尚未由新训练 batch 验收。`tests/test_artifact_credit.py` 在 veRL 源码路径可见时为 17 passed；不含 veRL 路径时 14 passed、3 skipped。

### 未完成且阻止正式方法实验的事项

| 优先级 | 缺口 | 证据/影响 | 完成条件 |
|---|---|---|---|
| 未通过 P0 | 新版训练 batch 的比较组与动作 span 尚未实证 | adapter 与 Ray runner 集成测试通过；2026-12-08 真实训练尝试没有形成有效比较组，需重新验证重复任务采样、公开前缀、字段传输、真实工具调用和动作 span 对齐 | 使用 checkpoint-1727 与冻结配置完成真实 batch 核验；确认 task id 不进入模型输入/reward |
| 未通过 P0 | artifact credit 尚未证实参与策略更新 | `qwen25_3b_salc_grpo_sft_aligned_20261208` 的 `artifact_credit_groups` 和 `artifact_credit_tokens` 均为 0，训练日志出现 vLLM wake-up CUDA OOM | 新 batch 中出现非零有效组/token，且 credit 写回位置、span mask、consumer→producer 回传可审计 |
| 原型已实现，真实验收未通过 P0 | 产物/空间契约 | 代码含文件哈希、栅格/矢量头元数据、网格检查及 producer/consumer 关联；该次 run 的 consumer 事件为 0，尚无真实有效链路证据 | 在当前工具链的真实调用中记录 producer/consumer、pass/fail/unknown，并抽样核对原始文件头和轨迹 |
| 完成审计 | 当前训练图像路径与可读性 | `openearth/train.jsonl` 共 14,538 行、11,687 个图像引用；逐项路径存在检查为 0 个 unresolved，PIL verify 为 11,687/11,687 可读 | 如切换数据文件或机器，重新生成同口径审计清单 |
| 已完成 | 旧 10 步 checkpoint OEA rollout 和 judge | 1,162 条评测及 DeepSeek 评分已落盘 | 见 [OEA 指标横向对比](Qwen2.5-3B_OEA指标横向对比_20261208.md) |
| 进行中 P0 | checkpoint-1727 的完整 rollout 质量待冻结 | 截至 2026-12-11 00:35，本轮 858/1162 结果落盘；GPU lane 509/509，nogpu lane 349/653；`metrics_summary.json` 尚未汇总第二 lane | 完成全量 rollout、覆盖率核验、统一答案 judge，并在独立 train/dev 任务完成空间产物链执行核验 |
| P1 | 现有训练规模不足论文结论 | 上轮仅 10 steps，只能证明原型接线和真实工具交互，且核心方法信号为零 | 正式训练预算和停止标准预先写入 manifest，记录完整 update 与有效 credit 覆盖率 |
| P1 | 训练目标和最终答案正确性的联系偏弱 | 旧在线 loop 预填轨迹过程奖励 `reward_score`，主要衡量执行状态。异步 `reward_fn.py` 的配置不足以推定真实在线奖励 | 从实际回填的 score 与日志冻结两组共用的轨迹级奖励，单独验证 SALC 的局部优势 |

## 4. 实验设计

### 4.0 2025–2026 年方法调研与对照筛选（调研与计划已完成）

近期工作说明，多轮工具 Agent 的研究已从单一轨迹终局奖励扩展到回合级信用分配、过程/checklist 奖励、长程分步更新与工具成本控制。遥感方向也已出现面向长程任务的验证引导层级 RL，因此“把 RL 用于遥感 Agent”本身不足以构成创新。本文把贡献限定为**基于真实空间产物来源与可验证空间契约的在线局部信用分配**，并需要通过对照和消融与通用多轮 RL、通用过程奖励区分。

| 方法/工作 | 年份与机制 | 与本研究的关系 | 纳入计划 |
|---|---|---|---|
| Turn-level Credit Assignment | 2025 预印本，按交互回合分配优势，面向多轮推理/工具调用 | 直接对应终局奖励稀疏问题，但作为较早期通用方法 | 作为机制背景；若较新方法无法复现可作简化对照 |
| WebAgent-R1 | EMNLP 2025，真实网页环境中的端到端多轮 RL | 可参考在线环境训练实践，任务环境与 GIS 不同 | 不作为首批主 baseline |
| MUA-RL | 2025，模拟用户参与的多轮工具 RL | 适用于澄清/用户反馈会改变任务状态的场景；当前 OEA 多为固定请求 | 不纳入主矩阵，除非任务审计发现交互式澄清是核心痛点 |
| Turn-PPO | 2025 预印本 / EACL 2026，turn-level MDP 与 PPO/critic | 比轨迹级 GRPO 更细的通用多轮信用对照；需增加 critic 与训练状态流 | GTPO 无法可靠适配时的替代候选 |
| GTPO | ACL 2026，turn-level reward、return-based advantage 与自监督 reward shaping | 最贴近多轮工具链信用问题，可检验 SALC 的空间谱系信号是否超出通用 turn 信号 | **首选高级 baseline 候选**；先审计算法细节、代码和 veRL 适配成本 |
| CM2 | 2026，基于 evidence-grounded checklist 的多步工具奖励 | 可比较通用过程标准与遥感空间契约信号 | 条件性候选/消融；checklist 必须只由 train/dev 公开信息生成并冻结 |
| Flow-GRPO | ICLR 2026，将多轮优化拆成 sequential single-turn updates，处理长程稀疏信用 | 与本地在线 episode 有关，但更新范式与 rollout/策略同步方式可能有适配成本 | 第二优先候选，完成算法和代码审计后决定 |
| ARPO | ICLR 2026，面向多轮 agent 的工具预算/交互效率优化 | 若 OEA 轨迹证实不必要工具调用是主要模型可控错误，可作为效率对照 | 非首批必跑 |
| HiRS-Agent | 2026 遥感长程任务的层级协作与 verification-guided hierarchical RL | 直接限定领域创新边界；其公开资源需核实后再谈复现 | 必须纳入相关工作对比；不以论文报告结果替代本项目 baseline |
| EAPO | 2026 预印本，工具使用/不使用决策与工具滥用控制 | 主要适用于可避免调用；并非已验证的遥感方法 | 仅在工具滥用分层证据充分且能公平适配时考虑 |

**对照优先级。** 保留 SFT-only 与 Online GRPO 两个控制组。先核验 GTPO 是否能在相同真实工具 loop 和共同奖励下忠实复现；若能，作为首选高级对照。若不能，核验 Turn-PPO 或 Flow-GRPO 中实现成本最低且定义清晰的一种。CM2 作为过程奖励对照候选。不得同时把多个未经验证的 adapted 版本列作“最新方法”堆入主表，也不得称 adapted baseline 为官方复现。所有偏离论文原方法的部分写入 run manifest 和论文实验设置。

文献链接： [Turn-level Credit Assignment (2025)](https://arxiv.org/abs/2505.11821)，[WebAgent-R1 (EMNLP 2025)](https://aclanthology.org/2025.emnlp-main.401/)，[MUA-RL (2025)](https://arxiv.org/abs/2508.18669)，[Turn-PPO (EACL 2026)](https://arxiv.org/abs/2512.17008)，[GTPO (ACL 2026)](https://aclanthology.org/2026.acl-long.1962/)，[CM2 (2026)](https://arxiv.org/abs/2602.12268)，[Flow-GRPO (ICLR 2026)](https://agentflow.stanford.edu/)，[ARPO (ICLR 2026)](https://openreview.net/forum?id=f7b5188c9166a72f74c457c6525b61bb0bf68a7b)，[HiRS-Agent (ACM MM 2026)](https://arxiv.org/abs/2608.30672)，[EAPO (2026)](https://arxiv.org/abs/2606.02132)。

遥感/地理空间证据： [ThinkGeo](https://arxiv.org/abs/2505.23752) 同时关注逐步执行和答案正确性；[OpenEarthAgent](https://arxiv.org/abs/2602.17665) 提供遥感/地理空间多步任务与轨迹；[GISAgentBench](https://arxiv.org/abs/2608.01645) 使用可执行参考轨迹和确定性输出评分；[GeoAgentBench](https://www.tandfonline.com/doi/full/10.1080/10095020.2026.2736957) 关注 GIS Agent 的参数执行和长流程可靠性。这些工作用于界定研究问题和评价缺口，不能替代对本项目真实失败轨迹的统计。

### 4.1 数据与共同控制

- **当前候选初始化模型**为 `tmp/agent_rl_runs/sft/qwen25_3b_current_harness_aligned_sft_20261209/merged_hf/checkpoint-1727`。训练集保留当前 23 个工具 schema、使用 train-only 验证集并规范化重复首轮问题，system prompt 与 v4-clean / matched Base 同 SHA-256。它优于旧 ckpt-148 作为新 RL 起点；但正式长预算训练前仍须完成全量 SFT test rollout、答案 judge 和固定 dev 的真实工具链验收。所有主对照组使用同一起点，并校验模型、prompt 和 tool catalog hash。
- 训练只用 OEA train split 的公开问题、输入影像/数据及工具 schema。不可把 test 的 expected tools、答案、task type 或评测指标放入 prompt、reward、retriever 或 sampler 策略。
- 固定 system prompt、工具目录、最大交互轮数、每任务 rollout 数、采样温度、token budget、optimizer、update 数、GPU 配置和服务版本。
- 固定 test 为 1162 条 OEA test task。各模型用同一 prompt、工具目录、执行器和 agent context；图像/空间服务故障单独标记。
- 本地 vLLM agent LLM 维持单 worker；GPU 感知服务按现有 lane 和服务锁规则运行。训练前测峰值显存、CPU RAM、context/token 分布，再设定正式并发。

### 4.2 主对照组

| 组别 | 初始化 | 训练 | 目的 |
|---|---|---|---|
| SFT only | 当前 harness 对齐并通过验收的 checkpoint-1727 | 不更新 | 能力起点 |
| Online GRPO | 同一 SFT | 真实工具 rollout + 轨迹级组内优势 | 必要的基础 RL 控制，判断常规在线 RL 收益 |
| GTPO-style turn-level baseline | 同一 SFT | 真实工具 rollout + 逐回合奖励/回报优势；按论文机制实现并记录差异 | 首选较新多轮 RL 对照，验证 SALC 是否超出通用 turn-level 信号 |
| SALC | 同一 SFT | 与 Online GRPO 共用轨迹奖励和采样预算，增加空间产物谱系动作级信用 | 主方法 |

Online GRPO、GTPO-style 与 SALC 应共享训练任务序列、模型提示词、真实工具环境、最终 checkpoint 选取规则、评测工具和答案 judge。需同时报告 optimizer steps、生成 tokens、完整 episodes 和真实工具调用数。GTPO-style 若未完成原文/代码审计，不得进入正式主表。

### 4.3 消融实验

按论文时间与有效信号覆盖率分阶段执行。所有消融仍使用在线真实工具交互。

| 优先级 | 消融 | 移除/替换内容 | 检验问题 |
|---|---|---|---|
| P0 | SALC → Online GRPO | 关闭全部局部产物信用，只保留共同轨迹奖励 | 方法总体收益是否超出相同优化器、数据和采样预算 |
| P0 | SALC → GTPO-style | 以通用 turn-level reward/advantage 替换 artifact-lineage advantage；终局奖励和 rollout 固定 | 空间谱系是否超出通用逐回合信用带来增益 |
| P0 | 无因果门控 | 所有工具 error 都按模型负奖励，保留相同 lineage 和采样预算 | unknown/级联错误是否是 SALC 相对 GRPO 的主要改进来源 |
| P0 | 无非局部回传 | 只保留动作自身的契约结果，不把 consumer 信号传回 producer | 早期产物动作的 credit 是否需要跨 turn 路由 |
| P1 | 无空间/类型契约 | 保留 artifact 路径和依赖边，但不计算 CRS/bounds/resolution/type compatibility | 可验证空间语义是否超出通用文件存在信号 |
| P1 | 无终止证据 | 保留执行、门控和 lineage，但移除最终答案 grounding | “工具成功但答案空泛”是否由 evidence credit 改善 |
| P1 | 无重复抑制 | 相同公开状态的每次确定性失败都按独立错误扣分 | 重复调用抑制是否减少长轨迹退化，而不压制合理重试 |
| P1 | 无动作 token 定位 | 保留局部信号统计，所有 response token 只使用基线优势 | 增益是否确由动作级信用定位产生 |
| P2 | 打乱谱系边 | 对可匹配产物依赖边做受控置换，近似保持奖励值与覆盖率分布 | 来源关系本身是否必要，而非额外密集奖励 |
| P2 | 仅 consumer vs producer-consumer 回传 | 对照只更新 consumer action 与沿已验证边回传到 producer action | 上游信用回传的独立贡献是多少 |
| P2 | 无重复任务组采样 | 同任务 K 条候选改成不同任务各一条，匹配总环境交互数 | 同状态 outcome 对照是否是局部信用成立条件 |
| 条件性 | 通用 checklist reward | 若纳入 CM2-style checklist，单独加入/移除通用过程标准，且不含 SALC 私有空间契约 | checklist 过程监督与空间产物契约各自贡献多少 |

最低优先矩阵调整为 Online GRPO、DepGPO、SALC、SALC 无因果门控、SALC 无非局部回传、SALC 无空间/类型契约。SALC 无终止证据作为下一项消融。DepGPO 是必要近邻对照，用于判断 SALC 收益是否仅来自一般依赖回溯。时间允许时加入 GTPO-style、打乱谱系边和无重复抑制。匹配 optimizer steps 时也必须报告环境交互量，不能让不同采样成本被相同步数掩盖。所有阈值只用 train/dev 冻结，不能根据 test 结果选版本。

### 4.4 训练长度与重复

旧 10-step run 不能作为正式训练结果。第一轮正式预算在修复后按有效 credit 覆盖率和资源监控确定：至少完成一个预先登记的中等规模训练阶段，并记录环境交互条数，而不只登记 optimizer steps。只有当有效 credit 组覆盖率、NaN/OOM、样本重复率及 reward 分布健康后再扩展预算。论文主模型与 vanilla GRPO 至少采用相同训练交互预算；关键主对照建议 3 个随机种子，若毕业时间只允许 1 个种子，须明确标为单次运行并以 task-level paired bootstrap 给区间，不能声称跨种子稳健。

每次训练至少保存可恢复的 sharded checkpoint、配置/依赖版本、seed、数据与 prompt hash、显存/CPU 峰值、工具调用次数、模型可控错误数、基础设施错误数、effective artifact-credit group/token 数及模型 checkpoint hash。避免 veRL/FSDP 高频导出 HuggingFace full checkpoint。

## 5. 评测指标

### 主结果

- OEA 答案准确率：固定一个答案判分模型与 prompt，报告 judge 判分和 provider/model/version。核验历史 LongCat 结果范围，禁止沿用超过 100% 的异常汇总。
- OEA 工具链指标：task completion、tool precision/recall/F1、Exact/Ordered/LCS、Table 4 AnyOr/SameO/Uni，以及按工具类别的 micro F1。
- 资源效率：每任务 agent token、真实工具调用数、时长、推理/API 成本和 OOM/timeout 数。

### 方法特定指标

- artifact producer 检出与 consumer 连接数量、谱系边 precision（抽样人工审计）、无法解析比例。
- CRS/bounds/resolution/type/time 契约检查覆盖率、通过率、失败率、unknown 比例。
- 产物链完整率、consumer 成功率、被后续使用的无效产物比例。
- action credit 覆盖率：有效 credit 组/所有 episode 组、写回 token/response token、producer 与 consumer token 分布。
- 错误分层：路径/参数/schema、产物来源/空间不匹配、重复调用、模型未完成、工具基础设施失败。OOM/服务失败不得归作策略错误。

所有模型先按相同 `task_id` 配对，再做 paired bootstrap 95% CI；答案二元判分可附 McNemar 检验。主表必须同时报告有效任务数和各类基础设施排除数，避免因失败样本选择造成偏差。

## 6. 毕业论文一章需要归档的结果和图

每个 run 下保存 `manifest.json`、训练配置、prompt/catalog/model hash、原始 rollout、完整 tool observation、artifact lineage JSONL、spatial contract JSONL、credit metrics JSONL、checkpoint 信息、评测结果、judge 明细和最终汇总表。结果目录放在 `tmp/agent_rl_runs/` 对应方法目录，论文交付图表归入仓库 `paper/` 对应目录。

建议准备以下图表：

1. **方法总览图**：策略→真实工具→产物登记/空间契约→谱系边→轨迹/局部优势→veRL update。
2. **遥感产物链案例图**：展示一条经过人工审计的输入影像、处理中间产物、契约检查和下游动作信用传播，不展示虚构结果。
3. **训练曲线**：episode reward、答案/工具成功代理指标、有效 credit 覆盖率、契约 unknown 率、KL/entropy（若框架可可靠记录）。
4. **主结果图**：SFT、Online GRPO、通过复现审计的高级 turn-level baseline、SALC 在答案准确率和工具链指标上的 task-paired 置信区间。
5. **消融图**：无空间契约、无谱系回传、无动作级优势与完整方法的对比。
6. **错误类型图**：按可归因错误与基础设施故障拆分，统计多步链中 producer/consumer 失败分布。
7. **资源—效果图**：准确率/工具质量与 token、耗时、真实工具调用成本的 Pareto 对比。

图表必须从保存的 `results/`、judge JSONL 和训练 metrics 自动生成；只绘制已完成实验，不手工补点或把训练奖励当评测准确率。

## 7. 执行顺序与验收门槛

### 阶段 0：收尾和冻结基线（部分完成）

1. ✅ 冻结已完成的旧 10 步 OEA eval 和 judge，保留为诊断记录。
2. ✅ 已确定答案 judge 使用独立后处理和 DeepSeek 统一口径。🔄 checkpoint-1727 的 DeepSeek judge 尚未启动，需等全量 eval 与覆盖率核验完成。
3. ✅ 当前训练 split 路径、格式、图像读取率、SFT system prompt 和工具 schema 已完成审计；切换训练文件后须重做。

### 阶段 1：完成核心信用信号（代码原型已完成，训练信号验收未完成）

1. ⏳ 在 sampler 中重复抽取同一训练任务形成固定 K 的组；隐藏内部 task group id，不污染模型输入与 reward。尚未由正式 batch 验证。
2. 🟡 artifact ledger 已加入内容哈希及 producer/consumer 记录；需在有效真实 episode 中验收，当前失败 run 没有 consumer。
3. 🟡 空间元数据与契约检查代码已加入；需在真实工具产物上核验 pass/fail/unknown。
4. 🟡 credit adapter 已接入 veRL 并有测试；需确认非零局部优势被策略更新消费。
5. ⛔ 尚未通过新训练 batch 验收。2026-12-08 尝试遭遇 vLLM wake-up OOM，且有效组/token 为零；先解决启动资源和信号覆盖问题，不启动长预算训练。

### 阶段 2：运行主实验和消融（尚未开始）

先完成 Online GRPO 和 SALC 同预算正式对照。GTPO 通过复现审计后加入高级对照，再跑 P0/P1 消融。每个 run 实时记录 GPU、CPU、进程、服务状态及有效 credit 指标；遇 OOM 或 Docker 故障先识别责任层，保留干净结果并按模型可控错误/基础设施错误分类。

### 阶段 3：固定测试集评测与论文图表（SALC checkpoint 尚未产生）

对所有最终 checkpoint 运行完整 1162 条 OEA test，统一 judge、统一工具栈和指标口径。完成 task-paired 统计、错误审计、表格和图，并把实际差异、失败样本、消融结论及局限同步进论文草稿。

### 正式训练启动门槛

- [ ] 用固定 dev 题覆盖 GIS、影像感知和多步产物链，按 checkpoint-1727 的非空 system prompt、23 个工具 schema 和 native tool-call 协议核对标准 harness。
- [ ] sampler 实际提供重复任务比较组，且 prompt/reward 中不含 test 标签。
- [ ] artifact producer/consumer 在真实训练日志中均非零，空间契约字段可抽样核验。
- [ ] `artifact_credit_groups > 0` 且 `artifact_credit_tokens > 0`，信用写回位置与动作 span 对齐。
- [ ] 有效信号归因率高于基础设施 unknown，训练 worker、GPU lane 和 context budget 无已知竞态。
- [x] 当前 train 数据所选文件路径已通过存在性和可读性审计。

未达到门槛时可继续修复数据/adapter 接线，不启动长预算训练，也不把结果称作 SALC。

## 8. 历史服务与 LongCat-2 状态快照（2026-12-08）

以下内容是 2026-12-08 的历史检查记录，不代表当前服务或进程状态。若需判断当前运行情况，应重新检查进程、队列和服务日志。

当时的检查确认 LongCat-2 请求来自 `promptevo_nogpu_20261208` tmux 中的 `api_bank_formal_calls_20261208` GEPA 搜索进程。队列文件 `tmp/promptevo_api_bank_experiments/formal_nogpu_queue_20261208/queue.log` 记录了 API-Bank calls 与 tool-search 两组顺序运行；检查时处于 calls 组 GEPA 搜索阶段，后续队列还包含 tool-search 组。该进程设置 `CUDA_VISIBLE_DEVICES=''`，不占用 GPU。

同一时点，Qwen OEA 训练后 watcher 停在 no-GPU lane 的本地 worker 校验错误，尚未到达其 LongCat answer judge；`qwen25_eval_cleanup_20261207` 只等待 Qwen 评测结束后清理容器，不发起 API 请求。

## 9. 重要路径

- 代码：`src/terrabox/evolution/artifact_credit_rl/`、`src/terrabox/evolution/experience_evo_rl/`
- 旧训练 run：`tmp/experience_evo_rl/qwen25_3b_artifact_credit_grpo_sft_oea_cpuoffload_20261207/`
- 旧训练关键日志：`metrics/online_episode_traces.jsonl`、`metrics/artifact_credit_metrics.jsonl`、`logs/post_train_eval.log`
- 旧评测目录：`tmp/agent_rl_runs/rl_grpo/qwen25_3b_artifact_credit_grpo_sft_oea_eval_20261207/`
- 固定 test：`data/oea_full_sft/openearth_test_tasks.json`（1162 条）
- 首选 SFT checkpoint：`tmp/agent_rl_runs/sft/qwen25_3b_current_harness_aligned_sft_20261209/merged_hf/checkpoint-1727`（须待完整 test eval 和 dev 门槛验收）
- 本计划的实现说明：`artifact_credit_rl/README.md`

## 10. 微调算法对照与近期论文核对（2026-12-11）

“LoRA SFT 配对实验”原先指固定同一批任务和模型，只改变监督轨迹的 observation 来源。这是数据来源对照，不是微调算法对照。若研究 LoRA、DoRA 等算法，应固定训练样本、system prompt、工具 schema、训练 token/epoch、随机种子和评测 harness，只改变微调算法配置。

近期论文常见的参数高效微调对照包括 Full fine-tuning、LoRA、QLoRA、DoRA、PiSSA、AdaLoRA、LoftQ，以及论文提出的新适配器。GroundLM 2026 workshop 在 Qwen2.5-1.5B/7B 和 Llama-3-8B 上比较 LoRA、QLoRA、DoRA、PiSSA、LoftQ、AdaLoRA，使用统一训练预算和三个随机种子。[论文](https://aclanthology.org/2026.groundlm-1.91/)

NeurIPS 2025 的 CrossSpectra 将 Full fine-tuning、LoRA 及多种 PEFT 变体列为比较背景；EMNLP 2025 的 TASO 在 Qwen2.5-3B 等小模型上与标准 LoRA 对照。它们支持“强基线与新增适配器需在相近可训练参数量和任务设置下比较”，不能据此推出某一种方法普遍最优。[CrossSpectra](https://proceedings.neurips.cc/paper_files/paper/2025/file/cefd66867df56c214b19654ca4a35b61-Paper-Conference.pdf) [TASO](https://aclanthology.org/2025.emnlp-main.1157/)

对于当前 OEA 工具调用 SFT，建议把 LoRA 作为已运行基线，优先增加 DoRA 和 PiSSA 两个适配器对照，并将 QLoRA 作为显存/吞吐对照。Full fine-tuning 只有在硬件配置、训练预算和稳定性可复现时再列入，不宜只为凑方法数而放入。建议同一 Qwen2.5-3B base、同一当前 harness 训练集、相同 prompt/schema、相近 rank 与目标模块、相同 token 预算和三种子；每个模型都使用同一套固定 OEA test rollout 与 DeepSeek judge。SFT 适配器对照回答“如何监督微调”，Online GRPO/GTPO-style/SALC 对照回答“如何做强化学习”，两者应分别报告。

## 11. SALC OOM 复盘与 watcher 接续状态

2026-12-08 的旧 SALC 启动日志显示两阶段资源故障。vLLM 初始化时先用 `gpu_memory_utilization=0.25`，日志明确报 `No available memory for the cache blocks`；提高到 `0.4` 后 engine 可启动，但在 vLLM `wake_up` 恢复 CUDA memory pool 时触发 `CUDA Error: out of memory at /workspace/csrc/cumem_allocator.cpp:112`。该配置把 FSDP actor 与 vLLM rollout colocate 在两张 3090 上，启用 sleep/wake，并为 vLLM 配置 16K max model length、16K batched tokens、LoRA 和每条样本 8K response。证据指向 vLLM cache 预算不足及 colocated actor/wake-up 时显存重新映射冲突，不能概括成单纯“显卡不够”或归因给模型；旧 run 使用的是 checkpoint-148。

2026-12-10 的 checkpoint-1727 单步闭环改用 TP=2 和 `gpu_memory_utilization=0.2`，成功完成一次 rollout、优化器步骤和分片 checkpoint 保存，因此说明当前 SFT 模型与 veRL 的最小更新路径可启动。但两条轨迹 reward 都为 -1，GRPO 优势为 0，产物 producer/consumer 和 artifact credit 均为 0。交接记录确认外部 OSM TLS 链路失败，并有模型自行编造且数据记录未声明的 DIOR 文件路径。这不是有效 SALC 训练结果，也不能作为方法效果或 OOM 已解决的证据。

当前 `post_train_eval.sh` watcher 只串接 SFT 全量 eval、覆盖率核验和 DeepSeek judge，没有接 RL 队列。评测仍运行在本地 vLLM GPU0 上，随后还须完成 judge。RL 接续必须在 eval 与 judge 成功后检查固定 dev 的真实工具成功率、OSM/STAC 链路、任务输入和空间产物信用；通过后依次运行同起点的 Online GRPO、SALC，再进入通过复现审计的 GTPO-style 与消融。若工具/API 故障或有效 credit 为零，watcher 应保存失败阶段并暂停后续正式训练，不能将短测自动升级为主实验。

