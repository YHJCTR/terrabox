# Qwen2.5-3B 在 OEA 上的横向对比

初始横向表核查日期为 2026-12-08。这里的 **Base** 指未做本项目 SFT 或 RL 的 **Qwen2.5-3B-Instruct**。已核对下表各组的结果文件，覆盖同一批 1,162 个 OEA test 任务 ID。2026-12-11 新增经 harness 对齐的冷启动 LoRA SFT 完整评测及 DeepSeek 判分。

## 答案和工具链指标

| 模型或训练方法 | 普通答案准确率 | 生成／展示得分 | 工具集合 F1 | 工具多重集合 F1 | 工具序列完全匹配率 | GIS 类工具 F1 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-3B-Instruct Base | 10.55% | 33.10% | 51.42% | 44.96% | 7.06% | 63.34% |
| Real-replayed SFT · ckpt-148 | **13.16%** | 38.73% | 28.51% | 21.80% | 3.79% | 0.22% |
| Swift GRPO · ckpt-1900 | 10.48% | 38.73% | 51.02% | 45.14% | 6.28% | 63.82% |
| Swift RLOO · ckpt-1900 | 10.14% | 33.10% | 51.91% | 45.48% | 7.23% | 63.70% |
| Swift REINFORCE++ · ckpt-1900 | 9.35% | 38.73% | **51.97%** | 45.22% | 6.28% | 64.01% |
| Real-replayed SFT → veRL 10 步 · 诊断版 | 11.81% | **40.85%** | 28.57% | 21.89% | 3.61% | 0.44% |
| 历史冷启动 SFT · ckpt-1817 | 3.43% | 8.45% | 16.88% | 15.60% | 5.25% | 34.49% |
| Swift GRPO + ExperienceEvo v4-clean · 推理时注入经验（Qwen，DeepSeek judge） | 7.90% | 21.83% | 51.37% | 43.00% | 6.37% | 59.65% |
| Base + ExperienceEvo v4-clean · 推理时注入经验（Qwen，DeepSeek judge） | 8.68% | 24.65% | 51.56% | 42.98% | 5.94% | 60.08% |
| Current-harness LoRA SFT · ckpt-1727 · 2026-12-11 | 20.50% | 43.66% | 63.53% | 61.62% | 37.01% | 88.26% |

普通答案按 1,020 条任务计算。Qwen Base、各 Swift RL、veRL 与 current-harness LoRA SFT 使用 `deepseek-v4-flash` judge；生成／展示类 142 条采用最后工具匹配和执行状态的规则评分。Base 的工具指标由原始轨迹用当前 `rollout_report.summarize_rows` 重算，其余取各实验的 `metrics_summary.json`，答案得分来自各自的 `answer_acc_deepseek.json`。LongCat Base 与 ExperienceEvo 的原始 OEA 评测使用 `LongCat-2.0` 自评，结果为 49.67%/66.20% 与 49.32%/76.06%，不能与 DeepSeek judge 的 Qwen 行当作同一 judge 口径直接排名。先前将 DeepSeek 重判的 Qwen+ExperienceEvo 子实验分数用于代表 LongCat 的表述有误，已在此明确区分。新增 SFT 指标来自完整 1,162 条当前 OEA test，使用 `standard` native Hermes 工具协议、训练时同一 system prompt、上下文 24,576、最大 completion 4,096、15 轮及全部 23 个工具；旧 Real-replayed SFT 与 veRL 10 步行是不同 checkpoint、不同工具协议或上下文设置，不能和新行混称同一 SFT。

## 运行表现

| 模型或训练方法 | Runner success | 至少一次工具错误 | 触及轮次上限 | 同一工具连续调用 ≥4 次的任务 | 工具调用／题 | Tokens／题 | 秒／题 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 71.86% | 48.45% | 1.98% | 109 | 3.84 | 36,198 | 102.11 |
| Real-replayed SFT | 37.52% | 47.93% | 26.33% | 604 | 7.98 | 57,853 | 53.34 |
| Swift GRPO | 70.65% | 49.74% | 2.07% | 92 | 3.75 | 35,608 | 103.65 |
| Swift RLOO | 72.72% | 48.19% | 2.15% | 96 | 3.90 | 36,557 | 96.20 |
| Swift REINFORCE++ | 72.03% | 48.11% | 1.98% | 101 | 3.72 | 34,812 | 94.64 |
| veRL 10 步诊断版 | 37.87% | 50.17% | 26.42% | 604 | 8.05 | 57,669 | 32.25 |
| 历史冷启动 SFT | 24.61% | 6.20% | 0.17% | 7 | 0.79 | 11,899 | 26.80 |
| Swift GRPO + ExperienceEvo v4-clean | 73.75% | 34.17% | 1.29% | 77 | 3.63 | 42,081 | 86.30 |
| Base + ExperienceEvo v4-clean | 74.44% | 37.69% | 0.95% | 94 | 3.60 | 41,795 | 65.37 |
| Current-harness LoRA SFT · ckpt-1727 | 79.43% | 11.96% | 1.03% | 50 | 3.46 | 31,928 | 32.68 |

- Runner success 取轨迹的 `success` 标记。普通答案正确性看 DeepSeek 判分。同一工具连续调用可以包含参数不同的有效操作，计数用于定位轨迹。
- 当前 SFT 的普通答案得分最高，但工具集合 F1 比 Base 低 22.90 个百分点，GIS 类工具 F1 低 63.12 个百分点。两个 real-replayed SFT 系模型各有 604 条任务触发连续调用统计，约四分之一任务触及轮次上限。
- 三种 Swift RL 的工具集合 F1 与 Base 相差 −0.40 至 +0.56 个百分点。答案和生成／展示的配对区间见下文。
- Base 和 Swift RL 使用原生工具调用协议。Real-replayed SFT 和 10 步诊断版使用同一份训练提示词与 `sft-json`，评测上下文分别为 24,576 和 16,384 tokens。历史运行还存在提示词、运行版本与服务条件差异，跨组分差不能直接归因到训练算法。

## 低指标分别发生在哪

| 检查项 | Real-replayed SFT | veRL 10 步 | Swift GRPO |
|---|---:|---:|---:|
| 659 条含预期 GIS 工具的任务中，有实际 GIS 调用 | 1 | 2 | 582 |
| 同一批任务中，首个实际调用为 GIS | 0 | 1 | 560 |
| 1,162 条任务中，同一工具连续调用至少 4 次 | 604 | 604 | 92 |

- **ckpt-148 的训练覆盖有明确缺口。** 按训练 manifest 指向的 `replayed_sft_offline_full_20261004/train.jsonl`，解析 assistant JSON 的 `actions`，1,179 条监督样本全部以 `geo_perception.*` 开头，其中 1,080 条（91.6%）以 `instructsam` 开头，GIS 调用监督为零。评测的完整 catalog 已开放 GIS 工具。在 Big Basin 的 NBR 变化题 `oea_test_106` 中，两个 SFT 系模型主要调用感知与计算工具，Swift GRPO 调用了 `compute_index_change → add_index_layer → show_index_layer`。这是训练覆盖与实际路由偏差一致的证据，仍需固定 checkpoint 的协议和消息对照来量化 harness 影响。
- **历史 ckpt-1817 的主要症状是工具未执行。** 824/1,162 条轨迹没有工具执行记录，其中 344 条的最终文本含 `<tool_call>`。旧 watcher 使用当时的 standard 默认协议，缺少显式协议和 rollout contract 记录。应先用原始输出复查标签、参数 schema 与 parser，再决定哪些属于工具协议失败。工具错误率低同时伴随调用数极少。
- **veRL 10 步继承了 SFT 的 GIS 路由问题。** 两组使用相同的 SFT prompt SHA-256 与 `sft-json` 评测协议，但上下文窗口为 24,576 对 16,384，两组结果均未记录显式 overflow。旧 run 没有有效局部信用组，且只有约 20 条训练轨迹。

## Swift RL 的收益与训练信号

| 配对对照 | 普通答案差值（95% CI，百分点） | 生成／展示差值（95% CI，百分点） |
|---|---:|---:|
| Swift GRPO vs Base | −0.08 [−2.03, +1.87] | +5.63 [−2.11, +13.38] |
| Swift RLOO vs Base | −0.42 [−2.29, +1.47] | 0.00 [−7.75, +7.75] |
| Swift REINFORCE++ vs Base | −1.20 [−3.16, +0.72] | +5.63 [−2.82, +13.38] |
| veRL 10 步 vs Real-replayed SFT | −1.35 [−3.53, +0.76] | +2.11 [−4.93, +9.86] |

按相同 task ID 对原始分数做配对 bootstrap（10,000 次，seed 42，普通答案 1,020 条、生成／展示 142 条）。区间均跨零。每种方法只有一份 checkpoint，区间反映测试题采样波动。

- **过程奖励与任务正确性没有对齐。** 三种 Swift 训练都使用 `terrabox_oea` 的 Gym reward。奖励看工具是否成功、是否报错、是否有产物标记，可给选错但执行成功的工具正分。奖励缺少答案正确性、空间产物兼容性与有效终止的判定。调用数惩罚在超过 8 次时才生效，训练上限为 6 轮，常规单调用每轮触发不到。
- **训练生成经常被标记裁切。** 三组启动配置均为每题两条轨迹、6 轮、`max_completion_length=128`。按各版本 `logging.jsonl` 的训练日志行均值，GRPO 最后恢复段 v4 的 `completions/clipped_ratio` 为 65.38%，RLOO 为 67.91%，REINFORCE++ 为 68.12%。GRPO v4 的 `frac_reward_zero_std` 为 6.52%，另外两组约为 0.03%。两候选限制了比较范围，日志支持优先查裁切和奖励质量；目前缺少改变预算或奖励后的因果对照。

## veRL 需要对齐的训练链路

Swift GRPO ckpt-1900 已验证真实工具链。其 Swift **训练**走 compact prompt 与 Gym 文本动作解析，历史 **评测**走 native Hermes。旧 veRL **训练**走 SFT JSON actions 与 user 角色的工具 observation，两者共享真实执行器和摘要基础逻辑，但消息模板、计划重问与终止逻辑、轮次和生成预算均有差异。旧 veRL 以整段 response IDs 长度传入奖励，Swift 结束时传最终文本词数或 0。veRL 在线 loop 已填入 `reward_score`，因此配置中的异步 reward 函数不能用来推定实际在线奖励。

已修正当前 veRL 适配器中的工具观察前缀，将字面 `\n` 改为与 SFT/eval 一致的实际换行。完整对齐还需用同一批 dev 题核验实际工具目录、输入路径和文件别名解析、执行结果、下一轮模型看到的 observation、合法终止与上下文预算。优先看首个 GIS 调用和有效产物复用。对可以执行的重复调用保留为模型轨迹，仅在原始输出、解析或消息回填证实异常时归为 harness 问题。正式试验用同一合格起点、同一协议及预算运行 veRL vanilla GRPO 与 SALC-GRPO，用真实 producer/consumer 和有信号的 group/token 验证局部信用参与更新。

2026-12-08 增补的 ckpt-148 dev rollout 覆盖 12 个 train-split 题，其中 8 个无图任务实际运行，4 个影像任务因本轮只启动 `gpu-class=nogpu` 被跳过。已运行的 8 题中 4 题触及 14 轮上限，工具序列指标很低；其中至少 4 条 GIS 轨迹先调用 InstructSAM、随后在工具明确报错后继续使用虚构的 `/data1/yuhongjie2/OpenEarthAgent/data/train_images/dior_12442.jpg`，并反复调用 solver。该路径不在题目提供的文件清单中，且这些题没有图像输入，证据指向策略幻觉和错误恢复失败，不是路径 alias 解析错误。此小样本只用于定位问题，不能当成完整 dev 基线或统计结论。完整训练集引用的 11,687 个图像文件存在性检查无缺失。

代码审计确认自定义工具循环会将 `terrabox_action_events` 作为对象数组带入 veRL 的 `non_tensor_batch`；driver-side adapter 读取事件，以相同状态的不同 rollout outcome 计算局部优势，再写回 `advantages` 与 `returns`，仅更新动作 span 中 `response_mask=1` 的位置。相关 parser、credit 和 adapter 单测为 20 项通过。运行时仍需检查每批 `artifact_credit_groups`、`artifact_credit_tokens` 是否非零，以及 producer/consumer 边和空间契约信号是否真实出现。

正式对照前还需解决训练与 eval 的预算差异。当前 veRL 默认 `max_prompt_length=8192`、`max_response_length=4096`、vLLM `max_model_len=10240`，而同题评测使用 24,576 上下文及每次 completion 最多 4,096 tokens。多轮工具 observation 也会占用 veRL 的总 response 序列长度。因此旧训练预算不能视为与 Swift GRPO 或正式 eval 对齐；应先按真实训练 prompt/轨迹长度分布设定能运行的共同预算，并在 manifest 中明确记录。

## 10 step 是什么

这里指 veRL 的 **10 个训练迭代**，由 `trainer.total_training_steps=10` 指定，最后保存并导出 `checkpoint-10`。起点是 SFT ckpt-148。每个迭代取 1 个训练任务（`data.train_batch_size=1`），由当前策略采样 2 条多轮轨迹（`rollout.n=2`）。模型实际调用 Terrabox 工具、读取返回并继续决策，随后 veRL 根据奖励和组内优势更新策略。主训练共采样约 20 条轨迹，日志另有 1 条轨迹，与 veRL 在最后一轮执行验证的行为一致。

训练 step 与单条轨迹里的工具调用轮次是两个计数。训练结束后，固定 1,162 条 OEA test 是单独评测，也不会增加训练步数。该 run 的 10 条信用指标中，`artifact_credit_groups` 与 `artifact_credit_tokens` 都为 0。这个 checkpoint 用于记录当时在线训练链路的表现，新版 SALC-GRPO 的局部信用效果仍待真实训练检验。

## 结果来源

以下为仓库根目录下的结果目录，可查逐条 `results/` 和 DeepSeek 判分文件。

| 实验 | 路径 |
|---|---|
| Base | `tmp/trajectories/A_Base_3B_standard_20260903/standard/` |
| Real-replayed SFT | `tmp/agent_rl_runs/sft/qwen25_3b_replayed_sft_oea_full_catalog_fixed_20261008/` |
| Swift GRPO | `tmp/agent_rl_runs/rl_grpo/qwen25_3b_swift_grpo_ckpt1900_oea_standard_eval_tok24576_stable3_20260914/` |
| Swift RLOO | `tmp/agent_rl_runs/rl_grpo/qwen25_3b_swift_rloo_ckpt1900_oea_standard_eval_tok24576_20260923/` |
| Swift REINFORCE++ | `tmp/agent_rl_runs/rl_grpo/qwen25_3b_swift_reinforcepp_ckpt1900_oea_standard_eval_tok24576_20260928/` |
| veRL 10 步评测 | `tmp/agent_rl_runs/rl_grpo/qwen25_3b_artifact_credit_grpo_sft_oea_eval_20261207/` |
| veRL 10 步训练 | `tmp/experience_evo_rl/qwen25_3b_artifact_credit_grpo_sft_oea_cpuoffload_20261207/` |
| 历史冷启动 SFT | `tmp/agent_rl_runs/sft/qwen25_3b_sft_coldstart_ckpt1817_oea_standard_eval_tok24576_20260917/` |
| Swift GRPO + ExperienceEvo | `tmp/agent_rl_runs/rl_grpo/qwen25_3b_swift_grpo_ckpt1900_experience_evo_v4clean_eval_tok24576_20260915/` |
| Base + ExperienceEvo | `tmp/agent_rl_runs/base_expevo/qwen25_3b_base_experience_evo_v4clean_eval_tok24576_after_sft_20260917/` |

Base + ExperienceEvo 的 manifest 指向原始 Instruct 模型。`after_sft` 表示该评测排在冷启动 SFT 评测之后。
