# 科研绘图 Skill 重绘预览总清单（共 28 张可编辑矢量 SVG，未覆盖正式论文图）

本目录存放使用 `academic-diagram` 与 `scientific-visualization` 两个科研绘图 Skill 绘制的全套 **28 张可编辑矢量 `<svg>` 图表**（其中图 4-7 `B6` 已合入论文，其余 27 张均可在 **[`../图表候选总览/图库总览_浏览器打开选图.html`](../图表候选总览/图库总览_浏览器打开选图.html)** 与 **[`../图表候选总览/图库对比选图册_直接打开看大图.pdf`](../图表候选总览/图库对比选图册_直接打开看大图.pdf)** 中与当前论文版并排逐张对比挑选）。

- **可编辑性**：所有 SVG 均由原生 `<rect>`、`<polygon>`、`<path>`、`<line>`、`<circle>`、`<text>` 与 `<g>` 组装（**未将文字转曲栅格化**），可直接导入 Adobe Illustrator、Inkscape、Figma、draw.io 或 PowerPoint（插入 SVG → 转换为形状）进行二次精细修改。
- **目录结构**：
  - `academic_diagram_v2/`：14 张架构图与机制示意图可编辑 SVG（`A1_v2` 至 `A14_v2`）
  - `previews_v2/`：上述 14 张架构与示意图的高清 PNG 预览
  - `scientific_visualization/`：14 张定量统计与实验图可编辑 SVG（`B1` 至 `B13`，附完整数据溯源 `provenance_manifest.json`）
  - `previews/`：上述定量统计图的高清 PNG 预览

---

## 一、`academic-diagram` 架构图与机制示意图 V2（共 14 张，含本次新补齐 9 张）

严格对照 CVPR / ICLR / ICCV / ICML / NeurIPS / RSS 2025–2026 顶会原图设计文法绘制，纯白画布、宋体/衬线学术排版、有含义的几何形状与真实遥感缩略图，并通过逐图高清渲染查线消除连线交叉与压字；同时将原论文中的 3 张不可编辑 AI 位图（图 1-3、图 2-4、图 4-1）全部替换为 100% 可编辑矢量 SVG。

| 编号 | 对应论文图号与主题 | 对标顶会参考图 | 预览与可编辑矢量源 |
|---|---|---|---|
| **A6-V2** 🆕 | **图 1-2** 遥感智能体与自进化发展脉络 | `16 FLAIR` + `04 MambaVision` | [PNG](previews_v2/A6_v2_research_landscape.png) · [SVG](academic_diagram_v2/A6_v2_research_landscape.svg) |
| **A7-V2** 🆕 | **图 1-3** 端到端遥感 VLM 与工具智能体对比 | `03 Janus` + `25 Pi0` | [PNG](previews_v2/A7_v2_vlm_vs_agent.png) · [SVG](academic_diagram_v2/A7_v2_vlm_vs_agent.svg) |
| **A1-V2** | **图 1-4** 本文研究内容与全篇技术路线总图 | `07 DrivoR` + `04 MambaVision` | [PNG](previews_v2/A1_v2_roadmap_drivorstyle.png) · [SVG](academic_diagram_v2/A1_v2_roadmap_drivorstyle.svg) |
| **A11-V2** 🆕 | **图 2-1** RRF 倒数排序融合与经验贝叶斯收缩原理 | `24 TabICL` + Efron–Morris 平行轴 | [PNG](previews_v2/A11_v2_rrf_eb_basics.png) · [SVG](academic_diagram_v2/A11_v2_rrf_eb_basics.svg) |
| **A8-V2** 🆕 | **图 2-4** 四类典型遥感任务工具链与跨步数据传递 | `09 CUT3R` + `16 FLAIR` | [PNG](previews_v2/A8_v2_multimodal_chains.png) · [SVG](academic_diagram_v2/A8_v2_multimodal_chains.svg) |
| **A12-V2** 🆕 | **图 2-5** 多轮交互与空间容器数据状态更新时序 | `09 CUT3R` 持久状态主轴 | [PNG](previews_v2/A12_v2_task_sequence.png) · [SVG](academic_diagram_v2/A12_v2_task_sequence.svg) |
| **A2-V2** | **图 2-6** DSTE 单步经验提取、双路检索与排序框架 | `02 SAM 2`（ICLR 2025 Fig.3） | [PNG](previews_v2/A2_v2_dste_sam2style.png) · [SVG](academic_diagram_v2/A2_v2_dste_sam2style.svg) |
| **A13-V2** 🆕 | **图 2-7** 转移族与工具双层经验表示及贝叶斯平滑 | `15 COSMOS` + Okabe-Ito 收缩曲线 | [PNG](previews_v2/A13_v2_hierarchical_smoothing.png) · [SVG](academic_diagram_v2/A13_v2_hierarchical_smoothing.svg) |
| **A9-V2** 🆕 | **图 2-8** 多模态遥感工具执行环境与容器化运行框架 | `25 Pi0` + `01 VGGT` | [PNG](previews_v2/A9_v2_rs_agent_platform.png) · [SVG](academic_diagram_v2/A9_v2_rs_agent_platform.svg) |
| **A14-V2** 🆕 | **图 2-15** 任务 1165 与任务 188 真实多轮轨迹对比 | `21 LLaDA` 并行步骤条 | [PNG](previews_v2/A14_v2_rollout_comparison_case.png) · [SVG](academic_diagram_v2/A14_v2_rollout_comparison_case.svg) |
| **A3-V2** | **图 3-5** TDPE 两阶段轨迹诊断与回归门控框架 | `14 TokenFlow`（CVPR 2025 Fig.3） | [PNG](previews_v2/A3_v2_tdpe_tokenflowstyle.png) · [SVG](academic_diagram_v2/A3_v2_tdpe_tokenflowstyle.svg) |
| **A10-V2** 🆕 | **图 4-1** PEFT 微调结构（LoRA/DoRA/PiSSA）与 PPO/GRPO 对比 | `24 TabICL` + `15 COSMOS` | [PNG](previews_v2/A10_v2_peft_rl_basics.png) · [SVG](academic_diagram_v2/A10_v2_peft_rl_basics.svg) |
| **A4-V2** | **图 4-2** SDCA 空间数据依赖强化学习总体架构 | `01 VGGT`（CVPR 2025 Fig.2） | [PNG](previews_v2/A4_v2_sdca_vggtstyle.png) · [SVG](academic_diagram_v2/A4_v2_sdca_vggtstyle.svg) |
| **A5-V2** | **图 4-3** 遥感面积测算依赖信用回传与动作区间掩码 | `23 Timer-XL` + `21 LLaDA` | [PNG](previews_v2/A5_v2_credit_lladatimerstyle.png) · [SVG](academic_diagram_v2/A5_v2_credit_lladatimerstyle.svg) |

---

## 二、`scientific-visualization` 定量统计与实验图（共 14 张，含本次新补齐 7 张）

全套采用经 `palette_audit.py` 审计的 **`Okabe-Ito on white` 色盲安全色板**（WCAG 图形对比度 $\ge 3.06:1$），结合**斜纹/网格纹理、点型与实虚线多重冗余编码**，柱状图严格保持零基线，非零区间采用合规 Cleveland 森林图，并用共享横轴对齐面板消除易混淆的双纵轴。

| 编号 | 对应论文图号与主题 | 科研可视化规范要点 | 预览与可编辑矢量源 |
|---|---|---|---|
| **B7** 🆕 | **图 2-2** OpenEarthAgent 数据集模态、步数与长尾分布 | 全中文统一排版 + 测试集斜纹冗余 + 去双纵轴长尾分界 | [PNG](previews/B7_fig2_2_dataset_statistics.png) · [SVG](scientific_visualization/B7_fig2_2_dataset_statistics.svg) |
| **B1** | **图 2-9** 八种方法 Token 效率前沿与循环/触顶抑制 | 零基线坐标 + Pareto 占优区 + 斜纹双编码 | [PNG](previews/B1_fig3_7_pareto_efficiency.png) · [SVG](scientific_visualization/B1_fig3_7_pareto_efficiency.svg) |
| **B8** 🆕 | **图 2-10** 逐任务配对增益分布与胜负统计 | 精确分离 `0.0` 持平柱（395 题）+ 退化斜纹冗余 | [PNG](previews/B8_fig3_3_paired_delta_dist.png) · [SVG](scientific_visualization/B8_fig3_3_paired_delta_dist.svg) |
| **B9** 🆕 | **图 2-11** 按参考链路长度分层的 95% CI 增益森林图 | 四类点型冗余编码 + 95% 非参数 Bootstrap 置信区间 | [PNG](previews/B9_fig3_4_chain_length_forest.png) · [SVG](scientific_visualization/B9_fig3_4_chain_length_forest.svg) |
| **B10** 🆕 | **图 2-12** 各决策步位推荐覆盖率、采纳率与活跃样本数 | 消除双纵轴混叠，改为共享步位横轴的上下对齐双面板 | [PNG](previews/B10_fig3_6_step_adoption_curve.png) · [SVG](scientific_visualization/B10_fig3_6_step_adoption_curve.svg) |
| **B2** | **图 2-13** DSTE 组件消融、联合变化矩阵与模态分层 | 零基线分组柱 + 含“+终局答案校验”完整消融 | [PNG](previews/B2_fig3_5_dste_ablation_modality.png) · [SVG](scientific_visualization/B2_fig3_5_dste_ablation_modality.svg) |
| **B11** 🆕 | **图 2-14** 经验库 803 转移族构成、长尾支持度与风险校准 | 全中文排版 + 去双轴单轴风险率并直标各档 $n$ | [PNG](previews/B11_fig3_8_store_qnr_calibration.png) · [SVG](scientific_visualization/B11_fig3_8_store_qnr_calibration.svg) |
| **B3** | **图 3-6** TDPE 跨五基准表现与最差单域稳定性 | Cleveland 差值点图 + 平均排名散点 | [PNG](previews/B3_fig4_3_tdpe_cross_benchmark.png) · [SVG](scientific_visualization/B3_fig4_3_tdpe_cross_benchmark.svg) |
| **B12** 🆕 | **图 3-7** StableToolBench 严格划分与 API-Bank 三种子消融 | 统一 TDPE 命名 + 将子图 b 截断柱图升级为均值±SD森林图 | [PNG](previews/B12_fig4_6_promptevo_multiseed.png) · [SVG](scientific_visualization/B12_fig4_6_promptevo_multiseed.svg) |
| **B4** | **图 4-4** Qwen2.5-3B 不同微调与常规在线 RL 对比 | 零基线纹理分组柱 + 95% Wilson CI 森林图 | [PNG](previews/B4_fig5_3_qwen3b_sft_rl.png) · [SVG](scientific_visualization/B4_fig5_3_qwen3b_sft_rl.svg) |
| **B13** 🆕 | **图 4-5** SFT-LoRA、DoRA 与 PiSSA 1,727 步收敛对比 | $\log_{10}$ 对数损失 + 线型/空心验证符号冗余 + 末段放大 | [PNG](previews/B13_fig5_5_sft_training_curves.png) · [SVG](scientific_visualization/B13_fig5_5_sft_training_curves.svg) |
| **B5a** | **图 4-6** SDCA 在线 946 步训练动态与机制活跃度 | 去双轴四宫格 + 同序列配对增益 | [PNG](previews/B5a_fig5_6_sdca_hard946_scivis.png) · [SVG](scientific_visualization/B5a_fig5_6_sdca_hard946_scivis.svg) |
| **B6** | **图 4-7** 五种同起点在线 RL 对比与视觉交付完成率（已在用） | 零基线斜纹冗余 + 全量测试集交付分解 | [PNG](previews/B6_fig5_8_sdca_credit_ladder_and_delivery.png) · [SVG](scientific_visualization/B6_fig5_8_sdca_credit_ladder_and_delivery.svg) |
| **B5b** | **图 4-8** 局部信用融合权重 $\lambda$ 敏感性曲线 | 四线四型四符号冗余编码 | [PNG](previews/B5b_fig5_7_sdca_lambda_scivis.png) · [SVG](scientific_visualization/B5b_fig5_7_sdca_lambda_scivis.svg) |
