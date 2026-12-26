# 科研绘图 Skill 重绘预览清单（未替换正式论文图）

本目录存放使用新安装的两个科研绘图 Skill（`academic-diagram` 与 `scientific-visualization`）重新绘制的 **11 张核心论文图表预览版**。所有文件均隔离存放于本目录，**未修改 `figures_v2/` 及任何正式论文 `.typ` 源码**。

- **可编辑矢量源（SVG）**：
  - 架构与机制图（5 张）：`academic_diagram/`
  - 量化实验图（6 张）：`scientific_visualization/`（附完整数据溯源清单 `provenance_manifest.json`）
- **高清 PNG 预览**：`previews/`（可直接打开逐张对比）

---

## 一、`academic-diagram` 顶会原图风架构图 V2（去 AI 味重绘版，推荐优先看这一版）

针对首版“嵌套圆角卡片 + 胶囊徽章 + 框内长文字”导致 AI 仪表盘味偏重的问题，V2 严格对照 `01 VGGT`、`02 SAM 2`、`07 DrivoR`、`14 TokenFlow`、`21 LLaDA` 与 `23 Timer-XL` 原图彻底重写：
- **去掉全部外层虚线大框、胶囊标签、编号圆圈和框内长句**，回归纯白留白画布 + 宋体/衬线学术排版；
- **嵌入本仓库真实遥感影像与 GIS 出图缩略图**（光学桥梁、SAR 舰船、机场检测框、GIS 矢量距离图）；
- **每张图独立匹配对应顶会原图的视觉语法**（如 SAM 2 无边框渐变叠层、VGGT 居中虚线双柱、TokenFlow 9 槽竖向码本、LLaDA 交叉掩码条）。

| 编号 | 对应论文原图 | 直接对标顶会原图 | V2 预览与可编辑 SVG |
|---|---|---|---|
| **A1-V2** | 图 1-3 总体研究路线 | `07 DrivoR` + `04 MambaVision` | [PNG](previews_v2/A1_v2_roadmap_drivorstyle.png) · [SVG](academic_diagram_v2/A1_v2_roadmap_drivorstyle.svg) |
| **A2-V2** | 图 2-6 DSTE 方法框架 | `02 SAM 2`（ICLR 2025 Fig.3） | [PNG](previews_v2/A2_v2_dste_sam2style.png) · [SVG](academic_diagram_v2/A2_v2_dste_sam2style.svg) |
| **A3-V2** | 图 3-5 TDPE 两阶段框架 | `14 TokenFlow`（CVPR 2025 Fig.3） | [PNG](previews_v2/A3_v2_tdpe_tokenflowstyle.png) · [SVG](academic_diagram_v2/A3_v2_tdpe_tokenflowstyle.svg) |
| **A4-V2** | 图 4-2 SDCA 总体框架 | `01 VGGT`（CVPR 2025 Fig.2） | [PNG](previews_v2/A4_v2_sdca_vggtstyle.png) · [SVG](academic_diagram_v2/A4_v2_sdca_vggtstyle.svg) |
| **A5-V2** | 图 4-3 依赖回传与掩码 | `23 Timer-XL` + `21 LLaDA` | [PNG](previews_v2/A5_v2_credit_lladatimerstyle.png) · [SVG](academic_diagram_v2/A5_v2_credit_lladatimerstyle.svg) |

---

## 一（旧）、`academic-diagram` 首版草稿（已保留对比）

遵循 `academic-diagram` 规范：实际审阅 2025–2026 顶会原图（CVPR / ICLR / NeurIPS）后提取设计文法，采用短标签、有含义的图形语言（分层叠放、色块阵列、虚线分区、掩码矩阵）、克制低饱和配色与正交端口连线，并逐张渲染复查精修。

| 编号 | 对应论文原图 | 参考顶会原图 | 核心精修亮点 | 预览与矢量源 |
|---|---|---|---|---|
| **A1** | 图 1-3 总体研究路线图（`fig1_3`） | `04 MambaVision` + `27 MoGe` | 顶部“空间数据状态”统一主轴 + 三章浅色分区 + 底部演化尺度轴 | [PNG](previews/A1_fig1_3_thesis_roadmap.png) · [SVG](academic_diagram/A1_fig1_3_thesis_roadmap.svg) |
| **A2** | 图 2-6 DSTE 方法框架（`fig3_1`） | `02 SAM 2` + `09 CUT3R` | 透明叠放状态栈 + 梯形指纹编码器 + 顶部轻色离线经验库回路 | [PNG](previews/A2_fig3_1_dste_framework.png) · [SVG](academic_diagram/A2_fig3_1_dste_framework.svg) |
| **A3** | 图 3-5 TDPE 方法框架（`fig4_1`） | `14 TokenFlow` + `27 MoGe` | 阶段一/二上下分区 + 9 类结构化补丁阵列 + 配对差分与双分支门控 | [PNG](previews/A3_fig4_1_tdpe_framework.png) · [SVG](academic_diagram/A3_fig4_1_tdpe_framework.svg) |
| **A4** | 图 4-2 SDCA 总体框架（`fig5_1`） | `01 VGGT` + `21 LLaDA` | $G=4$ 轨迹阵列 + 无标注空间校验依赖图 + 二值动作掩码更新闭环 | [PNG](previews/A4_fig5_1_sdca_framework.png) · [SVG](academic_diagram/A4_fig5_1_sdca_framework.svg) |
| **A5** | 图 4-3 依赖回传与掩码（`fig5_2`） | `23 Timer-XL` + `21 LLaDA` | 四类错因门控 DAG（含屏蔽闸门）+ 逐列对齐的 Token 掩码与优势条 | [PNG](previews/A5_fig5_2_sdca_credit_dag.png) · [SVG](academic_diagram/A5_fig5_2_sdca_credit_dag.svg) |

---

## 二、`scientific-visualization` 量化实验图（6 张）

遵循 `scientific-visualization` 规范：全套采用经 `palette_audit.py` 核验的 **`Okabe-Ito on white` 色盲安全高对比色板**（WCAG 图形对比度 $\ge 3.0:1$）、**颜色 + 线型 + 标记 + 纹理填充冗余编码**（黑白打印依然清晰可辨）、**柱状图严格零基线**、**显式标明 $n$ 与配对 95% Bootstrap 置信区间**、**消除易致误读的双纵轴**，并输出 `provenance_manifest.json` 溯源清单。

| 编号 | 对应论文原图 | 关键科研规范升级 | 预览与矢量源 |
|---|---|---|---|
| **B1** | 图 2-9 效率前沿与故障抑制（`fig3_7`） | 左图补齐 0% 纵轴基线并标注 Pareto-Dominant 区；右图斜纹+纯色双编码 | [PNG](previews/B1_fig3_7_pareto_efficiency.png) · [SVG](scientific_visualization/B1_fig3_7_pareto_efficiency.svg) |
| **B2** | 图 2-13 DSTE 消融与模态分层（`fig3_5`） | 严格零基线 + 纹理冗余区分 Base/DSTE + 显式标注各模态样本量 $n$ | [PNG](previews/B2_fig3_5_dste_ablation_modality.png) · [SVG](scientific_visualization/B2_fig3_5_dste_ablation_modality.svg) |
| **B3** | 图 3-6 TDPE 五基准全景（`fig4_3`） | 改用 Cleveland 差值点图（以 Base=0 为中心）+ 平均排名 vs 最大跌幅散点图，避免截断柱状图失真 | [PNG](previews/B3_fig4_3_tdpe_cross_benchmark.png) · [SVG](scientific_visualization/B3_fig4_3_tdpe_cross_benchmark.svg) |
| **B4** | 图 4-4 Qwen2.5-3B SFT vs 常规 RL（`fig5_3`） | 严格零基线分组纹理柱图 + 右下配对 Bootstrap 95% CI 森林图（直观展示全跨 0 线） | [PNG](previews/B4_fig5_3_qwen3b_sft_rl.png) · [SVG](scientific_visualization/B4_fig5_3_qwen3b_sft_rl.svg) |
| **B5a** | 图 4-6 SDCA 946 步训练动态（`fig5_6`） | **消除双纵轴**：左上限改用同序列 SDCA−DepGPO 配对增益 + Non-OSM 均分，彻底避免 P5 OSM 占比激增导致的“训练下降”误读；右下改用阶段胶囊标注隔离故障数 | [PNG](previews/B5a_fig5_6_sdca_hard946_scivis.png) · [SVG](scientific_visualization/B5a_fig5_6_sdca_hard946_scivis.svg) |
| **B5b** | 图 4-7 局部信用权重 $\lambda$ 敏感性（`fig5_7`） | Okabe-Ito 四线四型四标记冗余编码，清晰呈现 $\lambda = 0.35$ 倒 U 形全局峰值 | [PNG](previews/B5b_fig5_7_sdca_lambda_scivis.png) · [SVG](scientific_visualization/B5b_fig5_7_sdca_lambda_scivis.svg) |

---

如需将其中任意几张或全部替换进正式论文，告知编号即可直接替换并重新编译 PDF 与 Word。
