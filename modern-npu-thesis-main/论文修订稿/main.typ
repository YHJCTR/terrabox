#import "模板适配/template.typ": graduate-thesis, capfig, captab, equation-note, multicite, zh

#show: graduate-thesis.with(
  degree: "master",
  track: "professional",
  colored-cover: true,
  bibliography: read("refs.bib"),
  achievements-bibliography: none,
  scan-declaration: none,
  list-of-figures: true,
  list-of-tables: true,
  info: (
    title: ("基于大语言模型驱动的", "多模态遥感智能体研究"),
    title-en: "Research on Multimodal Remote Sensing Agents Driven by Large Language Models",
    student-id: "2024262997",
    class-no: "TP391",
    secret-level: "公开",
    author: "虞鸿杰",
    author-en: "Hongjie Yu",
    department: "计算机学院",
    major: "计算机技术",
    supervisor: ("袁媛", ""),
    supervisor-en: "Yuan Yuan",
    submit-date: "年    月",
    reviewers: (("", "", ""), ("", "", ""), ("", "", "")),
    defence-committee: (
      date: "年    月    日",
      chairman: ("", "", ""),
      members: (("", "", ""), ("", "", ""), ("", "", "")),
      secretary: ("", "", ""),
    ),
  ),
  abstract: (
    content: [
      随着高分辨率光学、合成孔径雷达（SAR）及多时相遥感观测数据的不断积累，遥感智能解译正从单一视觉识别走向融合自然语言理解、专用感知模型与地理信息系统（GIS）工具的复合分析流程。基于大语言模型的多模态遥感智能体虽然能够自主规划工具调用，但在真实长链工具环境中运行时仍面临三方面挑战：一是遥感任务输入模态与中间产物阶段差异大，传统按文本相似度复用整条轨迹经验容易引发跨模态误调，且难以应对工具频次的长尾分布；二是跨任务反复出现的参数绑定、错误恢复与终止控制缺陷，在整段提示词自由改写下难以归因且易造成跨任务退化；三是小规模开源模型在多轮强化学习中面临终局反馈稀疏、响应截断以及模型错误与外部服务故障混杂等问题。针对上述挑战，本文依托多模态遥感智能体真实工具执行环境，围绕跨步骤遥感产物状态衔接开展系统研究，主要工作和创新点如下：

      （1）提出了基于产物状态转移的经验自进化方法（Artifact-State Transition Experience Evolution，简称ASTE）。针对文本相似但模态和中间阶段不同、长尾工具样本稀缺的问题，该方法把历史轨迹拆分为步骤级状态转移记录，按转移族和具体工具两层组织。运行时先以输入模态和前置产物做硬过滤，再结合词法与结构倒数排序融合检索，并用经验贝叶斯层次平滑稳定低频感知工具排序，辅以GSD换算与空间交付检查。在OpenEarthAgent测试集上，ASTE在工具链匹配率、执行成功率与调用效率上均明显优于基础智能体及多种基线。

      （2）提出了基于轨迹诊断与版本对比的静态提示词自进化方法（Trajectory-Diagnosed Prompt Evolution，简称TDPE）。针对跨任务反复出现的规则缺口，该方法用带触发条件和作用范围的类型化局部补丁替代整段改写，并在编译前做静态冲突检查。通过两阶段闭环先筛除外部故障定位高频缺口，再依托新旧版本同题成对轨迹的退化优先对比收窄过宽规则，由回归门控决定发布或回滚。在OpenEarthAgent、API-Bank、tau2-bench、StableToolBench与AgentDojo等基准上，TDPE有效压低了报错率并表现出稳定的防退化能力。

      （3）开展了紧凑型遥感智能体微调与在线强化学习实证，并提出了基于空间产物依赖与信用分配的强化学习方法（Spatial Artifact Lineage Credit，简称SALC）。对比实验查明了协议对齐微调对感知路由的关键作用，以及常规轨迹级强化学习因奖励失配与高截断率停滞的根源。据此，SALC由程序读取空间文件头、GeoPackage图层目录与参数来源构建产物依赖图，用四类根因门控隔离外部故障与级联缺层，将下游核验与终局证据信号沿依赖边反向传回关键动作并仅在模型动作区间更新参数。在线训练与测试验证了SALC在视觉交付、操作类工具及减少文件格式误用上的有效性。

      综上所述，本文构建了面向多模态遥感智能体的三层次自进化方法体系，为复杂地理空间分析工作流的可靠自动化执行提供了理论与实验支撑。
    ],
    keywords: ("多模态遥感智能体", "产物状态转移", "经验自进化", "静态提示词优化", "空间产物依赖", "强化学习"),
  ),
  abstract-en: (
    content: [
      With the rapid growth of high-resolution optical, synthetic aperture radar (SAR), and multi-temporal Earth observation data, intelligent remote-sensing interpretation is shifting from isolated visual recognition toward composite geospatial workflows that integrate natural-language instructions, specialized perception models, and geographic information system (GIS) tools. Although multimodal remote-sensing agents driven by large language models can autonomously plan tool chains, deploying them in real-world tool environments still faces three key challenges: (1) queries with similar text often differ substantially in sensor modality and intermediate artifact state, causing stage mismatch in whole-trajectory experience reuse and high estimation variance across long-tail tools; (2) recurring cross-task defects in parameter binding, error recovery, and termination control are difficult to attribute via whole-prompt rewriting and frequently trigger regressions on previously solved tasks; and (3) standard trajectory-level reinforcement learning on compact open-weight models suffers from sparse terminal feedback, heavy response clipping, and conflation of model mistakes with external geospatial service faults. To address these challenges, this thesis investigates self-evolving multimodal remote-sensing agents around cross-step geospatial artifact-state transitions across three complementary levels. The main contributions are as follows:

      First, we propose Artifact-State Transition Experience Evolution (ASTE), a step-level experience reuse method for multimodal remote-sensing tool chains. ASTE distills real training trajectories into two-tier transition-family and tool-strategy records. At inference time, it applies modality and precondition hard filtering, lexical–structural reciprocal rank fusion retrieval, empirical-Bayes hierarchical smoothing for low-frequency perception tools, and lightweight process verification for ground sampling distance (GSD) conversion and spatial outputs. Evaluations on the full OpenEarthAgent benchmark demonstrate consistent gains over the base agent and multiple self-evolving baselines in tool-chain matching, execution reliability, and call efficiency.

      Second, we propose Trajectory-Diagnosed Prompt Evolution (TDPE), a static prompt self-evolution method based on trajectory diagnosis and version comparison. Replacing unconstrained whole-prompt rewriting, TDPE represents protocol updates as typed local patches with explicit trigger conditions, scopes, and static conflict validation. It operates in a two-stage loop that first isolates model-controllable defects from external service faults to generate candidate patches, and then performs degradation-first paired trajectory comparison between versions to narrow over-broad rules under regression-safe acceptance gating. Across OpenEarthAgent, API-Bank, tau2-bench, StableToolBench, and AgentDojo over multiple backbones, TDPE reliably lowers tool and parameter error rates while preventing cross-task regression.

      Third, we conduct a systematic empirical study of supervised fine-tuning and online reinforcement learning on compact open-weight models, and propose Spatial Artifact Lineage Credit (SALC). Our experiments highlight the decisive impact of protocol-aligned fine-tuning and reveal how reward mismatch and response clipping stall standard trajectory-level reinforcement learning. SALC programmatically inspects raster and vector file headers, GeoPackage layer catalogs, and cross-tool argument provenance to build typed artifact lineage graphs, applies four-class causal gating to shield external service failures and cascaded missing layers, propagates downstream contract and terminal grounding signals along verified dependency edges, and updates parameters strictly on model-controlled action spans. Online multi-turn training and full-set evaluations on OpenEarthAgent validate its effectiveness in visual delivery, operational tool orchestration, and suppressing cross-modal file-type mismatches.

      Overall, this thesis establishes a three-level self-evolution framework spanning runtime experience reuse, batch-level protocol evolution, and parameter-level artifact credit learning, providing methodological and experimental foundations for reliable multimodal remote-sensing agents.
    ],
    keywords: ("multimodal remote-sensing agents", "artifact-state transitions", "experience self-evolution", "static prompt optimization", "spatial artifact lineage", "reinforcement learning"),
  ),
  appendix: [
    = OpenEarthAgent遥感与地理空间工具完整接口目录

    遥感智能体平台通过统一插件注册机制开放OpenEarthAgent基准中的全部23个工具接口，涵盖遥感视觉感知（9项）、地理信息系统与多光谱指数分析（9项）、科学计算与绘图（4项）及外部地理检索（1项）。各工具的类别归属、核心输入输出产物契约及真实运行服务形态汇总如附表A-1所示。

    #captab(
      caption: [遥感智能体平台注册的23类多模态遥感与地理空间工具接口及产物契约汇总],
      label: <tab-app-tools>,
    )[
      #set text(size: 7.5pt)
      #table(
        columns: (1.72fr, 0.55fr, 1.48fr, 1.25fr, 0.82fr),
        stroke: none,
        align: (left, center, left, left, center),
        inset: (x: 2.4pt, y: 2.9pt),
        table.header([工具接口标识], [类别], [输入产物与关键参数], [输出产物类型], [运行环境]),
        table.hline(stroke: 0.75pt),
        [`geo_perception.instructsam`], [感知], [光学/航空影像 + 开放文本类别], [目标边框、像素计数与掩膜], [Docker GPU],
        [`geo_perception.sam2_segment`], [感知], [遥感影像 + 文本/点框提示], [紧凑像素统计与落盘掩膜], [Docker GPU],
        [`geo_perception.change_os_detect`], [感知], [灾前/灾后双时相遥感影像对], [建筑损毁分级掩膜与像素统计], [Docker GPU],
        [`geo_perception.strip_rcnn_detect`], [感知], [遥感影像（DOTA-15类别）], [旋转边界框集合与置信度], [Docker GPU],
        [`geo_perception.count_given_object`], [感知], [遥感影像 + 目标类别名], [目标实例计数值与定位列表], [Docker GPU],
        [`geo_perception.`\ `region_attribute_description`], [感知], [遥感影像 + 局部边界框], [区域属性文本描述], [Docker GPU],
        [`geo_perception.vlm_analyze`], [感知], [单/多幅遥感影像 + 分析问题], [综合视觉语义描述文本], [Docker GPU],
        [`geo_perception.ocr_extract`], [感知], [影像路径 + 语言设定], [识别文本与坐标框], [CPU OCR],
        [`geo_perception.draw_bboxes`], [操作], [影像路径 + 边界框与标签], [叠加边框的标注影像文件], [本地渲染],
        [`geo_perception.add_text`], [操作], [影像路径 + 文本坐标与颜色], [叠加文字说明的影像文件], [本地渲染],
        [`osm_gis.get_area_boundary`], [GIS], [地名/地标 + 可选缓冲区半径], [含`area_boundary`的GPKG], [OSM接口],
        [`osm_gis.add_pois_layer`], [GIS], [已有GPKG + POI类别标签], [追加专题POI矢量图层], [Overpass],
        [`osm_gis.compute_route_dist`], [GIS], [GPKG + 源/目标POI图层名], [最短路网距离表与路径图层], [本地路网],
        [`osm_gis.add_index_layer`], [GIS], [GPKG + 指数类型 + 年份/双波段], [NDVI/NDBI/NBR栅格图层], [STAC/本地],
        [`osm_gis.compute_index_change`], [GIS], [GPKG + 早期/晚期指数图层名], [双期差分栅格与增减比例统计], [本地栅格],
        [`osm_gis.show_index_layer`], [GIS], [GPKG + 指数或差分图层名], [彩色专题预览图PNG], [本地渲染],
        [`osm_gis.display_on_map`], [GIS], [GPKG + 选定矢量/距离图层列表], [多图层专题矢量地图PNG], [本地渲染],
        [`osm_gis.display_on_geotiff`], [GIS], [GeoTIFF栅格 + GPKG矢量层], [栅格底图叠加矢量标注PNG], [本地渲染],
        [`osm_gis.get_bbox_from_raster`], [GIS], [GeoTIFF路径], [空间范围、CRS与分辨率元数据], [GDAL],
        [`compute.calculator`], [逻辑], [数学表达式（面积/距离换算）], [高精度数值结果], [Python],
        [`compute.solver`], [逻辑], [符号方程或统计脚本], [解析解或数值求解结果], [SymPy],
        [`compute.plot`], [操作], [数据数组与绘图脚本], [统计分布图表PNG], [Matplotlib],
        [`bing_search.search`], [检索], [地理或领域常识检索词], [结构化网页检索摘要], [缓存/在线],
      )
    ]

    = 典型遥感多轮真实执行轨迹与进化日志实例

    本附录收录自三项核心方法实测运行日志中的四组完整代表性轨迹，涵盖ASTE空间制图与遥感影像计数正向注入实例、TDPE协议补丁结构化编译范例以及SALC真实失败谱系因果门控实例，用于佐证正文各章的机理分析。

    == ASTE空间制图正向轨迹全记录（任务233）

    任务请求：在东京浅草寺（Senso-ji Temple）周边500 m范围内，在地图上标注最近自行车停放点与幼儿园之间的路网距离。基础方法（Base）首步误调网络检索并两次重复建界，出图后又多余追加两次文字标注（共9次调用、78,843 Token、耗时694.2 s、得分0.0）。ASTE在按步转移经验与过程软校验引导下仅用5步达成100%顺序完全匹配（52,024 Token、耗时310.1 s、得分1.0），逐轮状态与注入摘要如附表B-1所示。

    #captab(
      caption: [任务233（浅草寺周边设施测距制图）ASTE逐轮产物状态、注入经验与执行记录],
      label: <tab-app-trace-233>,
    )[
      #set text(size: 7.8pt)
      #table(
        columns: (0.55fr, 1.35fr, 2.25fr, 1.45fr),
        stroke: none,
        align: (center, left, left, left),
        inset: (x: 2.6pt, y: 3.2pt),
        table.header([轮次], [实际调用工具与参数要点], [调用后产物状态与注入的经验/校验摘要], [执行效果与作用]),
        table.hline(stroke: 0.75pt),
        [第1步], [`get_area_boundary`\ （Senso-ji Temple, 500 m）], [状态：`gpkg(boundary)`。命中转移族`boundary → add_pois_layer`（$Q_upright("sig") = 0.95, N_upright("sig") = 82, R_upright("sig") = 0$）], [一次建立准确边界容器，避免Base冗余检索与重绘],
        [第2步], [`add_pois_layer`\ （bicycle\_parking）], [状态：`gpkg + poi_layer(×1)`；校验提示仍缺第二类设施图层、距离统计与地图交付], [在同容器内追加首类POI图层],
        [第3步], [`add_pois_layer`\ （kindergartens）], [状态：`gpkg + poi_layer(×2)`；引导进入空间路网最近距离计算阶段], [在同容器内追加第二类POI图层],
        [第4步], [`compute_route_dist`\ （两类图层最近距）], [状态：`gpkg + poi(×2) + dist_result`。校验风险提示“分析结果已存在但请求地图输出缺失”], [生成全部设施对精确距离并触发地图渲染],
        [第5步], [`display_on_map`\ （边界 + 双POI + 路径）], [状态新增`map_png`。校验翻转`status = likely_ready`，提示证据齐备应直接输出最终答复], [即时终止，杜绝Base末尾两次多余`add_text`错误],
      )
    ]

    == ASTE航空遥感计数绘图正向轨迹全记录（任务915）

    任务请求：统计航空遥感影像中带泳池住宅与不带泳池住宅的数量，并绘制数量分布图。基础方法连续三次误调重型开放分割接口`instructsam`，并在绘图完成后追加无意义的`draw_bboxes`（共5次调用、51,802 Token、耗时139.6 s、得分0.0）。ASTE严格按三步完成（27,921 Token、耗时80.5 s、得分1.0）：
    - 第1步：调用`geo_perception.count_given_object`统计带泳池住宅。状态更新为`input:image + count(×1)`，过程校验提示尚缺另一请求类别计数与统计分布图；
    - 第2步：再次调用`geo_perception.count_given_object`统计不带泳池住宅。状态更新为`input:image + count(×2)`，过程校验提示仅缺分布图表产物；
    - 第3步：调用`compute.plot`生成柱状分布图。状态更新包含`image:from:compute.plot`，校验立即切换为`likely_ready`并提示终止作答，实现100%顺序匹配且节省46.1% Token开销。

    == TDPE类型化协议补丁编译范例

    以下展示TDPE阶段二经成对退化诊断收窄后通过静态冲突校验的典型条件化协议补丁结构（面向遥感多时相重复调用与物理尺度换算场景）：

    - 补丁标识与类别：`patch_id = eo_repeat_temporal_guard`，`kind = termination_and_repetition`，`priority = 85`，`risk = low`；
    - 触发条件（`trigger`）：当模型准备再次调用此前已调用过的工具名称时触发；
    - 协议规则（`rule`）：若新调用针对不同观测年份（如早/晚时相光谱指数）或不同专题POI类别，则属于合法多角色复用，允许执行，若公开产物状态与关键参数与前一次失败调用完全一致，则禁止原样重试，必须根据报错修正参数或更换替代接口；
    - 适用范围（`scope`）：多轮遥感指数分析与空间图层构建任务；
    - 溯源证据（`evidence`）：阶段一宽泛禁用同工具复调导致多时相双年份任务退化，经阶段二成对样本对比收窄后恢复合法双期调用并保持错误重试拦截能力。

    == SALC真实失败谱系与因果门控日志样例

    以第4章审计的`oea_test_1000`与`oea_test_1144`为例，SALC谱系解析器输出的节点与门控记录如下：
    - 样例一（`oea_test_1000`，`model`根因）：根节点登记`root_input = TG_40010.jpg (media_type=jpeg)`。动作1调用`osm_gis.add_pois_layer(gpkg_path="TG_40010.jpg")`。空间契约校验器直接读取文件魔数判定JPEG非合法GeoPackage容器，标记`root_cause = model`、`gate = 1`，仅向动作1对应token跨度施加直接负信用。后续第2至第7次相同参数重复报错触发状态保持重复抑制，附加有界停滞惩罚而不放大梯度方差。
    - 样例二（`oea_test_1144`，`unknown + inherited`屏蔽）：动作1调用`get_area_boundary`成功产出`aoi.gpkg`（`root_cause = success, gate = 1`）。动作2调用`add_pois_layer`查询医院图层遭遇外部Overpass HTTP 502超时，归类`root_cause = unknown, gate = 0`。动作3调用`compute_route_dist`报缺失医院图层，谱系图沿消费依赖边追踪至上游故障动作2，将其归类`root_cause = inherited, gate = 0`，既屏蔽外部服务波动引发的误罚，又保护动作1的正向策略更新。

    = 实验复现口径、平台隔离与产物契约检查清单

    == 评测隔离与统计口径

    全篇所有实验均按任务标识逐条持久化记录原始输入摘要、多轮模型请求、实际工具调用与参数、工具返回观察、产物引用、终止状态与资源消耗（调用次数、Token数与耗时）。所有主表对比严格在共同固定任务集合上进行，保留运行失败与空回答，工具序列指标默认基于完整调用序列统计。第2章主实验采用严格不依赖数据集任务类别标注的状态条件经验方法，经验库仅由训练集2,000条真实轨迹离线构建并在测试期冻结。第3章API-Bank、tau2-bench、StableToolBench与AgentDojo均采用固定数据划分与统一外部调用预算，开发集用于候选门控，独立冻结测试集用于泛化评测。第4章Qwen2.5-3B的全部对比实验覆盖同一1,162条测试任务并采用统一DeepSeek-V4-Flash判分器口径，与第2章LongCat自评口径严格分列。

    == 平台资源隔离与确定性缓存配置

    全部遥感真实工具实验均运行于多模态遥感智能体平台与Docker容器化感知服务环境：感知容器（VLM、SAM2、RemoteSAM、InstructSAM、ChangeOS等）通过服务级GPU钉卡与跨进程文件锁隔离显存资源。工具结果缓存仅作用于确定性只读工具与GPU感知工具且按输入内容SHA-256校验，链式GeoPackage写入工具默认关闭缓存以杜绝跨运行状态污染。多轮强化学习训练采用FSDP分片检查点周期保存策略以控制主机内存峰值。

    == SALC空间产物契约检查项与动作跨度样本结构

    SALC的空间契约校验器围绕六类程序可核查维度运行：（1）接口契约项：检查工具名称合法性、必需参数完整性与参数类型；（2）输入来源与图层目录项：校验输入文件是否溯源至公开输入或合法上游产物，并核查GeoPackage图层目录中是否存在下游必需图层（如`area_boundary`）；（3）空间网格对齐项：程序直读栅格文件头元数据核验双波段或双时相输入的CRS、空间范围、尺寸、分辨率与仿射变换一致性；（4）尺度与时相角色项：核对GSD换算量纲与早晚年份顺序；（5）下游可消费与错误恢复项：检验输出是否被后续步骤成功读取以及报错后是否变更有效参数；（6）终止证据覆盖项：核验最终答案数值、单位与交付文件是否均有实际工具观察支撑。无法读取元数据或受外部服务异常影响的项目均显式归入`unknown` / `inherited`门控屏蔽，不计入模型负信用。

    面向多轮强化学习的轨迹训练样本记录任务提示、公开状态哈希、各轮模型生成的动作文本与精确token起止跨度、外部工具返回观察、产物内容哈希与producer/consumer边关系、四类因果根因标签以及执行成本。在构建策略梯度损失时，系统仅为模型可控的工具调用、错误恢复与最终终止回答位置设置`response_mask = 1`，系统与用户上下文、外部环境观察及批次填充位均置为`0`，确保梯度更新对齐智能体自身决策。
  ],
  acknowledgement: [
    不知不觉已经要去跟生活对线了，人生的意义便是在此吧，无论怎样，终归是要走出象牙塔，置身于广阔天地之间的。

    感谢一路走来遇到的人与事情。

    感谢我的导师袁媛教授、熊志同教授。从论文的选题、实验开展，到开题、中期和论文的完成，每一个环节都伴随着老师的悉心指导和不懈支持。

    感谢实验室的所有同学们，学术讨论、闲散聊天、相会聚餐，无一不是这段研究生生涯的难忘回忆。

    感谢David、Leo、Cherry、Frey，机缘巧合的相遇，留下了足够美好的回忆。

    感谢我的高中好友们，一路扶持，望终生为挚友。

    感谢我的家人，姐姐曾跟我说过，父母在我们的成长道路上只是管了我们衣食住行，却缺乏了情感的指引，她想说的或许是情绪价值吧？以前我也是赞成她这种说法的，可当我情绪低落时，老妈总能第一时间发现，她用她的时间陪我说话，洞察我的不易察觉的情绪变化。许久许久，才明白，我向前进的动力，其实一直在身边。爱你，老妈，老爸，老姐。

    最后的最后，往后余生，希望能时时刻刻听到自己对自己说那句“意气风发啊！鸿杰。”
  ],
  achievements: (
    [（作者在学期间发表的学术论文、专利与参与科研项目情况，请按学校最新格式核对后填写）],
  ),
)

// ============================================================================
// 正文五章（严格对齐师兄论文五章体例）
// ============================================================================

#include "chapters/ch1_intro.typ"
#include "chapters/ch2_experienceevo.typ"
#include "chapters/ch3_promptevo.typ"
#include "chapters/ch4_pact_rl.typ"
#include "chapters/ch5_conclusion.typ"
