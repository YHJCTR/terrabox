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
      随着高分辨率光学、多光谱与多时相遥感数据的不断积累，遥感解译已从单一图像识别发展为结合自然语言理解、专用视觉模型与地理信息系统（GIS）工具的多步空间分析。基于大语言模型的多模态遥感智能体虽然能够自主规划工具顺序，但在真实多步分析中仍面临三类问题。一是遥感任务包含单幅影像、双时相影像和纯GIS矢量等多种输入，步骤间需传递边界、掩膜等空间文件，直接照搬整条历史轨迹容易引发跨模态误调，也难以准确评估低频视觉工具。二是共用系统提示词下常出现跳过工具估算、GIS参数填错、报错后原样重试或未出图便作答等共性失误，整段改写提示词既难定位原因又容易引发退化。三是小规模开源模型在算力受限场景下易将影像图片误传入GeoPackage工具并频繁触发长度截断，且在线强化学习缺少标准答案，仅凭接口报错既无法核查空间文件内容，也分不清模型失误、外部服务超时与上游缺层引发的连锁报错。针对上述问题，本文以跟踪和自动核验每步生成的空间文件为主线，从单步经验复用、静态提示词演化和小模型强化学习三个层面开展研究，主要工作与创新点如下：

      （1）提出了基于数据状态转移的经验自进化方法。该方法把历史轨迹拆成单步记录，按转移类型和具体工具两层保存。在线推理时，先按当前输入类型和已有空间文件筛掉不可用工具，再结合文本匹配与步骤衔接关系排序推荐，用经验贝叶斯平滑稳定低频视觉工具评分，并在每轮给出建议前检查地面采样距离（GSD）换算和制图是否完成。实验表明，该方法在OpenEarthAgent上显著提升了工具链匹配精度、流程成功率与调用效率，整体优于基础智能体和多种对比方法。

      （2）提出了基于轨迹诊断与版本对比的静态提示词自进化方法。该方法用九类带触发条件和适用范围的局部补丁代替整段改写，合并前通过静态检查拦住冲突与题目信息泄露。更新分两阶段，先剔除外部故障并从模型高频失误中生成候选补丁，再把新旧版本在同批任务上的轨迹逐题对比，针对变差题目收窄过宽规则，最后由验证集多指标门控决定保留或回滚。在OpenEarthAgent及四套通用工具与安全基准上的对比表明，该方法综合表现优于现有提示演化方法，能稳定降低报错率并防止跨任务退化。

      （3）分析了小规模开源遥感智能体的微调与强化学习瓶颈，并提出了基于空间数据依赖与信用分配的强化学习方法。基于Qwen2.5-3B的对照实验表明，统一格式且覆盖全目录的微调是小模型掌握视觉工具的前提，也查明了常规强化学习因浅层奖励不合理与高截断率而停滞的原因。在此基础上，该方法读取影像与GeoPackage文件头、图层目录和参数来源构建数据依赖图，用四类错因门控剔除外部异常和上游缺层，滤掉无区分度样本后沿依赖边将下游核验与答案依据传回关键步骤，且仅在动作部分更新参数。在OpenEarthAgent上与多种微调及在线强化学习方法对比，该方法无需标准答案即实现问答、工具顺序匹配与出图交付同步提升，综合表现优于现有方法。

      综上，本文从单步经验复用、静态提示词演化与小模型强化学习三个层面改进了多步遥感工具决策，为复杂地理空间分析流程的可靠自动化提供了新的思路与实验依据。
    ],
    keywords: ("多模态遥感智能体", "数据状态转移", "经验自进化", "静态提示词优化", "空间数据依赖", "强化学习"),
  ),
  abstract-en: (
    content: [
      With the continuous accumulation of high-resolution optical, multispectral, and multi-temporal remote-sensing data, Earth observation interpretation has expanded from isolated visual recognition to multi-step geospatial workflows combining natural-language instructions, specialized vision models, and geographic information system (GIS) tools. Although multimodal remote-sensing agents powered by large language models can autonomously plan tool sequences, deploying them reliably in multi-step geospatial analysis still faces three major challenges.

      First, remote-sensing tasks span single-image, bi-temporal, and pure GIS vector inputs and require passing spatial files such as area boundaries and segmentation masks between steps; reusing whole historical trajectories often triggers mismatched tool calls and yields unreliable estimates for rarely invoked vision tools. Second, under shared system prompts, agents repeatedly skip registered tools to guess answers, bind GIS layer arguments incorrectly, retry failing calls verbatim, or terminate before generating required spatial outputs, while free-form whole-prompt rewriting obscures root causes and frequently causes regressions on previously solved tasks. Third, when deploying compact open-weight models in resource-constrained settings, models frequently pass raster images into vector GeoPackage tools and hit length truncation in multi-step workflows; moreover, online reinforcement learning lacks ground-truth labels, and checking only shallow tool error flags can neither verify spatial file contents nor separate model mistakes from external map or satellite service timeouts and upstream missing-layer cascades.

      To address these challenges, this thesis centers on tracking and programmatically verifying cross-step spatial files across step-level experience reuse, static prompt evolution, and reinforcement learning for compact models. The main contributions are summarized as follows.

      First, we propose Data-State Transition Experience Evolution (DSTE). DSTE decomposes training trajectories into single-step records organized into transition types and tool-level strategies. During inference, it filters out tools incompatible with current input modalities or available spatial files, ranks feasible candidates by combining query text matching and step-transition relevance, applies empirical-Bayes smoothing to stabilize estimates for low-frequency vision tools, and checks whether ground sampling distance (GSD) conversion and map delivery are completed before injecting suggestions. Experiments on OpenEarthAgent demonstrate consistent gains over the base agent and multiple self-evolving baselines in tool-chain matching, workflow completion, and call efficiency.

      Second, we propose Trajectory-Diagnosed Prompt Evolution (TDPE). TDPE replaces whole-prompt rewriting with nine types of local patches carrying explicit trigger conditions and applicable scopes, checked for conflicts and task leakage prior to compilation. Updates proceed in two stages: Stage 1 filters out external service faults to extract recurring model-side rule gaps, while Stage 2 compares paired trajectories across versions on the same tasks, prioritizing degraded cases to tighten overly broad rules under multi-metric validation gating. Comparative, ablation, and repeated-run evaluations against existing prompt-evolution baselines across OpenEarthAgent and four general tool-use and security benchmarks show superior overall performance, lower tool error rates, and reliable regression protection.

      Third, we analyze fine-tuning and reinforcement learning bottlenecks for compact remote-sensing agents and propose Spatial Data-Dependency Credit Assignment (SDCA). Controlled experiments on Qwen2.5-3B show that format-aligned fine-tuning covering the full tool catalog is essential for visual perception routing and clarify why standard trajectory-level RL stalls under shallow reward mismatch and heavy truncation. SDCA directly inspects raster and GeoPackage headers, layer catalogs, and cross-tool argument provenance to build spatial data-dependency graphs, applies four-class root-cause gating to exclude external faults and cascaded missing-layer errors, filters flat rollout groups, propagates downstream verification and terminal evidence along dependency edges, and updates weights strictly on model action spans. Compared with multiple fine-tuning and online RL baselines on OpenEarthAgent without ground-truth labels, SDCA simultaneously improves answer accuracy, exact ordered tool matching, and visual delivery, outperforming existing methods overall.

      Taken together, DSTE, TDPE, and SDCA systematically improve multi-step remote-sensing tool decisions across step-level experience reuse, static prompt evolution, and compact-model reinforcement learning, providing a practical methodological and experimental foundation for dependable automated geospatial analysis.
    ],
    keywords: ("multimodal remote-sensing agents", "data-state transitions", "experience self-evolution", "static prompt optimization", "spatial data dependency", "reinforcement learning"),
  ),
  appendix: [
    = OpenEarthAgent遥感与地理空间工具完整接口目录

    遥感智能体平台通过统一插件注册机制开放OpenEarthAgent基准中的全部23个工具接口，涵盖遥感视觉感知（8项）、地理信息系统与多光谱指数分析（9项）、可视化操作（3项）、数值逻辑计算（2项）及外部地理检索（1项）。各工具的类别、输入输出与运行方式汇总如附表A-1所示。

    #captab(
      caption: [遥感智能体平台注册的23类多模态遥感与地理空间工具输入输出汇总],
      label: <tab-app-tools>,
    )[
      #set text(size: 7.5pt)
      #table(
        columns: (1.72fr, 0.55fr, 1.48fr, 1.25fr, 0.82fr),
        stroke: none,
        align: (left, center, left, left, center),
        inset: (x: 2.4pt, y: 2.9pt),
        table.header([工具名称], [类别], [输入数据与关键参数], [输出数据类型], [运行环境]),
        table.hline(stroke: 0.75pt),
        [`geo_perception.instructsam`], [感知], [光学/航空影像 + 开放文本类别], [目标边框、像素计数与掩膜], [Docker GPU],
        [`geo_perception.sam2_segment`], [感知], [遥感影像 + 文本/点框提示], [像素统计与分割掩膜], [Docker GPU],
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

    = 典型遥感多轮真实执行轨迹与可视化案例

    本附录收录三项方法运行日志中的四组真实代表性案例及平台实际生成的空间可视化结果，涵盖DSTE多图层矢量测距制图、DSTE多时相光谱指数变化分析、TDPE条件协议补丁编译以及SDCA错因门控解析日志，用于补充印证正文各章的实验分析。

    == DSTE矢量测距制图案例（任务325）

    任务请求：在东京浅草寺（Senso-ji Temple）周边1000 m范围内，计算全部消防站与医院之间的路网距离并在地图上可视化连接关系。基础方法（Base）在完成出图后仍多余追加了第6步文字标注`geo_perception.add_text`（共6次调用、耗时327.4 s、未达成顺序完全匹配）。DSTE在单步转移经验与进度检查引导下，严格按5步完成并达成100%顺序完全匹配（耗时283.2 s，节省44.2 s），逐轮状态与注入摘要见下表，平台实际渲染的专题矢量地图见附图。

    #captab(
      caption: [任务325（浅草寺周边消防站与医院路网测距制图）DSTE逐轮执行记录],
      label: <tab-app-trace-325>,
      placement: none,
    )[
      #set text(size: 7.8pt)
      #table(
        columns: (0.55fr, 1.38fr, 2.22fr, 1.45fr),
        stroke: (x, y) => if y > 1 { (top: 0.4pt + luma(185)) } else { none },
        align: (center, left, left, left),
        inset: (x: 2.6pt, y: 3.4pt),
        table.header([轮次], [实际调用工具与参数要点], [调用后数据状态与经验/进度检查摘要], [执行效果与作用]),
        table.hline(stroke: 0.75pt),
        [第1步], [`get_area_boundary`\ （Senso-ji Temple, 1000 m）], [状态更新为`gpkg(boundary)`，推荐下一步在同容器内叠加目标POI图层], [一次建好带1000 m缓冲区的研究区边界容器],
        [第2步], [`add_pois_layer`\ （`fire_stations`）], [状态更新为`gpkg + poi(×1)`，进度检查提示尚缺第二类设施图层、距离结果与地图], [在同容器内追加全部消防站矢量图层],
        [第3步], [`add_pois_layer`\ （`hospitals`）], [状态更新为`gpkg + poi(×2)`，引导进入空间路网最近距离计算阶段], [在同容器内追加全部医院矢量图层],
        [第4步], [`compute_route_dist`\ （两类设施路网距离）], [状态更新为`gpkg + poi(×2) + dist_result`，提示距离结果已具备但尚未出图], [生成消防站至医院的完整路网距离图层],
        [第5步], [`display_on_map`\ （边界 + 双POI + 距离线）], [新增专题地图文件`map_png`，进度检查判定结果已齐并提示直接收尾], [立即结束作答，避免Base末尾多余的`add_text`调用],
      )
    ]

    #capfig(
      image("figures_v2/fig_app_b1_task325_gis_map.png", width: 8.4cm),
      caption: [任务325（浅草寺周边1000 m消防站与医院路网距离）DSTE实际渲染的多图层矢量地图],
      label: <fig-app-b1>,
      placement: none,
    )

    == DSTE多时相光谱指数变化案例（任务248）

    任务请求：基于2019年9月与2020年1月两期卫星影像，计算并生成澳大利亚昆士兰Noosa Shire地区的归一化燃烧指数（NBR）差分预览图，同时输出前后两期基础指数图层以呈现山火烧毁程度与植被恢复情况。基础方法在完成全部7步出图后未能及时收尾，又额外调用了3次耗时的通用视觉问答`vlm_analyze`（共10次调用、80253 Token、耗时548.6 s）。

    DSTE则严格按7步达成100%顺序完全匹配（76620 Token、耗时399.7 s，缩短148.9 s）。具体过程为：第1步调用`get_area_boundary`建立Noosa Shire研究区边界，第2至第3步依次调用`add_index_layer`生成2019年9月（火前）和2020年1月（火后）两期NBR栅格图层。随后第4步调用`compute_index_change`计算双期差分图层，第5至第7步调用`show_index_layer`依次输出三张专题预览图，进度检查在确认三张交付图齐全后即提示直接作答。平台实际生成的三联光谱指数预览图如下所示。

    #capfig(
      image("figures_v2/fig_app_b2_task248_nbr_trio.png", width: 14.6cm),
      caption: [任务248（澳大利亚Noosa Shire山火）DSTE实际生成的火前、火后NBR及烧毁差分三联预览图],
      label: <fig-app-b2>,
      placement: none,
    )

    == TDPE条件补丁示例

    下表展示了TDPE阶段二经配对退化诊断收窄、并通过静态冲突检查的典型条件补丁结构（面向遥感多时相重复调用防误拦场景）。阶段一生成的宽泛禁重规则容易误伤双年份指数对比任务，经阶段二配对样本对比收窄触发条件后，既保留了合法多时相复用，又维持了对原地重复报错的拦截能力。

    #captab(
      caption: [TDPE阶段二收窄后的遥感多时相条件协议补丁结构范例],
      label: <tab-app-tdpe-patch>,
      placement: none,
    )[
      #set text(size: 8.0pt)
      #table(
        columns: (1.25fr, 4.35fr),
        stroke: (x, y) => if y > 1 { (top: 0.4pt + luma(185)) } else { none },
        align: (left, left),
        inset: (x: 3.5pt, y: 3.6pt),
        table.header([补丁字段], [编译内容与作用说明]),
        table.hline(stroke: 0.75pt),
        [标识与类别], [`patch_id = eo_repeat_temporal_guard`，类型`termination_and_repetition`，优先级85，风险等级`low`],
        [触发条件（`trigger`）], [当模型准备再次调用此前已经调用过的同一工具名称时触发检查],
        [协议规则（`rule`）], [若新调用面向不同观测年份（如早/晚两期光谱指数）或不同专题POI类别，属于合法多角色复用，允许执行。若当前数据状态与关键参数同前一次失败调用完全一致，则禁止原样重试，必须修改参数或改用替代接口],
        [适用范围（`scope`）], [多轮遥感光谱指数变化分析与多图层空间查询任务],
        [来源证据（`evidence`）], [阶段一宽泛禁用同工具复调导致双年份指数任务退化，阶段二配对对比后定向收窄触发边界],
      )
    ]

    #pagebreak()

    == SDCA真实遥感故障与错因门控案例

    以第4章表4-1分析的三道真实遥感故障题为例，SDCA依赖图与四类错因门控的判定过程如下。

    （1）模型自身格式错误（任务1000，`model`）。根节点登记输入文件`TG_40010.jpg`的真实格式为JPEG光学影像。第1步模型误将其传入要求GeoPackage容器的`osm_gis.add_pois_layer`，空间校验器直接读取文件头判定格式不匹配，标为`model`（$g = 1$）并仅对第1步动作区间记负信用。后续第2至第7次相同参数重复报错触发重复抑制，施加有上限的小额惩罚而不拉偏整批梯度。经SDCA在线训练后，模型在第1步即可识别JPEG输入并改调视觉指令分割工具。

    （2）框架环境异常与上游连带缺层屏蔽（任务654与任务1144，`unknown`与`inherited`）。在任务654中，模型已正确完成2018与2025双期NDVI及变化计算，但`show_index_layer`因输出父目录未自动创建报错，SDCA将其归入环境异常（`unknown`，$g = 0$）以免误罚策略（修复目录创建后可正常渲染出下左图所示的NDVI变化预览图）。在任务1144（苏黎世大学周边3000 m火车站与医院路网测距）中，第1步成功建界（`success`，$g = 1$），第2步查询医院图层遭遇外部Overpass HTTP 502超时（`unknown`，$g = 0$），第3步计算路网距离随即报缺少医院图层。SDCA沿数据依赖边追踪到上游外部故障，将第3步标记为连带失败（`inherited`，$g = 0$），既避免外部断网沿链重复扣分，又保住了第1步建界的正向更新（当外部服务正常时，完整矢量出图如下右图所示）。

    #capfig(
      image("figures_v2/fig_app_b3_salc_cases.png", width: 14.6cm),
      caption: [SDCA典型错因门控案例的真实空间可视化参考（左：任务654双期NDVI变化预览，右：任务1144苏黎世多图层矢量参考图）],
      label: <fig-app-b3>,
      placement: none,
    )

    = 实验复现说明与超参数配置

    == 评测设置与统计说明

    全篇实验均按任务编号记录原始输入摘要、多轮模型请求、工具调用与参数、工具返回结果、数据引用、终止状态与资源消耗。所有主表均在固定任务集上统计，保留失败与空回答，工具序列指标按完整调用序列计算。第2章经验库由OpenEarthAgent完整训练集轨迹离线构建并在测试期冻结。第3章API-Bank、tau2-bench、StableToolBench与AgentDojo采用固定数据划分与统一调用上限，验证集用于候选门控，独立测试集用于泛化评测。第4章Qwen2.5-3B实验覆盖同一1162道测试题并统一由DeepSeek-V4.1-Flash判分，与第2章LongCat自评口径分开报告。

    == 运行环境与工具缓存配置

    全部遥感工具实验运行于多模态遥感智能体平台与Docker容器环境。感知容器（VLM、SAM2、RemoteSAM、InstructSAM、ChangeOS等）通过GPU设备绑定与跨进程文件锁隔离显存。工具结果缓存仅对只读工具与GPU感知工具开启并按输入内容SHA-256校验，链式GeoPackage写入工具默认关闭缓存以防状态污染。强化学习训练采用FSDP分片检查点周期保存，以控制主机内存峰值。

    == SDCA空间校验项与训练样本格式

    SDCA的空间校验器覆盖六类由程序自动核查的维度。（1）接口契约检查，核对工具名合法性、必填参数完整性与参数类型。（2）输入来源与图层目录检查，核验输入文件是否来自初始输入或合法上游数据，并检查GeoPackage中是否包含下游必需图层（如`area_boundary`）。（3）空间网格对齐检查，直接读取栅格文件头，核验双波段或双时相输入的坐标系、范围、尺寸与分辨率一致性。（4）尺度与时相顺序检查，核对GSD换算量纲与早晚年份先后顺序。（5）下游使用与错误恢复检查，检验中间数据是否被后续步骤正确读取以及报错后是否修改了有效参数。（6）最终回答核验，检查最终回答中的数值、单位与交付文件是否有实际工具返回支撑。

    无法读取元数据或受外部服务异常影响的步骤均归入`unknown`或`inherited`直接屏蔽，不计入模型负信用。强化学习样本记录任务提示、状态哈希、各轮模型动作文本与token起止区间、工具返回结果、数据哈希与依赖边、四类错因标记及执行成本。计算策略梯度损失时，仅为模型自身生成的工具调用、错误恢复与最终回答位置设置动作掩码$m_(i, l) = 1$，系统提示、用户输入、工具返回内容及填充位均置为$0$。

    == SDCA在线多轮强化学习实验环境与超参数配置

    第4章SDCA在线多轮强化学习所采用的完整训练环境、优化器参数、回报权重、单步分值与超限阈值汇总如下表，所有权重与阈值均在训练前按$[-1, 1]$回报区间和错误严重度固定，训练期间不接触测试集标签。

    #captab(
      caption: [SDCA在线多轮强化学习实验环境与完整超参数配置],
      label: <tab-app-salc-hp>,
      placement: none,
    )[
      #set text(size: 8.2pt)
      #table(
        columns: (1.5fr, 1.85fr, 2.35fr),
        stroke: (x, y) => if y > 1 { (top: 0.4pt + luma(185)) } else { none },
        align: (left, left, left),
        inset: (x: 3.5pt, y: 4.0pt),
        table.header([配置类别], [参数名称与取值], [设定说明]),
        table.hline(stroke: 0.75pt),
        [初始化策略起点], [Qwen2.5-3B-Instruct（SFT-PiSSA）], [统一采用与评测一致的标准工具调用格式与完整工具目录],
        [训练与采样框架], [veRL（FSDP分片）+ vLLM异步推理 + 遥感执行环境], [策略训练卡与感知工具容器GPU物理隔离，启用跨进程锁],
        [组采样与轮次上限], [组大小$G = 4$，最大轮次10，上下文24576], [相比原6轮、128 Token设定，消除65%至68%的高截断瓶颈],
        [优化器与截断正则], [AdamW，$upright("lr") = 1 times 10^(-6)$，$beta = 0.01$，上截断$0.28$], [按动作区间有效掩码独立归一化，采用低方差KL正则],
        [SDCA信用与门控], [回传折扣$gamma = 0.5$，融合$lambda = 0.35$，分差阈值$tau_upright("spread") = 0.05$], [单步分值$d_i$：通过$+1.0$、模型错$-1.0$、空返回$-0.25$、冗余$-0.5$],
        [回报权重与阈值], [$w_0 = 0.15$，$w_s = 0.75$，$w_e = 0.45$，$w_emptyset = 0.20$，$w_a = 0.05$（上限$0.10$），$w_upright("term") = 0.25$，$w_upright("done") = 0.10$], [开销阈值$C > 8$（上限$0.30$）、$T > 14$（$0.10$）、$L_upright("tok") > 2500$（上限$0.10$），冗余$-0.12$/次（上限$0.36$），$e_upright("term")$对合格出图取$+1.0$、空泛总结取$-0.75$、无依据绘图取$-0.80$],
        [评测隔离协议], [独立测试集与配对Bootstrap检验], [训练期不接触测试标签，普通答案统一由DeepSeek-V4.1-Flash判分],
      )
    ]
  ],
  acknowledgement: [
    不知不觉已经要去跟生活对线了，人生的意义便是在此吧，无论怎样，终归是要走出象牙塔，置身于广阔天地之间的。

    感谢一路走来遇到的人与事情。

    感谢我的导师袁媛教授、熊志同教授。从论文的选题、实验开展，到开题、中期和论文的完成，每一个环节都伴随着老师的悉心指导和不懈支持。

    感谢实验室的所有同学们，学术讨论、闲散聊天、相会聚餐，无一不是这段研究生生涯的难忘回忆。

    感谢David、Leo、Cherry、Frey，机缘巧合的相遇，留下了足够美好的回忆。

    感谢我的高中好友们，一路扶持，望终生为挚友。

    感谢我的家人，姐姐曾跟我说过，父母在我们的成长道路上只是管了我们衣食住行，却缺乏了情感的指引，她想说的或许是情绪价值吧？以前我也是赞成她这种说法的，可当我情绪低落时，老妈总能第一时间发现，她用她的时间陪我说话，洞察我的不易察觉的情绪变化。许久许久，才明白，我向前进的动力，其实一直在身边。爱你，老妈，老爸，老姐。

    最后的最后，往后余生，希望能有生机地活着，希望能时时刻刻听到自己对自己说“意气风发啊！鸿杰。”
  ],
  achievements: (
    [袁媛, 虞鸿杰, 熊志同. 一种基于三维高斯的大场景三维重建方法. 发明专利, 申请号: 202511425789.X（等待实审提案）.],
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
