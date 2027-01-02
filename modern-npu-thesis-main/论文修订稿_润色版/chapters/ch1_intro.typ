#import "../模板适配/template.typ": capfig, captab, multicite, zh

// 第1章 绪论（参照西工大iOPEN硕士论文四节体例：1.1 选题背景与研究意义 -> 1.2 国内外研究现状[含1.2.6关键挑战] -> 1.3 研究内容 -> 1.4 论文安排）

= 绪论
== 选题背景与研究意义
随着高分辨率光学卫星、合成孔径雷达（SAR）和无人机低空平台陆续组网运行，对地观测数据在空间分辨率、重访周期与光谱波段上的覆盖能力不断增强。遥感影像解译技术也由此广泛进入国土资源调查、生态环境监测、城市精细化治理、基础设施巡检以及灾害应急评估等实际业务场景。

过去十年间，深度卷积神经网络与视觉Transformer已将单幅遥感影像的场景分类#cite(<cheng2020remote>)、光学目标检测#cite(<li2020object>)和地表覆盖变化检测#cite(<lv2022land>)推向了较高精度。然而在实际地理信息业务中，分析需求很少停留在单一的图像分类或目标框识别上。业务人员往往需要把视觉模型的识别结果与研究区矢量边界、地理信息系统（GIS）专题图层、地面采样距离（GSD）、坐标参考系以及数值计算工具结合起来，先完成数据准备与视觉识别，再计算空间关系和物理量数值。

以灾害应急评估和城市空间监测中的常见任务为例，若要统计指定区域内的受损建筑情况、测算某类地物的实际占地面积，或对比不同年份建成区的扩张趋势，系统需要先从遥感影像中提取语义分割掩膜或目标检测实例，再结合当前影像的GSD将像素统计值换算为真实物理面积。

在此之后，系统还要区分同一地理空间数据库（如GeoPackage容器）中不同年份与不同专题类别的图层，按正确的时相先后顺序执行栅格差分或路网邻近度计算，进而输出定量数值结论或专题地图。如图1-1所示，高分辨率光学、SAR、多时相光谱指数与灾损空间分析这四类常见遥感场景，在数据格式、物理单位和跨步骤文件衔接上差异很大。

面对这类步骤较多、工具异构的分析任务，传统的单任务深度学习模型既缺少动态任务分解能力，也无法自主管理跨步骤生成的中间空间文件。实际业务流程往往仍需领域人员手动切换专业软件并编写数据处理脚本，在一定程度上制约了大规模遥感观测数据的自动化处理效率。

#capfig(
  image("../figures_v2/fig1_4_eo_multimodal_challenges.svg", width: 14.8cm),
  caption: [四类典型遥感多模态任务的影像样本与跨步骤数据约束],
  label: <fig-ch1-eo-challenges>,
  placement: auto,
)

近年来，大语言模型在理解自然语言、拆解任务和调用外部工具方面进展很快，逐步形成了“推理、行动、观察”（ReAct）交替推进的工具智能体工作模式#cite(<yao2023react>)，能够作为顶层控制器调度多个专用专家模型协同处理多模态任务#cite(<shen2023hugginggpt>)。

受此启发，遥感与对地观测领域出现了两类代表性研究路线。一类是通过图文指令微调构建端到端遥感视觉语言模型#multicite("kuckreja2024geochat", "muhtar2024lhrsbot")，另一类是将专用视觉模型与GIS工具接入大语言模型的遥感工具智能体#multicite("xu2024rsagent", "feng2025earthagent", "shabbir2026openearthagent")。借助工具智能体，用户可以直接用自然语言下达指令，由模型安排调用次序、匹配参数并汇总观测结果，降低了复杂遥感分析的操作门槛。

但是，当这类工具智能体在真实容器和地理服务环境中执行多步任务时，运行可靠性与持续适应能力上的不足就会显现。不同于纯文本问答或常规网页检索，遥感智能体在多轮交互中需要频繁读写多源影像与各类中间空间数据。在长链调用中，单步工具返回“执行成功”，并不代表中间结果在地理与物理语义上准确。

例如，面积换算时误用了另一幅影像的GSD参数，双时相变化差分时传反了早晚图层顺序，或者空间统计引用了偏离研究区的边界乃至覆盖整图的过分割掩膜，这些局部错误都会沿下游工具链传递放大。此外，现有遥感智能体大多采用静态部署、单次独立推理的方式，既缺少从历史轨迹中积累调用经验的机制，也难以根据工具反馈修正系统提示词与模型参数，难以满足实际业务对稳定性与准确性的要求。

因此，围绕多模态遥感智能体开展自进化研究具有明确的应用价值与学术意义。在实际应用中，国土监管、城市治理、生态监测与灾后应急响应往往时间紧、步骤多，且对面积、距离与数量等定量指标要求很高。让遥感智能体在实际运行中积累经验、补齐规则漏洞并改进决策，能减少人工编排，加快遥感数据向业务结论的转化。在学术研究上，多模态遥感任务同时涉及多种影像识别和严格的空间数值换算，是检验工具智能体持续改进能力的典型场景。围绕跨步骤中间数据的状态追踪与核验探索自进化方法，有助于推动遥感解译走向持续改进，也能为其他垂直领域的工具智能体提供借鉴。

== 国内外研究现状
围绕大语言模型驱动的多模态遥感智能体如何准确编排外部工具并在交互中持续改进，国内外相关工作主要沿着五个方向展开，包括遥感影像理解与视觉语言模型、遥感工具智能体与评测基准、智能体非参数经验记忆、自动提示词与执行协议优化，以及工具智能体强化学习与信用分配。图1-2展示了上述研究方向之间的关系以及本文的研究切入点。

#capfig(
  image("../figures_v2/fig1_1_research_landscape.svg", width: 14.4cm),
  caption: [遥感智能体与自进化研究的发展脉络],
  label: <fig-ch1-landscape>,
  placement: none,
)

=== 遥感影像理解与视觉语言模型
遥感智能解译的视觉模型研究大致沿着两条技术路线发展：一条是面向单一解译任务或通用特征提取的专用感知与基础模型路线，另一条是将视觉编码器与大语言模型对齐的端到端遥感视觉语言模型（RS-VLM）路线。

第一条路线以提升视觉识别精度为核心。早期工作围绕场景分类#cite(<cheng2020remote>)、光学目标检测#cite(<li2020object>)与多源变化检测#cite(<lv2022land>)展开，重点应对俯视视角下的尺度跨度大、类间相似以及跨传感器辐射不一致等成像难题。在此基础上，面向具体业务需求的专用模型不断成熟，例如联合建筑定位与损毁评估的ChangeOS#cite(<zheng2021changeos>)、面向旋转细长目标的Strip R-CNN#cite(<yuan2025striprcnn>)，以及依托通用分割模型SAM 2#cite(<ravi2025sam2>)拓展出的开放文本分割模型RemoteSAM#cite(<yao2025remotesam>)和免训练开放词汇识别框架InstructSAM#cite(<zheng2025instructsam>)。另一批工作则转向大规模跨模态预训练，通过联合光学、SAR与多时相序列（SkySense#cite(<guo2024skysense>)）、三维高光谱张量建模（SpectralGPT#cite(<hong2024spectralgpt>)）或遥感图文对比学习（RemoteCLIP#cite(<liu2024remoteclip>)）来增强通用特征表征。不过，这类模型大多仍是独立的单步感知算子，缺乏跨步骤任务拆解与空间数据管理能力。

第二条路线试图用统一的对话接口直接处理开放指令。GeoChat#cite(<kuckreja2024geochat>)、LHRS-Bot#cite(<muhtar2024lhrsbot>)、EarthGPT#cite(<zhang2024earthgpt>)与SkyEyeGPT#cite(<zhan2025skyeyegpt>)通过多任务或多传感器指令微调，将影像问答、区域描述与目标定位整合到单一模型中。后续工作进一步向多时相序列推理（TEOChat#cite(<irvin2025teochat>)）、像素级指代掩膜输出（GeoPixel#cite(<shabbir2025geopixel>)）以及轻量级强化学习推理（TinyRS-R1#cite(<koksal2025tinyrsr1>)）延伸。

两条路线背后的核心分歧在于：端到端多模态大模型究竟能否靠“看图直接作答”替代外部专业工具链。近年来的定量评测给出了明确的否定信号。端到端RS-VLM虽擅长语义描述，却无法读写GeoPackage等空间容器、核验投影坐标与像元分辨率，也难以完成路网距离计算与多图层叠加分析。Lv等在Earth-Agent-Pro#cite(<lv2026earthagentpro>)中测试了GeoChat、TEOChat、LHRS-Bot与TerraScope等六种主流RS-VLM。结果显示，端到端模型在地面面积测量上的最高准确率仅为4.65%（TerraScope低至0.00%），在空间距离测量上也只有0.00%至0.78%。而一旦接入外部空间计算工具链，面积测量准确率便跃升至31.58%。这表明在需要严谨定量测算的对地观测场景中，必须引入能调度外部视觉模型与GIS工具的多步遥感智能体。

=== 遥感工具智能体与评测基准
将大语言模型的工具调度能力引入遥感解译，源于通用智能体中推理与行动交替推进的ReAct方法#cite(<yao2023react>)，以及以语言模型作为中枢串联专家模型的HuggingGPT思路#cite(<shen2023hugginggpt>)。围绕如何组织工具调用，当前遥感工具智能体主要分化出两类架构流派，评测重心也从单纯比对最终答案逐步转向核验空间中间数据。

第一类流派侧重在固定工具目录内集中编排，强调接口规范与执行可控。RS-Agent#cite(<xu2024rsagent>)把控制器、模块化遥感工具和领域知识检索结合起来，连通了自然语言指令与多步空间分析流程。Earth-Agent#cite(<feng2025earthagent>)按统一接口封装了上百个地球观测工具并配套Earth-Bench评测集，OpenEarthAgent#cite(<shabbir2026openearthagent>)则进一步把多源影像、感知模型与GIS工具链整合为大规模参考轨迹平台。第二类流派追求更强的复杂任务扩展能力，包括通过顶层规划与底层专家分工处理长任务链的分层多智能体架构（HiRS-Agent#cite(<mu2026hirsagent>)），以及允许智能体在开放环境中动态编写并注册新工具代码的方案（OpenEarth-Agent#cite(<zhao2026openearthcreation>)）。两派之间的核心权衡在于灵活性与稳定性：分层协作与动态生成工具虽拓宽了任务边界，但在真实容器环境下更容易出现参数错配与调用失控。图1-3直观对比了端到端遥感视觉语言模型与多步工具智能体的工作差异。

#capfig(
  image("../figures_v2/fig1_2_vlm_vs_agent.png", width: 14.8cm),
  caption: [端到端遥感视觉语言模型与遥感工具智能体的工作方式对比],
  label: <fig-ch1-paradigms>,
  placement: auto,
)

与架构演进同步，遥感与通用工具评测体系围绕“什么才算真正做对”也产生了明显分化。早期评测多只比对最终答案或调用过的工具名称，但ThinkGeo#cite(<shabbir2025thinkgeo>)、PhiLiveBench#cite(<dercole2026philivebench>)与GISAgentBench#cite(<pothuri2026gisagentbench>)先后指出，遥感与GIS任务里“工具名匹配”并不等价于地理计算正确，必须把分步规划合理性、参数精度、输出矢量几何与空间中间文件纳入独立核验。与此同时，通用领域的基准为检验提示词优化的泛化性与防退化能力提供了参照。其中，API-Bank#cite(<li2023apibank>)和StableToolBench#cite(<guo2024stabletoolbench>)分别侧重单步参数规范与带缓存的开放API多轮探索。AgentDojo#cite(<debenedetti2024agentdojo>)和tau2-bench#cite(<barres2025tau2bench>)则分别考察工具返回中的提示注入防护与双端业务数据库交互。表1-1汇总了上述代表性评测基准的特点。

#captab(
  caption: [国内外代表性遥感智能体与通用工具评测基准特点对比],
  label: <tab-ch1-benchmarks>,
  size: zh(5.5),
  placement: none,
)[
  | 评测基准 | 所属领域 | 输入模态与数据类型 | 工具执行方式 |
  | --- | --- | --- | --- |
  | Earth-Bench#cite(<feng2025earthagent>) | 地球观测 | 光学、多光谱遥感影像 | 标准化工具接口 |
  | ThinkGeo#cite(<shabbir2025thinkgeo>) | 遥感推理 | 单时相、多时相卫星影像 | 多步工具执行 |
  | OpenEarthAgent#cite(<shabbir2026openearthagent>) | 遥感与GIS | 光学、SAR、双期影像与矢量 | 真实感知与OSM、GIS容器 |
  | GISAgentBench#cite(<pothuri2026gisagentbench>) | 专业GIS | 矢量、栅格空间数据库 | 真实GIS引擎 |
  | PhiLiveBench#cite(<dercole2026philivebench>) | 地球观测 | 多源卫星观测数据 | 真实工具链 |
  | API-Bank#cite(<li2023apibank>) | 通用工具 | 自然语言对话 | 本地结构化API |
  | StableToolBench#cite(<guo2024stabletoolbench>) | 通用多轮 | 开放式复杂指令 | 稳定缓存与虚拟API |
  | AgentDojo#cite(<debenedetti2024agentdojo>) | 工具安全 | 办公与邮件上下文 | 沙箱业务工具 |
  | tau2-bench#cite(<barres2025tau2bench>) | 双端对话 | 用户与智能体双端交互 | 多域数据库与业务工具 |
]

=== 智能体经验记忆与非参数自进化
在不更新大模型权重的前提下利用历史轨迹持续改进决策，称为非参数自进化（Non-Parametric Self-Evolution）。现有研究按经验的积累范围与调度机制，大致可分为三个流派。

第一个流派聚焦单个任务内的即时修正与上下文管理。Self-Refine#cite(<madaan2023selfrefine>)、CRITIC#cite(<gou2024critic>)与Reflexion#cite(<shinn2023reflexion>)分别借助自我审视、外部工具验证和短期情景反思来修正当前轮次的失误，MemGPT#cite(<packer2023memgpt>)则仿照操作系统虚拟内存的分页机制管理超长对话。这类方法改动轻量，但经验往往局限于当前任务内部，很难跨题复用。

第二个流派转向跨任务工作流与推理策略的离线提炼。代表工作包括从成败轨迹对照中归纳经验条目的ExpeL#cite(<zhao2024expel>)、抽取网页高频操作模板的AWM#cite(<wang2025awm>)，以及在运行期持续维护策略备忘或联合离线蒸馏与在线检索的ReasoningBank#cite(<ouyang2025reasoningbank>)、Dynamic Cheatsheet#cite(<suzgun2025dynamiccheatsheet>)与EvolveR#cite(<wu2025evolver>)。近期遥感领域也顺着这一思路展开了探索，例如围绕实验循环沉淀经验的RingMoClaw#cite(<kang2026ringmoclaw>)、将成功处理链保存为技能并按需补工具的RemoteEvolver#cite(<xu2026remoteevolver>)，以及同步抽取工作流记忆与单步纠错规则的GeoForge#cite(<xiao2026geoforge>)。

第三个流派则重点改造记忆本身的组织结构与效用评估方式。从早期的开放环境代码技能库Voyager#cite(<wang2024voyager>)出发，近期工作把关联网络索引（A-MEM#cite(<xu2025amem>)）、基于运行时强化学习信号的效用更新（MemRL#cite(<zhang2026memrl>)）、记忆架构元搜索（MemEvolve#cite(<zhang2025memevolve>)）以及技能的创建、调用与更新维护（MemSkill#cite(<zhang2026memskill>)、MUSE-Autoskill#cite(<lin2026museautoskill>)）引入检索环节，不再单纯依赖文本向量相似度。

综合来看，该领域存在两个核心争议：一是经验粒度该选“整条工作流模板”还是“细粒度单步策略”，前者复用直接但步骤稍有变化就失效，后者灵活却难保证前后衔接。二是检索排序该看“问题文本相似”还是“历史执行收益”，仅靠文本相似容易召回看似相关却不合当前状态的错配案例。将这类通用方法迁移至遥感工具链时，上述矛盾会进一步凸显：两道题表述相近，输入模态和已有空间中间数据却可能截然不同，而且低频专用感知工具的历史样本极少，现有方案缺少针对模态中间数据前置条件的硬过滤和小样本平滑估计。

=== 自动提示词优化与规则演化
系统提示词规定了智能体的工具调用边界、填参规范、报错恢复与终止时机。为摆脱人工反复试错，自动提示词优化（Automatic Prompt Optimization）逐渐分化出两大主流路线：整段黑盒搜索派与模块化局部演化派。

第一类路线把整段提示词视为待优化对象，依托搜索或进化算法迭代改写。早期工作如Plan-and-Solve#cite(<wang2023plansolve>)、APE#cite(<zhou2023ape>)与ProTeGi#cite(<pryzant2023protegi>)尝试通过分步引导、批量候选打分和“错误反思加束搜索”改写单轮指令。随后，研究者引入遗传与差分进化（EvoPrompt#cite(<guo2024evoprompt>)、Promptbreeder#cite(<fernando2024promptbreeder>)）、蒙特卡洛树搜索（PromptAgent#cite(<wang2024promptagent>)）、上下文历史轨迹寻优（OPRO#cite(<yang2024opro>)）以及结合轨迹反思与帕累托前沿筛选的GEPA#cite(<agrawal2026gepa>)，不断扩大离散文本空间的搜索效率。这类方法的优势在于探索自由度高，但缺陷同样突出：一次重写牵动整篇提示，很难定位究竟哪句话带来了收益或引发了掉分。

第二类路线主张把提示词拆解为结构化组件或单条规则，按归因信号做局部增量修订。DSPy#cite(<khattab2024dspy>)、MIPRO#cite(<opsahlong2024mipro>)与TextGrad#cite(<yuksekgonul2025textgrad>)把多阶段调用抽象为计算图，分别通过声明式编译和“文本梯度”反向传播更新局部节点指令。面向多轮工具交互，ACE#cite(<zhang2025ace>)用增量策略手册替代整段覆盖以防规则丢失，RACE#cite(<chen2026race>)通过分支回放评估单条规则的边际贡献，PRISM#cite(<zhao2026prism>)则主张在修改提示词前先做分层故障归因，分清问题出在提示层、工具定义层还是中间件层。

两类路线之间的核心矛盾集中在“探索广度”与“改动可控性”的冲突上。正如Lumer等#cite(<lumer2026deepresearch>)在主题隔离与多次重复实验中所警示的，在小样本上反复改写提示极易过拟合特定错题，导致看似合理的修复变成过宽约束，在未见任务上引发隐蔽退化。现有方法虽然意识到了局部演化和分层归因的重要性，但在外部环境波动与模型自身缺陷混杂的真实多步工具任务中，仍缺少把故障过滤、条件化局部补丁、新旧版本配对收窄和回归门控衔接起来的完整流程。

=== 工具智能体强化学习与信用分配
外部经验与静态提示词都不改动模型权重，当边缘部署或算力条件迫使系统采用小规模开源模型时，模型本身的格式遵循与多步决策短板往往仍需通过参数优化来补齐。常见范式是先借参数高效微调完成冷启动，再通过在线强化学习吸收环境交互反馈。

在微调与策略优化层面，LoRA#cite(<hu2022lora>)、DoRA#cite(<liu2024dora>)与PiSSA#cite(<meng2024pissa>)等旁路微调方法降低了显存门槛。进入强化学习阶段后，无价值网络的策略梯度路线因省去庞大的评论家网络而成为主流：RLOO#cite(<ahmadian2024rloo>)、GRPO#cite(<shao2024deepseekmath>)与REINFORCE++#cite(<hu2025reinforcepp>)分别采用留一基线、组内归一化与全局批次归一化来稳定梯度估计。围绕这一框架，Search-R1#cite(<jin2025searchr1>)、ARTIST#cite(<singh2025artist>)与WebAgent-R1#cite(<wei2025webagentr1>)实现了多轮端到端工具交互训练。针对多步采样容易出现方差放大与策略退化的问题，后续工作从多个方向加以改进。在系统与稳定性方面，RAGEN#cite(<wang2025ragen>)分析了多轮不稳机制，Agent Lightning#cite(<luo2025agentlightning>)与Agent-R1#cite(<cheng2025agentr1>)将环境与训练器解耦以支持多轮并发采样。在反馈与探索方面，Tool-R1#cite(<zhang2025toolr1>)和SkillRL#cite(<xia2026skillrl>)引入代码或技能反馈，ToolRL#cite(<qian2025toolrl>)对比了不同奖励粒度，ARPO#cite(<dong2026arpo>)则按策略熵动态分配分支采样预算。

随着交互轮次拉长，该领域的核心争议集中在“结果稀疏奖励”与“细粒度过程信用分配”之间的取舍。仅靠最终得分做轨迹级更新虽然省去了逐步标注成本，却难以分辨长链路中哪一步真正有效、哪一步引发了后续错误。为此，过程监督与细粒度信用分配流派逐渐兴起。在数学推理中，PRM800K#cite(<lightman2024letsverify>)和Math-Shepherd#cite(<wang2024mathshepherd>)证明了步骤级监督的优势。在多轮工具智能体中，研究进一步发展出轨迹与状态双层优势估计（GiGPO#cite(<feng2025gigpo>)）、回合级优势分配（GTPO#cite(<ding2026gtpo>)、Turn-PPO#cite(<li2026turnppo>)）、基于前置谓词依赖图的子目标归因（DARS#cite(<chen2026dars>)），以及区分错误引入、错误继承与主动纠错的责任划分方法（ECHO#cite(<diao2026echo>)）。

在遥感智能体领域，强化学习探索也已起步。WeaveAgent#cite(<pang2026weaveagent>)用微调加GRPO训练模型在高分影像上自主决策是否裁剪放大，Earth-Agent-Pro#cite(<lv2026earthagentpro>)结合规划器微调与执行器节点级GRPO以提升参数准确率，HiRS-Agent#cite(<mu2026hirsagent>)尝试了验证信号引导的分层强化学习。其中，RSure-Agent#cite(<liu2026rsureagent>)明确指出了遥感工具链中一个容易被忽视的痛点：工具接口返回“成功”并不意味着生成结果在地理语义上可用，必须核验工具返回内容。然而，现有方法大多仍停留在文本规则校验或人工标注层面，既未直接读取栅格与矢量文件头建立跨步骤数据依赖图，也尚未在信用回传中剔除网络超时等外部故障与前置缺层引发的连锁报错。

=== 现有研究的不足与关键挑战
表1-2归纳了上述五个方向的主要研究对象与代表工作。尽管现有研究已建立起遥感工具调度的基本框架，并在外部经验、提示优化与强化学习方向取得进展，但在真实多步遥感工具环境中，仍存在以下三项有待解决的关键挑战：

#captab(
  caption: [国内外相关研究方向与代表工作汇总],
  label: <tab-ch1-related>,
  placement: auto,
)[
  #set text(zh(5.5))
  #table(
    columns: (1.3fr, 2.35fr, 1.85fr),
    stroke: (x, y) => if y > 1 { (top: 0.4pt + luma(185)) } else { none },
    align: (left, left, left),
    inset: (x: 4pt, y: 4pt),
    table.header([研究方向], [代表工作], [主要研究对象]),
    table.hline(stroke: 0.75pt),
    [遥感基础模型与视觉理解], [RemoteCLIP#cite(<liu2024remoteclip>)、EarthGPT#cite(<zhang2024earthgpt>)、SkyEyeGPT#cite(<zhan2025skyeyegpt>)、TEOChat#cite(<irvin2025teochat>)、GeoChat#cite(<kuckreja2024geochat>)], [多传感器视觉特征、时序对话与区域、像素定位],
    [遥感工具智能体与基准], [RS-Agent#cite(<xu2024rsagent>)、Earth-Agent#cite(<feng2025earthagent>)、OpenEarthAgent#cite(<shabbir2026openearthagent>)、GISAgentBench#cite(<pothuri2026gisagentbench>)], [多步任务规划、工具编排与空间输出核验],
    [经验与技能记忆演化], [Voyager#cite(<wang2024voyager>)、AWM#cite(<wang2025awm>)、A-MEM#cite(<xu2025amem>)、MemRL#cite(<zhang2026memrl>)、GeoForge#cite(<xiao2026geoforge>)], [轨迹反思、工作流记忆、效用检索与技能积累],
    [提示与执行协议优化], [TextGrad#cite(<yuksekgonul2025textgrad>)、DSPy#cite(<khattab2024dspy>)、GEPA#cite(<agrawal2026gepa>)、RACE#cite(<chen2026race>)、PRISM#cite(<zhao2026prism>)], [文本梯度优化、声明式编译、单规则评估与分层纠错],
    [工具强化学习与信用分配], [GTPO#cite(<ding2026gtpo>)、Turn-PPO#cite(<li2026turnppo>)、ARPO#cite(<dong2026arpo>)、GiGPO#cite(<feng2025gigpo>)、HiRS-Agent#cite(<mu2026hirsagent>)], [多轮策略采样、回合级优势与依赖图信用分配],
  )
]

（1）输入模态与中间数据不同导致的经验用错，以及工具频次长尾问题。多步遥感分析严格受物理元数据与中间数据状态约束。例如做目标量测时，实际地面面积与直线距离须结合地面采样距离（GSD）由像素值换算得到。多时相变化分析里早晚两期影像常调同一光谱指数接口，同一空间容器下又往往混存多个专题图层。

这就导致两道题即便文字表述很像，所处数据阶段和输入模态也可能完全不同。如果沿用通用经验记忆的做法按文本相似度检索整条轨迹，很容易在单图任务里误推双时相工具，或者在掩膜已经算出来之后继续推荐分割。再加上遥感工具数据常呈现明显长尾分布，在OpenEarthAgent数据集中，高频GIS和计算工具出现上千次，低频专用感知工具只出现十余次，直接依据少量历史样本估计尾部工具的调用质量往往不够可靠。

（2）系统提示规则不明确，以及整段改写容易引发退化的问题。真实轨迹分析表明，很多多步失败并不是模型推理能力不够，而是系统提示词里的执行规则缺少清晰约定。在OpenEarthAgent中甚至出现推理能力较强的模型在规则不清的提示下绕开环境提供的工具自行估算，导致工具指标反而低于较弱模型，最终答案分数也较低。

参数与图层角色绑错、接口报错后拿无效参数原样重试、未满足用户要求的统计粒度就提前结束任务，这类共性缺陷会跨任务反复出现。但传统自动提示优化多以整段自由改写和总体平均分选优为主，一次改动牵涉多条规则，很难查清某次掉分究竟源于哪条修改，还容易把局部修复变成无条件的全局限制。例如为防止循环调用而简单禁止重复调用同一工具，就会误拦合理的双年份光谱指数建层，引发跨任务性能退化。

（3）小模型能力有限，且多步强化学习反馈稀疏、出错原因混杂。当部署算力受限，只能选用像3B参数量这样的小模型时，外部经验提示和静态提示词都不会更新模型参数，小模型在按格式调用工具、给遥感影像选视觉模型以及连续做数值计算时仍然容易出错。

如果直接把GRPO、RLOO、REINFORCE++这类常规轨迹级强化学习用到多工具遥感场景，会遇到两个主要问题。第一，单纯依靠接口报错信号设计奖励，和空间语义层面的真实目标脱节，训练后模型效果很难提升。第二，遥感任务轨迹中的失败来源很杂，既有模型自身错误（如向GIS工具传入JPEG图像而非GeoPackage、虚构文件路径），也有网络波动这类外部随机故障，还有前置步骤出错带来的后续工具缺层异常。如果把这些情况全部合并成最后的单一奖励分数，算法既难以定位最先出错的动作步骤，还会将外部故障与连锁报错错误归因于模型参数。

== 研究内容
针对上面三项挑战，本文在真实遥感工具执行环境和OpenEarthAgent基准上，围绕跨步骤遥感数据状态的衔接与利用，从单步经验复用、静态提示词演化和小模型强化学习三个层面开展研究，主要工作如下：

（1）基于数据状态转移的经验自进化方法（Data-State Transition Experience Evolution，DSTE）。针对第一项挑战，本文不再按问题文本相似度检索整条历史轨迹，而是把真实训练轨迹切分成单步状态转移记录，按转移族和具体工具两层组织，记录当前输入模态、已有中间数据、要做的动作、参数对应关系以及执行后的结果状态。运行时先做硬过滤，排除与当前影像模态或中间数据不符的候选经验，再用词法和结构排序混合检索，避免跨模态误调或重复调用。针对长尾工具样本稀少导致估计不稳的问题，采用经验贝叶斯平滑把低频工具的得分向所在转移族收缩，并加入面向GSD换算和图层依赖的轻量过程检查。在OpenEarthAgent测试集上，该方法相对基础智能体（ReAct）和六种经验自进化基线明显提高了工具链匹配率与执行效率，并通过组件消融验证了各部分的作用。

（2）基于轨迹诊断与版本对比的静态提示词自进化方法（Trajectory-Diagnosed Prompt Evolution，TDPE）。针对第二项挑战，本文用结构化的局部补丁替代整段提示词自由改写，将执行规则拆成带触发条件、作用范围和风险等级的协议补丁，并在正式合并前用静态检查拦住冲突条目。整个更新过程分为两阶段。第一阶段先从失败轨迹里过滤外部异常，定位模型反复出现的规则缺口并生成候选补丁。第二阶段把新旧版本提示词在同一批任务上的轨迹逐题对比，优先检查变差的样本，把过宽的规则收窄到具体触发边界（例如无效原地重试），最后由回归门控决定保留还是回滚。在OpenEarthAgent、StableToolBench、API-Bank、tau2-bench与AgentDojo等基准上与多种方法对比，验证了各模块的有效性。

（3）基于空间数据依赖与信用分配的强化学习方法（Spatial Data-Dependency Credit Assignment，SDCA）。针对第三项挑战，本文不再只看最终答案对不对或接口有没有报错来给整条轨迹打分，而是由程序直接读取影像和矢量文件头信息、GeoPackage图层目录以及每一步的参数来源，把前面生成的文件和后面使用它的步骤连成一张依赖图。训练时先做故障过滤，把网络超时这类外部异常以及前置链路出错拖累后续链路的情况区分开，避免把不属于模型的问题更新到参数权重上。同时把后续检查结果和最终答案是否有据可查的信号沿着依赖图传回前面真正起作用的工具步骤，并只在模型自己生成的动作位置更新参数。在OpenEarthAgent测试集上与多种监督微调及在线强化学习方法对比，该方法在问答准确率、工具链匹配精度与出图交付方面均取得了更好的综合表现。

== 论文安排
全文共分五章，整体技术路线如图1-4所示，各章安排如下：

#capfig(
  image("../figures_v2/fig1_3_thesis_roadmap.svg", width: 14.2cm),
  caption: [本文研究内容与全篇技术路线总图],
  label: <fig-ch1-roadmap>,
  placement: auto,
)

第1章为绪论，说明多模态遥感智能体的研究背景与意义，梳理相关研究现状并总结三项主要挑战，随后交代本文的研究内容与章节安排。

第2章研究基于数据状态转移的经验自进化方法（DSTE），先分析OpenEarthAgent多模态任务的数据特征并给出多轮交互与数据状态的形式化定义，介绍单步经验表示、模态过滤和双层平滑方法，再说明统一实验环境与评价指标，并给出对比、消融与真实轨迹案例分析。

第3章研究基于轨迹诊断与版本对比的静态提示词自进化方法（TDPE），提出带触发条件的协议补丁与两阶段演化门控框架，并在多个工具基准与遥感案例上验证降低错误率和防止退化的效果。

第4章研究基于空间数据依赖与信用分配的强化学习方法（SDCA），先通过小规模开源模型的微调与常规强化学习对照找出训练瓶颈，再提出数据依赖图与按错误原因过滤的信用分配方法，给出空间校验、离线消融和在线训练结果。

第5章总结全文工作与核心结论，说明当前研究在视觉感知误差传递与泛化方面的局限，并展望后续研究方向。
