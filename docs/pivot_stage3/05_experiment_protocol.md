# 实验与对照

核心组全部共享新逐步解码器、Patch Encoder、宽度32、8步计算块、默认 M=32/K=4、AdamW、batch8、lr=0.001 和种子 2024/2025/2026。正式预测最多30轮，验证标准化 masked MSE 早停耐心5轮。Teacher 每折10轮，Scorer 训练5轮。暂未用测试结果决定任何配置。

| 核心组 | Coherence 与合成 | 语义 | 新近性 | 效用 | 逐步融合 |
|---|---|---|---|---|---|
| numerical | 关 | 关 | 关 | 关 | 关 |
| ctsr_only | 开 | 关 | 关 | 关 | 关 |
| semantic | 开 | 开 | 关 | 关 | 开 |
| semantic_temporal | 开 | 开 | 开 | 关 | 开 |
| semantic_utility | 开 | 开 | 关 | 开 | 开 |
| full_pivot | 开 | 开 | 开 | 开 | 开 |

去掉时间和语义项时同样在粗检索阶段去掉相应项。候选数量预算不变，Top-M 成员可能变化，因此严格说比较的是整个检索策略。无效用开关与对应无效用主表使用相同候选协议。关闭 CTSR 后合成没有参考，因而与不合成控制的数值路径等价。

Stage 2 对照包括 Naive、DLinear、PatchTST-style、PIVOT-Base、旧数值 Backbone、Text Mean、Latest、旧 Semantic、旧 Semantic+Temporal。iTransformer-style 在同一数据上将每个通道的历史与 Mask 嵌入为 variate token，采用通道间 Transformer、自身历史动态归一化和逐通道多步头。它是本地可执行适配，网络宽度和配方由此协议冻结。[iTransformer 原论文](https://proceedings.iclr.cc/paper_files/paper/2024/hash/2ea18fdc667e0ef2ad82b2b4d65147ad-Abstract-Conference.html)

ReTime 提供检索和内容合成的数值方法，现有论文接口不能直接替代三数据集的异构文本管线，严格复现需要统一参考时钟及 MIMO 数据适配。TGTSF 的频道描述与逐时文本可直接类比 Jena，但需要额外适配 StockNet 实体索引和 CAISO 隐式步长，并加入相同 As-of 与共同窗口约束。两项完整外部适配留 Stage 4。当前三数据集没有引用其他划分的论文分数作对照。[ReTime 原论文](https://arxiv.org/abs/2209.13525) · [TGTSF 原论文](https://arxiv.org/abs/2405.13522)

| 消融 | 控制 |
|---|---|
| without_ctsr / without_synthesis | 分别关参考选择或参考合成 |
| without_semantic / without_temporal / without_utility | 分别去掉对应评分，保留权限 |
| without_horizon / channelwise / utility_no_horizon | 分别禁用解码/重排步长，按通道共享重排规则，仅去掉 Scorer 步长 embedding |
| without_fusion / text_missing | 全部数值退化，样本保留 |
| random_eligible / shuffled_content | 合法组内随机抽取，或保留发出时间与候选 ID 后置换合法正文 |
| metadata_only / content_only | 前者不索引真实正文向量，后者移除可学习时间、地区和修订元数据以及显式新近性/区域分数，保留硬权限 |
| pearson / stage2_similarity / random_channel | 参考通道选择评分 |
| m16 / m64 / k1 / k8 | 粗细预算 |
| StockNet 专项 | 既有 lag0/3 敏感性，默认仍为1h |
| Jena 专项 | utility_no_valid_time、lag3/6、timezone_cet_common/berlin/utc |
| CAISO 专项 | strict_inputs_full/numeric、lag1/6、timezone_pacific_common/utc/fixed_pst |

Jena 的 channelwise 去掉效用步长编码和相对有效时刻输入，仍只在每个目标步的合法 GFS 候选内比较，保留预报自身的年龄与提前量。without_horizon 额外关解码步长及融合的相对有效时刻输入。utility_no_valid_time 去掉评分器的显式目标时间及提前量三项，保持源权限过滤。Utility without Horizon Embedding 只移除一个输入，其他权限或结构时间仍可携带时间线索。

默认主表为459个预测执行任务，其中27个 Naive 无优化器。默认消融为702个预测训练任务。完整配置表覆盖 Jena 可选 H336；它不进默认计划。各比较作用域保持目标和样本一致，时区共同队列单独汇总。Coverage、每通道原单位 MSE/MAE、聚合标准化 MSE/MAE、按长度 H 的起点块 Bootstrap 区间与对照配对差值另存。输出总参数包括已注册但禁用的组件。Scorer 和冻结 history encoder 的参数分列。

按 Dataset、H、seed、输入权限、时区、延迟、候选配置和源码/数据哈希绑定 A、B、C。改变 Scorer 的步长或时间特征可共享同一 Teacher/标签，单独拟合 C。GFS 刻意以选定文本决定与 Full 相同的候选，再换为原数值投影以比较表征。只调整最终 K 或融合的实验可共享评分器。改变 CTSR 或数值合成的实验共享 Teacher 标签，但因评分器的历史编码路径同步变更，需要重新拟合 C。范围错误或阶段缺失时脚本在训练前给出依赖产物路径。
