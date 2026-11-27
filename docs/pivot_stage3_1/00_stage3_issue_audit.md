# Stage 3 实现审计

基准提交为 f922a04232c3c45a468bddc2a4f032ed27cb9595。旧实现作为独立对照保留。

| 审计项 | Stage 3 的实际行为 | Stage 3.1 修复 |
|---|---|---|
| 检索与预测步长 | models.py 的 UtilityScorer.horizon 和 PIVOT.steps 是不同参数，但 settings.py 的 without_horizon 同时关闭二者，并改变一部分时间字段。channelwise 关闭显式检索步长及相对有效时刻。utility_no_horizon 仅关闭 Scorer 的步长 embedding | 默认矩阵独立切换检索 embedding，预测步长始终开启 |
| 固定选取 | models.py 的 rank 对有效候选排序，仍可选入预测效用为负的文本。样本无文本时，掩码融合退化到数值路径 | 独立的效用门槛、停机与空集合路径 |
| 单键 Teacher | teacher_blocks 训练数值和单条文本，HorizonFusion.single 直接求 V，softmax 权重为1。Q/K 不参与这条训练图 | 使用共享的真实多键 Attention，联合训练0至K文本 |
| 折外隔离 | workflow.py 的 folds 保留早期40%预热与后续三个时间块，按最后目标的可用时刻 purge，前缀归一化与早期冻结编码器 | 保留隔离，增加集合预算、采样器、紧凑标签和依赖哈希 |
| 数值检索 | coherence.py 的 Welch 自谱与互谱使用成对共同完整片段，至少3段有效。Pearson 分支按各列单独有效点中心化后做零填充内积 | 真实共同观测 Pearson，按共同片段数将 Welch 向绝对 Pearson 收缩 |
| 缓存与张量 | data.py 去重候选向量为 bank 和 slot，现成天气索引只对合法模板打分，models.py 分块；原标签存储候选轴上的密集值及 Mask | 复用向量 bank、候选分块、增量统计、合法稀疏记录 |
| 预测接口 | 共享标量头依赖步长表示，可一次输出全部 C 通道 | 沿用相同头及 [B,H,C] 输出，固定检索和解码的职责 |

查阅范围包括 Stage 3 的 models、coherence、data、settings、workflow、train、cli、metrics、collect、原测试与交付文档。Stage 3 的文档按实际运行行为保留，不作为新版代码的实现说明。
