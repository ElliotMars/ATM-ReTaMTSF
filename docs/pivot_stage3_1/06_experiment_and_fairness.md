# 分层实验与公平性

| 矩阵 | 组成 |
|---|---|
| Screening | StockNet H5、Jena H24、CAISO H24，种子2024。CTSR-only、Semantic+Temporal、Stage 3 Legacy 与四种效用策略 |
| Main | numerical_only、ctsr_only、semantic_temporal、stage3_legacy、singleton_fixed、singleton_adaptive、conditional_fixed、full_pivot |
| Ablations | without_retrieval_horizon、channelwise_retrieval、without_set_features、pure_coherence、pairwise_pearson、without_ctsr、stage2_similarity、random_channel |
| 可选 Sensitivity | 原延迟、时区共同样本及 CAISO strict inputs；预算和阈值开关可单独指定 |

without_utility 与 semantic_temporal 别名相同。conditional_adaptive 与 reliability_coherence 指向 full_pivot。without_synthesis 和 without_ctsr 在当前残差架构均禁用参考增强，避免重复训练。原 Stage 3 的混合步长消融不进入新矩阵。Jena H336 可明确指定。

同一新模型的四个策略共享 Teacher、标签与 Scorer。只改检索步长、逐通道规则或集合特征需重新拟合 Scorer，可复用原标签。改变数值检索方法、权限、M 或最大集合预算需要独立核验。K=8 自动要求训练覆盖至7条条件，Teacher 有数据时训练至8条文本，Jena 受源档位上限约束。新方法和旧方法整体差异不能单归因于条件集合。

以 Stage 3.1 的代码与 Stage 3 共享模块哈希、数据 Seal、候选参数、Fold、存储的候选指纹和上游 Seal 绑定每阶段。Stage 3 Legacy 使用原算法，但将本轮运行隔离在 Stage 3.1 目录。原 Stage 2 和 Stage 3 交付不被覆盖。

三个数据集数据时钟、样本 ID、目标 Mask 和 Scaler 沿用上一阶段。股票的 archived tweet 默认+1h，原敏感性0/3h单列。Jena 固定CET、GFS 两端点名义时刻较晚者+12h，支持3h/6h。CAISO Pacific、WMO+3h，支持1h/6h与严格输入。外部发布时间与接收时点仍为条件假设，上游插值、归档修订和现代 MiniLM 风险依然存在。

每行的 Teacher 数为独立依赖任务数，正式每任务含3折。三矩阵相互重叠的成功产物会复用。

| 矩阵 | Teacher任务 | Teacher折拟合 | 标签任务 | Scorer训练 | Forecast训练 |
|---|---|---|---|---|---|
| main | 54 | 162 | 54 | 54 | 216 |
| ablations | 162 | 486 | 162 | 216 | 216 |
| screening | 6 | 18 | 6 | 6 | 21 |
