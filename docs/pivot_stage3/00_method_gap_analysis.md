# 方法差距

Git 版本 86ff6be172690e029ce9f3e2dd72c65915eb3d6b 的 Prompt 将 coherence、content synthesis、时间评分、预测效用重排、交叉注意力和 MIMO 列为研究方向。当时的 Stage 1 实施范围只包含数据准备与审计。

| 部分 | 原 ReTaMTSF | Stage 2 PIVOT-Base | Stage 3 |
|---|---|---|---|
| 数值检索 | 分帧 Hann 窗，CPSD/APSD 比值后平均频率。在指定目标和参考数据库间选 Top-K | Mask 中心化内积与整窗 FFT 幅值余弦各占一半 | 成对共享有效片段的 Welch coherence，非 DC 频点，明确剔除退化对 |
| 数值合成 | 目标及参考嵌入按时间及内容维度注意力，再加入 FFN | 参考通道均值经线性映射并残差加入 | 加权参考通道注意力与门控残差，保留原目标表示 |
| 文本检索 | query 与文档向量相似度，亦有 aligned/random 路径。部分实现不足 K 时重复文档 | As-of 后按语义与新近性排序。每通道一组 Top-K | 有界 As-of 粗检索与通道、步长重排。Jena 保留逐小时预报候选 |
| 预测效用 | 未对单文档带来的误差变化建立监督 | 无 | 同一 Teacher 的两种输入模式、时间交叉拟合标签、独立训练的冻结评分器 |
| 融合 | 文本序列作 query、合成后的时间序列作 memory。分支内临时创建 channel_align | 每通道融合 [B,C,K,384]，随后由头一次输出 H 步 | 历史表示加步长条件作为 query，逐步加权文本。全部可训练层在初始化注册 |
| 输出 | Model 张量接口保留 C_T，实际历史实验配置使用单目标 | [B,H,C]，固定全通道 Mask | 沿用同一输出与队列，带独立逐步数值解码对照 |

原始 utils/Coherence_Compute.py 在多段时计算互谱与自谱，没有成对缺失和常数筛选，单段会退化。原始 ContentSynthesis 保留参考和时间 token 后在两轴做注意力。Stage 3 为全通道预测使用已编码通道向量和门控注意力，保留原思想并明确改变了计算图。Stage 2 的 CTSR 与频域相干估计不同。

StockNet 对照使用 v1，Jena 使用 v2，CAISO 使用 v3。Jena 旧主表没有单列 Naive、DLinear 和 PatchTST，本轮将旧实现迁入同一 Jena 样本与协议。
