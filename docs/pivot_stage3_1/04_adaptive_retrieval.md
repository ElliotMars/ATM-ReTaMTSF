# 自适应证据选择与步长对照

Forecast 的步长参数在同一新架构的所有核心对照保持开启。without_retrieval_horizon 仅把 Scorer 的显式步长 embedding 输入清零，保留其它元数据。channelwise_retrieval 进一步关闭 Scorer 的相对目标时间输入。在 StockNet/CAISO，同一通道的已授权池在各预测步共享，从而可以复用同一选集。Jena 只能共享与步长编号无关的评分策略，始终按每个目标时刻过滤其事实。关闭显式步长编码依然可以保留事实自身的提前量等结构语义。

每轮先限定未选且合法候选，使用 \(\hat U>\delta\) 原始归一化效用直接判定，再以综合分数选择。高语义分无权越过效用阈值。分数并列时保留候选原顺序，重复全局文档 ID 在合法检查后归一到第一个 slot。某目标没有通过者即停止，不随其它目标继续选择而复活。空集保留数值预测逐元素一致，填充位永远不参与融合。

| 对照 | Utility 条件 | 是否按阈值提前停 |
|---|---|---|
| singleton_fixed | 空集合 | 否 |
| singleton_adaptive | 空集合 | 是 |
| conditional_fixed | 当前集合 | 否 |
| full_pivot / conditional_adaptive | 当前集合 | 是 |

零阈值是未经校准的预设。手动校准入口只允许 Validation，使用冻结 Scorer 和最后一个 Train Teacher，在预定网格 [0,.05,.1,.2,.5,1] 上按各有正负值集合大小的判别 balanced accuracy 取均值，并列取较小阈值。校准产物绑定 Scorer，并在 Forecast 前固定。测试诊断只读取封存后的预测模型，不生成可被训练读取的标签分片。

预测报告给出实际K直方图、早停比例、逐预测步和通道的候选拒绝率与访问量。拒绝率以实际访问的未选候选为分母，候选可跨轮重复被访问。事后诊断用真实 Teacher proxy 报告准入混淆矩阵、假接纳、假拒绝、同权重 Fixed 配对误差、集合实际内容重复及两两余弦。余弦与内容重复需要结合 Teacher 和 Forecast 误差解释。
