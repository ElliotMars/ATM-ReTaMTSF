# 模型、检索与公平性

Patch Encoder → 可选 CTSR(K=4) → 冻结384维MiniLM文本及 age/区域/修订特征 → STR(K=4) → Cross Attention → Gated Residual Fusion → 20通道 H 步输出。复用 v1 已验收数值结构、损失/指标/训练思想，v3独立 Dataset、时间权限、模型包装和训练入口；共享代码 SHA 纳入 checkpoint binding，未改 v1/v2 文件。

查询只取 x 历史：最近24h需求水平相对train均值±0.5std，最近24h与前24h需求均值差超过±500MW定义趋势；最近6h solar/demand>0.10、wind/demand>0.08；24h需求波动与train std比较。3×3×2×2×2=72个历史状态，20通道确定性英语描述，384维冻结 query cache。Temperature-related load pressure 是检索关联假设，不冒充观测温度；不读取 y、未来天气或测试统计构造查询。

所有通道可访问五个办公室全部合法公告。需求、进口和热电使用全局文本；Solar描述云量/沿海低云/日照，Wind描述风与风暴，Hydro描述雨雪积雪，CO2描述燃料天气相关负荷。区域先验按办公室顺序 MTR/SGX/LOX/STO/HNX：Solar=[.8,1,1,.9,1]，Wind=[1,.9,1,.85,1]，Hydro=[.6,.5,.6,1,1]，Geothermal=[1,.7,.7,.8,1]，其余全1。它们是预设相关性假设，没有用测试表现学习地区映射；多区域可以共同影响同一通道。

合法池确定后，score=cos(query,chunk)+0.05×region_affinity+0.2×exp(−age_hours/72)。age从assumed_available_at计算。语义对照去掉时间项；Latest选合法池最新，Mean平均整个合法池所有片段（文档前缀和加速，非只取TopK），Random确定seed/origin/channel随机数，Shuffled只在当前合法origin内置换通道关联，绝不跨未来origin搬文本。缓存的内容分数只用于当前已经合法的模板。文本元数据投影3→384后融合；全mask时融合严格返回数值表示。

主表九种：Naive、DLinear、PatchTST-style、PIVOT Numerical Backbone、Text Mean、Latest、Semantic、Semantic+Temporal、Full PIVOT。Semantic等主表控制关闭CTSR，Full打开；without_ctsr与semantic_temporal相同结构，without_temporal与semantic主表在CTSR设置上不同，不能把主表差异全部归因为时间权重。without_str用全合法池平均替代STR；without_fusion/text_missing/strict_numeric保留原池权限但不给模型文本。部分消融与数值主表计算图等价，需作为控制而非独立新方法解释。

总参数含已实例化但某些模式不激活的模块；MiniLM冻结参数不计入可训练模型总参数。以下为CPU、batch1、每split一个真实样本的工程成本，受warm cache影响，不是正式训练预算或性能结论。formal每run继续记录参数、训练/验证/推理秒数、CUDA峰值、版本。

| H | 方法 | 总参数 | 单步训练秒(含加载) | 测试推理秒(含检索) |
|---|---|---|---|---|
| 24 | naive | 0 | 0.0000 | 0.0034 |
| 24 | dlinear | 25968 | 0.0079 | 0.0052 |
| 24 | patchtst | 33528 | 0.0124 | 0.0061 |
| 24 | numeric_backbone | 34680 | 0.0136 | 0.0053 |
| 24 | text_mean | 34680 | 0.0162 | 0.0073 |
| 24 | latest | 34680 | 0.2120 | 0.0061 |
| 24 | semantic | 34680 | 0.5034 | 0.0064 |
| 24 | semantic_temporal | 34680 | 0.2701 | 0.0071 |
| 24 | full_pivot | 34680 | 0.0610 | 0.0073 |
| 72 | naive | 0 | 0.0000 | 0.0055 |
| 72 | dlinear | 77904 | 0.0051 | 0.0481 |
| 72 | patchtst | 35112 | 0.0104 | 0.0074 |
| 72 | numeric_backbone | 36264 | 0.0168 | 0.0098 |
| 72 | text_mean | 36264 | 0.0143 | 0.0099 |
| 72 | latest | 36264 | 0.0225 | 0.0109 |
| 72 | semantic | 36264 | 0.0591 | 0.0098 |
| 72 | semantic_temporal | 36264 | 0.0605 | 0.0108 |
| 72 | full_pivot | 36264 | 0.0611 | 0.0103 |
| 168 | naive | 0 | 0.0000 | 0.0066 |
| 168 | dlinear | 181776 | 0.0063 | 0.0052 |
| 168 | patchtst | 38280 | 0.0109 | 0.0090 |
| 168 | numeric_backbone | 39432 | 0.0125 | 0.0083 |
| 168 | text_mean | 39432 | 0.0140 | 0.0088 |
| 168 | latest | 39432 | 0.0229 | 0.0099 |
| 168 | semantic | 39432 | 0.0619 | 0.0580 |
| 168 | semantic_temporal | 39432 | 0.0633 | 0.0571 |
| 168 | full_pivot | 39432 | 0.0744 | 0.0676 |

所有默认方法同H共享starts、truth、target mask及原始文本权限池；实际27个smoke已独立核对。缺文本不删数值窗口。时区敏感性在Pacific/UTC/固定PST共同合法原始行交集比较，三套实验的 x/y 和原始naive行ID相同，仅物理UTC/公告权限随假设变化；不能从该测试集MSE倒选时区。严格输入实验改变输入mask而不改变目标或sample。

当前工程未计量完整正式epoch成本，也没有GPU可用；CPU路径已实测。ONNX文本编码是离线预处理成本，不与模型训练时间混为一谈。现代预训练MiniLM可能带有晚于历史期的语言先验，论文需披露冻结模型版本与该限制。
