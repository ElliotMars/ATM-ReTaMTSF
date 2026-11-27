# 固定实验协议

75个YAML=3H×(9主表+16消融)；所有配置已经落地并dry-run。seed=2024/2025/2026；L360/C20，H24/72/168，batch8、AdamW lr0.001/wd0.0001，最多30epochs、patience5，按validation standardized masked MSE保存best，测试仅最终评估。dim32/layer1/head4/patch16/stride8/dropout0.1；所有方法使用相同有效窗口与标签权限。时区、办公室、30天窗口、TopK、区域规则均先于训练固定，禁止按测试集选取。

主表：9×3H×3seed=81任务，其中Naive9个为零优化评估，可训练72个。消融16×3H×3seed=144个可训练任务。合计225个执行任务，**216次独立带优化器训练+9次Naive评估**，不是225次训练。

16消融：without_ctsr、without_str、without_temporal、without_fusion、random_eligible、shuffled_eligible、text_missing、topk1、topk8、lag1、lag6、timezone_pacific_common、timezone_utc、timezone_fixed_pst、strict_inputs_full、strict_inputs_numeric。控制可重复某些主表结构，不应在论文中重复计算独立证据。

本轮只执行27个pilot(seed2024)，24个训练模型各1step、3Naive0step，检查点保存/回读、所有输出finite。另12个季节×H真实前向反向probe不执行任何optimizer step，三个真实源verified-receipt-only零文本case、三个严格输入forward；validation/test上的梯度仅验证工程图，权重未更新，未用于选择参数。378个pytest全部通过（含旧版324个与本轮54个），两个warning分别是刻意重复ZIP名与transformers弃用提示。一次测试收集因v2/v3同名模块失败后，把本轮测试文件改为唯一名，最终完整重跑通过，日志保留最终结果。

所有六个入口 `bash -n` 与实际dry-run通过，main81/ablation144/pilot27。正式训练运行数=0，正式结果汇总返回no_formal_results_yet且排除smoke。所有来源和checkpoint/config/code哈希绑定可追溯；已完成正式结果若绑定变化则拒绝覆写，smoke可移入retired_smoke后重跑；中断run保留并按完整绑定恢复optimizer、best、patience和RNG。

输出标准化masked MSE/MAE为主要跨通道比较，原单位总体及每通道MSE/MAE作补充（CO2/电力通道不同量纲，原单位总体不能单独代表科学结论）；保存逐样本prediction/truth/mask、原始origin误差。formal汇总按H/scope/variant输出seed均值与样本标准差、长度H的时间block bootstrap，方法相对numerical_backbone的配对误差区间；严格输入与strict_inputs_numeric配对，时区组与timezone_pacific_common配对。目标仍包含Day/Hour ahead forecast两类历史预测序列，部分未来有效时间的预测标签可能提前形成；这是原20通道混合序列基准，不等同于20类纯观测未来量预测，应分通道解释结果。

当前 admission=CONDITIONAL，不是严格实时交易/调度可用数据认证。论文应准确写：Pacific时钟由日前数值跨冬夏验证；负荷/短期预测和源头采集时钟没有全部独立证明；最终数值归档含上游插值/修订；NWS为WMO+假设延迟而非已知receipt；所有方法在相同限制下对比并提供严格输入、延迟与时区敏感性。不得把全部20通道称为已知实时特征，也不得声称秋季重复小时已完整恢复。
