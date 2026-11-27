# PIVOT Stage 2 v3 — CAISO 时区溯源与 NWS 真实多模态实验

你是一名熟悉多变量时间序列预测、CAISO 电力市场数据、NWS 历史气象公告、时区与夏令时处理、数据溯源、信息检索及 PyTorch 的高级科研工程师。

仓库：`/opt/data/private/ATM-ReTaMTSF`

项目：PIVOT / Retrieval-Based Text-Augmented Multivariate Time Series Forecasting

## 核心任务

当前项目已完成：

- Stage 2 v1：StockNet + Twitter 多模态管线。
- Stage 2 v2：Jena + 历史 GFS 多模态管线。
- CAISO：已有 20 通道数值 N2 数据及部分真实 NWS AFD 文本，但因为原始数值时间戳缺少明确时区证据，Stage 2 v1 关闭了 CAISO 多模态实验。

本轮需要解决 CAISO 的实际时间语义，并完成 CAISO+NWS 多模态实验。

**最终目标：确定 CAISO 数值时间戳最可能的物理时区，按照该时区构建真实 NWS 历史文本增强的 CAISO 预测数据集，完成数据获取、Embedding、Dataset、模型适配、基线、消融配置和真实样本验收。**

正式主实验和消融训练仍由用户手动启动。

本轮允许自动访问公开数据源、运行 Shell/Python、安装必要依赖、下载、预处理、修改代码、执行测试及单批次 Smoke Test。

不要覆盖既有 Stage 2 v1/v2 的数据、模型结果或验收记录。新产物写入独立的 `stage2_v3` 和 `pivot_stage2_v3` 路径。

不要只输出可行性报告而不实现代码，也不要反复进行同一来源的可行性调查。

---

## 第一阶段：确定 CAISO 数值时间戳的真实语义

### 1.1 比较三种时区解释

候选 H1：UTC。

候选 H2：America/Los_Angeles，即 Pacific Time，冬季 PST（UTC−8）、夏季 PDT（UTC−7）。

候选 H3：固定 PST，即全年 UTC−8，不处理 DST。

初始不预设哪个候选正确。

注意：

- CAISO Today's Outlook 使用 Pacific Time，不能直接推出 Fidel-TS 文件中的 `Time` 就是 Pacific Time。
- CAISO OASIS 存在 GMT/UTC 时间字段，也不能据此推断所有 Fidel-TS 记录都使用 UTC。
- 数据集在 2021 年具有连续 8760 个小时，这是一条时区分析线索，但不是 UTC 的充分证明。
- 必须检查是否存在上游时区转换、固定时间网格、重采样或补齐。

### 1.2 追溯原始数据来源

检查本地：

- `dataset/Fidel-TS/raw/California_ISO/`
- `time_series/all_except_battery.parquet`
- `raw_data/`
- `scripts/`
- `README.md`
- `static_info_except_battery.json`
- `id_info*.json`
- `configs/fidel_ts/sources.json`
- Stage 1.5 N2 的全部相关预处理代码与数据验收记录。

检查 Fidel-TS 数据源：

`https://huggingface.co/datasets/fidel-ts/California_ISO`

检查 CAISO 官方数据：

- Today's Outlook 及其公开历史数据。
- CAISO OASIS 的时间字段和相关接口文档。
- 官方关于 UTC、GMT、PST、PDT、Trading Day、Operating Hour、DST 的定义。

必须追溯：

`CAISO 原始来源 → Fidel-TS 原始数据 → 中间处理 → N2 时间标签`

找到实际生成或转换 `Time` 列的代码与字段语义。

不得仅依据 CAISO 的地理位置推断时区。

### 1.3 使用真实数值比对时间偏移

这是本阶段最重要的验证任务。

至少选择以下时期：

- 2024 年 1 月普通工作日。
- 2024 年 7 月普通工作日。
- 2024 年春季 DST 切换前后。
- 2024 年秋季 DST 切换前后。
- 2021 年相应冬季、夏季样本。

优先获取同一来源的真实历史 CAISO 数值，重点对照：

- Current demand。
- Day ahead forecast。
- Hour ahead forecast。

可以增加 SOLAR、WIND 等通道作为辅助验证。

对每个候选时区分别进行 UTC 映射，再与 Fidel-TS 中实际数值进行比对。

必须考虑：

- Source timestamp 指的是区间开始还是区间结束。
- 分钟、小时聚合与 5 分钟原始采样。
- 数据单位与精度。
- 5 分钟到 1 小时的聚合方法。
- 原始数据是否存在修订。
- DST 重复小时及不存在的小时。
- 不同渠道的时间定义可能不同。

比对报告至少包含：

1. 成功匹配的原始数值数量。
2. 数值匹配率。
3. 绝对误差与最大误差。
4. 最优时间偏移及其稳定性。
5. 冬季、夏季分别的结果。
6. DST 边界结果。
7. 反例及无法解释的记录。
8. 来源 URL、版本与 SHA256。

特别注意：不能单纯根据哪个时间偏移下数值相关系数最高来确认时区；必须结合真实字段定义、来源关系和聚合语义。

### 1.4 检查全部 20 个通道

必须确认以下通道的实际时间语义：

- Biogas CO2
- Biomass CO2
- Natural Gas CO2
- Coal CO2
- Imports CO2
- Geothermal CO2
- Day ahead forecast
- Hour ahead forecast
- Current demand
- SOLAR
- WIND
- GEOTHERMAL
- BIOMASS
- BIOGAS
- SMALL HYDRO
- COAL
- NUCLEAR
- NATURAL GAS
- LARGE HYDRO
- IMPORTS

不要假设所有通道具有相同的原始发布时间。

尤其检查：

**Day ahead forecast 和 Hour ahead forecast 是历史预测信息，并不一定在其对应有效时刻之前的任意预测起点都已可获得。**

应区分：

- 数值记录所描述的有效时间。
- 数值记录真正发布或形成的时间。
- 最终归档值是否经过修订。
- 可否将其作为实时预测输入。

如果无法证明某些预测类通道的实时可用性，至少提供两个不同设置：

A. Benchmark-Compatible：保留原有 20 通道，明确披露发布时点未验证的风险。

B. Strict Point-in-Time Sensitivity：屏蔽无法证明在预测起点已可用的预测类输入字段，或将其单独隔离为对照实验。

不能把这些历史预测列未经核实就认定为严格实时已知信息。

### 1.5 最终时区决策

输出：

`docs/pivot_stage2_v3/caiso_timezone_decision.md`

需要明确回答：

- 最可能的时区是什么。
- 三种候选解释各有什么支持证据。
- Fidel-TS 是否改变过原始时钟。
- 是否存在混合时区或多来源时间语义。
- DST 如何处理。
- 选择方案的可信度。
- 最终 UTC 转换代码。
- 不能独立验证的风险。

决策规则：

如果找到直接来源证据，优先采用直接证据。

如果直接元数据缺失，但原始值跨冬季、夏季及 DST 的匹配能够稳定支持某个解释，允许采用该解释作为有证据支持的 Conditional Working Assumption。

如果不同通道确实采用不同物理时间定义，必须分别处理，不能强行使用同一种时区。

不允许使用测试集预测 MSE 来选择时区。

不允许因为缺少显式 timezone 字段就停止多模态实验。

如果仍无法完全确认，选择证据最强且不会将未来文本提前放行的方案，并保留另外两种解释的敏感性实验。

---

## 第二阶段：构建 CAISO 的正确 UTC 时间轴

在独立 v3 目录保留原始 N2 数值与 Mask。

按照第一阶段选定的时间解释，生成 UTC 时间戳。

明确区分：

- `raw_time`
- `physical_utc_time`
- `history_end_time`
- `forecast_origin`
- `first_target_time`

必须确定 CAISO 数值数据的时间标签对应观测区间开始、区间结束还是瞬时采样。

模型只能在最后一个历史观测已经可用后进行预测。

如果原始时间字段代表区间起点，需要计算对应区间的真实完成时间，再考虑必要的数据可用性延迟。

严格要求：

`last_observation_available_at <= forecast_origin < first_target_available_time`

不得直接照搬 v1 中天气数据将第一个目标时刻作为 origin 的实现。

修复后的时间轴必须进行：

- 唯一性检查。
- 单调性检查。
- DST 检查。
- 连续性检查。
- Train/Validation/Test 边界检查。
- 数值与 Mask 一致性检查。
- 原生 5 分钟数据与 N2 小时数据对应检查。

不要用时区转换修复原始数据本身的缺失、重复或修订问题。

---

## 第三阶段：获取真实 NWS 历史文本

优先使用 IEM 保存的历史 NWS Area Forecast Discussion（AFD）公告。

现有接口：

`https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py`

复用并扩展：

`pivot_stage2/weather.py`

候选办公室：

- AFDMTR：San Francisco Bay Area。
- AFDSGX：San Diego。
- AFDLOX：Los Angeles/Oxnard。
- AFDSTO：Sacramento。
- AFDHNX：Hanford/Central California。

每个办公室的实际代码与档案可用性必须通过接口返回值验证，不可凭名称制造公告。

### 3.1 获取范围

尽量覆盖 CAISO 的现有实验时期：

- Train：2018-04 至 2020-12。
- Validation：2021 年。
- Test：2022-01 至 2025-02。

如果原始数据连续段或时间转换要求调整边界，记录具体原因，但不要为了提高文本覆盖率删除困难样本。

优先复用已有数据与请求缓存。

正式批量下载前只进行一次有限的真实性验证：

- 选取冬季、夏季及 DST 附近的实际公告。
- 验证 API 返回。
- 验证文本解析。
- 验证发行时间。
- 验证正文与来源哈希。

随后直接执行覆盖实验时期的分块下载，不再循环撰写来源可行性报告。

使用有界并发、请求限速、请求重试和断点缓存。

出现 401、403、429 或明显服务限制时遵守限制，不绕过访问控制。

### 3.2 NWS 时间权限

记录：

- `issued_at`
- `assumed_available_at`
- `received_at`（没有证据则为 null）
- 发布办公室。
- 产品 ID。
- 修订标志。
- 版本及来源。
- 原始正文哈希。

默认：

`assumed_available_at = issued_at + 3h`

提供 1h、6h 的敏感性设置。

只有：

`assumed_available_at <= forecast_origin`

的公告才允许进入候选集合。

公告的 WMO 发布时间不能冒充经过验证的历史网络接收时间。

禁止使用预测起点之后发布的 NWS 公告。

### 3.3 文本处理

NWS AFD 通常比股票推文长，应避免将整个公告直接截断为 MiniLM 的前 128 tokens 后导致大部分天气信息消失。

建议：

1. 保留完整原文。
2. 保留公告 ID、来源、时间和版本。
3. 按合理的段落或气象主题划分文本片段。
4. 去除重复页眉、无意义格式字符。
5. 不能改变原始气象事实。
6. 每个片段继承对应公告的合法可用时间。
7. 生成冻结 MiniLM 的 384 维文本向量。

对同一办公室同一公告的修订版本，按独立版本保存，不能将未来修订内容提前替换旧版本。

文本预处理与编码时间、数量、哈希均需记录。

---

## 第四阶段：构建 CAISO+NWS 多模态预测数据集

### 4.1 数值设置

默认保留现有任务：

- 数据集：CAISO。
- 通道数 C=20。
- Lookback L=360 小时。
- Horizon H={24,72,168}。
- 原有 Train/Validation/Test 划分。
- 每个 Horizon 的所有方法共享相同数值样本、标签和 Mask。

如时间证据要求调整源时间转换，仅在 v3 中调整，不修改原有 N2 数据。

### 4.2 文本检索策略

不能沿用 StockNet 的股票收益率查询。

根据 CAISO 的历史数值构造电力系统查询，包括：

- Demand level。
- Demand rising/falling trend。
- Solar generation。
- Wind generation。
- Temperature-related load pressure。
- Weather-sensitive generation。
- Historical volatility。
- Relevant regional weather conditions。

查询特征只能使用预测起点之前的数值信息。

天气公告的通道关联不能简单假设为一对一实体关联。

支持：

- 全局天气文本。
- 区域关联文本。
- 与具体通道相关的天气文本。
- 多区域天气公告共同影响某些电力通道。

例如：

Demand 可访问加州多个地区的合法气象公告。

Solar 可检索云量、日照、沿海低云等相关讨论。

Wind 可检索风速、风向和风暴系统相关讨论。

必须将这种关联设计为确定性的通道描述或检索规则，并在文档中清楚说明。

不要为不同方法提供不同时间权限的文本候选集合。

### 4.3 检索与融合

复用已经实现的：

- Patch Encoder。
- CTSR。
- STR。
- MiniLM。
- Cross-Attention。
- Gated Residual Fusion。

默认：

- CTSR Top-K=4。
- STR Top-K=4。
- Semantic + Temporal Retrieval。
- Time score weight=0.2。

时间过滤必须发生在文本相似度评分之前。

候选文本窗口默认采用最近 30 天，但应报告窗口内覆盖和实际候选数。

如果 NWS 文本没有覆盖某个预测起点，必须使用文本 Mask，不能删除该数值样本。

文本全缺失时，模型应退化为纯数值表示。

---

## 第五阶段：实验矩阵与公平性

CAISO 主表必须包括：

1. Numerical Naive。
2. DLinear。
3. PatchTST-style。
4. PIVOT Numerical Backbone。
5. Text Mean Fusion。
6. Latest Eligible Text。
7. Semantic Retrieval。
8. Semantic + Temporal Retrieval。
9. Full PIVOT。

至少实现以下消融：

- Without CTSR。
- Without STR。
- Without Temporal Score。
- Without Fusion。
- Random Eligible Text。
- Shuffled Eligible Text。
- Text Missing。
- Text Top-K=1。
- Text Top-K=8。
- NWS availability latency 1h/6h。
- 时区假设敏感性。
- CAISO 预测类数值通道的信息权限敏感性。

默认种子：

2024、2025、2026。

当前只需要生成配置和执行 dry-run，不运行正式训练。

特别要求：

- 禁止根据测试结果选择时区、公告办公室、文本窗口或 Top-K。
- 不同方法使用同一数据划分与标签。
- 缺失文本不能导致测试样本减少。
- 报告数值-only 与多模态的参数量、训练成本和推理成本。
- 时区敏感性若样本集合不同，必须在共同合法样本交集上比较。

---

## 第六阶段：自动执行完整工程验收

本轮 Codex 必须完成：

1. CAISO 来源溯源。
2. 原始数值比对。
3. 时区判定。
4. UTC 时间轴构建。
5. NWS 历史公告真实获取。
6. 公告正文清洗和切分。
7. MiniLM Embedding 缓存。
8. 实际合法文本覆盖审计。
9. CAISO 多模态 Dataset。
10. CTSR/STR/Fusion 适配。
11. 所有主表及消融配置。
12. Pytest。
13. 真实数值+真实 NWS 文本 smoke test。
14. 检查点保存与回读。
15. 所有实验入口 dry-run。

真实 Smoke Test 至少包括：

- 冬季。
- 夏季。
- 春季 DST 切换附近。
- 秋季 DST 切换附近。
- 有多条合法文本的预测起点。
- 无合法文本的预测起点。
- H=24/72/168。
- 全通道 forward/backward。

所有测试必须检查：

`text_assumed_available_at <= forecast_origin`

禁止通过修改断言、使用未来公告或增加没有来源依据的时间戳来让测试通过。

不得把合成文本测试冒充真实 NWS 多模态验收。

---

## 第七阶段：交付与停止规则

本任务不应无限重复数据可行性检查。

按以下顺序执行：

1. 一次集中来源核查及有限真实数值比对。
2. 作出有证据支持的时区决定。
3. 固定信息权限协议。
4. 构建完整数据与模型管线。
5. 一次集中测试和工程验收。
6. 交付结果。

如果存在不影响实验基本合法性的历史接收时点不确定性，可以采用明确披露的保守延迟假设继续实现。

但如果发现数值来源本身存在无法排除的严重未来信息泄漏，不得通过猜测掩盖；应实现 Benchmark-Compatible 与严格敏感性版本，并明确说明严格版本的限制。

不允许为满足交付目标而编造 NWS 文本、时间或结果。

### 最终文件

至少交付：

`docs/pivot_stage2_v3/caiso_timezone_decision.md`

`docs/pivot_stage2_v3/caiso_source_provenance.md`

`docs/pivot_stage2_v3/data_and_asof_report.md`

`docs/pivot_stage2_v3/model_and_fairness.md`

`docs/pivot_stage2_v3/experiment_protocol.md`

`docs/pivot_stage2_v3/manual_run_guide.md`

以及相应的：

- `pivot_stage2_v3/` 代码。
- `dataset/PIVOT/stage2_v3/` 数据。
- `configs/pivot_stage2_v3/` 配置。
- `artifacts/pivot_stage2/v3/` 验收证据。
- `scripts/experiments_v3/` 运行入口。

如部分模块能够复用 v1/v2，可以共享代码，不要求复制全部模块，但必须保证实验版本与数据哈希可追溯。

### 最终中文报告

A. CAISO 最可能采用什么时区？证据和置信度如何？

B. 原始 CAISO 数值匹配结果如何？冬季、夏季、DST 的匹配情况分别是什么？

C. 真实 NWS AFD 获取多少条？涉及哪些办公室？各 Split 覆盖率多少？

D. 最终多模态实验的 L/H/C、划分、文本检索与 As-of 规则是什么？

E. 每个 Horizon 的有效窗口数、文本覆盖率和缺失比例是多少？

F. 所有测试、Smoke Test 和 dry-run 的实际执行结果是什么？

G. 主实验和消融总共有多少次独立训练运行？

H. 剩余风险是什么，论文中应该如何准确披露？

I. 给出用户无需再次预处理、可以直接手动执行的完整主实验和消融命令。

**严禁自动启动正式主实验和正式消融训练。**

最终目标是交付可以真正运行的 CAISO+NWS 多模态实验，而不是再次以“数值时间戳未显式标注时区”为理由只保留 Numerical-only 实验。