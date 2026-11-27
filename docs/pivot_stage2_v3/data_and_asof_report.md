# 数据与 As-of 实际验收

L=360h，C=20，H={24,72,168}，1h 步进，原始 N2 连续段与 train/validation/test 划分。训练 scaler 完全复用 native train；数值不是本轮重新按小时平均，N2 保留的是原生整点快照。每个整点值都已与 native 5 分钟 primary 精确比较。

| Split | 原始本地时间起止 | 点数 | 未解析 DST 行 |
|---|---|---|---|
| train | 2018-04-10 00:00:00 — 2020-12-31 23:00:00 | 23928 | 5 |
| validation | 2021-01-01 00:00:00 — 2021-12-31 23:00:00 | 8760 | 2 |
| test | 2022-01-01 00:00:00 — 2025-02-28 23:00:00 | 27720 | 6 |

Train 起于 2018-04-10 是原有 N2 段边界，不是为了 NWS 覆盖率删样本。除原有连续段/样本合法性与未解析时钟约束外，没有按文本覆盖率删窗口。每个 H 的方法共享同一数值样本、标签及 Mask。

| H | Split | 有效窗口 | 默认文本覆盖 | 默认文本缺失 | 三时区共同窗口 |
|---|---|---|---|---|---|
| 24 | train | 21625 | 100% | 0% | 21625 |
| 72 | train | 21337 | 100% | 0% | 21337 |
| 168 | train | 20761 | 100% | 0% | 20761 |
| 24 | validation | 7609 | 100% | 0% | 7609 |
| 72 | validation | 7465 | 100% | 0% | 7465 |
| 168 | validation | 7177 | 100% | 0% | 7177 |
| 24 | test | 25033 | 100% | 0% | 25033 |
| 72 | test | 24697 | 100% | 0% | 24697 |
| 168 | test | 24025 | 100% | 0% | 24025 |

每个 split、H、lag=1/3/6 的真实候选覆盖率均为 100%，五个办公室各自对所有默认有效 origin 也都有候选公告；这是 30 天池的可用性，不代表每个小时有新公告或每段文本都与目标相关。全部数值样本保留；真实自然零文本数为 0。

| H | Split | 候选片段最小 | 中位 | 最大 |
|---|---|---|---|---|
| 24 | train | 15331 | 17756 | 21881 |
| 72 | train | 15331 | 17737 | 21881 |
| 168 | train | 15331 | 17689 | 21788 |
| 24 | validation | 17580 | 18991 | 23803 |
| 72 | validation | 17580 | 18966 | 23803 |
| 168 | validation | 17580 | 18923 | 23803 |
| 24 | test | 15293 | 19340 | 26501 |
| 72 | test | 15293 | 19316 | 26501 |
| 168 | test | 15293 | 19281 | 26501 |

候选数统计的是 chunk 数，不是唯一公告数；公告数五分位与每个办公室覆盖在 `data_acceptance.json`。同一通道候选池相同，通道区域权重仅影响评分，不改变权限。

真实 NWS AFD：**65,881 份独立版本公告、1,615,337 个正文片段、625,283 个去重语义片段**。请求 2018-03-01 UTC 至 2025-03-02 UTC（右端排除），含起点预热与 Pacific 末日 UTC 补边；实际发行首尾 2018-03-01T00:25:00+00:00 — 2025-03-01T23:01:00+00:00。

| 办公室 | 真实公告数 |
|---|---|
| AFDMTR | 21072 |
| AFDSGX | 10629 |
| AFDLOX | 21359 |
| AFDSTO | 6018 |
| AFDHNX | 6803 |

一次有限验证含冬夏及春秋切换日；返回 WMO 中心/产品确认五个真实办公室。随后 82 个月块加 7 个末段块完成全区间，共 89 块。单网络 worker、1.05s 限速、有界重试、原始 ZIP 缓存与 SHA。2025-01 长请求超时后只拆分未完成末段为≤14天，没有重复下载已完成月份、没有绕过访问限制。[IEM endpoint help](https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py?help=)。

每个版本记录原始正文、ZIP/正文 SHA、URL/member、WMO issue、office/PIL/product、修订标志；received_at=null。ZIP 存在同文件名、不同 WMO 时间的更正版，读取 ZipInfo 对象分别保留，不让未来修订覆盖旧版。初次错误版本的本轮中间结果另目录隔离，不参与最终数据。

正文按段落/主题切分，逐片段≤96 WordPieces 加办公室/主题前缀，含 special tokens≤128；保留正文末尾天气讨论，未把整篇公告截为前128 tokens。语义切片边界仍可能跨词，完整原文始终保存；这属于检索分块，并不是对气象事实改写或摘要生成。

冻结 MiniLM all-MiniLM-L6-v2，固定 commit `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`，384维。官方 FP32 ONNX 图 `6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452`；ONNXRuntime1.20.1 在 v3 runtime 独立安装。256个真实片段与原 Torch FP32 比较最小余弦0.999999821。INT8、BF16仅做拒绝使用的基准尝试，最终缓存没有使用量化/BF16。8个进程×4线程有界 CPU 编码；完整切分进程1656.44s，最终汇总封存208.22s，89份编码分片的各自计时在 `_SUCCESS.json`，并行时间不可直接相加当墙钟时间。

时间字段定义：raw_time=原 N2 naive 标签；physical_utc_time=所选时区映射；history_end_time=physical_utc_time+5min；last_observation_available_at=history_end_time+10min；forecast_origin=last_observation_available_at；first_target_time=下一原生整点 physical UTC；first_target_available_time=该点+15min 的观测完成/延迟假设。hour-ending 有较强日前字段证据，5min 观测端点仍不完全证明；+5min 对 start/end 两种情况保守，但+10min并非已验证历史接收时间，不覆盖修订与预测字段 vintage 风险。

每个窗口检查 `last_observation_available_at <= forecast_origin < first_target_available_time`，且更严格要求 `forecast_origin < first_target_time`。不把第一个目标时刻当 origin。三组数据使用同一保守观测完成策略，但没有声称各组实际同时发布。

NWS 默认 `assumed_available_at=issued_at+3h`，1h/6h独立敏感性。先二分过滤 `origin−30d < assumed_available_at <= origin`，之后才读取候选向量、计算相似度。WMO 发行时间不是实际网络接收时间，3h是披露的权限假设；任何超3h的历史延迟、追补或修订仍可能影响结论。

冬/夏/春秋真实样本 trace：`seasonal_real_smoke.json`。DST smoke 使用最接近切换时间、完整 L+H 合法的窗口：H24 约前25h，H72约前73h，H168约前169h；没有在已丢失 fold 的小时伪造完整窗口。精确非法小时另由时区单测覆盖。零文本实际源验收使用 verified_receipt_only：所有 received_at未知，因此无合法文本，三H输出与同一模型不传文本完全相等；**不是默认档案自然缺档**。另有 text_missing 消融。
