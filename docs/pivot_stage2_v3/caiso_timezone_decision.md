采用 **America/Los_Angeles（Pacific prevailing time，冬 UTC−8、夏 UTC−7）**，评级为 **Conditional Working Assumption**。日前预测跨冬夏的真实数值吻合有力支持这一解释，但没有找到最初创建 raw `Time` 的采集代码，不能声称全部通道的物理时间、首次发布时间及历史版本均已直接证明。

证据顺序：Fidel 本地实际脚本与值链 → 固定版本源文件 → 独立 EIA-930 数值逐点对照 → CAISO 官方时间概念及第三方解析代码。没有使用预测模型测试 MSE 选择时区。

官方 Today's Outlook 的 Pacific 显示与 OASIS API 的 GMT 是不同系统的语义，二者单独都不足以确定 Fidel 时钟。[CAISO demand](https://www.caiso.com/todays-outlook/demand)、[CAISO DST long-day](https://www.caiso.com/documents/daylightsavingtimelongdayinformation.pdf)。本机原始 HTTP 获取 CAISO 页面/历史 CSV 遇到 403；网页工具可读的官方文字只作语义参考，没有伪造可下载 CSV 或其 SHA。30 个初始 CSV 请求均 403，后续停止该来源；OASIS 独立匿名探测超时，未作为成功参考。

公开 EIA-930 提供 CAISO 报送的独立小时参考，不是同版本 Today’s Outlook 快照。`frequency=hourly` 的 UTC 小时与当地小时必须区分；使用 UTC hour-ending 对齐，参照 EIA-930 UTC 报送说明及公开客户端对 hourly/local-hourly 的定义。API 响应未直接附 timezone 字段，因此语义证据仍应保留在复现材料中。[EIA-930 instructions（政府存档）](https://www.reginfo.gov/public/do/DownloadDocument?objectID=126698001)、[EIA time reporting](https://www.eia.gov/electricity/930-content/about.html)、[Gridstatus EIA 客户端文档](https://opensource.gridstatus.io/en/latest/autoapi/gridstatus/eia/)。九个成功请求缓存及 SHA 在 `eia_acquisition.json`；第十个请求 429 后停止，后续 prepare 复用九份成功缓存，不更换 key 绕过限制。

| 解释 | 配对数 | ≤1 MW 数 | 匹配率 | 加权 MAE (MW) | 最大误差 (MW) |
|---|---|---|---|---|---|
| pacific | 176 | 176 | 100.00% | 0.5341 | 1.0 |
| utc | 182 | 0 | 0.00% | 4552.1099 | 13982.0 |
| fixed_pst | 176 | 86 | 48.86% | 568.7955 | 2807.0 |

| 日期 | 配对数 | ≤1 MW 数/比例 | MAE (MW) | 最大误差 (MW) |
|---|---|---|---|---|
| 2021-01-19 | 23 | 23/23 | 0.5217 | 1.0000 |
| 2021-07-20 | 23 | 23/23 | 0.6087 | 1.0000 |
| 2024-01-16 | 23 | 23/23 | 0.6087 | 1.0000 |
| 2024-07-16 | 23 | 23/23 | 0.5652 | 1.0000 |
| 2024-03-09 | 23 | 23/23 | 0.6957 | 1.0000 |
| 2024-03-10 | 22 | 22/22 | 0.3636 | 1.0000 |
| 2024-03-11 | 23 | 23/23 | 0.5217 | 1.0000 |
| 2024-11-02 | 0 | 0/0 | 无参考值 | 无参考值 |
| 2024-11-03 | 0 | 0/0 | 无参考值 | 无参考值 |
| 2024-11-04 | 16 | 16/16 | 0.3125 | 1.0000 |

日前预测使用原始唯一、有限的整点快照；有重复 midnight 值的时刻预先排除，故普通日通常 23 对而非 24 对。匹配容忍为 1 MW 整数舍入。零附加小时偏移支持 Pacific；另保存 ±1h 的真实误差，未只比较相关系数。固定 PST 冬季可吻合、夏季晚一小时，UTC 全部不吻合。每个日期/候选/偏移的结果及最大误差见 `numeric_reference_comparison.json`，逐点值见 `real_numeric_pairs.parquet`。

春季 2024-03-09/10/11 分别 23/22/23 对全部吻合；春季不存在的 02 点没有猜补。秋季 11-02、11-03 的 EIA DF 缺失，不能声称切换小时已被外部逐点确认；11-04 仅有前序缓存覆盖的 16 对，全部吻合。2021/2024 冬夏工作日各 23 对全部吻合。

Current demand 使用原始 12 个 5 分钟值的右闭小时均值与 EIA D 比较，**没有任何 ≤1 MW 精确匹配**。2021 冬/夏 MAE 75.83/332.47 MW，2024 冬/夏 1420.55/1701.27 MW，秋季差距更大。统计口径、归档版本可能不同，但本轮没有证明差异的完整原因；不能把它作为已验证负荷对齐的证据。Hour ahead forecast 未取得独立外部值，明确未验证。没有用这些反例调整数值或源时间戳。

全部 20 通道来自 demand/co2/fuelsource 三组。实际验证三组 imputed 时间完全相同、各组值与 primary 完全相等，未发现存储表之间的时区偏移；这不能证明三类数据的发布时间相同。原始采集器未公开，无法排除更上游的隐含变换。

源清洗会删除非递增记录，再铺 5 分钟固定网格，长缺口填零、短缺口线性插值。因此每年 8760 小时不是 UTC 的证据；春季不存在小时可由清洗插值得到。固定网格本身不能恢复秋季重复小时的 fold。

UTC 转换代码在 `pivot_stage2_v3/timezone.py::to_utc`：

```python
pd.DatetimeIndex(raw_time).tz_localize(
    'America/Los_Angeles', ambiguous='NaT', nonexistent='NaT'
).tz_convert('UTC')
```

不修改数值或 Mask，不推断 fold；保留 NaT 行并排除整个 L+H 覆盖未解析时钟的窗口。只有解析成功的 UTC 行要求唯一、单调，所有窗口要求严格 1h 连续。UTC/固定 PST 两套解释仅用于共同合法原始行窗口交集的敏感性实验，不为它们另行选择更容易的样本。
