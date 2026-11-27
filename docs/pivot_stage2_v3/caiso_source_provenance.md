# CAISO 来源与 20 通道信息权限

本轮独立目录：`pivot_stage2_v3/`、`dataset/PIVOT/stage2_v3/`、`artifacts/pivot_stage2/v3/`。先前 v1/v2 的数据、结果、验收文档均按原交付 manifest 校验，详见 `preservation_verification.json`；用户已有 `Prompt.md` 的变更不属于本轮实现修改。

来源链：CAISO Today’s Outlook（Fidel README 声明）→ Fidel `raw_data/all_channel_raw/{raw_demand,raw_co2,raw_fuelsource}.parquet` → `scripts/clean_and_impute.py` → `raw_data/all_channel_imputed/` → `scripts/merge_all_channel.py` → `time_series/all_except_battery.parquet` → Stage 1.5 N2 strict_contiguous → v1 原生训练 scaler → 独立 v3 UTC/窗口/输入权限。

固定 Hugging Face revision：`75f74f556edd5fbdd080c4db6d4b7547fc331f39`。[Fidel source](https://huggingface.co/datasets/fidel-ts/California_ISO)。本地 README、static_info、id_info、源配置、N2 预处理代码与既有审计记录已核查。原始 Time 的生成采集器未找到，已找到的 clean/merge 脚本没有显式 timezone 转换；不能虚构一条完整、已证明的采集链。

clean 实际删除非递增 Time，再 `resample('5T').asfreq()`，连续空值≥24 个采样填零，其余线性插值。线性插值可能读取未来端点。merge 按位置 concat 而非按时间 join；本轮对三个真实 imputed 表作完整逐行比较，Time 与保留的 20 列均确实等于 primary，没有观察到该 concat 造成错位。不能由此推断更上游没有问题。

| 组 | 原始行数 | 重复额外行 | 倒序边 | 保留通道 |
|---|---|---|---|---|
| co2 | 723885 | 12 | 12 | Biogas CO2, Biomass CO2, Natural Gas CO2, Coal CO2, Imports CO2, Geothermal CO2 |
| demand | 726835 | 2515 | 2515 | Day ahead forecast, Hour ahead forecast, Current demand |
| fuelsource | 723884 | 11 | 11 | SOLAR, WIND, GEOTHERMAL, BIOMASS, BIOGAS, SMALL HYDRO, COAL, NUCLEAR, NATURAL GAS, LARGE HYDRO, IMPORTS |

Primary SHA256：`babcfd1cb1002e511ffd22a9171e98ca87a53c6296bebf6f0d122b9400b171a3`。clean SHA256：`4081158d76f41767d96a9be08bbe19ec2a740a922e65a857e07a6012c503414f`。merge SHA256：`2ce4cea26c2d48bd6da725586506588cfdf2e009bcc36a0a4017b994868fbe02`。每个原始/中间表 SHA、DST 诊断及处理操作在 `source_provenance.json`；N2 完整值/Mask 原样保留验收在 `data_acceptance.json`。

| 通道组 | 有效时间解释 | 实际发布/首次可用时间 | 默认输入 | strict_inputs |
|---|---|---|---|---|
| Day ahead forecast | 小时有效期，整点值支持 hour-ending | 官方提前形成的说明不证明最终档案对应哪次历史版本；未核实 | 保留，披露风险 | 全部屏蔽输入 |
| Hour ahead forecast | 历史短期预测有效时刻，共用存储网格 | 无独立外部值、历史 vintage 或 receipt 证据 | 保留，披露风险 | 全部屏蔽输入 |
| Current demand | 5 分钟平均负荷的存储标签；区间端点未完全证明 | 没有原始接收/修订时间证据 | 保留 | 仅保留等于唯一原始有限记录的单元 |
| 11 类发电/进口通道 | 同源 5 分钟存储网格 | 发布时间可与负荷不同，未验证 | 保留 | 同上 |
| 6 类 CO2 通道 | 同源 5 分钟存储网格，衍生排放值 | 不应假设与燃料或负荷同时发布 | 保留 | 同上 |

Benchmark-Compatible 保留原 20 输入、原标签/Mask、原 train scaler。Strict Point-in-Time Sensitivity 配置为 `strict_inputs_full` 与 `strict_inputs_numeric`：屏蔽两类预测输入，再逐单元屏蔽无法在原始文件找到唯一同值的数值，随后仅沿历史前向填充，Mask 保持 False。所有 20 输出、标签、目标 Mask、样本集合不变。

**严格敏感性仍不是经过历史实时验证的 PIT 数据集**：原始文件也可能已修订；“等于原始值”不证明首次发布时点，目标标签和训练 scaler 仍沿用归档基准。上游插值与修订风险必须写入论文，不应通过给数据统一增加任意延迟来宣称风险消失。

日前数值验证强，负荷数值未精确重现，短期预测无独立参考；不能声称已独立验证全部 20 通道物理时钟。2018 的第三方历史 CSV 仅作为来源调查留档，没有用作 2021/2024 匹配证据。
