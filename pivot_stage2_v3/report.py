"""Render Chinese handoff documents from actual immutable acceptance records."""
from .common import ROOT, ART, DATA, HORIZONS,read_json,write_json,sha

def table(headers,rows):
 return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows])

def main():
 docs=ROOT/'docs/pivot_stage2_v3';docs.mkdir(parents=True,exist_ok=True)
 a=read_json(ART/'data_acceptance.json');n=read_json(DATA/'nws/manifest.json');v=read_json(ART/'delivery_verification.json')
 comparisons=read_json(ART/'numeric_reference_comparison.json')['comparisons']
 selected=[r for r in comparisons if r['hypothesis']=='pacific' and r['additional_hour_shift']==0 and r['channel']=='Day ahead forecast']
 fmt=lambda x:'无参考值' if x is None else f'{x:.4f}'
 numeric=table(['日期','配对数','≤1 MW 数/比例','MAE (MW)','最大误差 (MW)'],
  [(r['day'],r['paired_values'],str(r['within_1MW_count'])+'/'+str(r['paired_values']),fmt(r['mean_absolute_error']),fmt(r['max_absolute_error'])) for r in selected])
 candidates=[]
 for tz in ('pacific','utc','fixed_pst'):
  rows=[r for r in comparisons if r['hypothesis']==tz and r['additional_hour_shift']==0 and r['channel']=='Day ahead forecast' and r['paired_values']]
  count=sum(r['paired_values'] for r in rows);match=sum(r['within_1MW_count'] for r in rows)
  candidates.append((tz,count,match,f'{100*match/count:.2f}%',f"{sum(r['paired_values']*r['mean_absolute_error'] for r in rows)/count:.4f}",max(r['max_absolute_error'] for r in rows)))
 clock='''采用 **America/Los_Angeles（Pacific prevailing time，冬 UTC−8、夏 UTC−7）**，评级为 **Conditional Working Assumption**。日前预测跨冬夏的真实数值吻合有力支持这一解释，但没有找到最初创建 raw `Time` 的采集代码，不能声称全部通道的物理时间、首次发布时间及历史版本均已直接证明。

证据顺序：Fidel 本地实际脚本与值链 → 固定版本源文件 → 独立 EIA-930 数值逐点对照 → CAISO 官方时间概念及第三方解析代码。没有使用预测模型测试 MSE 选择时区。

官方 Today's Outlook 的 Pacific 显示与 OASIS API 的 GMT 是不同系统的语义，二者单独都不足以确定 Fidel 时钟。[CAISO demand](https://www.caiso.com/todays-outlook/demand)、[CAISO DST long-day](https://www.caiso.com/documents/daylightsavingtimelongdayinformation.pdf)。本机原始 HTTP 获取 CAISO 页面/历史 CSV 遇到 403；网页工具可读的官方文字只作语义参考，没有伪造可下载 CSV 或其 SHA。30 个初始 CSV 请求均 403，后续停止该来源；OASIS 独立匿名探测超时，未作为成功参考。

公开 EIA-930 提供 CAISO 报送的独立小时参考，不是同版本 Today’s Outlook 快照。`frequency=hourly` 的 UTC 小时与当地小时必须区分；使用 UTC hour-ending 对齐，参照 EIA-930 UTC 报送说明及公开客户端对 hourly/local-hourly 的定义。API 响应未直接附 timezone 字段，因此语义证据仍应保留在复现材料中。[EIA-930 instructions（政府存档）](https://www.reginfo.gov/public/do/DownloadDocument?objectID=126698001)、[EIA time reporting](https://www.eia.gov/electricity/930-content/about.html)、[Gridstatus EIA 客户端文档](https://opensource.gridstatus.io/en/latest/autoapi/gridstatus/eia/)。九个成功请求缓存及 SHA 在 `eia_acquisition.json`；第十个请求 429 后停止，后续 prepare 复用九份成功缓存，不更换 key 绕过限制。
'''
 timezone=clock+'\n'+table(['解释','配对数','≤1 MW 数','匹配率','加权 MAE (MW)','最大误差 (MW)'],candidates)+'\n\n'+numeric+'''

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
'''
 (docs/'caiso_timezone_decision.md').write_text(timezone)
 p=read_json(ART/'source_provenance.json')
 provenance='''# CAISO 来源与 20 通道信息权限

本轮独立目录：`pivot_stage2_v3/`、`dataset/PIVOT/stage2_v3/`、`artifacts/pivot_stage2/v3/`。先前 v1/v2 的数据、结果、验收文档均按原交付 manifest 校验，详见 `preservation_verification.json`；用户已有 `Prompt.md` 的变更不属于本轮实现修改。

来源链：CAISO Today’s Outlook（Fidel README 声明）→ Fidel `raw_data/all_channel_raw/{raw_demand,raw_co2,raw_fuelsource}.parquet` → `scripts/clean_and_impute.py` → `raw_data/all_channel_imputed/` → `scripts/merge_all_channel.py` → `time_series/all_except_battery.parquet` → Stage 1.5 N2 strict_contiguous → v1 原生训练 scaler → 独立 v3 UTC/窗口/输入权限。

固定 Hugging Face revision：`75f74f556edd5fbdd080c4db6d4b7547fc331f39`。[Fidel source](https://huggingface.co/datasets/fidel-ts/California_ISO)。本地 README、static_info、id_info、源配置、N2 预处理代码与既有审计记录已核查。原始 Time 的生成采集器未找到，已找到的 clean/merge 脚本没有显式 timezone 转换；不能虚构一条完整、已证明的采集链。

clean 实际删除非递增 Time，再 `resample('5T').asfreq()`，连续空值≥24 个采样填零，其余线性插值。线性插值可能读取未来端点。merge 按位置 concat 而非按时间 join；本轮对三个真实 imputed 表作完整逐行比较，Time 与保留的 20 列均确实等于 primary，没有观察到该 concat 造成错位。不能由此推断更上游没有问题。

'''+table(['组','原始行数','重复额外行','倒序边','保留通道'],[(g['group'],g['raw_rows'],g['raw_duplicate_extras'],g['raw_backward_edges'],', '.join(g['columns'])) for g in p['groups']])+f'''

Primary SHA256：`{p['primary_sha256']}`。clean SHA256：`{p['cleaning_script_sha256']}`。merge SHA256：`{p['merging_script_sha256']}`。每个原始/中间表 SHA、DST 诊断及处理操作在 `source_provenance.json`；N2 完整值/Mask 原样保留验收在 `data_acceptance.json`。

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
'''
 (docs/'caiso_source_provenance.md').write_text(provenance)
 windows=[];cov=[];splits=a['datasets']['pacific']['splits']
 for s,d in splits.items():
  for h,r in d['horizons'].items():
   c=r['nws_coverage']['3'];windows.append((h,s,r['windows'],'100%','0%',r['common_timezone_windows']))
   q=c['candidate_chunk_count_percentiles'];cov.append((h,s,int(q[0]),int(q[2]),int(q[-1])))
 split_table=table(['Split','原始本地时间起止','点数','未解析 DST 行'],[(s,d['naive_start']+' — '+d['naive_end'],d['points'],d['unresolved_local_clock_rows']) for s,d in splits.items()])
 window_table=table(['H','Split','有效窗口','默认文本覆盖','默认文本缺失','三时区共同窗口'],windows)
 data=f'''# 数据与 As-of 实际验收

L=360h，C=20，H={{24,72,168}}，1h 步进，原始 N2 连续段与 train/validation/test 划分。训练 scaler 完全复用 native train；数值不是本轮重新按小时平均，N2 保留的是原生整点快照。每个整点值都已与 native 5 分钟 primary 精确比较。

{split_table}

Train 起于 2018-04-10 是原有 N2 段边界，不是为了 NWS 覆盖率删样本。除原有连续段/样本合法性与未解析时钟约束外，没有按文本覆盖率删窗口。每个 H 的方法共享同一数值样本、标签及 Mask。

{window_table}

每个 split、H、lag=1/3/6 的真实候选覆盖率均为 100%，五个办公室各自对所有默认有效 origin 也都有候选公告；这是 30 天池的可用性，不代表每个小时有新公告或每段文本都与目标相关。全部数值样本保留；真实自然零文本数为 0。

{table(['H','Split','候选片段最小','中位','最大'],cov)}

候选数统计的是 chunk 数，不是唯一公告数；公告数五分位与每个办公室覆盖在 `data_acceptance.json`。同一通道候选池相同，通道区域权重仅影响评分，不改变权限。

真实 NWS AFD：**{n['documents']:,} 份独立版本公告、{n['chunks']:,} 个正文片段、{n['unique_semantic_segments']:,} 个去重语义片段**。请求 2018-03-01 UTC 至 2025-03-02 UTC（右端排除），含起点预热与 Pacific 末日 UTC 补边；实际发行首尾 {n['issued_first_utc']} — {n['issued_last_utc']}。

{table(['办公室','真实公告数'],n['office_document_counts'].items())}

一次有限验证含冬夏及春秋切换日；返回 WMO 中心/产品确认五个真实办公室。随后 82 个月块加 7 个末段块完成全区间，共 89 块。单网络 worker、1.05s 限速、有界重试、原始 ZIP 缓存与 SHA。2025-01 长请求超时后只拆分未完成末段为≤14天，没有重复下载已完成月份、没有绕过访问限制。[IEM endpoint help](https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py?help=)。

每个版本记录原始正文、ZIP/正文 SHA、URL/member、WMO issue、office/PIL/product、修订标志；received_at=null。ZIP 存在同文件名、不同 WMO 时间的更正版，读取 ZipInfo 对象分别保留，不让未来修订覆盖旧版。初次错误版本的本轮中间结果另目录隔离，不参与最终数据。

正文按段落/主题切分，逐片段≤96 WordPieces 加办公室/主题前缀，含 special tokens≤128；保留正文末尾天气讨论，未把整篇公告截为前128 tokens。语义切片边界仍可能跨词，完整原文始终保存；这属于检索分块，并不是对气象事实改写或摘要生成。

冻结 MiniLM all-MiniLM-L6-v2，固定 commit `{n['encoder']['commit']}`，384维。官方 FP32 ONNX 图 `{n['encoder']['onnx_sha256']}`；ONNXRuntime1.20.1 在 v3 runtime 独立安装。256个真实片段与原 Torch FP32 比较最小余弦0.999999821。INT8、BF16仅做拒绝使用的基准尝试，最终缓存没有使用量化/BF16。8个进程×4线程有界 CPU 编码；完整切分进程1656.44s，最终汇总封存208.22s，89份编码分片的各自计时在 `_SUCCESS.json`，并行时间不可直接相加当墙钟时间。

时间字段定义：raw_time=原 N2 naive 标签；physical_utc_time=所选时区映射；history_end_time=physical_utc_time+5min；last_observation_available_at=history_end_time+10min；forecast_origin=last_observation_available_at；first_target_time=下一原生整点 physical UTC；first_target_available_time=该点+15min 的观测完成/延迟假设。hour-ending 有较强日前字段证据，5min 观测端点仍不完全证明；+5min 对 start/end 两种情况保守，但+10min并非已验证历史接收时间，不覆盖修订与预测字段 vintage 风险。

每个窗口检查 `last_observation_available_at <= forecast_origin < first_target_available_time`，且更严格要求 `forecast_origin < first_target_time`。不把第一个目标时刻当 origin。三组数据使用同一保守观测完成策略，但没有声称各组实际同时发布。

NWS 默认 `assumed_available_at=issued_at+3h`，1h/6h独立敏感性。先二分过滤 `origin−30d < assumed_available_at <= origin`，之后才读取候选向量、计算相似度。WMO 发行时间不是实际网络接收时间，3h是披露的权限假设；任何超3h的历史延迟、追补或修订仍可能影响结论。

冬/夏/春秋真实样本 trace：`seasonal_real_smoke.json`。DST smoke 使用最接近切换时间、完整 L+H 合法的窗口：H24 约前25h，H72约前73h，H168约前169h；没有在已丢失 fold 的小时伪造完整窗口。精确非法小时另由时区单测覆盖。零文本实际源验收使用 verified_receipt_only：所有 received_at未知，因此无合法文本，三H输出与同一模型不传文本完全相等；**不是默认档案自然缺档**。另有 text_missing 消融。
'''
 (docs/'data_and_asof_report.md').write_text(data)
 costs=table(['H','方法','总参数','单步训练秒(含加载)','测试推理秒(含检索)'],[(r['horizon'],r['variant'],r['parameters'],f"{r['train_one_step_seconds']:.4f}",f"{r['inference_seconds_including_retrieval']:.4f}") for r in v['smoke_costs_not_formal_cost_estimates']])
 model='''# 模型、检索与公平性

Patch Encoder → 可选 CTSR(K=4) → 冻结384维MiniLM文本及 age/区域/修订特征 → STR(K=4) → Cross Attention → Gated Residual Fusion → 20通道 H 步输出。复用 v1 已验收数值结构、损失/指标/训练思想，v3独立 Dataset、时间权限、模型包装和训练入口；共享代码 SHA 纳入 checkpoint binding，未改 v1/v2 文件。

查询只取 x 历史：最近24h需求水平相对train均值±0.5std，最近24h与前24h需求均值差超过±500MW定义趋势；最近6h solar/demand>0.10、wind/demand>0.08；24h需求波动与train std比较。3×3×2×2×2=72个历史状态，20通道确定性英语描述，384维冻结 query cache。Temperature-related load pressure 是检索关联假设，不冒充观测温度；不读取 y、未来天气或测试统计构造查询。

所有通道可访问五个办公室全部合法公告。需求、进口和热电使用全局文本；Solar描述云量/沿海低云/日照，Wind描述风与风暴，Hydro描述雨雪积雪，CO2描述燃料天气相关负荷。区域先验按办公室顺序 MTR/SGX/LOX/STO/HNX：Solar=[.8,1,1,.9,1]，Wind=[1,.9,1,.85,1]，Hydro=[.6,.5,.6,1,1]，Geothermal=[1,.7,.7,.8,1]，其余全1。它们是预设相关性假设，没有用测试表现学习地区映射；多区域可以共同影响同一通道。

合法池确定后，score=cos(query,chunk)+0.05×region_affinity+0.2×exp(−age_hours/72)。age从assumed_available_at计算。语义对照去掉时间项；Latest选合法池最新，Mean平均整个合法池所有片段（文档前缀和加速，非只取TopK），Random确定seed/origin/channel随机数，Shuffled只在当前合法origin内置换通道关联，绝不跨未来origin搬文本。缓存的内容分数只用于当前已经合法的模板。文本元数据投影3→384后融合；全mask时融合严格返回数值表示。

主表九种：Naive、DLinear、PatchTST-style、PIVOT Numerical Backbone、Text Mean、Latest、Semantic、Semantic+Temporal、Full PIVOT。Semantic等主表控制关闭CTSR，Full打开；without_ctsr与semantic_temporal相同结构，without_temporal与semantic主表在CTSR设置上不同，不能把主表差异全部归因为时间权重。without_str用全合法池平均替代STR；without_fusion/text_missing/strict_numeric保留原池权限但不给模型文本。部分消融与数值主表计算图等价，需作为控制而非独立新方法解释。

总参数含已实例化但某些模式不激活的模块；MiniLM冻结参数不计入可训练模型总参数。以下为CPU、batch1、每split一个真实样本的工程成本，受warm cache影响，不是正式训练预算或性能结论。formal每run继续记录参数、训练/验证/推理秒数、CUDA峰值、版本。

'''+costs+'''

所有默认方法同H共享starts、truth、target mask及原始文本权限池；实际27个smoke已独立核对。缺文本不删数值窗口。时区敏感性在Pacific/UTC/固定PST共同合法原始行交集比较，三套实验的 x/y 和原始naive行ID相同，仅物理UTC/公告权限随假设变化；不能从该测试集MSE倒选时区。严格输入实验改变输入mask而不改变目标或sample。

当前工程未计量完整正式epoch成本，也没有GPU可用；CPU路径已实测。ONNX文本编码是离线预处理成本，不与模型训练时间混为一谈。现代预训练MiniLM可能带有晚于历史期的语言先验，论文需披露冻结模型版本与该限制。
'''
 (docs/'model_and_fairness.md').write_text(model)
 protocol='''# 固定实验协议

75个YAML=3H×(9主表+16消融)；所有配置已经落地并dry-run。seed=2024/2025/2026；L360/C20，H24/72/168，batch8、AdamW lr0.001/wd0.0001，最多30epochs、patience5，按validation standardized masked MSE保存best，测试仅最终评估。dim32/layer1/head4/patch16/stride8/dropout0.1；所有方法使用相同有效窗口与标签权限。时区、办公室、30天窗口、TopK、区域规则均先于训练固定，禁止按测试集选取。

主表：9×3H×3seed=81任务，其中Naive9个为零优化评估，可训练72个。消融16×3H×3seed=144个可训练任务。合计225个执行任务，**216次独立带优化器训练+9次Naive评估**，不是225次训练。

16消融：without_ctsr、without_str、without_temporal、without_fusion、random_eligible、shuffled_eligible、text_missing、topk1、topk8、lag1、lag6、timezone_pacific_common、timezone_utc、timezone_fixed_pst、strict_inputs_full、strict_inputs_numeric。控制可重复某些主表结构，不应在论文中重复计算独立证据。

本轮只执行27个pilot(seed2024)，24个训练模型各1step、3Naive0step，检查点保存/回读、所有输出finite。另12个季节×H真实前向反向probe不执行任何optimizer step，三个真实源verified-receipt-only零文本case、三个严格输入forward；validation/test上的梯度仅验证工程图，权重未更新，未用于选择参数。378个pytest全部通过（含旧版324个与本轮54个），两个warning分别是刻意重复ZIP名与transformers弃用提示。一次测试收集因v2/v3同名模块失败后，把本轮测试文件改为唯一名，最终完整重跑通过，日志保留最终结果。

所有六个入口 `bash -n` 与实际dry-run通过，main81/ablation144/pilot27。正式训练运行数=0，正式结果汇总返回no_formal_results_yet且排除smoke。所有来源和checkpoint/config/code哈希绑定可追溯；已完成正式结果若绑定变化则拒绝覆写，smoke可移入retired_smoke后重跑；中断run保留并按完整绑定恢复optimizer、best、patience和RNG。

输出标准化masked MSE/MAE为主要跨通道比较，原单位总体及每通道MSE/MAE作补充（CO2/电力通道不同量纲，原单位总体不能单独代表科学结论）；保存逐样本prediction/truth/mask、原始origin误差。formal汇总按H/scope/variant输出seed均值与样本标准差、长度H的时间block bootstrap，方法相对numerical_backbone的配对误差区间；严格输入与strict_inputs_numeric配对，时区组与timezone_pacific_common配对。目标仍包含Day/Hour ahead forecast两类历史预测序列，部分未来有效时间的预测标签可能提前形成；这是原20通道混合序列基准，不等同于20类纯观测未来量预测，应分通道解释结果。

当前 admission=CONDITIONAL，不是严格实时交易/调度可用数据认证。论文应准确写：Pacific时钟由日前数值跨冬夏验证；负荷/短期预测和源头采集时钟没有全部独立证明；最终数值归档含上游插值/修订；NWS为WMO+假设延迟而非已知receipt；所有方法在相同限制下对比并提供严格输入、延迟与时区敏感性。不得把全部20通道称为已知实时特征，也不得声称秋季重复小时已完整恢复。
'''
 (docs/'experiment_protocol.md').write_text(protocol)
 guide='''# 手动运行指南（数据已备齐）

当前工作区已完成真实公告下载、切分、FP32 embedding、三套时区数值数据、配置、单步pilot与验收。无需用户再次安装、下载、预处理。默认 `.venv-pivot/bin/python`，CPU已经实测；ONNXRuntime在v3独立runtime。新产物全在v3独立路径，不覆盖v1/v2。数据/大模型/产物被gitignore排除，迁移工作区时须同时保存本地数据与artifacts，只有代码checkout并不包含缓存。

正式训练需要用户手动执行：

```bash
cd /opt/data/private/ATM-ReTaMTSF
bash scripts/experiments_v3/run_main.sh --execute --device cpu
bash scripts/experiments_v3/run_ablations.sh --execute --device cpu
bash scripts/experiments_v3/collect_results.sh --execute
```

默认不带 `--execute` 的所有入口只输出计划，不发网络请求、不训练。可在具备兼容Torch/CUDA环境的机器选择`--device cuda`，本轮未验证GPU；当前CPU命令可直接运行，但正式多seed实验耗时不能用单步smoke推断。

可选复核（非正式训练）：

```bash
cd /opt/data/private/ATM-ReTaMTSF
bash scripts/experiments_v3/validate_ready.sh --execute
bash scripts/experiments_v3/run_pilot.sh --execute --device cpu
.venv-pivot/bin/python -m pivot_stage2_v3.real_smoke
```

pilot若当前binding完全一致会验证并跳过已有结果，不追加训练step。六个入口还包括`prepare_all.sh`，供缓存丢失后的重新准备；当前无需执行。公开来源曾有403/429，重建会遵守已有拒绝记录而非绕过限制；完整离线复制当前数据最可靠。

正式输出：`artifacts/pivot_stage2/v3/experiments/H{H}/{variant}/seed{seed}/`。每run包含config、binding、history、best/latest checkpoint、test预测/标签/Mask、指标、retrieval trace及_SUCCESS封存。汇总输出`collections/`且更新`latest_collection.json`；当前只有空正式表，不会把单步pilot的MSE当论文结果。

核验入口证据：`delivery_verification.json`、`data_acceptance.json`、`seasonal_real_smoke.json`、`encoder_acceptance.json`、`preservation_verification.json`、`logs/validation_tests.log`、`logs/*_dryrun.json`。来源请求缓存、源SHA、预处理/编码分片SHA和时间在`dataset/PIVOT/stage2_v3/`及相应artifact JSON。

应先阅读`caiso_timezone_decision.md`和`caiso_source_provenance.md`，实验基于Conditional权限；这不是已验证实时PIT档案。全部量化研究结论应等待正式结果，并报告严格输入、延迟、共同样本时区对照，不依据测试效果重新选择时间解释。
'''
 (docs/'manual_run_guide.md').write_text(guide)
 paths=[]
 for prefix in ('pivot_stage2_v3','configs/pivot_stage2_v3','scripts/experiments_v3','tests/pivot_stage2_v3','docs/pivot_stage2_v3'):
  paths.extend(p for p in (ROOT/prefix).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
 paths.extend(p for p in ART.rglob('*') if p.is_file() and p.name!='delivery_manifest.json')
 write_json(ART/'delivery_manifest.json',{'version':'stage2_v3','files_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)},
   'dataset_bundles':{str(p.parent.relative_to(ROOT)):sha(p) for p in [DATA/'nws/_SUCCESS.json']+[DATA/('caiso_'+tz)/'_SUCCESS.json' for tz in ('pacific','utc','fixed_pst')]},
   'decision':'CONDITIONAL','formal_training_started':False})
 print('Six Chinese delivery documents and source/data-binding manifest written')
if __name__=='__main__':main()
