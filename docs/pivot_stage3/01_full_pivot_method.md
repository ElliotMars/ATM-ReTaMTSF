# 完整 PIVOT 方法

## 问题与信息集

对预测起点 \(t\)，输入同一时间序列的历史 \(X\in\mathbb R^{L\times C}\) 和观测指示 \(V\)，输出 \(\hat Y\in\mathbb R^{H\times C}\)。实验沿用各数据集 Stage 2 窗口、Scaler 与有效标签 Mask。对文本 \(d\)，先检查假设可用时间 \(a(d)\le t\) 与数据源的实体或有效时间条件，再采样、读取文本向量或评分。语义相似度衡量文本与通道描述的关联。预测效用进一步估计该文本能否改善指定预测步的误差。

## 数值通道检索与合成

设 \(I_{ij}\) 为通道 \(i,j\) 同时完整有效且方差大于阈值的历史长度 \(q\) 分段。每段去均值和按段能量缩放，乘 Hann 窗后取实 FFT 得 \(X_{isf}\)。对每一对通道，共同片段数至少为3。互谱与两个自谱使用同一批片段。

$$
 P_{ij}(f)=|I_{ij}|^{-1}\sum_{s\in I_{ij}}X_{isf}^*X_{jsf},\quad
 P_{ii}^{(ij)}(f)=|I_{ij}|^{-1}\sum_{s\in I_{ij}}|X_{isf}|^2,\quad
 \rho_{ij}=\mathrm{mean}_{f\in F_{ij}}
            \frac{|P_{ij}(f)|^2}{P_{ii}^{(ij)}(f)P_{jj}^{(ij)}(f)}.
$$

分子分母共同片段数因子抵消，实际以和计算。频点 \(F_{ij}\) 排除 DC 和低能量分母，至少保留2个频点，结果限制在 \([0,1]\)。只保留共同有效片段的策略避免把补值当频域证据。StockNet 采用8点/4步、最多4段，属于低分辨率短窗估计。天气采用64点/32步、最多10段。排除自身，按分数与通道索引稳定选4个。Pearson、Stage 2 幅值混合、种子固定随机与关闭选项提供对照。

Patch Encoder 将每个通道的历史值和 Mask 编码为 \(z_c^0\)。对其合法参考 \(j\in N_c\)，以 \(q(z_c^0)^\top k(z_j^0)/\sqrt d+\rho_{cj}\) 作掩码 softmax，得到 \(\Delta_c=\sum_j w_{cj}v(z_j^0)\)，然后 \(z_c=z_c^0 + \sigma(W_s[z_c^0;\Delta_c])\odot\Delta_c\)。无参考时 \(\Delta_c=0\)。这是通道级注意力合成，原 ReTaMTSF 对参考和每个时间 token 的两轴合成见差距报告。

## 文本粗检索与效用重排

每个通道使用历史状态选取预先编码的查询 \(q_c\)。合法候选按下式取 \(M=32\)。

$$
 s^{\mathrm{coarse}}_{c}(d,t)=
 \alpha\langle q_c,e_d\rangle+\beta\exp[-(t-a(d))/\tau]+\eta\,r_c(d).
$$

StockNet/CAISO 的 \(\tau=72h\)，Jena 为24h。默认 \(\alpha=1,\beta=0.2,\eta=0.05\)，地区项仅 CAISO 非零。Jena 先按有效时间精确切成 H 组，每组最多7个已有提前量，逐步拥有独立候选额度。最近30天的可用时间窗口用于 StockNet 和 CAISO。对齐失败的 GFS 步保持空。

效用评分器的历史输入使用冻结的早期 Teacher history encoder。通道描述 \(e_c\) 取该通道冻结查询模板向量的均值。以 \(e_h\) 为预测步 embedding，以 \(m_d\) 为预测起点已知文本的属性组合。

$$
 r_{c,h}=\mathrm{MLP}([z^{\mathrm{early}}_c;W_ce_c;e_h]),\qquad
 \widehat u_{c,h,d}=\langle r_{c,h},W_de_d\rangle/\sqrt d+
 b(r_{c,h})+\mathrm{MLP}_m(m_d).
$$

\(m_d\) 包括可用后年龄、地区关联、修订标记，及 GFS 的相对有效时刻、名义提前量和显式时间标记。股票及 AFD 的未知有效时间保持未知。\(e_d\) 为固定384维 MiniLM。训练标签和计算详见效用与泄漏控制文档。最终按语义、时间、地区的加权和加上 \(\gamma\operatorname{clip}(\widehat u,-3,3)/3\) 选 \(K=4\)。默认 \(\gamma=1\)，分数并列按粗检索固定顺序。候选不足按 Mask 补位。推理再检查可用时间和显式有效时刻，然后投影、排序和融合。

## 逐步融合、损失与数据流

$$
 q_{c,h}=z_c+W_h[z_c;e_h^{\rm decoder}],\quad
 v_{c,h}=q_{c,h}+\sigma(W_g[q_{c,h};u_{c,h}])\odot u_{c,h}.
$$

\(u_{c,h}\) 为以 \(q_{c,h}\) 查询所选文本的单头缩放点积交叉注意力，键和值来自文本及已知元数据。无合法文本时注意力更新为0。用共享标量头将 \(v_{c,h}\) 映射为 \(\hat y_{c,h}\)。数值对照使用相同逐步解码头，只用 \(q_{c,h}\)。用原 Stage 2 标准化目标的 masked MSE 训练最终预测模型，以验证集同一指标选择 checkpoint。

历史数值经过 Patch Encoder、coherence CTSR 和 Content Synthesis 得到每个通道表示。文本档案经过 As-of、粗检索、冻结效用重排得到每步的候选集合。逐步注意力汇合这两个分支并输出 [B,H,C]。

训练依次拟合共享 Teacher、生成折外误差差值、训练冻结评分器，再训练独立预测模型。推理输入包含历史、已知候选数据、冻结评分器及预测模型。Teacher 编码历史一次并复用，单文本注意力的 softmax 等于1，可以批量生成每步和候选预测。输入采用去重向量库加索引，先在低维空间用8步为一块打分，再 gather Top-K 做注意力。全局不会复制 [B,H,C,M,384]，代价分解见资源报告。
