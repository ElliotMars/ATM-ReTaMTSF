# PIVOT Stage 3.1 方法

输入为预测起点 \(t\) 已知的历史矩阵 \(X\in\mathbb R^{L\times C}\)、数值有效 Mask \(V\) 以及合法外部档案。输出 \(B\times H\times C\) 的标准化预测，损失仅作用于有效标签。三个领域共享预测网络、Teacher、集合效用估计和贪心选择。适配器继续承担实体、时钟及 GFS 有效时间检查。

## 数值表示

Patch Encoder 得 \(z_c^0\)。在共同完整历史片段上求 Welch magnitude-squared coherence \(\rho_{ij}\)，在成对共同观测上求 \(r_{ij}\)。同时有效时以 \(w\rho+(1-w)|r|\) 选参考，其中 \(w=(n-2)/(n-2+\lambda)\) 且要求至少3段。无效情况及合成见 CTSR 文档。对参考表示作掩码注意力后加门控残差得到 \(z_c\)。

数值解码器使用独立的 \(e_h^{dec}\) 和
\[
b_{c,h}=z_c+W_{dec}[z_c;e_h^{dec}].
\]
数值对照直接用共享标量头 \(f(b_{c,h})\)。最终融合使用
\[
\hat y_{c,h}=f\bigl(b_{c,h} + \sigma(W_g[b_{c,h};v])\odot v \bigr),\qquad
v=\operatorname{MaskedAttention}(Qb_{c,h},K E_{\mathcal A},V E_{\mathcal A}).
\]
每条文本的投影包含合法元数据。空集合取 \(v=0\)，不引入补位文本向量。

## 有界候选与边际效用

沿用 Stage 3 的 As-of 与作用域规则，先过滤，再按冻结模板的语义、新近性和地区分数获取 M 条。Jena 逐目标小时选择，只接受该小时的合法事实。默认 M=32，Jena 物理可供的档位上限为7。StockNet 和 CAISO 的未知文本有效时间保留为未知。

同一共享 Teacher 对两个集合的标准化平方误差作差，生成 \(U(d\mid A)=\ell(y,\hat y^A)-\ell(y,\hat y^{A+d})\)。Scorer 自身历史特征为第0折冻结 Encoder 的 \(z_c^{early}\)，渠道描述和独立的 \(e_h^{ret}\) 与集合摘要拼接。令 \(u_d=W_e e_d+W_m m_d\)，轻量集合元素变换为 \(\phi(u_a)\)。设
\[
p_A=\frac{\sum_{a\in A}\phi(u_a)}{\max(1,|A|)},\quad
q=\mathrm{MLP}([z_c^{early};W_c e_c;e_h^{ret};p_A;|A|/K;\mathbb1_{|A|=0}]),
\quad \hat U=\langle q,u_d\rangle/\sqrt{d}+b(q).
\]
空集合摘要为零。Scorer 在 Train OOF 上按共享 RMS 缩放用 Huber 监督，按出现的集合大小均衡损失。原始单位是 Stage 2 标准化值的平方误差差值，准入用带符号的归一化效用，其零点不变。

贪心每轮重估候选边际效用，依次做硬权限、排重、效用准入、综合排序。最高分加入，直至无通过候选或达到 K。分数为旧语义、年龄及地区和加上 \(\gamma\operatorname{clip}(\hat U,-3,3)/3\)。默认 \(\alpha=1,\beta=.2,\eta=.05,\gamma=1\)，阈值0、最大K=4。候选数不足保留 Mask。推理仅使用冻结 Scorer，监督标签不进入决策。

完整的训练顺序为多键 Teacher、折外标签、冻结效用评分、独立 Forecast、封存后诊断。四个策略对照共用相同上游权重。Stage 3 Legacy 则按原单键 Teacher 和固定 Top-K 的独立配方训练。
