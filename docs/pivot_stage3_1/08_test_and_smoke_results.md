# 工程与合成验收

执行了以下命令。

    bash scripts/experiments_stage3_1/validate_ready.sh --execute --device cpu
    bash scripts/experiments_stage3_1/run_pilot.sh --execute --device cpu
    bash scripts/experiments_stage3_1/run_pilot.sh --dataset stocknet --horizon 5 --variant stage3_legacy --execute --device cpu
    OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv-pivot/bin/python -m pivot_stage3_1.acceptance stability
    OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv-pivot/bin/python -m pivot_stage3_1.acceptance stress

完整回归 409 项通过，新增 13 项。包含掩码权限、空条件折回单文本公式、增量注意力与直接计算、置换不变、负效用拒绝、早停、解码器回读、合成互补性学习及独立 Pearson 参考。数据审计逐集合比对原数值窗口和样本 ID，覆盖时钟与严格输入。核对旧交付文件计数 {'v1': 238, 'v2': 109, 'v3': 586, 'stage3': 57}。

各核心任务仅使用首折的2个早期 Teacher 样本和2个时间隔离 OOF 样本，Teacher、Scorer、Forecast 各更新1次。梯度为实际训练中 Q/K 范数。每条路径预测和选集回读一致，空选集逐元素等于数值路径。

| 数据集 | H | 输出 | A大小0/1/2/3标签数 | Q梯度 | K梯度 |
|---|---|---|---|---|---|
| stocknet | 1 | [1, 1, 88] | 1878 / 951 / 892 / 832 | 1.621e-03 | 1.915e-03 |
| stocknet | 3 | [1, 3, 88] | 6006 / 2946 / 2781 / 2619 | 1.745e-03 | 1.504e-03 |
| stocknet | 5 | [1, 5, 88] | 10240 / 4970 / 4690 / 4420 | 1.844e-04 | 2.094e-04 |
| caiso | 24 | [1, 24, 20] | 30720 / 7680 / 7680 / 7680 | 2.473e-03 | 1.957e-03 |
| caiso | 72 | [1, 72, 20] | 92160 / 23040 / 23040 / 23040 | 6.830e-04 | 7.537e-04 |
| caiso | 168 | [1, 168, 20] | 215040 / 53760 / 53760 / 53760 | 1.691e-04 | 1.431e-04 |
| jena | 24 | [1, 24, 21] | 6510 / 5502 / 4494 / 3486 | 2.685e-04 | 2.151e-04 |
| jena | 72 | [1, 72, 21] | 16506 / 13482 / 10458 / 7434 | 4.144e-05 | 5.432e-05 |
| jena | 168 | [1, 168, 21] | 24402 / 17892 / 12390 / 7896 | 1.796e-05 | 1.735e-05 |

下表给出噪声标准差0.3时的稳定性切片。其它噪声、阻断缺失、段长与评分分位数见 coherence_stability.json。命中与 Jaccard 在不同合成条件下各有变化，不能用它们推断正式预测收益。

| L | 掩码 | 检索 | 相关参考命中率 | Top-K Jaccard | 平均参考数 | 可用对仅Pearson比例 |
|---|---|---|---|---|---|---|
| 20 | complete | coherence | 0.719 | 0.938 | 4.00 | 0.000 |
| 20 | complete | pairwise_pearson | 0.562 | 0.981 | 4.00 | 0.000 |
| 20 | complete | reliability | 0.691 | 0.975 | 4.00 | 0.000 |
| 20 | independent_missing | coherence | 0.031 | 1.000 | 0.23 | 0.973 |
| 20 | independent_missing | pairwise_pearson | 0.586 | 0.988 | 4.00 | 0.973 |
| 20 | independent_missing | reliability | 0.582 | 0.988 | 4.00 | 0.973 |
| 360 | complete | coherence | 0.816 | 0.944 | 4.00 | 0.000 |
| 360 | complete | pairwise_pearson | 0.766 | 0.981 | 4.00 | 0.000 |
| 360 | complete | reliability | 0.805 | 0.969 | 4.00 | 0.000 |
| 360 | independent_missing | coherence | 0.000 | 无参考 | 0.00 | 1.000 |
| 360 | independent_missing | pairwise_pearson | 0.770 | 0.988 | 4.00 | 1.000 |
| 360 | independent_missing | reliability | 0.770 | 0.988 | 4.00 | 1.000 |

所有 shell 入口语法及 dry-run 通过。旧单文本管线在 Stage 3.1 隔离目录完成一次额外联调。正式汇总为空，正式验证校准和测试效用诊断没有运行。默认阈值仍为未经校准的0。18组资源探针与旧阶段成本对照见资源文档。
