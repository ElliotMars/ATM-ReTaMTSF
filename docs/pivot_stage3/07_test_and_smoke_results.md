# 实际验收结果

执行了 bash scripts/experiments_stage3/validate_ready.sh --execute --device cpu。Stage 3 的18项通过。将 Stage 0 至 Stage 2 回归目录和 Stage 3 一起执行 pytest，共 396 项通过。两个已知 warning 来自旧测试刻意重复 ZIP 名与 Transformers 弃用提示。原始输出见 artifacts/pivot_stage3/regression.log 和 validation_tests.xml。

    bash scripts/experiments_stage3/validate_ready.sh --execute --device cpu
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv-pivot/bin/python -m pytest -q tests/fidel_ts tests/pivot_sources tests/pivot_stage2 tests/pivot_stage2_v2 tests/pivot_stage2_v3 tests/pivot_stage3 --junitxml=artifacts/pivot_stage3/regression.xml

真实样本同 Stage 2 验证了窗口、Scaler、样本 ID、起点、值与 Mask。时区共同窗口及 CAISO 严格输入通过对照。旧交付文件哈希已核验 {'v1': 238, 'v2': 109, 'v3': 586}。合成测试验证 Welch 独立计算、缺失/常数通道、裁剪和有符号效用学习、未来文本及目标替换不改变输出、Top-K Mask 与保存恢复。真实候选探针额外覆盖股票实体、Jena 有效时刻及缺失尾部退化和 CAISO 的合法索引。

执行了 bash scripts/experiments_stage3/run_pilot.sh --execute --device cpu。全部9个核心组合都从实际 embedding、数值与已设定 As-of 权限运行。每个组合只用2条独立 Teacher 样本、2条后续 Utility 监督，并各执行1次 Teacher、Scorer 和 Forecast 更新。各 checkpoint 回读后重现预测，文本全空时逐元素保持数值输出。以下比例仅来自微型验收样本。

| 数据集 | H | 输出 | 有效 Utility 数 | 正效用比例 | 负效用比例 | 真实可用候选量 |
|---|---|---|---|---|---|---|
| stocknet | 1 | [1, 1, 88] | 1878 | 54.0% | 46.0% | 666 |
| stocknet | 3 | [1, 3, 88] | 6006 | 63.6% | 36.4% | 659 |
| stocknet | 5 | [1, 5, 88] | 10240 | 24.7% | 75.3% | 682 |
| caiso | 24 | [1, 24, 20] | 30720 | 43.5% | 56.5% | 17075 |
| caiso | 72 | [1, 72, 20] | 92160 | 43.8% | 56.2% | 16911 |
| caiso | 168 | [1, 168, 20] | 215040 | 51.7% | 48.3% | 16656 |
| jena | 24 | [1, 24, 21] | 6510 | 35.7% | 64.3% | 155 |
| jena | 72 | [1, 72, 21] | 16506 | 39.9% | 60.1% | 393 |
| jena | 168 | [1, 168, 21] | 24402 | 44.0% | 56.0% | 581 |

额外的7个真实对照包括三个 iTransformer-style、StockNet 原单位零 Naive、Jena GFS 全量数值、GFS 选定事实数值及 PIVOT-Base。9个 shell 入口语法和显式 dry-run 通过。真实 CAISO 资源测试18组，未更新模型。额外9个 batch8 阶段成本探针完成，反向后不更新权重。正式汇总为空，0个正式运行完成或启动。

正式完整 Fold 只审计边界与计数，无 Teacher 拟合或标签生成。每一折的目标权限与起点 UTC ns、各阶段报告和原始候选 source ID 可在 artifacts/pivot_stage3/data_acceptance.json、delivery_verification.json 及各 smoke trace.json 查阅。

| 数据集 | H | 三折 Teacher/OOF 样本数 |
|---|---|---|
| stocknet | 1 | 141/71，212/71，283/72 |
| stocknet | 3 | 138/71，209/71，280/71 |
| stocknet | 5 | 135/71，206/70，276/71 |
| caiso | 24 | 8626/4325，12951/4325，17276/4325 |
| caiso | 72 | 8462/4268，12730/4267，16997/4268 |
| caiso | 168 | 8136/4152，12288/4152，16440/4153 |
| jena | 24 | 9158/4592，13750/4591，18341/4592 |
| jena | 72 | 9053/4562，13615/4563，18178/4563 |
| jena | 168 | 8842/4505，13347/4505，17852/4505 |

CPU 已验收。CUDA 请求在 dry-run 得到正确计划，真实设备路径未测试。预测质量、不同方法的正式计算成本和长预算恢复尚待实际运行。
