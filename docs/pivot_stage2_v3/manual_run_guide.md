# 手动运行指南（数据已备齐）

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
