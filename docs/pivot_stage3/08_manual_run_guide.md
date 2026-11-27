# 手动运行

当前工作区可直接使用 .venv-pivot 与已验收 Stage 2 数据。以下均从仓库根目录执行。默认无 --execute 时只输出计划。CPU 已实测。兼容 CUDA 的环境可将设备参数设为 cuda，性能与设备路径需要自行测量。

## 轻量联调和单任务先导

    cd /opt/data/private/ATM-ReTaMTSF
    s3=scripts/experiments_stage3
    bash "$s3/validate_ready.sh" --execute --device cpu
    bash "$s3/run_pilot.sh" --execute --device cpu

Pilot 在独立 smoke 目录，默认各核心任务只用种子2024和一批优化。首折之后的两个正式折、全量监督和预测训练由下列命令单独执行。

    cd /opt/data/private/ATM-ReTaMTSF
    s3=scripts/experiments_stage3
    a=(--dataset caiso --horizon 24 --seed 2024 --variant full_pivot --device cpu)
    bash "$s3/train_teachers.sh" "${a[@]}" --execute
    bash "$s3/build_utility_labels.sh" "${a[@]}" --execute
    bash "$s3/train_utility.sh" "${a[@]}" --execute
    bash "$s3/run_main.sh" "${a[@]}" --execute
    bash "$s3/collect_results.sh" --dataset caiso --horizon 24 --execute

单跑某项消融，用相应 variant 替换数组内的 full_pivot，然后按有无 Utility 决定是否执行前三阶段，最后用 run_ablations.sh 代替 run_main.sh。例如 without_utility 无须 A/B/C。strict_inputs_full 使用独立严格输入的 A/B/C。命令删掉 --execute 或改成 --dry-run 可预览。

## 默认核心矩阵与完整消融

    cd /opt/data/private/ATM-ReTaMTSF
    s3=scripts/experiments_stage3

    bash "$s3/train_teachers.sh" --matrix main --device cpu --execute
    bash "$s3/build_utility_labels.sh" --matrix main --device cpu --execute
    bash "$s3/train_utility.sh" --matrix main --device cpu --execute
    bash "$s3/run_main.sh" --device cpu --execute

    bash "$s3/train_teachers.sh" --matrix ablations --device cpu --execute
    bash "$s3/build_utility_labels.sh" --matrix ablations --device cpu --execute
    bash "$s3/train_utility.sh" --matrix ablations --device cpu --execute
    bash "$s3/run_ablations.sh" --device cpu --execute
    bash "$s3/collect_results.sh" --execute

矩阵阶段按其自身权限和依赖去重。可为每条命令同时添加相同的 --dataset、--horizon 或 --seed 缩小范围。单独指定 --dataset jena --horizon 336 可纳入可选任务。

## 正式结果诊断与断点

    bash scripts/experiments_stage3/diagnose_utility.sh --dataset caiso --horizon 24 --seed 2024 --variant full_pivot --split test --limit 100 --device cpu --execute

阶段由 Train Teacher、Train OOF labels、utility scorer、forecast 再到 formal-only 汇总。成功任务核验 SHA256 后跳过。失败记录及已有分片保持原位，重跑同一命令从最后完整 epoch 或分片恢复。单任务输出在 artifacts/pivot_stage3/formal/{dataset}/H{h}/seed{seed} 下。CPU 资源估计见资源分析，先按一个 dataset/H/seed 确认预算再执行矩阵。
