# 手动执行

使用已经准备好的 .venv-pivot 及 Stage 2 数据。缺省入口输出 dry-run，加入 --execute 才执行。以下命令从仓库根目录运行。

    cd /opt/data/private/ATM-ReTaMTSF
    s=scripts/experiments_stage3_1
    bash "$s/validate_ready.sh" --execute --device cpu
    bash "$s/run_pilot.sh" --execute --device cpu
    bash "$s/run_screening.sh" --dry-run

正式 Screening 只包含三个指定 Dataset/Horizon 与 seed2024。以下依次手动运行。可在各命令同时添加 --dataset、--horizon 和 --seed 缩小范围。

    set -e
    bash "$s/train_teachers.sh"       --matrix screening --execute --device cpu
    bash "$s/build_utility_labels.sh" --matrix screening --execute --device cpu
    bash "$s/train_utility.sh"        --matrix screening --execute --device cpu
    bash "$s/run_screening.sh"        --execute --device cpu
    bash "$s/collect_results.sh"      --execute

完整矩阵将前三个命令内的 screening 改为 main 或 ablations，预测入口用 run_main.sh 或 run_ablations.sh。原敏感性矩阵可显式使用 --matrix sensitivity。单 Variant 通过 --dataset caiso --horizon 24 --seed 2024 --variant full_pivot 传给对应阶段。成功阶段核验后跳过，中断从最近已封存分片或 epoch 续跑。预测前会检查依赖。

预算配置包括 --m、--max-k、--nonempty-contexts-per-target、--marginal-candidates-per-context、--context-sampling、--reliability-lambda、--min-pair-observations 与 --utility-threshold。改变上游配置的参数应在所有相应阶段保持一致。K8 与 K4 有独立的上游产物和配方。

可选校准在阶段 C 后执行。以下使用单个实验配置，正式 Forecast 和诊断均应保持同样的 --calibrated。

    bash "$s/calibrate_threshold.sh" --dataset caiso --horizon 24 --seed 2024 --variant full_pivot --split validation --execute --device cpu
    bash "$s/run_main.sh" --dataset caiso --horizon 24 --seed 2024 --variant full_pivot --calibrated --execute --device cpu
    bash "$s/diagnose_utility.sh" --dataset caiso --horizon 24 --seed 2024 --variant full_pivot --calibrated --split test --limit 16 --execute --device cpu

默认不传 --calibrated，使用预先冻结的0阈值。正式诊断要求对应 Forecast 已封存。输出在 artifacts/pivot_stage3_1/，旧结果仅可读。CPU 已实测，CUDA 需在兼容设备上另行验证。
