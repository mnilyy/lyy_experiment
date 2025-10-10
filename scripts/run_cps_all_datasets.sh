#!/bin/bash

# CPS训练脚本 - 在20%监督数据下训练所有数据集
# 使用方法: bash scripts/run_cps_all_datasets.sh

echo "开始CPS训练 - 20%监督数据"
echo "================================"

# 确保 Python 能找到当前项目包（修复 No module named 'datasets'）
export PYTHONPATH="$(pwd):$PYTHONPATH"

# 数据集列表
datasets=("bladder" "CVC-ClinicDB" "ISIC2018" "Kvasir-SEG" "Kvasir-sessile")

# 训练参数
LABELED_RATIO=0.2
CONFIG="config/default.yaml"

# 循环训练每个数据集
for dataset in "${datasets[@]}"; do
    echo ""
    echo "正在训练数据集: $dataset"
    echo "标注数据比例: ${LABELED_RATIO} (20%)"
    echo "--------------------------------"
    
    # 执行训练命令
    python -m trainers.train_cps \
        --dataset "$dataset" \
        --labeled_ratio $LABELED_RATIO \
        --config "$CONFIG"
    
    # 检查训练是否成功
    if [ $? -eq 0 ]; then
        echo "✓ $dataset 训练完成"
    else
        echo "✗ $dataset 训练失败"
        exit 1
    fi
done

echo ""
echo "================================"
echo "所有数据集CPS训练完成！"