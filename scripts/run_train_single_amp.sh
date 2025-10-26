#!/bin/bash
# 单卡AMP训练启动脚本

# 设置环境变量
export CUDA_VISIBLE_DEVICES=1

# 基础配置
CONFIG="config/default.yaml"
DATASET="bladder"  # 可修改为其他数据集

echo "=== 单卡AMP训练启动 ==="
echo "使用GPU: $CUDA_VISIBLE_DEVICES"
echo "数据集: $DATASET"
echo "配置文件: $CONFIG"

# 启动单卡训练
python -m trainers.train_per_dataset_ddp \
    --config $CONFIG \
    --dataset $DATASET

echo "训练完成！"