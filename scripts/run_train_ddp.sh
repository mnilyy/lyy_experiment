#!/bin/bash
# DDP训练启动脚本 - 双RTX 4090优化版本

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0,1
export NCCL_DEBUG=INFO  # 调试时使用，生产环境可设为WARN

# 基础配置
CONFIG="config/amp_ddp_config.yaml"
DATASET="CVC-ClinicDB"  # 可修改为其他数据集
MASTER_PORT=12355   # 确保端口未被占用

echo "=== 双卡DDP训练启动 ==="
echo "使用GPU: $CUDA_VISIBLE_DEVICES"
echo "数据集: $DATASET"
echo "配置文件: $CONFIG"
echo "主端口: $MASTER_PORT"

# 启动DDP训练
torchrun \
    --nproc_per_node=2 \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr=localhost \
    --master_port=$MASTER_PORT \
    -m trainers.train_per_dataset_ddp \
    --config $CONFIG \
    --dataset $DATASET

echo "训练完成！"