#!/bin/bash
# CPS DDP训练启动脚本 - 双RTX 4090优化版本

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0,1
export NCCL_DEBUG=INFO  # 调试时使用，生产环境可设为WARN

# 基础配置
CONFIG="config/amp_ddp_config.yaml"  # 多卡训练使用 amp_ddp_config.yaml
DATASET="CVC-ClinicDB"  # 可修改为其他数据集: ISIC2018, Kvasir-SEG, bladder
MASTER_PORT=12356   # 确保端口未被占用（避免与其他训练冲突）

echo "=== CPS 双卡DDP训练启动 ==="
echo "使用GPU: $CUDA_VISIBLE_DEVICES"
echo "数据集: $DATASET"
echo "配置文件: $CONFIG"
echo "主端口: $MASTER_PORT"
echo "训练方法: Cross Pseudo Supervision (CPS)"

# 检查CPS配置是否启用
echo "检查CPS配置..."
python -c "
import yaml
with open('$CONFIG', 'r') as f:
    cfg = yaml.safe_load(f)
cps_enabled = cfg.get('train', {}).get('cps', {}).get('enabled', False)
if not cps_enabled:
    print('❌ 错误: CPS未启用，请在配置文件中设置 train.cps.enabled: true')
    exit(1)
else:
    print('✅ CPS配置已启用')
    print(f'   - lambda: {cfg[\"train\"][\"cps\"][\"lambda\"]}')
    print(f'   - labeled_frac: {cfg[\"train\"][\"cps\"][\"labeled_frac\"]}')
"

if [ $? -ne 0 ]; then
    exit 1
fi

echo ""
echo "启动CPS训练..."

# 启动CPS DDP训练
torchrun \
    --nproc_per_node=2 \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr=localhost \
    --master_port=$MASTER_PORT \
    -m trainers.train_cps \
    --config $CONFIG \
    --dataset $DATASET

echo "CPS训练完成！"