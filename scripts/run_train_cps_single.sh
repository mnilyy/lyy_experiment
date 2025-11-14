#!/bin/bash
# CPS 单卡训练启动脚本

# 设置环境变量
export CUDA_VISIBLE_DEVICES=1  # 使用第一块GPU

# 基础配置
CONFIG="config/default.yaml"  # 单卡训练使用 default.yaml
DATASET="ISIC2018"  # 可修改为其他数据集: ISIC2018, Kvasir-SEG, bladder

echo "=== CPS 单卡训练启动 ==="
echo "使用GPU: $CUDA_VISIBLE_DEVICES"
echo "数据集: $DATASET"
echo "配置文件: $CONFIG"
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

# 启动CPS单卡训练
python -m trainers.train_cps \
    --config $CONFIG \
    # --dataset $DATASET

echo "CPS训练完成！"