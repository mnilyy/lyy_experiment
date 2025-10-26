# 双RTX 4090 AMP+DDP 优化部署指南

## 📋 落地清单

### ✅ 已完成的修改

1. **配置文件优化**
   - ✅ 修改 `config/default.yaml` 启用AMP (`use_amp: true`)
   - ✅ 创建 `config/amp_ddp_config.yaml` 专用配置
   - ✅ 优化batch_size和num_workers参数

2. **训练脚本升级**
   - ✅ 创建 `trainers/train_per_dataset_ddp.py` (DDP版本)
   - ✅ 替换DataParallel为DistributedDataParallel
   - ✅ 添加DistributedSampler支持
   - ✅ 完善进程同步和状态管理

3. **启动脚本**
   - ✅ `scripts/run_train_single_amp.sh` (单卡AMP)
   - ✅ `scripts/run_train_ddp.sh` (双卡DDP+AMP)

## 🚀 快速启动命令

### 方案1: 单卡AMP训练 (推荐先测试)
```bash
# 使用默认配置
./scripts/run_train_single_amp.sh

# 或手动执行
CUDA_VISIBLE_DEVICES=0 python -m trainers.train_per_dataset_ddp \
    --config config/default.yaml \
    --dataset ISIC2018
```

### 方案2: 双卡DDP+AMP训练
```bash
# 使用脚本启动
./scripts/run_train_ddp.sh

# 或手动执行
CUDA_VISIBLE_DEVICES=0,1 torchrun \
    --nproc_per_node=2 \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr=localhost \
    --master_port=12355 \
    -m trainers.train_per_dataset_ddp \
    --config config/amp_ddp_config.yaml \
    --dataset ISIC2018
```

## ⚙️ 配置参数说明

### AMP+DDP优化配置 (`config/amp_ddp_config.yaml`)
```yaml
train:
  batch_size: 12      # 双卡时每卡6，总batch=12
  num_workers: 8      # 增加数据加载workers
  use_amp: true       # 启用混合精度
  
model:
  norm: "in"          # InstanceNorm对DDP更友好

out_dir: "checkpoints_amp_ddp"  # 区分输出目录
```

## 🔧 验证步骤

### Step 1: 环境检查
```bash
# 检查GPU状态
nvidia-smi

# 检查PyTorch版本和CUDA支持
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}'); print(f'GPU Count: {torch.cuda.device_count()}')"
```

### Step 2: 单卡AMP验证
```bash
# 先用小数据集测试
CUDA_VISIBLE_DEVICES=0 python -m trainers.train_per_dataset_ddp \
    --config config/default.yaml \
    --dataset ISIC2018 \
    --max_samples 100
```

### Step 3: 双卡DDP验证
```bash
# 小数据集DDP测试
CUDA_VISIBLE_DEVICES=0,1 torchrun \
    --nproc_per_node=2 \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr=localhost \
    --master_port=12355 \
    -m trainers.train_per_dataset_ddp \
    --config config/amp_ddp_config.yaml \
    --dataset ISIC2018 \
    --max_samples 100
```

## 📊 性能优化建议

### 批次大小调优
- **单卡AMP**: batch_size = 6-8
- **双卡DDP**: batch_size = 10-16 (每卡5-8)
- **内存不足时**: 逐步减小batch_size

### Workers数量
- **单卡**: num_workers = 4-6
- **双卡**: num_workers = 6-8
- **根据CPU核心数调整**

## 🐛 常见问题排查

### 1. NCCL通信错误
```bash
# 设置调试信息
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=ALL
```

### 2. 端口占用
```bash
# 检查端口占用
netstat -tulpn | grep 12355

# 修改启动脚本中的MASTER_PORT
```

### 3. 内存不足
- 减小batch_size
- 减少num_workers
- 检查数据预处理pipeline

### 4. 进程挂起
```bash
# 强制清理进程
pkill -f "train_per_dataset_ddp"
```

## 📈 监控指标

### 训练过程监控
- GPU利用率: `nvidia-smi -l 1`
- 内存使用: 观察训练日志中的内存信息
- 训练速度: 每epoch时间对比

### 预期性能提升
- **AMP**: 内存节省30-50%，速度提升15-30%
- **DDP**: 双卡近似2倍加速（理想情况1.7-1.9倍）

## 🔄 回退方案

如果遇到问题，可以回退到原始训练方式：
```bash
# 使用原始DataParallel训练
python -m trainers.train_per_dataset \
    --config config/default.yaml \
    --dataset ISIC2018 \
    --gpu_ids 0,1
```

## 📝 注意事项

1. **首次运行**: 建议先用单卡AMP测试稳定性
2. **数据集选择**: 从小数据集开始验证
3. **日志监控**: 关注loss收敛和dice指标
4. **checkpoint兼容**: 新旧模型checkpoint可能需要适配
5. **防火墙**: 确保localhost通信正常

## 🎯 下一步优化

1. **学习率调度**: 根据双卡调整学习率策略
2. **数据增强**: 优化数据pipeline减少CPU瓶颈
3. **模型并行**: 考虑更大模型的并行策略
4. **混合精度**: 微调AMP的loss scaling策略