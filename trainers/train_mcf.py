#!/usr/bin/env python3
"""
Train MCF (Mutual Consistency Framework) for binary segmentation with DDP support.
Based on original MCF implementation and train_cps.py.

Usage examples:
  # Single GPU MCF training (AMP enabled)
  python -m trainers.train_mcf --config config/mcf_ddp_config.yaml --dataset ISIC2018

  # Multi-GPU DDP MCF training (use torchrun)
  torchrun --nproc_per_node=2 --nnodes=1 --node_rank=0 --master_addr=localhost --master_port=12355 \
    -m trainers.train_mcf --config config/mcf_ddp_config.yaml --dataset ISIC2018
"""
import os
import sys
import argparse
import yaml
import time
import torch
import torch.distributed as dist
import glob
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets.dataset import BasenameSegDataset
from models.dual_hetero_unet import DualHeteroUNet
from losses.losses import get_loss
from trainers.engine import train_one_epoch_mcf_binary, validate_one_epoch
from datasets.transforms import build_pipeline_from_list, A_Resize, A_HFlip, A_Normalize, A_ToTensorV2, A_VFlip

def setup_ddp():
    """初始化DDP环境"""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
        
        # 初始化进程组
        dist.init_process_group(backend='nccl')
        torch.cuda.set_device(local_rank)
        
        return rank, world_size, local_rank, True
    else:
        # 单GPU模式
        return 0, 1, 0, False

def cleanup_ddp():
    """清理DDP环境"""
    if dist.is_initialized():
        dist.destroy_process_group()

def parse_args():
    parser = argparse.ArgumentParser(description='MCF Training')
    parser.add_argument('--config', type=str, required=True, help='Path to config YAML')
    parser.add_argument('--dataset', type=str, nargs='*', help='Dataset name(s) to train on')
    parser.add_argument('--out_root', type=str, help='Output root directory')
    parser.add_argument('--resume', type=str, help='Resume from checkpoint')
    parser.add_argument('--max_samples', type=int, help='Max samples per dataset (for debugging)')
    parser.add_argument('--num_workers', type=int, help='Number of dataloader workers')
    return parser.parse_args()

def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def build_dataloader_for_dataset(ds_dir, split, img_size, batch_size, num_workers, max_samples=None, 
                                shuffle=False, pipeline=None, is_distributed=False, world_size=1):
    """构建数据加载器"""
    ds = BasenameSegDataset(ds_dir, split=split, img_size=img_size, max_samples=max_samples, pipeline=pipeline)
    
    # 分布式采样器
    sampler = None
    if is_distributed and shuffle:
        sampler = DistributedSampler(ds, num_replicas=world_size, shuffle=shuffle)
        shuffle = False  # 使用sampler时不能设置shuffle
    
    loader = DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, 
                       pin_memory=True, sampler=sampler)
    return ds, loader

# MCF训练数据增强管道
mcf_train_transforms = [
    A_HFlip(p=0.5),              # 水平翻转，概率0.5
    A_VFlip(p=0.5),              # 垂直翻转，概率0.5
    A_Resize(512, 512),          # 调整大小
    A_Normalize(mean=(0.0,0.0,0.0), std=(1.0,1.0,1.0)),  # 归一化
    A_ToTensorV2()               # 转为张量
]
mcf_pipeline = build_pipeline_from_list(mcf_train_transforms)

def main():
    args = parse_args()
    
    # 设置DDP
    rank, world_size, local_rank, is_distributed = setup_ddp()
    device = torch.device(f'cuda:{local_rank}')
    
    # 只在主进程打印信息
    is_main_process = rank == 0
    
    if is_main_process:
        print(f"MCF Training - DDP Setup: rank={rank}, world_size={world_size}, local_rank={local_rank}")
        print(f"Device: {device}")
        if is_distributed:
            print(f"Multi-GPU DDP MCF training with {world_size} GPUs")
        else:
            print("Single GPU MCF training")
    
    cfg = load_config(args.config)

    # 检查MCF配置
    mcf_cfg = cfg.get('train', {}).get('mcf', {})
    if not mcf_cfg.get('enabled', False):
        raise RuntimeError("MCF is not enabled in config. Please set train.mcf.enabled: true")
    
    if is_main_process:
        print(f"MCF Configuration:")
        print(f"  - cps_w: {mcf_cfg.get('cps_w', 1.0)}")
        print(f"  - rectification_weight: {mcf_cfg.get('rectification_weight', 0.1)}")
        print(f"  - labeled_frac: {mcf_cfg.get('labeled_frac', 0.5)}")
        print(f"  - pseudo_prob_threshold: {mcf_cfg.get('pseudo_prob_threshold', 0.75)}")
        print(f"  - ramp_up_epoch: {mcf_cfg.get('ramp_up_epoch', 0)}")

    data_root = cfg['data']['root']
    cfg_datasets = cfg['data'].get('datasets', [])
    datasets_to_run = args.dataset if args.dataset else cfg_datasets
    if not datasets_to_run:
        raise RuntimeError("No datasets specified (either provide --dataset or set data.datasets in config).")

    # 初始化数据集结果收集字典
    dataset_results = {}

    img_size = tuple(cfg['data'].get('img_size')) if cfg['data'].get('img_size') else None
    train_cfg = cfg.get('train', {})
    batch_size = train_cfg.get('batch_size', 4)
    num_workers_cfg = train_cfg.get('num_workers', 4)
    num_workers = args.num_workers if args.num_workers is not None else num_workers_cfg
    epochs = train_cfg.get('epochs', 10)
    lr = train_cfg.get('lr', 1e-4)
    out_root = args.out_root if args.out_root is not None else cfg.get('out_dir', 'checkpoints_mcf')

    for ds_name in datasets_to_run:
        ds_dir = os.path.join(data_root, ds_name)
        if not os.path.isdir(ds_dir):
            if is_main_process:
                print(f"[WARN] dataset folder missing: {ds_dir}  (skipping)")
            continue

        if is_main_process:
            print(f"\n=== MCF TRAINING dataset: {ds_name} ===")
        
        # build datasets + loaders
        try:
            train_ds, train_loader = build_dataloader_for_dataset(
                ds_dir, 'train', img_size, batch_size, num_workers, 
                max_samples=args.max_samples, shuffle=True, pipeline=mcf_pipeline,
                is_distributed=is_distributed, world_size=world_size
            )
            val_ds, val_loader = build_dataloader_for_dataset(
                ds_dir, 'test', img_size, batch_size, num_workers, 
                max_samples=None, shuffle=False,
                is_distributed=False, world_size=world_size  # 验证不使用分布式
            )
        except FileNotFoundError as e:
            if is_main_process:
                print(f"[ERROR] failed to create dataset for {ds_name}: {e}. Skipping.")
            continue

        if is_main_process:
            print(f"Loaded {ds_name}: train={len(train_ds)}  val={len(val_ds)}")

        # DualHeteroUNet model for MCF (UNet + UNet++)
        model_cfg = cfg.get('model', {})
        model = DualHeteroUNet(
            n_channels=model_cfg.get('in_channels', 3),
            n_classes=model_cfg.get('num_classes', 1),
            bilinear=model_cfg.get('bilinear', True),
            norm_type=model_cfg.get('norm_type', 'batch'),
            unet_deep_supervision=model_cfg.get('deep_supervision', False),
            unetpp_deep_supervision=model_cfg.get('deep_supervision', False)
        )
        model = model.to(device)
        
        # DDP包装模型
        if is_distributed:
            model = DDP(model, device_ids=[local_rank], output_device=local_rank)
            if is_main_process:
                print(f"DualHeteroUNet wrapped with DDP on device {local_rank}")
        
        if is_main_process:
            model_for_params = model.module if is_distributed else model
            param_counts = model_for_params.count_parameters()
            print("DualHeteroUNet parameter counts:")
            for key, count in param_counts.items():
                print(f"  {key}: {count:,}")

        # loss, optimizer, scheduler
        loss_cfg = cfg.get('loss', None)
        loss_fn = get_loss(loss_cfg)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = None
        if train_cfg.get('scheduler', None):
            sch = train_cfg['scheduler']
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=sch.get('step_size',10), gamma=sch.get('gamma',0.1))

        # AMP scaler
        scaler = torch.amp.GradScaler('cuda') if train_cfg.get('use_amp', False) else None
        if is_main_process and scaler:
            print("AMP enabled with GradScaler for MCF training")

        # out dirs per dataset (只在主进程创建)
        if is_main_process:
            ds_out = os.path.join(out_root, ds_name)
            os.makedirs(ds_out, exist_ok=True)
        
        # 同步所有进程
        if is_distributed:
            dist.barrier()

        # optionally resume (只在主进程处理)
        if args.resume and is_main_process:
            resume_path = args.resume.format(dataset=ds_name) if '{dataset' in args.resume else args.resume
            if os.path.isfile(resume_path):
                print("Resuming MCF training from:", resume_path)
                ckpt = torch.load(resume_path, map_location=device)
                st = None
                for cand in ('model_state','state_dict','model_state_dict','model','state'):
                    if cand in ckpt:
                        st = ckpt[cand]; break
                if st is None and isinstance(ckpt, dict):
                    st = ckpt
                if st is not None:
                    # strip module. prefix for compatibility
                    newst = {}
                    for k,v in st.items():
                        newst[k[len('module.'):]] = v if k.startswith('module.') else v
                    
                    # 加载到正确的模型
                    target_model = model.module if is_distributed else model
                    target_model.load_state_dict(newst, strict=False)
                    print("Loaded state dict (resume MCF).")
                else:
                    print("[WARN] resume file had no model state dict; skipping load.")
            else:
                print(f"[WARN] resume path not found: {resume_path} (continuing from scratch)")

        # 同步模型状态到所有进程
        if is_distributed:
            dist.barrier()

        best_metric = -1.0
        start_epoch = 1
        
        # 清理旧的checkpoint文件 (只在主进程执行)
        def cleanup_old_checkpoints(output_dir):
            if not is_main_process:
                return
            epoch_files = glob.glob(os.path.join(output_dir, 'epoch_*.pth'))
            if epoch_files:
                print(f"[{ds_name}] Cleaning up {len(epoch_files)} old epoch checkpoint files...")
                for f in epoch_files:
                    try:
                        os.remove(f)
                    except Exception as e:
                        print(f"[{ds_name}] Failed to remove {f}: {e}")
        
        if is_main_process:
            cleanup_old_checkpoints(ds_out)
        
        for epoch in range(start_epoch, epochs+1):
            # 设置sampler的epoch (用于随机性)
            if is_distributed and hasattr(train_loader.sampler, 'set_epoch'):
                train_loader.sampler.set_epoch(epoch)
            
            if is_main_process:
                print(f"\n[{ds_name}] MCF Epoch {epoch}/{epochs}")
            
            # MCF训练
            train_res = train_one_epoch_mcf_binary(
                model, device, train_loader, optimizer, loss_fn, 
                cps_w=mcf_cfg.get('cps_w', 1.0),
                rectification_weight=mcf_cfg.get('rectification_weight', 0.1),
                labeled_frac=mcf_cfg.get('labeled_frac', 0.5),
                pseudo_prob_threshold=mcf_cfg.get('pseudo_prob_threshold', 0.5),  # 降低阈值从0.75到0.5
                ramp_up_epoch=mcf_cfg.get('ramp_up_epoch', 0),
                current_epoch=epoch,
                scaler=scaler, 
                log_every=train_cfg.get('log_every', 50)
            )
            
            if is_main_process:
                print(f"[{ds_name}] MCF Train: total_loss={train_res['total_loss']:.4f} dice={train_res['dice']:.4f}")
                print(f"  - sup_loss={train_res.get('sup_loss', 0):.4f} cons_loss={train_res.get('consistency_loss', 0):.4f} "
                      f"rect_loss={train_res.get('rectification_loss', 0):.4f} ramp={train_res.get('ramp_up_weight', 1.0):.3f} "
                      f"time={train_res['time']:.1f}s")

            # 验证只在主进程执行，使用branch1
            if is_main_process:
                # 创建验证用的模型包装器，只返回branch1的输出
                class ValidationWrapper(torch.nn.Module):
                    def __init__(self, dual_model):
                        super().__init__()
                        self.dual_model = dual_model
                    
                    def forward(self, x):
                        return self.dual_model.forward_branch1(x)
                
                val_model = ValidationWrapper(model.module if hasattr(model, 'module') else model)
                val_res = validate_one_epoch(val_model, device, val_loader, loss_fn, n_save=0,
                                           out_dir=os.path.join(ds_out, 'val'), compute_slow_metrics=False, max_visualize=16)
                print(f"[{ds_name}] Val  : loss={val_res['loss']:.4f} dice={val_res['dice']:.4f} time={val_res['time']:.1f}s")
            else:
                val_res = {'dice': -1.0}  # 非主进程的占位值

            if scheduler is not None:
                scheduler.step()

            # 保存模型 (只在主进程)
            if is_main_process:
                model_state = model.module.state_dict() if is_distributed else model.state_dict()
                state = {'epoch': epoch, 'model_state': model_state, 'optim_state': optimizer.state_dict()}
                
                # 保存最佳模型
                if val_res.get('dice', -1.0) > best_metric:
                    best_metric = val_res['dice']
                    best_path = os.path.join(ds_out, 'best_mcf.pth')
                    torch.save(state, best_path)
                    print(f"[{ds_name}] New best MCF dice={best_metric:.4f}. Saved {best_path}")
                
                # 保存最新模型
                last_path = os.path.join(ds_out, 'last_mcf.pth')
                torch.save(state, last_path)
                print(f"[{ds_name}] Saved latest MCF model to {last_path}")
            
            # 同步所有进程
            if is_distributed:
                dist.barrier()

        # end dataset training
        if is_main_process:
            # 收集当前数据集的结果
            last_dice = val_res.get('dice', -1.0)  # 最后一轮的Dice
            dataset_results[ds_name] = {
                'best_dice': best_metric,
                'last_dice': last_dice
            }
            print(f"\nFinished MCF training dataset: {ds_name}. Best dice = {best_metric:.4f}, Last dice = {last_dice:.4f}")

    # 所有数据集训练完成后，打印汇总结果
    if is_main_process and dataset_results:
        print("\n" + "="*80)
        print("MCF TRAINING SUMMARY - ALL DATASETS COMPLETED")
        print("="*80)
        print(f"{'Dataset':<20} {'Best Dice':<12} {'Last Dice':<12}")
        print("-" * 50)
        
        total_best_dice = 0.0
        total_last_dice = 0.0
        valid_count = 0
        
        for ds_name, results in dataset_results.items():
            best_dice = results['best_dice']
            last_dice = results['last_dice']
            print(f"{ds_name:<20} {best_dice:<12.4f} {last_dice:<12.4f}")
            
            if best_dice > 0:  # 只统计有效的结果
                total_best_dice += best_dice
                total_last_dice += last_dice
                valid_count += 1
        
        if valid_count > 0:
            avg_best_dice = total_best_dice / valid_count
            avg_last_dice = total_last_dice / valid_count
            print("-" * 50)
            print(f"{'AVERAGE':<20} {avg_best_dice:<12.4f} {avg_last_dice:<12.4f}")
        
        print("="*80)
        print(f"Total datasets processed: {len(dataset_results)}")
        print("="*80)

    # 清理DDP
    cleanup_ddp()

if __name__ == '__main__':
    main()