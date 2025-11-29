#!/usr/bin/env python3
"""
Train CPS (Cross Pseudo Supervision) for binary segmentation with DDP support.
Based on original CPS implementation and train_per_dataset_ddp.py.

Usage examples:
  # Single GPU CPS training (AMP enabled)
  python -m trainers.train_cps --config config/amp_ddp_config.yaml --dataset ISIC2018

  # Multi-GPU DDP CPS training (use torchrun)
  torchrun --nproc_per_node=2 --nnodes=1 --node_rank=0 --master_addr=localhost --master_port=12355 \
    -m trainers.train_cps --config config/amp_ddp_config.yaml --dataset ISIC2018
"""
import os
import argparse
import yaml
import time
import torch
import torch.distributed as dist
import glob
import csv
from utils.seed import set_seed, seed_worker, create_generator

from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

from datasets.dataset import BasenameSegDataset
from models.dual_unet import DualUNet
from losses.losses import get_loss
from trainers.engine import train_one_epoch_cps_binary, validate_one_epoch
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
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='config/default.yaml', help='path to config yaml')
    p.add_argument('--dataset', action='append', help='dataset name to train; if omitted trains all datasets from config')
    p.add_argument('--out_root', default=None, help='root folder to save checkpoints (overrides config.train.out_dir if provided)')
    p.add_argument('--resume', default=None, help='optional checkpoint path to resume (applied per-dataset if provided path contains {dataset})')
    p.add_argument('--max_samples', type=int, default=None, help='limit number of samples in dataset (for fast debugging)')
    p.add_argument('--num_workers', type=int, default=None, help='override num_workers from config')
    p.add_argument('--device', type=int, default=1, help='CUDA device index to use when not using DDP')
    p.add_argument('--seed', type=int, default=42, help='random seed for reproducible runs')
    return p.parse_args()

def load_config(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def build_dataloader_for_dataset(ds_dir, split, img_size, batch_size, num_workers, max_samples=None, 
                                shuffle=False, pipeline=None, is_distributed=False, world_size=1, seed=42):
    """构建数据加载器，支持DDP"""
    ds = BasenameSegDataset(ds_dir, split=split, img_size=tuple(img_size), max_samples=max_samples, pipeline=pipeline)
    
    # DDP模式下使用DistributedSampler
    sampler = None
    if is_distributed and split == 'train':
        sampler = DistributedSampler(ds, num_replicas=world_size, shuffle=shuffle, seed=seed)
        shuffle = False  # 使用sampler时不能同时设置shuffle
    
    loader = DataLoader(ds, batch_size=batch_size, shuffle=shuffle, sampler=sampler,
                        num_workers=num_workers, pin_memory=True,
                        drop_last=(split=='train'),
                        worker_init_fn=seed_worker,
                        generator=create_generator(seed))
    return ds, loader

# CPS训练的数据增强管道
cps_train_transforms = [
    A_HFlip(p=0.5),              # 水平翻转，概率0.5
    A_VFlip(p=0.5),              # 垂直翻转，概率0.5
    A_Resize(512, 512),          # 调整大小
    A_Normalize(mean=(0.0,0.0,0.0), std=(1.0,1.0,1.0)),  # 归一化
    A_ToTensorV2()               # 转为张量
]
cps_pipeline = build_pipeline_from_list(cps_train_transforms)

def main():
    args = parse_args()
    
    # 设置DDP
    rank, world_size, local_rank, is_distributed = setup_ddp()
    if is_distributed:
        device = torch.device(f'cuda:{local_rank}')
    else:
        device = torch.device(f'cuda:{args.device}') if torch.cuda.is_available() else torch.device('cpu')
        if torch.cuda.is_available():
            torch.cuda.set_device(args.device)
    
    # 只在主进程打印信息
    is_main_process = rank == 0
    
    if is_main_process:
        print(f"CPS Training - DDP Setup: rank={rank}, world_size={world_size}, local_rank={local_rank}")
        print(f"Device: {device}")
        if is_distributed:
            print(f"Multi-GPU DDP CPS training with {world_size} GPUs")
        else:
            print(f"Single GPU CPS training on cuda:{args.device}" if torch.cuda.is_available() else "Single CPU training")
    
    set_seed(args.seed, deterministic=False)
    cfg = load_config(args.config)

    if is_main_process:
        os.makedirs('logs', exist_ok=True)
        global_log_path = os.path.join('logs', 'cps_training_log.csv')
        if not os.path.isfile(global_log_path):
            with open(global_log_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['dataset','epoch','train_dice','val_dice','seed'])

    training_method = cfg.get('training_method', None)
    cps_cfg = cfg.get('method_configs', {}).get('cps', cfg.get('train', {}).get('cps', {}))
    if not cps_cfg.get('enabled', False):
        raise RuntimeError("CPS is not enabled in config. Set method_configs.cps.enabled: true (or train.cps.enabled for legacy configs)")
    if is_main_process:
        if training_method:
            print(f"Training method (config): {training_method}")
        print(f"CPS Configuration:")
        print(f"  - lambda: {cps_cfg.get('lambda', 1.0)}")
        print(f"  - labeled_frac: {train_cfg.get('labeled_frac', 0.1)}")
        print(f"  - pseudo_logit_threshold: {cps_cfg.get('pseudo_logit_threshold', 0.0)}")

    data_root = cfg['data']['root']
    cfg_datasets = cfg['data'].get('datasets', [])
    datasets_to_run = args.dataset if args.dataset else cfg_datasets
    if not datasets_to_run:
        raise RuntimeError("No datasets specified (either provide --dataset or set data.datasets in config).")

    img_size = tuple(cfg['data'].get('img_size')) if cfg['data'].get('img_size') else None
    train_cfg = cfg.get('train', {})
    batch_size = train_cfg.get('batch_size', 4)
    num_workers_cfg = train_cfg.get('num_workers', 4)
    num_workers = args.num_workers if args.num_workers is not None else num_workers_cfg
    epochs = train_cfg.get('epochs', 10)
    lr = train_cfg.get('lr', 1e-4)
    out_root = args.out_root if args.out_root is not None else cfg.get('out_dir', 'checkpoints_cps')

    for ds_name in datasets_to_run:
        ds_dir = os.path.join(data_root, ds_name)
        if not os.path.isdir(ds_dir):
            if is_main_process:
                print(f"[WARN] dataset folder missing: {ds_dir}  (skipping)")
            continue

        if is_main_process:
            print(f"\n=== CPS TRAINING dataset: {ds_name} ===")
        
        # build datasets + loaders
        try:
            train_ds, train_loader = build_dataloader_for_dataset(
                ds_dir, 'train', img_size, batch_size, num_workers, 
                max_samples=args.max_samples, shuffle=True, pipeline=cps_pipeline,
                is_distributed=is_distributed, world_size=world_size, seed=args.seed
            )
            val_ds, val_loader = build_dataloader_for_dataset(
                ds_dir, 'test', img_size, batch_size, num_workers, 
                max_samples=None, shuffle=False,
                is_distributed=False, world_size=world_size, seed=args.seed  # 验证不使用分布式
            )
        except FileNotFoundError as e:
            if is_main_process:
                print(f"[ERROR] failed to create dataset for {ds_name}: {e}. Skipping.")
            continue

        if is_main_process:
            print(f"Loaded {ds_name}: train={len(train_ds)}  val={len(val_ds)}")

        # DualUNet model for CPS
        model_cfg = cfg.get('model', {})
        model = DualUNet(in_channels=model_cfg.get('in_channels', 3),
                        num_classes=model_cfg.get('num_classes', 1),
                        base_c=model_cfg.get('base_c', 64),
                        bilinear=model_cfg.get('bilinear', True),
                        norm=model_cfg.get('norm', 'in'))
        model = model.to(device)
        
        # DDP包装模型
        if is_distributed:
            model = DDP(model, device_ids=[local_rank], output_device=local_rank)
            if is_main_process:
                print(f"DualUNet wrapped with DDP on device {local_rank}")
        
        if is_main_process:
            model_for_params = model.module if is_distributed else model
            print("DualUNet params:", model_for_params.num_params())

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
            print("AMP enabled with GradScaler for CPS training")

        # out dirs per dataset (只在主进程创建)
        if is_main_process:
            ds_out = os.path.join(out_root, ds_name)
            os.makedirs(ds_out, exist_ok=True)
        
        # 同步所有进程
        if is_distributed:
            dist.barrier()

        # optionally resume (所有进程加载，主进程打印)
        if args.resume:
            resume_path = args.resume.format(dataset=ds_name) if '{dataset}' in args.resume else args.resume
            exists = os.path.isfile(resume_path)
            if is_main_process:
                if exists:
                    print("Resuming CPS training from:", resume_path)
                else:
                    print(f"[WARN] resume path not found: {resume_path} (continuing from scratch)")
            if exists:
                ckpt = torch.load(resume_path, map_location=device)
                st = None
                for cand in ('model_state','state_dict','model_state_dict','model','state'):
                    if cand in ckpt:
                        st = ckpt[cand]; break
                if st is None and isinstance(ckpt, dict):
                    st = ckpt
                newst = {}
                for k,v in st.items():
                    newst[k[len('module.'):]] = v if k.startswith('module.') else v
                target_model = model.module if is_distributed else model
                target_model.load_state_dict(newst, strict=False)

        # 同步模型状态到所有进程
        if is_distributed:
            dist.barrier()

        best_metric = -1.0
        best_epoch = None
        best_train_dice = None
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
                print(f"\n[{ds_name}] CPS Epoch {epoch}/{epochs}")
            
            # CPS训练
            train_res = train_one_epoch_cps_binary(
                model, device, train_loader, optimizer, loss_fn, 
                cps_lambda=cps_cfg.get('lambda', 1.0),
                labeled_frac=train_cfg.get('labeled_frac', 0.1),
                pseudo_logit_threshold=cps_cfg.get('pseudo_logit_threshold', 0.0),
                scaler=scaler, 
                log_every=train_cfg.get('log_every', 50)
            )
            
            if is_main_process:
                print(f"[{ds_name}] CPS Train: loss={train_res['total_loss']:.4f} dice={train_res['dice']:.4f} "
                      f"sup_loss={train_res.get('sup_loss', 0):.4f} cps_loss={train_res.get('cps_loss', 0):.4f} "
                      f"time={train_res['time']:.1f}s")

            # 验证只在主进程执行，使用branch1
            if is_main_process:
                # 创建验证用的模型包装器，只返回branch1的输出
                class ValidationWrapper(torch.nn.Module):
                    def __init__(self, dual_model):
                        super().__init__()
                        self.dual_model = dual_model
                    
                    def forward(self, x):
                        return self.dual_model(x, branch='branch1')
                
                val_model = ValidationWrapper(model.module if hasattr(model, 'module') else model)
                val_res = validate_one_epoch(val_model, device, val_loader, loss_fn, n_save=0,
                                           out_dir=os.path.join(ds_out, 'val'), compute_slow_metrics=False, max_visualize=16)
                print(f"[{ds_name}] Val  : loss={val_res['loss']:.4f} dice={val_res['dice']:.4f} time={val_res['time']:.1f}s")
                with open(global_log_path, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([ds_name, epoch, train_res['dice'], val_res.get('dice', -1.0), args.seed])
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
                    best_epoch = epoch
                    best_train_dice = train_res['dice']
                    best_path = os.path.join(ds_out, 'best_cps.pth')
                    torch.save(state, best_path)
                    print(f"[{ds_name}] New best CPS dice={best_metric:.4f}. Saved {best_path}")
                
                # 保存最新模型
                last_path = os.path.join(ds_out, 'last_cps.pth')
                torch.save(state, last_path)
                print(f"[{ds_name}] Saved latest CPS model to {last_path}")
            
            # 同步所有进程
            if is_distributed:
                dist.barrier()

        # end dataset training
        if is_main_process:
            print(f"\nFinished CPS training dataset: {ds_name}. Best dice = {best_metric:.4f}")
            # 追加每个数据集的最佳验证记录到CSV（最后一行摘要）
            with open(global_log_path, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([ds_name, 'best', best_train_dice if best_train_dice is not None else '', best_metric, args.seed])

    # 清理DDP
    cleanup_ddp()

if __name__ == '__main__':
    main()