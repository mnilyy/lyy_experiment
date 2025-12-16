#!/usr/bin/env python3
"""
Train separate models per dataset with DDP (DistributedDataParallel) support.

Usage examples:
  # Single GPU training (AMP enabled)
  python -m trainers.train_per_dataset_ddp --config config/default.yaml --dataset ISIC2018

  # Multi-GPU DDP training (use torchrun)
  torchrun --nproc_per_node=2 --nnodes=1 --node_rank=0 --master_addr=localhost --master_port=12355 \
    -m trainers.train_per_dataset_ddp --config config/default.yaml --dataset ISIC2018
"""
import os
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
from utils.seed import set_seed, seed_worker, create_generator

from datasets.dataset import BasenameSegDataset
from models.unet import UNet
from losses.losses import get_loss
from trainers.engine import train_one_epoch, validate_one_epoch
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
    p.add_argument('--device', type=int, default=0, help='CUDA device index to use when not using DDP')
    p.add_argument('--seed', type=int, default=42, help='random seed for reproducible runs')
    return p.parse_args()

def load_config(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def build_dataloader_for_dataset(ds_dir, split, img_size, batch_size, num_workers, max_samples=None, 
                                shuffle=False, pipeline=None, is_distributed=False, world_size=1, seed=42):
    """构建数据加载器，支持DDP"""
    ds = BasenameSegDataset(ds_dir, split=split, img_size=tuple(img_size), max_samples=max_samples, pipeline=pipeline)
    
    sampler = None
    if is_distributed and split == 'train':
        sampler = DistributedSampler(ds, num_replicas=world_size, shuffle=shuffle)
        shuffle = False
    
    loader = DataLoader(ds, batch_size=batch_size, shuffle=shuffle, sampler=sampler,
                        num_workers=num_workers, pin_memory=True, drop_last=(split=='train'),
                        worker_init_fn=seed_worker, generator=create_generator(seed))
    return ds, loader

my_custom_train_transforms = [
    A_HFlip(p=0.5),              # 水平翻转，概率0.5
    A_VFlip(p=0.5),
    A_Resize(512,512),         # 调整大小
    A_Normalize(mean=(0.0,0.0,0.0),std=(1.0,1.0,1.0)),               # 归一化
    A_ToTensorV2()              # 转为张量
]
my_custom_pipeline = build_pipeline_from_list(my_custom_train_transforms)

def main():
    args = parse_args()
    
    # 设置DDP
    rank, world_size, local_rank, is_distributed = setup_ddp()
    if is_distributed:
        device = torch.device(f'cuda:{local_rank}')
    else:
        device = torch.device(f'cuda:{args.device}') if torch.cuda.is_available() else torch.device('cpu')
    
    # 只在主进程打印信息
    is_main_process = rank == 0
    
    if is_main_process:
        print(f"DDP Setup: rank={rank}, world_size={world_size}, local_rank={local_rank}")
        print(f"Device: {device}")
        if is_distributed:
            print(f"Multi-GPU DDP training with {world_size} GPUs")
        else:
            print("Single GPU training" if torch.cuda.is_available() else "Single CPU training")
    
    set_seed(args.seed, deterministic=False)
    cfg = load_config(args.config)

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
    if is_distributed:
        lr = lr * world_size
    out_root = args.out_root if args.out_root is not None else cfg.get('out_dir', 'checkpoints')

    for ds_name in datasets_to_run:
        ds_dir = os.path.join(data_root, ds_name)
        if not os.path.isdir(ds_dir):
            if is_main_process:
                print(f"[WARN] dataset folder missing: {ds_dir}  (skipping)")
            continue

        if is_main_process:
            print(f"\n=== TRAINING dataset: {ds_name} ===")
        
        # build datasets + loaders
        try:
            train_ds, train_loader = build_dataloader_for_dataset(
                ds_dir, 'train', img_size, batch_size, num_workers, 
                max_samples=args.max_samples, shuffle=True, pipeline=my_custom_pipeline,
                is_distributed=is_distributed, world_size=world_size, seed=args.seed
            )
            val_ds, val_loader = build_dataloader_for_dataset(
                ds_dir, 'val', img_size, batch_size, num_workers,
                max_samples=None, shuffle=False,
                is_distributed=False, world_size=world_size, seed=args.seed
            )
            test_ds, test_loader = build_dataloader_for_dataset(
                ds_dir, 'test', img_size, batch_size, num_workers,
                max_samples=None, shuffle=False,
                is_distributed=False, world_size=world_size, seed=args.seed
            )
        except FileNotFoundError as e:
            if is_main_process:
                print(f"[ERROR] failed to create dataset for {ds_name}: {e}. Skipping.")
            continue

        if is_main_process:
            print(f"Loaded {ds_name}: train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

        # model (fresh)
        model_cfg = cfg.get('model', {})
        model = UNet(in_channels=model_cfg.get('in_channels', 3),
                     num_classes=model_cfg.get('num_classes', 1),
                     base_c=model_cfg.get('base_c', 64),
                     bilinear=model_cfg.get('bilinear', True),
                     norm=model_cfg.get('norm', 'in'))
        model = model.to(device)
        
        if is_distributed and model_cfg.get('norm', 'in') == 'bn':
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        
        # DDP包装模型
        if is_distributed:
            model = DDP(model, device_ids=[local_rank], output_device=local_rank)
            if is_main_process:
                print(f"Model wrapped with DDP on device {local_rank}")
        
        if is_main_process:
            model_for_params = model.module if is_distributed else model
            print("Model params:", model_for_params.num_params())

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
            print("AMP enabled with GradScaler")

        # out dirs per dataset (只在主进程创建)
        if is_main_process:
            ds_out = os.path.join(out_root, ds_name)
            os.makedirs(ds_out, exist_ok=True)
        
        # 同步所有进程
        if is_distributed:
            dist.barrier()

        # optionally resume (只在主进程处理)
        if args.resume and is_main_process:
            resume_path = args.resume.format(dataset=ds_name) if '{dataset}' in args.resume else args.resume
            if os.path.isfile(resume_path):
                print("Resuming from:", resume_path)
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
                    print("Loaded state dict (resume).")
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
                print(f"\n[{ds_name}] Epoch {epoch}/{epochs}")
            
            train_res = train_one_epoch(model, device, train_loader, optimizer, loss_fn, 
                                      scaler=scaler, log_every=train_cfg.get('log_every',50))
            
            if is_main_process:
                print(f"[{ds_name}] Train: loss={train_res['loss']:.4f} dice={train_res['dice']:.4f} time={train_res['time']:.1f}s")

            # 验证只在主进程执行
            if is_main_process:
                val_res = validate_one_epoch(model, device, val_loader, loss_fn, n_save=0,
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
                    best_path = os.path.join(ds_out, 'best.pth')
                    torch.save(state, best_path)
                    print(f"[{ds_name}] New best dice={best_metric:.4f}. Saved {best_path}")
                
                # 保存最新模型
                last_path = os.path.join(ds_out, 'last.pth')
                torch.save(state, last_path)
                print(f"[{ds_name}] Saved latest model to {last_path}")
            
            # 同步所有进程
            if is_distributed:
                dist.barrier()

        # end dataset training
        if is_main_process:
            # strictly use best checkpoint for test evaluation
            best_path = os.path.join(ds_out, 'best.pth')
            ckpt = torch.load(best_path, map_location=device)
            st = None
            for cand in ('model_state','state_dict','model_state_dict','model','state'):
                if cand in ckpt:
                    st = ckpt[cand]; break
            if st is None and isinstance(ckpt, dict):
                st = ckpt
            newst = {}
            for k, v in st.items():
                newst[k[len('module.'):]] = v if isinstance(k, str) and k.startswith('module.') else v
            target_model = model.module if is_distributed else model
            target_model.load_state_dict(newst, strict=False)
            print(f"[{ds_name}] Using best checkpoint for test: {best_path}")

            test_res = validate_one_epoch(target_model, device, test_loader, loss_fn, n_save=0,
                                          out_dir=os.path.join(ds_out, 'test'), compute_slow_metrics=False, max_visualize=16)
            print(f"[{ds_name}] Test : loss={test_res['loss']:.4f} dice={test_res['dice']:.4f} time={test_res['time']:.1f}s")
            print(f"\nFinished training dataset: {ds_name}. Best dice = {best_metric:.4f}")

    # 清理DDP
    cleanup_ddp()

if __name__ == '__main__':
    main()
