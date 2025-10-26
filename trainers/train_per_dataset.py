#!/usr/bin/env python3
"""
Train separate models per dataset listed in config (or given on CLI).

Usage examples:
  # train all datasets from config/default.yaml
  python -m trainers.train_per_dataset --config config/default.yaml

  # train only one dataset (e.g. ISIC2018)
  python -m trainers.train_per_dataset --config config/default.yaml --dataset ISIC2018

  # resume training for a dataset from a checkpoint
  python -m trainers.train_per_dataset --config config/default.yaml --dataset ISIC2018 --resume checkpoints/ISIC2018/best.pth
"""
import os
import argparse
import yaml
import time
import torch
import glob
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader

from datasets.dataset import BasenameSegDataset
from models.unet import UNet
from losses.losses import get_loss
from trainers.engine import train_one_epoch, validate_one_epoch
from datasets.transforms import build_pipeline_from_list, A_Resize, A_HFlip, A_Normalize, A_ToTensorV2, A_VFlip

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='config/default.yaml', help='path to config yaml')
    p.add_argument('--dataset', action='append', help='dataset name to train; if omitted trains all datasets from config')
    p.add_argument('--out_root', default=None, help='root folder to save checkpoints (overrides config.train.out_dir if provided)')
    p.add_argument('--device', default=None, help="device (e.g. 'cuda' or 'cpu'). If omitted, uses CUDA if available.")
    p.add_argument('--gpu_ids', type=str, default=None, help='comma-separated GPU IDs to use (e.g., "0,1,2"). If omitted, uses all available GPUs or single GPU.')
    p.add_argument('--resume', default=None, help='optional checkpoint path to resume (applied per-dataset if provided path contains {dataset})')
    p.add_argument('--max_samples', type=int, default=None, help='limit number of samples in dataset (for fast debugging)')
    p.add_argument('--num_workers', type=int, default=None, help='override num_workers from config')
    return p.parse_args()

def load_config(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def build_dataloader_for_dataset(ds_dir, split, img_size, batch_size, num_workers, max_samples=None, shuffle=False, pipeline=None):
    ds = BasenameSegDataset(ds_dir, split=split, img_size=tuple(img_size), max_samples=max_samples, pipeline=pipeline)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                        num_workers=num_workers, pin_memory=True,
                        drop_last=(split=='train'))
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
    cfg = load_config(args.config)

    data_root = cfg['data']['root']
    cfg_datasets = cfg['data'].get('datasets', [])
    datasets_to_run = args.dataset if args.dataset else cfg_datasets
    if not datasets_to_run:
        raise RuntimeError("No datasets specified (either provide --dataset or set data.datasets in config).")

    # 处理GPU设备配置
    if args.device:
        # 如果明确指定了device，使用指定的设备
        device = torch.device(args.device)
        gpu_ids = None
        use_multi_gpu = False
    elif args.gpu_ids:
        # 如果指定了gpu_ids，解析并设置多GPU
        gpu_ids = [int(x.strip()) for x in args.gpu_ids.split(',')]
        device = torch.device(f'cuda:{gpu_ids[0]}')  # 主设备是第一个GPU
        use_multi_gpu = len(gpu_ids) > 1
        print(f"Using GPUs: {gpu_ids}")
    else:
        # 默认行为：使用CUDA如果可用
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        gpu_ids = None
        use_multi_gpu = False
    
    print("Device:", device)
    if use_multi_gpu:
        print(f"Multi-GPU training enabled with {len(gpu_ids)} GPUs: {gpu_ids}")

    img_size = tuple(cfg['data'].get('img_size')) if cfg['data'].get('img_size') else None
    train_cfg = cfg.get('train', {})
    batch_size = train_cfg.get('batch_size', 4)
    num_workers_cfg = train_cfg.get('num_workers', 4)
    num_workers = args.num_workers if args.num_workers is not None else num_workers_cfg
    epochs = train_cfg.get('epochs', 10)
    lr = train_cfg.get('lr', 1e-4)
    out_root = args.out_root if args.out_root is not None else cfg.get('out_dir', 'checkpoints')

    for ds_name in datasets_to_run:
        ds_dir = os.path.join(data_root, ds_name)
        if not os.path.isdir(ds_dir):
            print(f"[WARN] dataset folder missing: {ds_dir}  (skipping)")
            continue

        print(f"\n=== TRAINING dataset: {ds_name} ===")
        # build datasets + loaders
        try:
            train_ds, train_loader = build_dataloader_for_dataset(ds_dir, 'train', img_size, batch_size, num_workers, max_samples=args.max_samples, shuffle=True, pipeline=my_custom_pipeline)
            val_ds, val_loader = build_dataloader_for_dataset(ds_dir, 'test', img_size, batch_size, num_workers, max_samples=None, shuffle=False)
        except FileNotFoundError as e:
            print(f"[ERROR] failed to create dataset for {ds_name}: {e}. Skipping.")
            continue

        print(f"Loaded {ds_name}: train={len(train_ds)}  val={len(val_ds)}")

        # model (fresh)
        model_cfg = cfg.get('model', {})
        model = UNet(in_channels=model_cfg.get('in_channels', 3),
                     num_classes=model_cfg.get('num_classes', 1),
                     base_c=model_cfg.get('base_c', 64),
                     bilinear=model_cfg.get('bilinear', True),
                     norm=model_cfg.get('norm', 'in'))
        model = model.to(device)
        
        # 如果使用多GPU，用DataParallel包装模型
        if use_multi_gpu and gpu_ids:
            model = torch.nn.DataParallel(model, device_ids=gpu_ids)
            print(f"Model wrapped with DataParallel using GPUs: {gpu_ids}")
        
        print("Model params:", model.module.num_params() if use_multi_gpu else model.num_params())

        # loss, optimizer, scheduler
        loss_cfg = cfg.get('loss', None)
        loss_fn = get_loss(loss_cfg)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = None
        if train_cfg.get('scheduler', None):
            sch = train_cfg['scheduler']
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=sch.get('step_size',10), gamma=sch.get('gamma',0.1))

        scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' and train_cfg.get('use_amp', False) else None

        # out dirs per dataset
        ds_out = os.path.join(out_root, ds_name)
        os.makedirs(ds_out, exist_ok=True)

        # optionally resume
        if args.resume:
            # allow placeholders: {dataset} in resume path -> format with current ds_name
            resume_path = args.resume.format(dataset=ds_name) if '{dataset' in args.resume else args.resume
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
                    # strip module. prefix for compatibility with DataParallel
                    newst = {}
                    for k,v in st.items():
                        newst[k[len('module.'):]] = v if k.startswith('module.') else v
                    
                    # 加载到正确的模型（考虑DataParallel包装）
                    target_model = model.module if use_multi_gpu else model
                    target_model.load_state_dict(newst, strict=False)
                    print("Loaded state dict (resume).")
                else:
                    print("[WARN] resume file had no model state dict; skipping load.")
            else:
                print(f"[WARN] resume path not found: {resume_path} (continuing from scratch)")

        best_metric = -1.0
        start_epoch = 1
        
        # 清理旧的epoch模型文件，只保留best.pth和last.pth
        def cleanup_old_checkpoints(output_dir):
            """清理旧的epoch_xxx.pth文件，节省硬盘空间"""
            epoch_files = glob.glob(os.path.join(output_dir, 'epoch_*.pth'))
            if epoch_files:
                print(f"[{ds_name}] Cleaning up {len(epoch_files)} old epoch checkpoint files...")
                for f in epoch_files:
                    try:
                        os.remove(f)
                        print(f"[{ds_name}] Removed {f}")
                    except Exception as e:
                        print(f"[{ds_name}] Failed to remove {f}: {e}")
        
        # 在训练开始前清理旧文件
        cleanup_old_checkpoints(ds_out)
        for epoch in range(start_epoch, epochs+1):
            print(f"\n[{ds_name}] Epoch {epoch}/{epochs}")
            train_res = train_one_epoch(model, device, train_loader, optimizer, loss_fn, scaler=scaler, log_every=train_cfg.get('log_every',50))
            print(f"[{ds_name}] Train: loss={train_res['loss']:.4f} dice={train_res['dice']:.4f} time={train_res['time']:.1f}s")

            val_res = validate_one_epoch(model, device, val_loader, loss_fn, n_save=0,
                                         out_dir=os.path.join(ds_out, 'val'), compute_slow_metrics=False, max_visualize=16)
            print(f"[{ds_name}] Val  : loss={val_res['loss']:.4f} dice={val_res['dice']:.4f} time={val_res['time']:.1f}s")

            if scheduler is not None:
                scheduler.step()

            # 保存模型状态时需要考虑DataParallel包装
            model_state = model.module.state_dict() if use_multi_gpu else model.state_dict()
            state = {'epoch': epoch, 'model_state': model_state, 'optim_state': optimizer.state_dict()}
            
            # 只保存最佳模型，不保存每轮的checkpoint
            if val_res.get('dice', -1.0) > best_metric:
                best_metric = val_res['dice']
                best_path = os.path.join(ds_out, 'best.pth')
                torch.save(state, best_path)
                print(f"[{ds_name}] New best dice={best_metric:.4f}. Saved {best_path}")
            
            # 可选：保存最后一轮的模型（覆盖之前的last.pth）
            last_path = os.path.join(ds_out, 'last.pth')
            torch.save(state, last_path)
            print(f"[{ds_name}] Saved latest model to {last_path}")

        # end dataset training
        print(f"\nFinished training dataset: {ds_name}. Best dice = {best_metric:.4f}")

if __name__ == '__main__':
    main()
