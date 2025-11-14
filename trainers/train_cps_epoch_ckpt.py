#!/usr/bin/env python3
"""
Train CPS (Cross Pseudo Supervision) for binary segmentation with DDP support.
This variant saves a checkpoint at the end of EVERY epoch, named with dataset and epoch.

Usage examples:
  python -m trainers.train_cps_epoch_ckpt --config config/amp_ddp_config.yaml --dataset ISIC2018
  torchrun --nproc_per_node=2 -m trainers.train_cps_epoch_ckpt --config config/amp_ddp_config.yaml --dataset ISIC2018
"""
import os
import argparse
import yaml
import time
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

from datasets.dataset import BasenameSegDataset
from models.dual_unet import DualUNet
from losses.losses import get_loss
from trainers.engine import train_one_epoch_cps_binary, validate_one_epoch
from datasets.transforms import build_pipeline_from_list, A_Resize, A_HFlip, A_Normalize, A_ToTensorV2, A_VFlip


def setup_ddp():
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
        dist.init_process_group(backend='nccl')
        torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank, True
    else:
        return 0, 1, 0, False


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='config/amp_ddp_config.yaml', help='path to config yaml')
    p.add_argument('--dataset', action='append', help='dataset name to train; if omitted trains all datasets from config')
    p.add_argument('--out_root', default=None, help='root folder to save checkpoints (overrides config.train.out_dir if provided)')
    p.add_argument('--resume', default=None, help='optional checkpoint path to resume (applied per-dataset if provided path contains {dataset})')
    p.add_argument('--max_samples', type=int, default=None, help='limit number of samples in dataset (for fast debugging)')
    p.add_argument('--num_workers', type=int, default=None, help='override num_workers from config')
    return p.parse_args()


def load_config(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def build_dataloader_for_dataset(ds_dir, split, img_size, batch_size, num_workers, max_samples=None,
                                shuffle=False, pipeline=None, is_distributed=False, world_size=1):
    ds = BasenameSegDataset(ds_dir, split=split, img_size=tuple(img_size), max_samples=max_samples, pipeline=pipeline)
    sampler = None
    if is_distributed and split == 'train':
        sampler = DistributedSampler(ds, num_replicas=world_size, shuffle=shuffle)
        shuffle = False
    loader = DataLoader(ds, batch_size=batch_size, shuffle=shuffle, sampler=sampler,
                        num_workers=num_workers, pin_memory=True, drop_last=(split=='train'))
    return ds, loader


cps_train_transforms = [
    A_HFlip(p=0.5),
    A_VFlip(p=0.5),
    A_Resize(512, 512),
    A_Normalize(mean=(0.0,0.0,0.0), std=(1.0,1.0,1.0)),
    A_ToTensorV2()
]
cps_pipeline = build_pipeline_from_list(cps_train_transforms)


def main():
    args = parse_args()
    rank, world_size, local_rank, is_distributed = setup_ddp()
    device = torch.device(f'cuda:{local_rank}')
    is_main_process = rank == 0

    cfg = load_config(args.config)

    cps_cfg = cfg.get('train', {}).get('cps', {})
    if not cps_cfg.get('enabled', False):
        raise RuntimeError("CPS is not enabled in config. Please set train.cps.enabled: true")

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

        try:
            train_ds, train_loader = build_dataloader_for_dataset(
                ds_dir, 'train', img_size, batch_size, num_workers,
                max_samples=args.max_samples, shuffle=True, pipeline=cps_pipeline,
                is_distributed=is_distributed, world_size=world_size
            )
            val_ds, val_loader = build_dataloader_for_dataset(
                ds_dir, 'test', img_size, batch_size, num_workers,
                max_samples=None, shuffle=False, is_distributed=False, world_size=world_size
            )
        except FileNotFoundError as e:
            if is_main_process:
                print(f"[ERROR] failed to create dataset for {ds_name}: {e}. Skipping.")
            continue

        model_cfg = cfg.get('model', {})
        model = DualUNet(in_channels=model_cfg.get('in_channels', 3),
                         num_classes=model_cfg.get('num_classes', 1),
                         base_c=model_cfg.get('base_c', 64),
                         bilinear=model_cfg.get('bilinear', True),
                         norm=model_cfg.get('norm', 'in'))
        model = model.to(device)

        if is_distributed:
            model = DDP(model, device_ids=[local_rank], output_device=local_rank)

        loss_cfg = cfg.get('loss', None)
        loss_fn = get_loss(loss_cfg)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = None
        if train_cfg.get('scheduler', None):
            sch = train_cfg['scheduler']
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=sch.get('step_size',10), gamma=sch.get('gamma',0.1))

        scaler = torch.amp.GradScaler('cuda') if train_cfg.get('use_amp', False) else None

        if is_main_process:
            ds_out = os.path.join(out_root, ds_name)
            os.makedirs(ds_out, exist_ok=True)

        if is_distributed:
            dist.barrier()

        # optional resume
        if args.resume and is_main_process:
            resume_path = args.resume.format(dataset=ds_name) if '{dataset' in args.resume else args.resume
            if os.path.isfile(resume_path):
                print("Resuming CPS training from:", resume_path)
                ckpt = torch.load(resume_path, map_location=device)
                st = None
                for cand in ('model_state','state_dict','model_state_dict','model','state'):
                    if cand in ckpt:
                        st = ckpt[cand]; break
                if st is None and isinstance(ckpt, dict):
                    st = ckpt
                if st is not None:
                    newst = {}
                    for k,v in st.items():
                        newst[k[len('module.'):]] = v if k.startswith('module.') else v
                    target_model = model.module if is_distributed else model
                    target_model.load_state_dict(newst, strict=False)
                    print("Loaded state dict (resume CPS).")
                else:
                    print("[WARN] resume file had no model state dict; skipping load.")
            else:
                print(f"[WARN] resume path not found: {resume_path} (continuing from scratch)")

        if is_distributed:
            dist.barrier()

        best_metric = -1.0
        start_epoch = 1

        for epoch in range(start_epoch, epochs+1):
            if is_distributed and hasattr(train_loader.sampler, 'set_epoch'):
                train_loader.sampler.set_epoch(epoch)

            if is_main_process:
                print(f"\n[{ds_name}] CPS Epoch {epoch}/{epochs}")

            train_res = train_one_epoch_cps_binary(
                model, device, train_loader, optimizer, loss_fn,
                cps_lambda=cps_cfg.get('lambda', 1.0),
                labeled_frac=cps_cfg.get('labeled_frac', 0.5),
                pseudo_logit_threshold=cps_cfg.get('pseudo_logit_threshold', 0.0),
                scaler=scaler,
                log_every=train_cfg.get('log_every', 50)
            )

            if is_main_process:
                print(f"[{ds_name}] CPS Train: loss={train_res['total_loss']:.4f} dice={train_res['dice']:.4f} time={train_res['time']:.1f}s")

            # validation on main process
            if is_main_process:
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
            else:
                val_res = {'dice': -1.0}

            if scheduler is not None:
                scheduler.step()

            # save checkpoints on every epoch (main process only)
            if is_main_process:
                model_state = model.module.state_dict() if is_distributed else model.state_dict()
                state = {
                    'epoch': epoch,
                    'model_state': model_state,
                    'optim_state': optimizer.state_dict(),
                }

                # per-epoch checkpoint file name with dataset and epoch
                epoch_path = os.path.join(ds_out, f'{ds_name}_epoch_{epoch:03d}.pth')
                torch.save(state, epoch_path)
                print(f"[{ds_name}] Saved epoch checkpoint: {epoch_path}")

                # maintain best and last as well
                if val_res.get('dice', -1.0) > best_metric:
                    best_metric = val_res['dice']
                    best_path = os.path.join(ds_out, 'best_cps.pth')
                    torch.save(state, best_path)
                    print(f"[{ds_name}] New best CPS dice={best_metric:.4f}. Saved {best_path}")

                last_path = os.path.join(ds_out, 'last_cps.pth')
                torch.save(state, last_path)
                print(f"[{ds_name}] Saved latest CPS model to {last_path}")

            if is_distributed:
                dist.barrier()

        if is_main_process:
            print(f"\nFinished CPS training dataset: {ds_name}. Best dice = {best_metric:.4f}")

    cleanup_ddp()


if __name__ == '__main__':
    main()