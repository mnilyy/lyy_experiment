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
from trainers.engine import validate_one_epoch, dice_score
from datasets.transforms import build_pipeline_from_list, A_Resize, A_HFlip, A_Normalize, A_ToTensorV2, A_VFlip, default_train_pipeline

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
    p.add_argument('--config', default='config/experiment.yaml', help='path to config yaml')
    p.add_argument('--dataset', action='append', help='dataset name to train; if omitted trains all datasets from config')
    p.add_argument('--out_root', default=None, help='root folder to save checkpoints (overrides config.train.out_dir if provided)')
    p.add_argument('--resume', default=None, help='optional checkpoint path to resume (applied per-dataset if provided path contains {dataset})')
    p.add_argument('--max_samples', type=int, default=None, help='limit number of samples in dataset (for fast debugging)')
    p.add_argument('--num_workers', type=int, default=None, help='override num_workers from config')
    p.add_argument('--device', type=int, default=0, help='CUDA device index to use when not using DDP')
    p.add_argument('--seed', type=int, default=42, help='random seed for reproducible runs')
    p.add_argument('--gpus', default=None, help='Comma-separated GPU ids for DDP, length must equal world_size')
    p.add_argument('--sup_ratio', type=int, default=None, help='labeled ratio to select lists, e.g., 5/10/20')
    return p.parse_args()

def load_config(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def build_dataloader_for_dataset(ds_dir, split, img_size, batch_size, num_workers, max_samples=None,
                                shuffle=False, drop_last=None, pipeline=None, is_distributed=False, world_size=1, seed=42,
                                mean=None, std=None):
    ds = BasenameSegDataset(ds_dir, split=split, img_size=tuple(img_size) if img_size else None,
                            max_samples=max_samples, pipeline=pipeline, mean=mean, std=std)
    sampler = None
    dl_drop = drop_last if drop_last is not None else (split == 'train')
    if is_distributed and split == 'train':
        sampler = DistributedSampler(ds, num_replicas=world_size, shuffle=shuffle, drop_last=False)
        shuffle = False
    loader = DataLoader(ds, batch_size=batch_size, shuffle=shuffle, sampler=sampler,
                        num_workers=num_workers, pin_memory=True, drop_last=dl_drop,
                        worker_init_fn=seed_worker, generator=create_generator(seed))
    return ds, loader



def main():
    args = parse_args()
    
    rank, world_size, local_rank, is_distributed = setup_ddp()
    if is_distributed:
        gpu_arg = args.gpus
        if gpu_arg is not None:
            gpu_ids = [int(x) for x in str(gpu_arg).split(',') if x.strip() != '']
            if len(gpu_ids) != world_size:
                raise ValueError('--gpus 长度必须等于 world_size')
        else:
            gpu_ids = list(range(world_size))
        selected_gpu = int(gpu_ids[local_rank])
        torch.cuda.set_device(selected_gpu)
        device = torch.device(f'cuda:{selected_gpu}')
    else:
        device = torch.device(f'cuda:{args.device}') if torch.cuda.is_available() else torch.device('cpu')
    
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
                writer.writerow(['dataset','seed','iter','train_dice_200','val_dice'])

    methods_cfg = cfg.get('methods', {}) or {}
    methods_active = methods_cfg.get('active', []) or []
    if 'cps' not in methods_active:
        raise RuntimeError('methods.active 未包含 cps，无法运行 train_cps')
    cps_cfg = methods_cfg.get('cps', {}) or {}
    if is_main_process:
        print("CPS Configuration:")
        loss_cps = (cps_cfg.get('loss', {}) or {}).get('cps', {}) or {}
        pseudo = loss_cps.get('pseudo_label', {}) or {}
        print(f"  - cps.weight: {loss_cps.get('weight', 1.0)}")
        print(f"  - pseudo_label.threshold: {pseudo.get('threshold', 0.0)}")

    data_root = cfg['data']['root']
    cfg_datasets = cfg['data'].get('datasets', [])
    datasets_to_run = args.dataset if args.dataset else cfg_datasets
    if not datasets_to_run:
        raise RuntimeError("No datasets specified (either provide --dataset or set data.datasets in config).")

    img_size = tuple(cfg['data'].get('img_size')) if cfg['data'].get('img_size') else None
    data_mean = cfg['data'].get('mean', [0.0, 0.0, 0.0])
    data_std = cfg['data'].get('std', [1.0, 1.0, 1.0])
    train_cfg = cfg.get('train', {})
    batch_size = train_cfg.get('batch_size', 4)
    num_workers_cfg = train_cfg.get('num_workers', 4)
    num_workers = args.num_workers if args.num_workers is not None else num_workers_cfg
    epochs = train_cfg.get('epochs', 10)
    lr = train_cfg.get('lr', 1e-4)
    if is_distributed: lr = lr * world_size
    out_root = args.out_root if args.out_root is not None else (methods_cfg.get('cps', {}).get('output', {}).get('out_dir', 'checkpoints_cps'))
    dloader_cfg = cfg.get('dataloader', {}) or {}
    ddp_cfg = dloader_cfg.get('ddp_sampler', {}) or {}
    shuffle_on_train = bool(ddp_cfg.get('shuffle_on_train', True))
    drop_last_train = bool(ddp_cfg.get('drop_last', False))
    set_epoch_each_epoch = bool(ddp_cfg.get('set_epoch_each_epoch', True))
    two_stream_cfg = dloader_cfg.get('two_stream', {}) or {}
    labeled_bs = int(two_stream_cfg.get('labeled_bs', batch_size // 2))
    if labeled_bs <= 0 or labeled_bs > batch_size:
        raise ValueError(f"Invalid labeled_bs={labeled_bs}, must be in (0, batch_size={batch_size}]")
    unlabeled_bs = batch_size - labeled_bs
    if unlabeled_bs <= 0:
        raise ValueError(f"Invalid unlabeled_bs={unlabeled_bs}, batch_size must be greater than labeled_bs={labeled_bs}")
    two_lists = cfg['data']['splits']['two_stream_lists']
    available = two_lists.get('available_ratios', None)
    active_ratio = two_lists.get('active_ratio', None)
    ratio = args.sup_ratio if args.sup_ratio is not None else active_ratio
    if ratio is None:
        raise RuntimeError('No sup_ratio provided and active_ratio missing in config')
    if available is not None and int(ratio) not in [int(x) for x in available]:
        raise ValueError(f"sup_ratio {ratio} not in available {available}")
    labeled_key = two_lists['labeled_list_pattern'].format(ratio=int(ratio))
    unlabeled_key = two_lists['unlabeled_list_pattern'].format(ratio=int(ratio))
    val_key = two_lists.get('val_list_key', 'val')
    test_key = two_lists.get('test_list_key', 'test')

    for ds_name in datasets_to_run:
        ds_dir = os.path.join(data_root, ds_name)
        if not os.path.isdir(ds_dir):
            if is_main_process:
                print(f"[WARN] dataset folder missing: {ds_dir}  (skipping)")
            continue

        if is_main_process:
            print(f"\n=== CPS TRAINING dataset: {ds_name} ===")
        
        # build two-stream datasets + loaders
        train_pipeline = default_train_pipeline(img_size, mean=data_mean, std=data_std)
        try:
            labeled_ds, labeled_loader = build_dataloader_for_dataset(
                ds_dir, labeled_key, img_size, labeled_bs, num_workers,
                max_samples=args.max_samples, shuffle=shuffle_on_train, drop_last=drop_last_train,
                pipeline=train_pipeline, is_distributed=is_distributed, world_size=world_size, seed=args.seed,
                mean=data_mean, std=data_std
            )
            unlabeled_ds, unlabeled_loader = build_dataloader_for_dataset(
                ds_dir, unlabeled_key, img_size, unlabeled_bs, num_workers,
                max_samples=args.max_samples, shuffle=shuffle_on_train, drop_last=drop_last_train,
                pipeline=train_pipeline, is_distributed=is_distributed, world_size=world_size, seed=args.seed,
                mean=data_mean, std=data_std
            )
            val_ds, val_loader = build_dataloader_for_dataset(
                ds_dir, val_key, img_size, batch_size, num_workers,
                max_samples=None, shuffle=False, drop_last=False,
                pipeline=None, is_distributed=False, world_size=world_size, seed=args.seed,
                mean=data_mean, std=data_std
            )
            test_ds, test_loader = build_dataloader_for_dataset(
                ds_dir, test_key, img_size, batch_size, num_workers,
                max_samples=None, shuffle=False, drop_last=False,
                pipeline=None, is_distributed=False, world_size=world_size, seed=args.seed,
                mean=data_mean, std=data_std
            )
        except FileNotFoundError as e:
            if is_main_process:
                print(f"[ERROR] failed to create dataset for {ds_name}: {e}. Skipping.")
            continue

        if is_main_process:
            print(f"Loaded {ds_name}: train_labeled={len(labeled_ds)}  train_unlabeled={len(unlabeled_ds)}  val={len(val_ds)}  test={len(test_ds)}")

        # DualUNet model for CPS
        model_cfg = cfg.get('model', {})
        model = DualUNet(in_channels=model_cfg.get('in_channels', 3),
                        num_classes=model_cfg.get('num_classes', 1),
                        base_c=model_cfg.get('base_c', 64),
                        bilinear=model_cfg.get('bilinear', True),
                        norm=model_cfg.get('norm', 'in'))
        model = model.to(device)
        
        if is_distributed and model_cfg.get('norm', 'in') == 'bn':
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        if is_distributed:
            model = DDP(model, device_ids=[selected_gpu], output_device=selected_gpu)
            if is_main_process:
                print(f"DualUNet wrapped with DDP on device {selected_gpu}")
        if is_main_process:
            model_for_params = model.module if is_distributed else model
            print("DualUNet params:", model_for_params.num_params())

        sup_loss_cfg = methods_cfg.get('cps', {}).get('loss', {}).get('supervised', {})
        loss_fn = get_loss(sup_loss_cfg)
        opt_cfg = cfg.get('optimizer', {}) or {}
        wd = float(opt_cfg.get('weight_decay', 0.0))
        momentum = float(opt_cfg.get('momentum', 0.0))
        param_groups = [{'params': [p for p in model.parameters() if p.requires_grad], 'weight_decay': wd}]
        optimizer = torch.optim.SGD(param_groups, lr=lr, momentum=momentum)
        scheduler = None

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
        
        iters_per_epoch = len(unlabeled_loader)
        max_iters = int(train_cfg.get('max_iters', 0))
        validate_cfg = train_cfg.get('validate', {}) or {}
        val_every = int(validate_cfg.get('every', 0))
        log_every = int(train_cfg.get('log_every', 50))
        cur_epoch = 1
        # set epoch for both loaders at start
        if set_epoch_each_epoch and is_distributed:
            if hasattr(labeled_loader.sampler, 'set_epoch'):
                labeled_loader.sampler.set_epoch(cur_epoch)
            if hasattr(unlabeled_loader.sampler, 'set_epoch'):
                unlabeled_loader.sampler.set_epoch(cur_epoch)
        l_iter = iter(labeled_loader)
        u_iter = iter(unlabeled_loader)
        scheduler_cfg = train_cfg.get('scheduler', {}) or {}
        use_warmup_poly = (scheduler_cfg.get('type', '') == 'warmup_poly')
        warmup_iters = int(scheduler_cfg.get('warmup_iters', 0))
        lr_power = float(scheduler_cfg.get('lr_power', 0.9))
        base_lr = lr
        loss_cps = (cps_cfg.get('loss', {}) or {}).get('cps', {}) or {}
        cps_lambda = loss_cps.get('weight', 1.0)
        pseudo_th = loss_cps.get('pseudo_label', {}).get('threshold', 0.0)
        cps_loss_fn = torch.nn.BCEWithLogitsLoss()
        running_loss = 0.0
        running_dice = 0.0
        n_since_log = 0
        train_dice_since_val_sum = 0.0
        train_dice_since_val_count = 0
        for it in range(1, max_iters + 1):
            # unlabeled drives iteration; on exhaustion restart both with new epoch
            try:
                u_batch = next(u_iter)
            except StopIteration:
                cur_epoch += 1
                if set_epoch_each_epoch and is_distributed:
                    if hasattr(labeled_loader.sampler, 'set_epoch'):
                        labeled_loader.sampler.set_epoch(cur_epoch)
                    if hasattr(unlabeled_loader.sampler, 'set_epoch'):
                        unlabeled_loader.sampler.set_epoch(cur_epoch)
                l_iter = iter(labeled_loader)
                u_iter = iter(unlabeled_loader)
                u_batch = next(u_iter)
            # labeled cycles independently
            try:
                l_batch = next(l_iter)
            except StopIteration:
                l_iter = iter(labeled_loader)
                l_batch = next(l_iter)
            imgs_l, masks_l, _ = l_batch
            imgs_u, _, _ = u_batch
            imgs_l = imgs_l.to(device, non_blocking=True)
            masks_l = masks_l.to(device, non_blocking=True)
            imgs_u = imgs_u.to(device, non_blocking=True)
            labeled_size = imgs_l.shape[0]
            imgs = torch.cat([imgs_l, imgs_u], dim=0)
            target_lab = masks_l.unsqueeze(1).float()
            if use_warmup_poly:
                if warmup_iters > 0 and it <= warmup_iters:
                    cur_lr = base_lr * (it / warmup_iters)
                else:
                    T = max(1, max_iters - max(0, warmup_iters))
                    t = it - max(0, warmup_iters)
                    if t < 0: t = 0
                    if t > T: t = T
                    cur_lr = base_lr * pow(1.0 - (t / T), lr_power)
                for g in optimizer.param_groups:
                    g['lr'] = cur_lr
            optimizer.zero_grad()
            if scaler is not None:
                with torch.amp.autocast('cuda'):
                    logits1_all, logits2_all = model(imgs, branch='both')
                    if labeled_size > 0:
                        sup_loss1 = loss_fn(logits1_all[:labeled_size], target_lab)
                        sup_loss2 = loss_fn(logits2_all[:labeled_size], target_lab)
                        sup_loss = sup_loss1 + sup_loss2
                    else:
                        sup_loss = torch.tensor(0.0, device=device)
                    with torch.no_grad():
                        pseudo1 = (logits1_all.detach() >= pseudo_th).float()
                        pseudo2 = (logits2_all.detach() >= pseudo_th).float()
                    cps_loss1 = cps_loss_fn(logits1_all, pseudo2)
                    cps_loss2 = cps_loss_fn(logits2_all, pseudo1)
                    cps_loss = cps_loss1 + cps_loss2
                    total_loss = sup_loss + cps_lambda * cps_loss
                scaler.scale(total_loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits1_all, logits2_all = model(imgs, branch='both')
                if labeled_size > 0:
                    sup_loss1 = loss_fn(logits1_all[:labeled_size], target_lab)
                    sup_loss2 = loss_fn(logits2_all[:labeled_size], target_lab)
                    sup_loss = sup_loss1 + sup_loss2
                else:
                    sup_loss = torch.tensor(0.0, device=device)
                with torch.no_grad():
                    pseudo1 = (logits1_all.detach() >= pseudo_th).float()
                    pseudo2 = (logits2_all.detach() >= pseudo_th).float()
                cps_loss1 = cps_loss_fn(logits1_all, pseudo2)
                cps_loss2 = cps_loss_fn(logits2_all, pseudo1)
                cps_loss = cps_loss1 + cps_loss2
                total_loss = sup_loss + cps_lambda * cps_loss
                total_loss.backward()
                optimizer.step()
            with torch.no_grad():
                if labeled_size > 0:
                    probs = torch.sigmoid(logits1_all[:labeled_size])
                    preds = (probs > 0.5).long()
                    batch_dice = dice_score(preds, masks_l)
                else:
                    batch_dice = 0.0
            running_loss += total_loss.item()
            running_dice += batch_dice
            n_since_log += 1
            train_dice_since_val_sum += batch_dice
            train_dice_since_val_count += 1
            if is_main_process and (log_every > 0) and (it % log_every == 0 or it == max_iters):
                avg_loss = running_loss / max(1, n_since_log)
                avg_dice = running_dice / max(1, n_since_log)
                print(f"[{ds_name}] iter {it}/{max_iters} lr={optimizer.param_groups[0]['lr']:.6f} loss={avg_loss:.4f} dice={avg_dice:.4f}")
                running_loss = 0.0
                running_dice = 0.0
                n_since_log = 0
            if (val_every > 0) and (it % val_every == 0 or it == max_iters):
                if is_main_process:
                    class ValidationWrapper(torch.nn.Module):
                        def __init__(self, dual_model):
                            super().__init__()
                            self.dual_model = dual_model
                        def forward(self, x):
                            return self.dual_model(x, branch='branch1')
                    val_model = ValidationWrapper(model.module if hasattr(model, 'module') else model)
                    val_res = validate_one_epoch(val_model, device, val_loader, loss_fn, n_save=0, out_dir=os.path.join(ds_out, 'val'), compute_slow_metrics=False, max_visualize=16)
                    train_dice_200 = train_dice_since_val_sum / max(1, train_dice_since_val_count)
                    with open(global_log_path, 'a', newline='', encoding='utf-8') as f:
                        w = csv.writer(f)
                        w.writerow([ds_name, args.seed, it, train_dice_200, val_res.get('dice', -1.0)])
                    train_dice_since_val_sum = 0.0
                    train_dice_since_val_count = 0
                    model_state = model.module.state_dict() if is_distributed else model.state_dict()
                    state = {'iter': it, 'epoch': cur_epoch, 'model_state': model_state, 'optim_state': optimizer.state_dict()}
                    if val_res.get('dice', -1.0) > best_metric:
                        best_metric = val_res['dice']
                        best_train_dice = train_dice_200
                        torch.save(state, os.path.join(ds_out, 'best_cps.pth'))
                        print(f"[{ds_name}] New best CPS dice={best_metric:.4f} at iter={it}")
                    torch.save(state, os.path.join(ds_out, 'last_cps.pth'))
                if is_distributed:
                    dist.barrier()

        # end dataset training
        if is_main_process:
            print(f"\nFinished CPS training dataset: {ds_name}. Best dice = {best_metric:.4f}")
            # 追加每个数据集的最佳验证记录到CSV（最后一行摘要）
            with open(global_log_path, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([ds_name, args.seed, 'best', best_train_dice if best_train_dice is not None else '', best_metric])

            best_path = os.path.join(ds_out, 'best_cps.pth')
            if os.path.isfile(best_path):
                ckpt = torch.load(best_path, map_location=device)
                st = None
                for k in ('model_state','state_dict','model_state_dict','model','state'):
                    if k in ckpt:
                        st = ckpt[k]
                        break
                if st is None and isinstance(ckpt, dict):
                    st = ckpt
                newst = {}
                for k,v in st.items():
                    newst[k[len('module.'):]] = v if isinstance(k, str) and k.startswith('module.') else v
                tgt = model.module if is_distributed else model
                tgt.load_state_dict(newst, strict=False)
                class ValidationWrapper(torch.nn.Module):
                    def __init__(self, dual_model):
                        super().__init__()
                        self.dual_model = dual_model
                    def forward(self, x):
                        return self.dual_model(x, branch='branch1')
                test_model = ValidationWrapper(tgt)
                tres = validate_one_epoch(test_model, device, test_loader, loss_fn, n_save=0, out_dir=os.path.join(ds_out, 'test'), compute_slow_metrics=False, max_visualize=16)
                print(f"[{ds_name}] Test: loss={tres['loss']:.4f} dice={tres['dice']:.4f}")
                with open(global_log_path, 'a', newline='', encoding='utf-8') as f:
                    w = csv.writer(f)
                    w.writerow([ds_name, args.seed, 'test', '', tres.get('dice', -1.0)])

    # 清理DDP
    cleanup_ddp()

if __name__ == '__main__':
    main()
