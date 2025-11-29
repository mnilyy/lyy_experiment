# trainers/train_uamt.py
import os
import argparse
import yaml
import time
import math
import glob
import csv
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from utils.seed import set_seed, seed_worker, create_generator
from datasets.dataset import BasenameSegDataset
from models.unet import UNet
from losses.losses import get_loss
from trainers.engine import validate_one_epoch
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
    p.add_argument('--config', default='config/default.yaml')
    p.add_argument('--dataset', action='append')
    p.add_argument('--out_root', default=None)
    p.add_argument('--resume', default=None)
    p.add_argument('--max_samples', type=int, default=None)
    p.add_argument('--num_workers', type=int, default=None)
    p.add_argument('--device', type=int, default=1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--eval_target', choices=['student','teacher'], default=None, help='validation/testing target model')
    return p.parse_args()

def load_config(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def build_dataloader_for_dataset(ds_dir, split, img_size, batch_size, num_workers, max_samples=None,
                                shuffle=False, pipeline=None, is_distributed=False, world_size=1, seed=42):
    ds = BasenameSegDataset(ds_dir, split=split, img_size=tuple(img_size), max_samples=max_samples, pipeline=pipeline)
    sampler = None
    if is_distributed and split == 'train':
        sampler = DistributedSampler(ds, num_replicas=world_size, shuffle=shuffle, seed=seed)
        shuffle = False
    loader = DataLoader(ds, batch_size=batch_size, shuffle=shuffle, sampler=sampler,
                        num_workers=num_workers, pin_memory=True, drop_last=(split=='train'),
                        worker_init_fn=seed_worker, generator=create_generator(seed))
    return ds, loader

uamt_train_transforms = [
    A_HFlip(p=0.5),
    A_VFlip(p=0.5),
    A_Resize(512, 512),
    A_Normalize(mean=(0.0,0.0,0.0), std=(1.0,1.0,1.0)),
    A_ToTensorV2()
]
uamt_pipeline = build_pipeline_from_list(uamt_train_transforms)

def sigmoid_rampup(current, rampup_length):
    if rampup_length <= 0:
        return 1.0
    current = max(0.0, min(float(current), float(rampup_length)))
    phase = 1.0 - current / rampup_length
    return float(math.exp(-5.0 * phase * phase))

def compute_batch_dice_binary(preds, masks):
    n = preds.shape[0]
    inter = (preds.float() * masks.float()).view(n, -1).sum(dim=1)
    cardinal = (preds.float() + masks.float()).view(n, -1).sum(dim=1)
    dice = (2.0 * inter + 1.0) / (cardinal + 1.0)
    return float(dice.mean().item())

def main():
    args = parse_args()
    rank, world_size, local_rank, is_distributed = setup_ddp()
    if is_distributed:
        device = torch.device(f'cuda:{local_rank}')
    else:
        device = torch.device(f'cuda:{args.device}') if torch.cuda.is_available() else torch.device('cpu')
        if torch.cuda.is_available():
            torch.cuda.set_device(args.device)
    is_main_process = rank == 0
    set_seed(args.seed, deterministic=False)
    cfg = load_config(args.config)

    if is_main_process:
        os.makedirs('logs', exist_ok=True)
        global_log_path = os.path.join('logs', 'uamt_training_log.csv')
        if not os.path.isfile(global_log_path):
            with open(global_log_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['dataset','epoch','train_dice','val_dice','seed'])

    training_method = cfg.get('training_method', None)
    uamt_cfg = cfg.get('method_configs', {}).get('uamt', {})
    if not uamt_cfg.get('enabled', False):
        raise RuntimeError("UA-MT not enabled. Set method_configs.uamt.enabled: true")
    eval_target = args.eval_target if args.eval_target is not None else uamt_cfg.get('eval_target', 'student')

    data_root = cfg['data']['root']
    cfg_datasets = cfg['data'].get('datasets', [])
    datasets_to_run = args.dataset if args.dataset else cfg_datasets
    if not datasets_to_run:
        raise RuntimeError("No datasets specified")

    img_size = tuple(cfg['data'].get('img_size')) if cfg['data'].get('img_size') else None
    train_cfg = cfg.get('train', {})
    batch_size = train_cfg.get('batch_size', 4)
    num_workers_cfg = train_cfg.get('num_workers', 4)
    num_workers = args.num_workers if args.num_workers is not None else num_workers_cfg
    epochs = train_cfg.get('epochs', 10)
    lr = train_cfg.get('lr', 1e-4)
    labeled_frac = train_cfg.get('labeled_frac', 0.1)
    out_root = args.out_root if args.out_root is not None else cfg.get('out_dir', 'checkpoints')

    cons_weight = float(uamt_cfg.get('consistency_weight', 0.1))
    ramp = uamt_cfg.get('rampup', {}) or {}
    ramp_type = ramp.get('type', 'sigmoid')
    ramp_len_cfg = ramp.get('length', 'auto')
    ramp_len = epochs if isinstance(ramp_len_cfg, str) else int(ramp_len_cfg)
    thr_base = float(ramp.get('uncertainty_threshold_base', 0.75))
    thr_scale = float(ramp.get('uncertainty_threshold_scale', 0.25))
    log_base = float(ramp.get('log_base', 2.0))
    apply_mask = bool(uamt_cfg.get('uncertainty', {}).get('apply_mask', True))

    for ds_name in datasets_to_run:
        ds_dir = os.path.join(data_root, ds_name)
        if not os.path.isdir(ds_dir):
            if is_main_process:
                print(f"[WARN] dataset missing: {ds_dir}")
            continue

        try:
            train_ds, train_loader = build_dataloader_for_dataset(
                ds_dir, 'train', img_size, batch_size, num_workers,
                max_samples=args.max_samples, shuffle=True, pipeline=uamt_pipeline,
                is_distributed=is_distributed, world_size=world_size, seed=args.seed
            )
            val_ds, val_loader = build_dataloader_for_dataset(
                ds_dir, 'test', img_size, batch_size, num_workers,
                max_samples=None, shuffle=False, pipeline=None,
                is_distributed=False, world_size=world_size, seed=args.seed
            )
        except FileNotFoundError as e:
            if is_main_process:
                print(f"[ERROR] dataloader failed for {ds_name}: {e}")
            continue

        model_cfg = cfg.get('model', {})
        student = UNet(in_channels=model_cfg.get('in_channels', 3),
                       num_classes=model_cfg.get('num_classes', 1),
                       base_c=model_cfg.get('base_c', 64),
                       bilinear=model_cfg.get('bilinear', True),
                       norm=model_cfg.get('norm', 'in')).to(device)
        teacher = UNet(in_channels=model_cfg.get('in_channels', 3),
                       num_classes=model_cfg.get('num_classes', 1),
                       base_c=model_cfg.get('base_c', 64),
                       bilinear=model_cfg.get('bilinear', True),
                       norm=model_cfg.get('norm', 'in')).to(device)
        teacher.load_state_dict(student.state_dict(), strict=False)
        for p in teacher.parameters():
            p.requires_grad = False

        if is_distributed:
            student = DDP(student, device_ids=[local_rank], output_device=local_rank)

        loss_fn = get_loss(cfg.get('loss', None))
        optimizer = torch.optim.Adam(student.parameters(), lr=lr)
        scheduler = None
        if train_cfg.get('scheduler', None):
            sch = train_cfg['scheduler']
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=sch.get('step_size',15), gamma=sch.get('gamma',0.1))
        scaler = torch.amp.GradScaler('cuda') if train_cfg.get('use_amp', False) else None

        if is_main_process:
            ds_out = os.path.join(out_root, ds_name)
            os.makedirs(ds_out, exist_ok=True)

        if is_distributed:
            dist.barrier()

        if args.resume:
            resume_path = args.resume.format(dataset=ds_name) if '{dataset}' in args.resume else args.resume
            exists = os.path.isfile(resume_path)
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
                target_model = student.module if is_distributed else student
                target_model.load_state_dict(newst, strict=False)
                teacher.load_state_dict(target_model.state_dict(), strict=False)

        if is_distributed:
            dist.barrier()

        best_metric = -1.0
        best_train_dice = None

        for epoch in range(1, epochs+1):
            if is_distributed and hasattr(train_loader.sampler, 'set_epoch'):
                train_loader.sampler.set_epoch(epoch)
            if ramp_type == 'sigmoid':
                ramp_w = sigmoid_rampup(epoch, ramp_len)
            else:
                ramp_w = 1.0
            thr = (thr_base + thr_scale * ramp_w) * math.log(log_base)

            student_for_step = student.module if hasattr(student, 'module') else student
            student_for_step.train()
            running_dice = 0.0
            n_batches = 0
            t0 = time.time()

            for i, batch in enumerate(train_loader):
                imgs, masks, _ = batch
                imgs = imgs.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                bsz = imgs.shape[0]
                labeled_size = int(bsz * labeled_frac)
                target_lab = masks[:labeled_size].unsqueeze(1).float() if labeled_size > 0 else None
                optimizer.zero_grad(set_to_none=True)

                if scaler is not None:
                    with torch.amp.autocast('cuda'):
                        logits_lab = student_for_step(imgs[:labeled_size]) if labeled_size > 0 else None
                        logits_ulab = student_for_step(imgs[labeled_size:]) if bsz > labeled_size else None
                        with torch.no_grad():
                            teacher_logits_ulab = teacher(imgs[labeled_size:]) if bsz > labeled_size else None

                        sup_loss = torch.tensor(0.0, device=device, requires_grad=True)
                        if labeled_size > 0:
                            sup_loss = loss_fn(logits_lab, target_lab)

                        cons_loss = torch.tensor(0.0, device=device, requires_grad=True)
                        if bsz > labeled_size:
                            student_probs = torch.sigmoid(logits_ulab)
                            teacher_probs = torch.sigmoid(teacher_logits_ulab)
                            mask = torch.ones_like(teacher_logits_ulab)
                            if apply_mask:
                                mask = (torch.abs(teacher_logits_ulab) > thr).float()
                            mse = torch.nn.functional.mse_loss(student_probs, teacher_probs, reduction='none')
                            cons_loss = torch.sum(mask * mse) / (2.0 * torch.sum(mask) + 1e-16)

                        total_loss = sup_loss + cons_weight * ramp_w * cons_loss
                    scaler.scale(total_loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    logits_lab = student_for_step(imgs[:labeled_size]) if labeled_size > 0 else None
                    logits_ulab = student_for_step(imgs[labeled_size:]) if bsz > labeled_size else None
                    with torch.no_grad():
                        teacher_logits_ulab = teacher(imgs[labeled_size:]) if bsz > labeled_size else None

                    sup_loss = torch.tensor(0.0, device=device, requires_grad=True)
                    if labeled_size > 0:
                        sup_loss = loss_fn(logits_lab, target_lab)

                    cons_loss = torch.tensor(0.0, device=device, requires_grad=True)
                    if bsz > labeled_size:
                        student_probs = torch.sigmoid(logits_ulab)
                        teacher_probs = torch.sigmoid(teacher_logits_ulab)
                        mask = torch.ones_like(teacher_logits_ulab)
                        if apply_mask:
                            mask = (torch.abs(teacher_logits_ulab) > thr).float()
                        mse = torch.nn.functional.mse_loss(student_probs, teacher_probs, reduction='none')
                        cons_loss = torch.sum(mask * mse) / (2.0 * torch.sum(mask) + 1e-16)

                    total_loss = sup_loss + cons_weight * ramp_w * cons_loss
                    total_loss.backward()
                    optimizer.step()

                with torch.no_grad():
                    if labeled_size > 0:
                        probs = torch.sigmoid(logits_lab)
                        preds = (probs > 0.5).long()
                        batch_dice = compute_batch_dice_binary(preds, masks[:labeled_size])
                    else:
                        batch_dice = 0.0
                running_dice += batch_dice
                n_batches += 1

                alpha_m = float(uamt_cfg.get('ema', {}).get('momentum', 0.999))
                gs = epoch * len(train_loader) + i + 1
                alpha = min(1.0 - 1.0 / float(gs), alpha_m)
                with torch.no_grad():
                    for ema_p, p in zip(teacher.parameters(), student_for_step.parameters()):
                        ema_p.data.mul_(alpha).add_(p.data, alpha=1.0 - alpha)

            if scheduler is not None:
                scheduler.step()

            if is_main_process:
                eval_model = student_for_step if eval_target == 'student' else teacher
                val_res = validate_one_epoch(eval_model, device, val_loader, loss_fn, n_save=0,
                                            out_dir=os.path.join(out_root, ds_name, 'val'), compute_slow_metrics=False, max_visualize=16)
                with open(global_log_path, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([ds_name, epoch, running_dice / max(1, n_batches), val_res.get('dice', -1.0), args.seed])

                if val_res.get('dice', -1.0) > best_metric:
                    best_metric = val_res['dice']
                    best_train_dice = running_dice / max(1, n_batches)
                    state = {
                        'epoch': epoch,
                        'model_state': student_for_step.state_dict(),
                        'teacher_state': teacher.state_dict(),
                        'optim_state': optimizer.state_dict()
                    }
                    best_path = os.path.join(out_root, ds_name, 'best_uamt.pth')
                    torch.save(state, best_path)

                last_state = {
                    'epoch': epoch,
                    'model_state': student_for_step.state_dict(),
                    'teacher_state': teacher.state_dict(),
                    'optim_state': optimizer.state_dict()
                }
                last_path = os.path.join(out_root, ds_name, 'last_uamt.pth')
                torch.save(last_state, last_path)

            if is_distributed:
                dist.barrier()

        if is_main_process:
            with open(global_log_path, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([ds_name, 'best', best_train_dice if best_train_dice is not None else '', best_metric, args.seed])

    cleanup_ddp()

if __name__ == '__main__':
    main()