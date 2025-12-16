#!/usr/bin/env python3
import os
import argparse
import yaml
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from utils.seed import set_seed, seed_worker, create_generator
from datasets.dataset import BasenameSegDataset
from models.unet import UNet
from losses.losses import get_loss
from trainers.engine import validate_one_epoch, dice_score

def setup_ddp():
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK']); world_size = int(os.environ['WORLD_SIZE']); local_rank = int(os.environ['LOCAL_RANK'])
        dist.init_process_group(backend='nccl'); torch.cuda.set_device(local_rank)
        return rank, world_size, local_rank, True
    return 0, 1, 0, False

def cleanup_ddp():
    if dist.is_initialized(): dist.destroy_process_group()

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='config/experiment.yaml')
    p.add_argument('--dataset', action='append')
    p.add_argument('--out_root', default=None)
    p.add_argument('--resume', default=None)
    p.add_argument('--max_samples', type=int, default=None)
    p.add_argument('--num_workers', type=int, default=None)
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--sup_ratio', type=int, default=None)
    p.add_argument('--gpus', default=None)
    return p.parse_args()

def load_config(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def build_dataloader_for_dataset(ds_dir, split, img_size, batch_size, num_workers,
                                max_samples=None, shuffle=False, drop_last=None, is_distributed=False,
                                world_size=1, seed=42, mean=None, std=None):
    ds = BasenameSegDataset(ds_dir, split=split, img_size=tuple(img_size) if img_size else None,
                            max_samples=max_samples, pipeline=None, mean=mean, std=std)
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
    is_main = rank == 0
    set_seed(args.seed, deterministic=False)
    cfg = load_config(args.config)

    log_csv_path = os.path.join('logs', 'sup_training_log.csv')
    if is_main:
        os.makedirs('logs', exist_ok=True)
        if not os.path.isfile(log_csv_path):
            with open(log_csv_path, 'w', encoding='utf-8') as f:
                f.write('dataset,seed,iter,train_dice_200,val_dice,test_dice\n')

    methods_cfg = cfg.get('methods', {}) or {}
    methods_active = methods_cfg.get('active', []) or []
    if 'supervised' not in methods_active:
        raise RuntimeError('methods.active 未包含 supervised，无法运行 train_sup')
    data_root = cfg['data']['root']
    cfg_datasets = cfg['data'].get('datasets', [])
    datasets_to_run = args.dataset if args.dataset else cfg_datasets
    if not datasets_to_run:
        raise RuntimeError("No datasets specified")

    img_size = tuple(cfg['data'].get('img_size')) if cfg['data'].get('img_size') else None
    data_mean = cfg['data'].get('mean', [0.0, 0.0, 0.0])
    data_std = cfg['data'].get('std', [1.0, 1.0, 1.0])

    dloader_cfg = cfg.get('dataloader', {}) or {}
    ddp_cfg = dloader_cfg.get('ddp_sampler', {}) or {}
    shuffle_on_train = bool(ddp_cfg.get('shuffle_on_train', True))
    drop_last_train = bool(ddp_cfg.get('drop_last', False))
    set_epoch_each_epoch = bool(ddp_cfg.get('set_epoch_each_epoch', True))

    two = cfg['data']['splits']['two_stream_lists']
    available_ratios = two.get('available_ratios', None)
    sup_ratio = args.sup_ratio
    if sup_ratio is not None and available_ratios is not None and int(sup_ratio) not in [int(x) for x in available_ratios]:
        raise ValueError(f"--sup_ratio {sup_ratio} 不在可用比例 {available_ratios} 中")
    pattern = two['labeled_list_pattern']
    train_key = 'train' if (sup_ratio is None or int(sup_ratio) >= 100) else pattern.format(ratio=int(sup_ratio))
    val_key = two['val_list_key']
    test_key = two['test_list_key']

    train_cfg = cfg.get('train', {})
    batch_size = train_cfg.get('batch_size', 4)
    num_workers_cfg = train_cfg.get('num_workers', 4)
    num_workers = args.num_workers if args.num_workers is not None else num_workers_cfg
    lr = train_cfg.get('lr', 1e-4)
    if is_distributed: lr = lr * world_size
    out_root = args.out_root if args.out_root is not None else cfg['methods']['supervised']['output']['out_dir']

    for ds_name in datasets_to_run:
        ds_dir = os.path.join(data_root, ds_name)
        if not os.path.isdir(ds_dir):
            if is_main: print(f"[WARN] dataset folder missing: {ds_dir}"); continue

        if is_main: print(f"\n=== TRAIN {ds_name} ===")
        tk = train_key; vk = val_key; ek = test_key
        train_list = os.path.join(ds_dir, f'{tk}.txt')
        val_list = os.path.join(ds_dir, f'{vk}.txt')
        test_list = os.path.join(ds_dir, f'{ek}.txt')
        if not os.path.isfile(train_list): raise FileNotFoundError(f"{ds_name} 缺少 {train_list}")
        if not os.path.isfile(val_list): raise FileNotFoundError(f"{ds_name} 缺少 {val_list}")
        if not os.path.isfile(test_list): raise FileNotFoundError(f"{ds_name} 缺少 {test_list}")
        train_ds, train_loader = build_dataloader_for_dataset(
            ds_dir, tk, img_size, batch_size, num_workers,
            max_samples=args.max_samples, shuffle=shuffle_on_train, drop_last=drop_last_train,
            is_distributed=is_distributed, world_size=world_size, seed=args.seed,
            mean=data_mean, std=data_std
        )
        val_ds, val_loader = build_dataloader_for_dataset(
            ds_dir, vk, img_size, batch_size, num_workers,
            shuffle=False, drop_last=False, is_distributed=False, world_size=world_size, seed=args.seed,
            mean=data_mean, std=data_std
        )
        test_ds, test_loader = build_dataloader_for_dataset(
            ds_dir, ek, img_size, batch_size, num_workers,
            shuffle=False, drop_last=False, is_distributed=False, world_size=world_size, seed=args.seed,
            mean=data_mean, std=data_std
        )


        if is_main: print(f"Loaded {ds_name}: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

        mcfg = cfg.get('model', {})
        model = UNet(in_channels=mcfg.get('in_channels', 3), num_classes=mcfg.get('num_classes', 1),
                     base_c=mcfg.get('base_c', 64), bilinear=mcfg.get('bilinear', True), norm=mcfg.get('norm', 'in'))
        model = model.to(device)
        if is_distributed and mcfg.get('norm', 'in') == 'bn':
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        if is_distributed:
            model = DDP(model, device_ids=[selected_gpu], output_device=selected_gpu)
            if is_main: print("DDP wrapped")

        if is_main:
            base_model = model.module if is_distributed else model
            print("Model params:", base_model.num_params())

        sup_loss_cfg = cfg['methods']['supervised']['loss']['supervised']
        loss_fn = get_loss(sup_loss_cfg)
        opt_cfg = cfg.get('optimizer', {}) or {}
        wd = float(opt_cfg.get('weight_decay', 0.0))
        momentum = float(opt_cfg.get('momentum', 0.0))
        param_groups = [{'params': [p for p in model.parameters() if p.requires_grad], 'weight_decay': wd}]
        optimizer = torch.optim.SGD(param_groups, lr=lr, momentum=momentum)
        scheduler_cfg = train_cfg.get('scheduler', {}) or {}
        scaler = torch.amp.GradScaler('cuda') if train_cfg.get('use_amp', False) else None

        ds_out = os.path.join(out_root, ds_name)
        if is_main: os.makedirs(ds_out, exist_ok=True)
        if is_distributed: dist.barrier()

        if args.resume and is_main:
            resume_path = args.resume.format(dataset=ds_name) if '{dataset}' in args.resume else args.resume
            if os.path.isfile(resume_path):
                ckpt = torch.load(resume_path, map_location=device)
                st = None
                for k in ('model_state','state_dict','model_state_dict','model','state'):
                    if k in ckpt: st = ckpt[k]; break
                if st is None and isinstance(ckpt, dict): st = ckpt
                newst = {}
                for k,v in st.items():
                    newst[k[len('module.'):]] = v if isinstance(k, str) and k.startswith('module.') else v
                tgt = model.module if is_distributed else model
                tgt.load_state_dict(newst, strict=False)
                print("Resumed:", resume_path)
        if is_distributed: dist.barrier()

        best_metric = -1.0
        iters_per_epoch = len(train_loader)
        max_iters = int(train_cfg.get('max_iters', 0))
        validate_cfg = train_cfg.get('validate', {}) or {}
        val_every = int(validate_cfg.get('every', 0))
        log_every = int(train_cfg.get('log_every', 50))
        total_epochs = (max_iters + iters_per_epoch - 1) // iters_per_epoch if iters_per_epoch > 0 else 0
        cur_epoch = 1
        if set_epoch_each_epoch and is_distributed and hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(cur_epoch)
        train_iter = iter(train_loader)
        warmup_cfg = scheduler_cfg
        use_warmup_poly = (warmup_cfg.get('type', '') == 'warmup_poly')
        warmup_iters = int(warmup_cfg.get('warmup_iters', 0))
        lr_power = float(warmup_cfg.get('lr_power', 0.9))
        base_lr = lr
        running_loss = 0.0
        running_dice = 0.0
        n_since_log = 0
        train_dice_since_val_sum = 0.0
        train_dice_since_val_count = 0
        for it in range(1, max_iters + 1):
            try:
                batch = next(train_iter)
            except StopIteration:
                cur_epoch += 1
                if set_epoch_each_epoch and is_distributed and hasattr(train_loader.sampler, 'set_epoch'):
                    train_loader.sampler.set_epoch(cur_epoch)
                train_iter = iter(train_loader)
                batch = next(train_iter)
            imgs, masks, _ = batch
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            target = masks.unsqueeze(1).float()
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
                    logits = model(imgs)
                    loss = loss_fn(logits, target)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(imgs)
                loss = loss_fn(logits, target)
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                if logits.shape[1] == 1:
                    probs = torch.sigmoid(logits)
                    preds = (probs > 0.5).long()
                else:
                    preds = torch.argmax(logits, dim=1)
                batch_dice = dice_score(preds, masks)
            running_loss += loss.item()
            running_dice += batch_dice
            n_since_log += 1
            train_dice_since_val_sum += batch_dice
            train_dice_since_val_count += 1
            if is_main and (log_every > 0) and (it % log_every == 0 or it == max_iters):
                avg_loss = running_loss / max(1, n_since_log)
                avg_dice = running_dice / max(1, n_since_log)
                print(f"[{ds_name}] iter {it}/{max_iters} lr={optimizer.param_groups[0]['lr']:.6f} loss={avg_loss:.4f} dice={avg_dice:.4f}")
                running_loss = 0.0
                running_dice = 0.0
                n_since_log = 0
            if (val_every > 0) and (it % val_every == 0 or it == max_iters):
                if is_main:
                    val_res = validate_one_epoch(model, device, val_loader, loss_fn, n_save=0, out_dir=os.path.join(ds_out, 'val'), compute_slow_metrics=False, max_visualize=16)
                    train_dice_200 = train_dice_since_val_sum / max(1, train_dice_since_val_count)
                    with open(log_csv_path, 'a', encoding='utf-8') as f:
                        f.write(f"{ds_name},{args.seed},{it},{train_dice_200:.6f},{val_res['dice']:.6f},\n")
                    train_dice_since_val_sum = 0.0
                    train_dice_since_val_count = 0
                    state = {'iter': it, 'epoch': cur_epoch, 'model_state': (model.module.state_dict() if is_distributed else model.state_dict()),
                             'optim_state': optimizer.state_dict()}
                    if val_res.get('dice', -1.0) > best_metric:
                        best_metric = val_res['dice']
                        torch.save(state, os.path.join(ds_out, 'best.pth'))
                        print(f"[{ds_name}] New best dice={best_metric:.4f} at iter={it}")
                    torch.save(state, os.path.join(ds_out, 'last.pth'))
                if is_distributed:
                    dist.barrier()

        if is_main:
            best_path = os.path.join(ds_out, 'best.pth')
            ckpt = torch.load(best_path, map_location=device)
            st = None
            for k in ('model_state','state_dict','model_state_dict','model','state'):
                if k in ckpt: st = ckpt[k]; break
            if st is None and isinstance(ckpt, dict): st = ckpt
            newst = {}
            for k, v in st.items():
                newst[k[len('module.'):]] = v if isinstance(k, str) and k.startswith('module.') else v
            tgt = model.module if is_distributed else model
            tgt.load_state_dict(newst, strict=False)
            print(f"[{ds_name}] Using best:", best_path)
            tres = validate_one_epoch(tgt, device, test_loader, loss_fn, n_save=0, out_dir=os.path.join(ds_out, 'test'), compute_slow_metrics=False, max_visualize=16)
            print(f"[{ds_name}] Test: loss={tres['loss']:.4f} dice={tres['dice']:.4f}")
            with open(log_csv_path, 'a', encoding='utf-8') as f:
                f.write(f"{ds_name},{args.seed},test,,,{tres['dice']:.6f}\n")
    cleanup_ddp()

if __name__ == '__main__':
    main()