# trainers/trainer.py
import os
import yaml
import time
import torch
from torch.utils.data import DataLoader, ConcatDataset
from datasets.dataset import BasenameSegDataset
from models.unet import UNet
from losses.losses import get_loss
from trainers.engine import train_one_epoch, validate_one_epoch
from torch.cuda.amp import GradScaler
import argparse

def build_datasets(data_root, datasets_list, split, img_size, max_samples=None):
    ds_objs = []
    for ds in datasets_list:
        ds_dir = os.path.join(data_root, ds)
        if not os.path.isdir(ds_dir):
            print(f"[WARN] dataset folder missing: {ds_dir} (skipped)")
            continue
        ds_obj = BasenameSegDataset(ds_dir, split=split, img_size=tuple(img_size), max_samples=max_samples)
        ds_objs.append(ds_obj)
        print(f"Loaded {ds}: {len(ds_obj)} samples")
    if not ds_objs:
        raise RuntimeError("No datasets found.")
    if len(ds_objs) == 1:
        return ds_objs[0]
    return ConcatDataset(ds_objs)

def build_dataloader(dataset, batch_size, num_workers, shuffle=True):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=True, drop_last=True)

def save_checkpoint(state, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)

def load_config(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def main(config_path):
    cfg = load_config(config_path)
    data_root = cfg['data']['root']
    datasets_list = cfg['data']['datasets']
    device = torch.device(cfg.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))

    # build datasets/dataloaders
    train_ds = build_datasets(data_root, datasets_list, split='train', img_size=cfg['data']['img_size'])
    val_ds = build_datasets(data_root, datasets_list, split='test', img_size=cfg['data']['img_size'])
    train_loader = build_dataloader(train_ds, cfg['train']['batch_size'], cfg['train']['num_workers'], shuffle=True)
    val_loader = build_dataloader(val_ds, cfg['train']['batch_size'], cfg['train']['num_workers'], shuffle=False)

    # model
    model_cfg = cfg['model']
    model = UNet(in_channels=model_cfg.get('in_channels', 3),
                 num_classes=model_cfg.get('num_classes', 1),
                 base_c=model_cfg.get('base_c', 64),
                 bilinear=model_cfg.get('bilinear', True),
                 norm=model_cfg.get('norm', 'in'))
    model = model.to(device)
    print("Model params:", model.num_params())

    # loss, optimizer, scheduler
    loss_cfg = cfg.get('loss', None)
    loss_fn = get_loss(loss_cfg)  # returns a nn.Module
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['train']['lr'])
    scheduler = None
    if cfg['train'].get('scheduler', None):
        sch = cfg['train']['scheduler']
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=sch.get('step_size',10), gamma=sch.get('gamma',0.1))

    scaler = torch.amp.GradScaler('cuda') if (device.type == 'cuda' and cfg['train'].get('use_amp', False)) else None

    out_dir = cfg.get('out_dir', 'checkpoints')
    best_metric = -1.0
    start_epoch = 1
    epochs = cfg['train']['epochs']

    for epoch in range(start_epoch, epochs+1):
        print(f"\nEpoch {epoch}/{epochs}")
        train_res = train_one_epoch(model, device, train_loader, optimizer, loss_fn, scaler=scaler, log_every=cfg['train'].get('log_every',50))
        print(f"Train: loss={train_res['loss']:.4f} dice={train_res['dice']:.4f} time={train_res['time']:.1f}s")

        # val_res = validate_one_epoch(model, device, val_loader, loss_fn)
        val_res = validate_one_epoch(model, device, val_loader, loss_fn,out_dir='logs/val', compute_slow_metrics=False, max_visualize=16)
        print(f"Val  : loss={val_res['loss']:.4f} dice={val_res['dice']:.4f} time={val_res['time']:.1f}s")

        # scheduler step
        if scheduler is not None:
            scheduler.step()

        # save checkpoint
        ckpt_path = os.path.join(out_dir, f"epoch_{epoch:03d}.pth")
        state = {'epoch': epoch, 'model_state': model.state_dict(), 'optim_state': optimizer.state_dict()}
        save_checkpoint(state, ckpt_path)
        print("Saved", ckpt_path)

        # save best by dice
        if val_res['dice'] > best_metric:
            best_metric = val_res['dice']
            best_path = os.path.join(out_dir, 'best.pth')
            save_checkpoint(state, best_path)
            print("New best. Saved", best_path)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='config/default.yaml', help='path to config yaml')
    args = p.parse_args()
    main(args.config)
