#!/usr/bin/env python3
"""
Batch visualize validation masks using selected epoch/best checkpoints per dataset.

For each dataset under out_root (e.g., 'checkpoints_amp_ddp'), this script finds
the requested checkpoint files (e.g., epoch 20/25/30/34/38/42 and best_cps.pth),
runs inference on the dataset's 'test' split using DualUNet branch1, collects a
small pool of samples, and saves a masks grid PNG next to the checkpoint file.

Usage examples:
  python -m utils.visualize_val_from_checkpoints \
         --config config/amp_ddp_config.yaml \
         --out_root checkpoints_amp_ddp \
         --epochs 20 25 30 34 38 42 --also_best

  # Or specify datasets explicitly
  python -m utils.visualize_val_from_checkpoints \
         --config config/amp_ddp_config.yaml \
         --out_root checkpoints_amp_ddp \
         --datasets bladder CVC-ClinicDB ISIC2018 Kvasir-SEG Kvasir-sessile \
         --epochs 20 25 30 34 38 42 --also_best

Output naming:
  - For epoch N:   {out_root}/{dataset}/val_masks_epoch_{N:03d}.png
  - For best:      {out_root}/{dataset}/val_masks_best.png

Files are saved in the SAME directory as the .pth files (dataset folder).
"""

import os
import argparse
import yaml
import torch
from torch.utils.data import DataLoader

from datasets.dataset import BasenameSegDataset
from models.dual_unet import DualUNet
from losses.losses import get_loss
from eval.visualize_masks import save_masks_grid


def load_config(cfg_path):
    with open(cfg_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def build_val_loader(ds_dir, img_size, batch_size, num_workers):
    ds = BasenameSegDataset(ds_dir, split='test', img_size=tuple(img_size), max_samples=None)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=True, drop_last=False)
    return ds, loader


def collect_batch_for_visualization(imgs_t, masks_t, basenames, max_items=16):
    """
    Convert tensors to numpy HWC/HW formats for visualization and collect up to max_items.
    """
    imgs = imgs_t.detach().cpu().numpy()
    masks = masks_t.detach().cpu().numpy().astype('uint8')
    # convert to uint8 HWC
    img_min, img_max = imgs.min(), imgs.max()
    if img_max <= 1.0:
        imgs_uint8 = (imgs * 255.0).astype('uint8')
    else:
        imgs_uint8 = imgs.astype('uint8')
    imgs_hwc = imgs_uint8.transpose(0, 2, 3, 1)

    items = []
    for i in range(imgs_hwc.shape[0]):
        if len(items) >= max_items:
            break
        items.append((imgs_hwc[i], masks[i], basenames[i]))
    return items


def infer_and_visualize(ckpt_path, ds_dir, img_size, batch_size, num_workers, out_png_path, device):
    # Build val loader
    ds, loader = build_val_loader(ds_dir, img_size, batch_size, num_workers)

    # Build model per config
    model = DualUNet(in_channels=3, num_classes=1, base_c=64, bilinear=True, norm='in').to(device)

    # Load checkpoint state
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = None
    for k in ('model_state', 'state_dict', 'model_state_dict', 'model', 'state'):
        if isinstance(ckpt, dict) and k in ckpt:
            state_dict = ckpt[k]
            break
    if state_dict is None and isinstance(ckpt, dict):
        state_dict = ckpt
    if state_dict is None:
        raise RuntimeError(f"No model state dict in checkpoint: {ckpt_path}")

    # Remove possible 'module.' prefix
    clean_state = {}
    for k, v in state_dict.items():
        nk = k[len('module.'):] if k.startswith('module.') else k
        clean_state[nk] = v
    model.load_state_dict(clean_state, strict=False)

    model.eval()
    items_imgs = []
    items_gts = []
    items_preds = []
    titles = []

    with torch.no_grad():
        for batch in loader:
            imgs, masks, basenames = batch
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            # forward branch1
            logits = model(imgs, branch='branch1')
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).long()  # (N,1,H,W)
            preds_np = preds.squeeze(1).detach().cpu().numpy().astype('uint8')

            # collect for visualization
            batch_items = collect_batch_for_visualization(imgs, masks, basenames, max_items=16)
            for i, (img_hwc, gt_hw, base) in enumerate(batch_items):
                items_imgs.append(img_hwc)
                items_gts.append(gt_hw)
                items_preds.append(preds_np[i])
                titles.append(base)

            if len(items_imgs) >= 16:
                break

    # save masks grid
    os.makedirs(os.path.dirname(out_png_path), exist_ok=True)
    save_masks_grid(items_imgs, items_gts, items_preds, out_png_path, n_cols=4, titles=None)
    return out_png_path


def find_ckpt_paths_for_dataset(ds_out_dir, epochs, include_best):
    paths = []
    for ep in epochs:
        fname = f"{os.path.basename(ds_out_dir)}_epoch_{int(ep):03d}.pth"
        p = os.path.join(ds_out_dir, fname)
        if os.path.isfile(p):
            paths.append(('epoch', ep, p))
        else:
            print(f"[WARN] missing epoch ckpt: {p}")
    if include_best:
        bestp = os.path.join(ds_out_dir, 'best_cps.pth')
        if os.path.isfile(bestp):
            paths.append(('best', None, bestp))
        else:
            print(f"[WARN] missing best ckpt: {bestp}")
    return paths


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True, help='path to config yaml (for data.root, data.datasets, img_size, batch_size, num_workers)')
    p.add_argument('--out_root', default=None, help='root folder containing per-dataset checkpoints (e.g., checkpoints_amp_ddp)')
    p.add_argument('--datasets', nargs='+', default=None, help='explicit dataset names (otherwise from config.data.datasets)')
    p.add_argument('--epochs', nargs='+', type=int, default=[20,25,30,34,38,42], help='epochs to visualize')
    p.add_argument('--also_best', action='store_true', help='include best_cps.pth for each dataset')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    data_root = cfg['data']['root']
    datasets = args.datasets if args.datasets else cfg['data'].get('datasets', [])
    if not datasets:
        raise RuntimeError('No datasets provided (either --datasets or data.datasets in config)')

    out_root = args.out_root if args.out_root else cfg.get('out_dir', 'checkpoints_amp_ddp')
    img_size = tuple(cfg['data'].get('img_size')) if cfg['data'].get('img_size') else (512,512)
    train_cfg = cfg.get('train', {})
    batch_size = train_cfg.get('batch_size', 4)
    num_workers = train_cfg.get('num_workers', 4)

    device = torch.device(args.device)

    for ds in datasets:
        ds_dir = os.path.join(data_root, ds)
        ds_out_dir = os.path.join(out_root, ds)
        if not os.path.isdir(ds_dir):
            print(f"[WARN] dataset dir missing: {ds_dir} (skip)")
            continue
        if not os.path.isdir(ds_out_dir):
            print(f"[WARN] checkpoint dir missing: {ds_out_dir} (skip)")
            continue

        ckpts = find_ckpt_paths_for_dataset(ds_out_dir, args.epochs, include_best=args.also_best)
        if not ckpts:
            print(f"[WARN] no checkpoints found for {ds}")
            continue

        # outputs next to checkpoint files (dataset-level directory)
        val_dir = ds_out_dir
        os.makedirs(val_dir, exist_ok=True)

        for kind, ep, ckpt_path in ckpts:
            if kind == 'epoch':
                out_png = os.path.join(val_dir, f'val_masks_epoch_{int(ep):03d}.png')
            else:
                out_png = os.path.join(val_dir, 'val_masks_best.png')

            try:
                res_path = infer_and_visualize(ckpt_path, ds_dir, img_size, batch_size, num_workers, out_png, device)
                print(f"[{ds}] saved visualization: {res_path}")
            except Exception as e:
                print(f"[ERROR] failed on {ds} {kind}={ep}: {e}")


if __name__ == '__main__':
    main()