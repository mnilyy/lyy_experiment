#!/usr/bin/env python3
"""
Batch visualize and evaluate validation/test split using best_mcf.pth per dataset.

For each dataset under out_root (e.g., 'checkpoints_mcf_ddp'), this script:
- loads DualHeteroUNet and restores weights from {dataset}/best_mcf.pth
- builds a DataLoader on the dataset's 'test' split
- runs validate_one_epoch to compute Dice/IoU and save visualizations
- renames output files to include 'best_mcf' suffix and prints metrics summary

Usage examples:
  python -m utils.visualize_and_eval_mcf_best \
         --config config/mcf_ddp_config.yaml \
         --out_root checkpoints_mcf_ddp

  # specify datasets explicitly
  python -m utils.visualize_and_eval_mcf_best \
         --config config/mcf_ddp_config.yaml \
         --out_root checkpoints_mcf_ddp \
         --datasets bladder CVC-ClinicDB ISIC2018 Kvasir-SEG Kvasir-sessile
"""

import os
import argparse
import yaml
import torch
from torch.utils.data import DataLoader

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets.dataset import BasenameSegDataset
from models.dual_hetero_unet import DualHeteroUNet
from losses.losses import get_loss
from trainers.engine import validate_one_epoch


def parse_args():
    p = argparse.ArgumentParser(description='Visualize and evaluate MCF best checkpoints')
    p.add_argument('--config', type=str, required=True, help='Path to config YAML')
    p.add_argument('--out_root', type=str, help='Output root where best_mcf.pth lives')
    p.add_argument('--datasets', type=str, nargs='*', help='Dataset names to process')
    p.add_argument('--split', type=str, default='test', help="Dataset split to evaluate ('test' or 'val')")
    p.add_argument('--num_workers', type=int, help='Number of dataloader workers')
    p.add_argument('--max_samples', type=int, help='Limit number of samples for quick run')
    p.add_argument('--max_visualize', type=int, default=16, help='Number of samples for visualization grid')
    p.add_argument('--compute_slow_metrics', action='store_true', help='Compute hd95/assd (slower)')
    return p.parse_args()


def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def build_loader(ds_dir, split, img_size, batch_size, num_workers, max_samples=None):
    ds = BasenameSegDataset(ds_dir, split=split, img_size=img_size, max_samples=max_samples)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return ds, loader


def strip_module_prefix(state_dict):
    newst = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            newst[k[len('module.'):]] = v
        else:
            newst[k] = v
    return newst


class ValidationWrapper(torch.nn.Module):
    def __init__(self, dual_model):
        super().__init__()
        self.dual_model = dual_model

    def forward(self, x):
        return self.dual_model.forward_branch1(x)


def main():
    args = parse_args()
    cfg = load_config(args.config)

    device = torch.device('cuda' if torch.cuda.is_available() and cfg.get('device', 'cuda') == 'cuda' else 'cpu')

    data_root = cfg['data']['root']
    cfg_datasets = cfg['data'].get('datasets', [])
    datasets_to_run = args.datasets if args.datasets else cfg_datasets
    if not datasets_to_run:
        raise RuntimeError('No datasets specified (either provide --datasets or set data.datasets in config).')

    img_size = tuple(cfg['data'].get('img_size')) if cfg['data'].get('img_size') else None
    train_cfg = cfg.get('train', {})
    batch_size = train_cfg.get('batch_size', 4)
    num_workers_cfg = train_cfg.get('num_workers', 4)
    num_workers = args.num_workers if args.num_workers is not None else num_workers_cfg
    out_root = args.out_root if args.out_root is not None else cfg.get('out_dir', 'checkpoints_mcf_ddp')

    model_cfg = cfg.get('model', {})
    loss_cfg = cfg.get('loss', None)
    loss_fn = get_loss(loss_cfg)

    results = {}

    for ds_name in datasets_to_run:
        ds_dir = os.path.join(data_root, ds_name)
        ckpt_dir = os.path.join(out_root, ds_name)
        ckpt_path = os.path.join(ckpt_dir, 'best_mcf.pth')

        if not os.path.isdir(ds_dir):
            print(f"[WARN] dataset folder missing: {ds_dir} (skipping)")
            continue

        if not os.path.isfile(ckpt_path):
            print(f"[WARN] checkpoint not found: {ckpt_path} (skipping)")
            continue

        print(f"\n=== MCF BEST EVAL dataset: {ds_name} ===")
        print(f"data_dir={ds_dir}")
        print(f"ckpt={ckpt_path}")

        ds, loader = build_loader(
            ds_dir, args.split, img_size, batch_size, num_workers, max_samples=args.max_samples
        )
        print(f"Loaded {ds_name} {args.split} split: {len(ds)} samples")

        model = DualHeteroUNet(
            n_channels=model_cfg.get('in_channels', 3),
            n_classes=model_cfg.get('num_classes', 1),
            bilinear=model_cfg.get('bilinear', True),
            norm_type=model_cfg.get('norm_type', 'batch'),
            unet_deep_supervision=model_cfg.get('deep_supervision', False),
            unetpp_deep_supervision=model_cfg.get('deep_supervision', False)
        ).to(device)

        ckpt = torch.load(ckpt_path, map_location=device)
        st = None
        for cand in ('model_state', 'state_dict', 'model_state_dict', 'model', 'state'):
            if isinstance(ckpt, dict) and cand in ckpt:
                st = ckpt[cand]
                break
        if st is None and isinstance(ckpt, dict):
            st = ckpt
        if st is None:
            raise RuntimeError(f'No model_state found in checkpoint: {ckpt_path}')
        st = strip_module_prefix(st)
        model.load_state_dict(st, strict=False)
        print('Loaded weights into DualHeteroUNet (branch1+branch2).')

        val_model = ValidationWrapper(model)
        res = validate_one_epoch(
            val_model, device, loader, loss_fn,
            n_save=0, out_dir=ckpt_dir, compute_slow_metrics=args.compute_slow_metrics,
            max_visualize=args.max_visualize
        )

        # Rename outputs to include suffix, if present
        masks_png = os.path.join(ckpt_dir, 'val_masks.png')
        overlays_png = os.path.join(ckpt_dir, 'val_overlays.png')
        csv_path = res.get('csv_path')

        try:
            if os.path.exists(masks_png):
                tgt = os.path.join(ckpt_dir, 'val_masks_best_mcf.png')
                if os.path.exists(tgt):
                    os.remove(tgt)
                os.rename(masks_png, tgt)
                print('Saved masks grid:', tgt)
        except Exception as e:
            print('[WARN] failed to rename masks grid:', e)

        try:
            if os.path.exists(overlays_png):
                tgt = os.path.join(ckpt_dir, 'val_overlays_best_mcf.png')
                if os.path.exists(tgt):
                    os.remove(tgt)
                os.rename(overlays_png, tgt)
                print('Saved overlays grid:', tgt)
        except Exception as e:
            print('[WARN] failed to rename overlays grid:', e)

        try:
            if csv_path and os.path.exists(csv_path):
                tgt = os.path.join(ckpt_dir, 'val_metrics_best_mcf.csv')
                if os.path.exists(tgt):
                    os.remove(tgt)
                os.rename(csv_path, tgt)
                print('Saved per-sample metrics CSV:', tgt)
        except Exception as e:
            print('[WARN] failed to rename metrics CSV:', e)

        ms = res.get('metrics_summary') or {}
        dice_mean = ms.get('dice', {}).get('mean', None)
        iou_mean = ms.get('iou', {}).get('mean', None)
        dice_med = ms.get('dice', {}).get('median', None)
        iou_med = ms.get('iou', {}).get('median', None)

        def fmt(x):
            return f"{x:.4f}" if x is not None else "nan"

        print(
            f"Metrics (Dice/IoU): mean=({fmt(dice_mean)}, {fmt(iou_mean)}) "
            f"median=({fmt(dice_med)}, {fmt(iou_med)})"
        )

        results[ds_name] = {
            'dice_mean': dice_mean,
            'iou_mean': iou_mean,
            'dice_median': dice_med,
            'iou_median': iou_med
        }

    if results:
        print("\n" + '='*80)
        print('MCF BEST EVAL SUMMARY')
        print('='*80)
        print(f"{'Dataset':<20} {'Dice(mean)':<12} {'IoU(mean)':<12} {'Dice(med)':<12} {'IoU(med)':<12}")
        print('-'*70)
        for ds_name, r in results.items():
            dm = r['dice_mean'] if r['dice_mean'] is not None else float('nan')
            im = r['iou_mean'] if r['iou_mean'] is not None else float('nan')
            dmed = r['dice_median'] if r['dice_median'] is not None else float('nan')
            imed = r['iou_median'] if r['iou_median'] is not None else float('nan')
            print(f"{ds_name:<20} {dm:<12.4f} {im:<12.4f} {dmed:<12.4f} {imed:<12.4f}")
        print('='*80)


if __name__ == '__main__':
    main()