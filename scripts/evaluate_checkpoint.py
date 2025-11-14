#!/usr/bin/env python3
"""
Evaluate a checkpoint on the project's 'test' split, produce per-sample CSV,
overlays (via validate_one_epoch) and print readable per-dataset & overall metrics.
"""
import os
import argparse
from collections import OrderedDict, defaultdict

import torch
import numpy as np
import pandas as pd

# project imports (ensure these modules are importable from your project root)
from datasets.dataset import BasenameSegDataset
from models.unet import UNet
from models.dual_unet import DualUNet
import torch.nn as nn
from losses.losses import get_loss
from trainers.engine import validate_one_epoch

from torch.utils.data import DataLoader, ConcatDataset

def infer_model_type_from_ckpt(ckpt_path):
    """
    Inspect checkpoint to infer model type.
    If state_dict contains keys starting with 'branch1.'/'branch2.',
    we consider it a DualUNet (CPS) checkpoint. Otherwise, UNet.
    """
    try:
        ckpt = torch.load(ckpt_path, map_location='cpu')
    except Exception:
        return 'unet'
    candidate_keys = ['model_state', 'state_dict', 'model_state_dict', 'model', 'state']
    state_dict = None
    for k in candidate_keys:
        if isinstance(ckpt, dict) and k in ckpt:
            state_dict = ckpt[k]
            break
    if state_dict is None and isinstance(ckpt, dict):
        state_dict = ckpt
    if not isinstance(state_dict, dict):
        return 'unet'
    has_branch = any(str(key).startswith('branch1.') or str(key).startswith('branch2.') for key in state_dict.keys())
    return 'dual_unet' if has_branch else 'unet'

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True, help='checkpoint path (e.g. checkpoints/best.pth)')
    p.add_argument('--data_root', default='data', help='root folder containing dataset subfolders')
    p.add_argument('--datasets', nargs='+', default=None, help='list of dataset folder names (overrides config if provided)')
    p.add_argument('--config', default='config/default.yaml', help='path to config yaml (used for defaults if available)')
    p.add_argument('--outdir', default='logs/eval', help='output dir')
    p.add_argument('--batch_size', type=int, default=None, help='override batch size (optional)')
    p.add_argument('--num_workers', type=int, default=4, help='num workers for DataLoader')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--compute_hd95', action='store_true', help='compute slow metrics (HD95/ASSD)')
    p.add_argument('--model_type', default=None, choices=[None, 'unet', 'dual_unet'],
                   help='override model type. If not set, inferred from checkpoint.')
    return p.parse_args()

def load_checkpoint_to_model(ckpt_path, model, device, prefer_branch1=False):
    ckpt = torch.load(ckpt_path, map_location=device)
    print("Checkpoint top-level keys:", list(ckpt.keys()))
    candidate_keys = ['model_state', 'state_dict', 'model_state_dict', 'model', 'state']
    state_dict = None
    for k in candidate_keys:
        if k in ckpt:
            state_dict = ckpt[k]
            print(f"Using checkpoint['{k}'] as state_dict (len={len(state_dict) if isinstance(state_dict, dict) else 'N/A'})")
            break
    if state_dict is None:
        # maybe ckpt is the state_dict itself
        if isinstance(ckpt, dict) and all(isinstance(v, torch.Tensor) or isinstance(v, (int,float,list,tuple,dict)) for v in ckpt.values()):
            state_dict = ckpt
            print("Checkpoint appears to be a raw state_dict")
        else:
            raise RuntimeError("Cannot find model state dict in checkpoint. Top keys: " + ", ".join(list(ckpt.keys())))
    # remove possible 'module.' prefix from keys
    new_state = OrderedDict()
    # If evaluating a UNet but checkpoint is DualUNet, keep branch1.* only and strip prefix
    is_dual_ckpt = any(str(k).startswith('branch1.') or str(k).startswith('branch2.') for k in state_dict.keys())
    for k, v in state_dict.items():
        k2 = k[len('module.'):] if str(k).startswith('module.') else str(k)
        if prefer_branch1 and is_dual_ckpt:
            if k2.startswith('branch1.'):
                new_key = k2[len('branch1.'):]
                new_state[new_key] = v
            else:
                # skip branch2.* when loading into single UNet
                continue
        else:
            new_state[k2] = v
    res = model.load_state_dict(new_state, strict=False)
    print("load_state_dict result: missing keys:", len(res.missing_keys), "unexpected:", len(res.unexpected_keys))
    if res.missing_keys:
        print("  sample missing keys:", res.missing_keys[:10])
    if res.unexpected_keys:
        print("  sample unexpected keys:", res.unexpected_keys[:10])
    return res

def build_val_dataset_and_mapping(data_root, datasets_list, img_size=None):
    """
    Build ConcatDataset (or single dataset) for 'test' split and collect:
      - basename_to_datasets: basename -> list of datasets where it appears
      - per_dataset_counts: dataset -> number of samples (test split)
      - dataset_test_lists: dataset -> set(basenames) read from test.txt (if exists)
    Returns: concat_dataset, basename_to_datasets, per_dataset_counts, dataset_test_lists
    """
    ds_objs = []
    basename_to_datasets = {}
    per_dataset_counts = {}
    dataset_test_lists = {}

    for ds_name in datasets_list:
        ds_dir = os.path.join(data_root, ds_name)
        if not os.path.isdir(ds_dir):
            print(f"[WARN] dataset folder missing: {ds_dir} (skipped)")
            continue
        # instantiate dataset for 'test' split
        ds_obj = BasenameSegDataset(ds_dir, split='test', img_size=img_size)
        ds_objs.append(ds_obj)
        per_dataset_counts[ds_name] = len(ds_obj)
        # record basenames discovered by dataset
        for b in ds_obj.basenames:
            basename_to_datasets.setdefault(b, []).append(ds_name)
        # read explicit test.txt if present (preferred for disambiguation)
        test_file = os.path.join(ds_dir, 'test.txt')
        if os.path.isfile(test_file):
            with open(test_file, encoding='utf-8') as f:
                bs = [os.path.splitext(l.strip())[0] for l in f if l.strip()]
            dataset_test_lists[ds_name] = set(bs)
        else:
            dataset_test_lists[ds_name] = set()

    if not ds_objs:
        raise RuntimeError("No datasets found under data_root for provided dataset list.")
    concat = ConcatDataset(ds_objs) if len(ds_objs) > 1 else ds_objs[0]
    return concat, basename_to_datasets, per_dataset_counts, dataset_test_lists

def print_grouped_metrics(csv_path, basename_to_datasets, dataset_test_lists, datasets_list, data_root):
    """
    Read CSV (with 'basename','dice','iou','hd95','assd' columns),
    assign a 'dataset' column using dataset_test_lists (preferred) then basename_to_datasets, and print summary.
    Also overwrites csv_path with the added 'dataset' column.
    """
    if not os.path.exists(csv_path):
        print("CSV not found:", csv_path)
        return
    df = pd.read_csv(csv_path, dtype=str)

    # convert numeric columns
    for col in ['dice','iou','hd95','assd']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Build dataset column
    ds_col = []
    for b in df['basename'].astype(str):
        assigned = None
        # 1) priority: check which dataset's test.txt includes the basename
        for ds in datasets_list:
            if ds in dataset_test_lists and b in dataset_test_lists[ds]:
                assigned = ds
                break
        # 2) fallback: check where basename was observed when we instantiated datasets
        if assigned is None:
            cand = basename_to_datasets.get(b, [])
            if len(cand) == 1:
                assigned = cand[0]
            elif len(cand) > 1:
                # fallback strategy: pick first dataset in datasets_list order that contains it
                for ds in datasets_list:
                    if ds in cand:
                        assigned = ds
                        break
            else:
                assigned = 'UNKNOWN'
        ds_col.append(assigned)
    df['dataset'] = ds_col

    # save updated csv
    try:
        df.to_csv(csv_path, index=False)
        print("Updated CSV with dataset column:", csv_path)
    except Exception as e:
        print("Warning: failed to overwrite CSV with dataset column:", e)

    # helper to filter finite numeric values
    def finite_series(s):
        if s is None:
            return pd.Series([], dtype=float)
        s2 = s.replace([np.inf, -np.inf], np.nan)
        return s2.dropna()

    def fmt(x):
        try:
            if x is None or (isinstance(x, float) and np.isnan(x)):
                return "nan"
            return f"{x:.4f}"
        except Exception:
            return "nan"

    # overall
    overall_dice = finite_series(df['dice']) if 'dice' in df.columns else pd.Series([], dtype=float)
    overall_iou  = finite_series(df['iou'])  if 'iou' in df.columns else pd.Series([], dtype=float)
    overall_hd95 = finite_series(df['hd95']) if 'hd95' in df.columns else pd.Series([], dtype=float)
    overall_assd = finite_series(df['assd']) if 'assd' in df.columns else pd.Series([], dtype=float)

    print("\n=== OVERALL METRICS ===")
    print(f"mDSC (Dice)   : mean = {fmt(overall_dice.mean())}, median = {fmt(overall_dice.median())}  (n={len(overall_dice)})")
    print(f"mIoU (IoU)    : mean = {fmt(overall_iou.mean())}, median = {fmt(overall_iou.median())}  (n={len(overall_iou)})")
    total_hd = len(df) if 'hd95' in df.columns else 0
    total_as = len(df) if 'assd' in df.columns else 0
    print(f"HD95          : mean = {fmt(overall_hd95.mean())}, median = {fmt(overall_hd95.median())}  (finite={len(overall_hd95)}/{total_hd})")
    print(f"ASSD          : mean = {fmt(overall_assd.mean())}, median = {fmt(overall_assd.median())}  (finite={len(overall_assd)}/{total_as})")

    # per-dataset
    print("\n=== PER-DATASET METRICS ===")
    datasets_present = sorted(df['dataset'].unique())
    for ds in datasets_present:
        sub = df[df['dataset'] == ds]
        if len(sub) == 0:
            continue
        d_dice = finite_series(sub['dice']) if 'dice' in sub.columns else pd.Series([], dtype=float)
        d_iou  = finite_series(sub['iou'])  if 'iou' in sub.columns else pd.Series([], dtype=float)
        d_hd   = finite_series(sub['hd95']) if 'hd95' in sub.columns else pd.Series([], dtype=float)
        d_as   = finite_series(sub['assd']) if 'assd' in sub.columns else pd.Series([], dtype=float)
        print(f"\nDataset: {ds}  (n={len(sub)})")
        print(f"  Dice: mean={fmt(d_dice.mean())}, median={fmt(d_dice.median())}")
        print(f"  IoU : mean={fmt(d_iou.mean())}, median={fmt(d_iou.median())}")
        print(f"  HD95: mean={fmt(d_hd.mean())}, median={fmt(d_hd.median())}  (finite={len(d_hd)}/{len(sub)})")
        print(f"  ASSD: mean={fmt(d_as.mean())}, median={fmt(d_as.median())}  (finite={len(d_as)}/{len(sub)})")

    # print top/bottom samples by dice
    if 'dice' in df.columns:
        df_sorted = df.copy()
        df_sorted['dice_num'] = pd.to_numeric(df_sorted['dice'], errors='coerce').fillna(-1.0)
        topk = 5
        print("\nTop samples (best dice):")
        for _, row in df_sorted.sort_values('dice_num', ascending=False).head(topk).iterrows():
            print(f"  {row['basename']} ({row['dataset']}): dice={row['dice']}  iou={row.get('iou','')}")
        print(f"\nTop samples (worst dice):")
        for _, row in df_sorted.sort_values('dice_num', ascending=True).head(topk).iterrows():
            print(f"  {row['basename']} ({row['dataset']}): dice={row['dice']}  iou={row.get('iou','')}")

def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # read config if present to get defaults (optional)
    cfg = {}
    try:
        import yaml
        with open(args.config, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
    except Exception:
        cfg = {}

    # dataset list: prefer CLI args.datasets else config data.datasets
    if args.datasets:
        datasets_list = args.datasets
    else:
        datasets_list = cfg.get('data', {}).get('datasets', [])
    if not datasets_list:
        raise RuntimeError("No datasets specified. Provide --datasets or set data.datasets in config.")

    img_size = tuple(cfg.get('data', {}).get('img_size')) if cfg.get('data', {}).get('img_size') else None

    # build val dataset(s) and basename->dataset mapping
    concat_ds, basename_to_datasets, per_dataset_counts, dataset_test_lists = \
        build_val_dataset_and_mapping(args.data_root, datasets_list, img_size=img_size)
    print("Per-dataset counts (test split):", per_dataset_counts)

    # build DataLoader with drop_last=False (so all samples are evaluated)
    batch_size = args.batch_size if args.batch_size is not None else cfg.get('train', {}).get('batch_size', 4)
    val_loader = DataLoader(concat_ds, batch_size=batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True, drop_last=False)

    # decide model type (use CLI override, else infer from checkpoint)
    model_type = args.model_type or infer_model_type_from_ckpt(args.ckpt)
    print(f"Model type for evaluation: {model_type}")

    # build model (use defaults from config if available)
    model_cfg = cfg.get('model', {})
    if model_type == 'dual_unet':
        model = DualUNet(in_channels=model_cfg.get('in_channels', 3),
                         num_classes=model_cfg.get('num_classes', 1),
                         base_c=model_cfg.get('base_c', 64),
                         bilinear=model_cfg.get('bilinear', True),
                         norm=model_cfg.get('norm', 'in'))
        # wrapper to return branch1 logits
        class Branch1Wrapper(nn.Module):
            def __init__(self, dual_model):
                super().__init__()
                self.dual_model = dual_model
            def forward(self, x):
                return self.dual_model(x, branch='branch1')
        eval_model = Branch1Wrapper(model)
        prefer_branch1 = False
    else:
        model = UNet(in_channels=model_cfg.get('in_channels', 3),
                     num_classes=model_cfg.get('num_classes', 1),
                     base_c=model_cfg.get('base_c', 64),
                     bilinear=model_cfg.get('bilinear', True),
                     norm=model_cfg.get('norm', 'in'))
        eval_model = model
        prefer_branch1 = True
    device = torch.device(args.device)
    model = model.to(device)
    print("Model params:", model.num_params())

    # load checkpoint
    load_checkpoint_to_model(args.ckpt, model, device, prefer_branch1=prefer_branch1)

    # build loss consistent with training config
    loss_cfg = cfg.get('loss', None)
    loss_fn = get_loss(loss_cfg)

    # run validation
    print("Starting evaluation on dataset(s):", datasets_list)
    res = validate_one_epoch(eval_model, device, val_loader, loss_fn,
                             n_save=0, out_dir=args.outdir,
                             compute_slow_metrics=args.compute_hd95, max_visualize=16)

    # post-process CSV: add dataset column and print grouped metrics
    csv_path = res.get('csv_path') if isinstance(res, dict) else None
    if csv_path and os.path.exists(csv_path):
        print("Saved per-sample validation CSV to:", csv_path)
        print("Saved overlays to:", os.path.join(args.outdir, 'val_overlays.png'))
        print_grouped_metrics(csv_path, basename_to_datasets, dataset_test_lists, datasets_list, args.data_root)
    else:
        print("No per-sample CSV produced by validate_one_epoch; raw summary:", res.get('metrics_summary') if isinstance(res, dict) else res)

if __name__ == '__main__':
    main()
