#!/usr/bin/env python3
import os
import sys
import csv
import hashlib
from typing import List, Tuple

try:
    from PIL import Image
    import numpy as np
    PIL_OK = True
except Exception:
    PIL_OK = False

def find_mask_path(masks_dir: str, base: str) -> str:
    exts = ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff']
    for ext in exts:
        p = os.path.join(masks_dir, base + ext)
        if os.path.isfile(p):
            return p
    # fallback: search by basename across directory
    for root, _, files in os.walk(masks_dir):
        for f in files:
            name, _ = os.path.splitext(f)
            if name == base:
                return os.path.join(root, f)
    return None

def is_positive_mask(masks_dir: str, base: str) -> bool:
    if not PIL_OK:
        return False
    p = find_mask_path(masks_dir, base)
    if p is None:
        return False
    try:
        img = Image.open(p)
        arr = np.array(img)
        # robust threshold: treat >0 as foreground; if palette, values>0 indicate class
        return bool((arr > 0).any())
    except Exception:
        return False

def read_basenames(path: str) -> List[str]:
    with open(path, 'r', encoding='utf-8') as f:
        return [os.path.splitext(line.strip())[0] for line in f if line.strip()]

def write_basenames(path: str, basenames: List[str]) -> None:
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        for b in basenames:
            f.write(b + '\n')

def stable_order(basenames: List[str], key_prefix: str, seed: int) -> List[str]:
    scored = [(int(hashlib.sha1(f'{key_prefix}/{seed}/{b}'.encode('utf-8')).hexdigest(), 16), b) for b in basenames]
    scored.sort(key=lambda x: x[0])
    return [b for _, b in scored]

def build_nested_splits(all_bases: List[str], ds_dir: str, ratios: List[float], seed: int,
                        ensure_pos_min: int = 0) -> List[Tuple[float, List[str], List[str]]]:
    # overall stable order
    ordered = stable_order(all_bases, key_prefix=os.path.basename(ds_dir), seed=seed)
    # optional positive list
    masks_dir = os.path.join(ds_dir, 'masks')
    pos_list = [b for b in ordered if is_positive_mask(masks_dir, b)] if ensure_pos_min > 0 and PIL_OK else []
    neg_list = [b for b in ordered if b not in set(pos_list)] if pos_list else ordered

    splits = []
    for r in ratios:
        k = max(1, int(round(len(all_bases) * r)))
        # nested: take first k of the global stable order
        labeled = ordered[:k]
        if ensure_pos_min > 0 and pos_list:
            # ensure at least min positives inside labeled
            cur_pos = [b for b in labeled if b in set(pos_list)]
            need = max(0, ensure_pos_min - len(cur_pos))
            if need > 0:
                # promote positives from pos_list not in labeled, demote some negatives at the tail
                extra_pos = [b for b in pos_list if b not in set(labeled)][:need]
                labeled = labeled[:-need] + extra_pos
        unlabeled = [b for b in ordered if b not in set(labeled)]
        splits.append((r, labeled, unlabeled))
    return splits

def update_split_report(report_path: str, ds_name: str, counts: List[Tuple[float, int, int]]) -> None:
    # counts: [(ratio, n_lab, n_unlab), ...]
    # add or update columns: n_train_labeled_{pct}, n_train_unlabeled_{pct}
    with open(report_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    # prepare headers
    fieldnames = list(rows[0].keys()) if rows else ['dataset','n_common','n_train','n_test','n_images_dir','n_masks_dir']
    for r, _, _ in counts:
        pct = int(round(r * 100))
        for col in [f'n_train_labeled_{pct}', f'n_train_unlabeled_{pct}']:
            if col not in fieldnames:
                fieldnames.append(col)
    # update rows
    for r in rows:
        if r.get('dataset') == ds_name:
            for ratio, n_lab, n_unlab in counts:
                pct = int(round(ratio * 100))
                r[f'n_train_labeled_{pct}'] = str(n_lab)
                r[f'n_train_unlabeled_{pct}'] = str(n_unlab)
    # write back
    with open(report_path, 'w', encoding='utf-8', newline='\n') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

def main(root: str, ratios: List[float], seed: int, ensure_pos_min: int, update_report: bool):
    report_path = os.path.join(root, 'split_report.csv')
    ds_names = []
    # list datasets by folders (require images/, masks/, train.txt)
    for name in os.listdir(root):
        ds_dir = os.path.join(root, name)
        if not os.path.isdir(ds_dir):
            continue
        if all(os.path.isdir(os.path.join(ds_dir, sub)) for sub in ['images','masks']) and \
           os.path.isfile(os.path.join(ds_dir, 'train.txt')):
            ds_names.append(name)
    ds_names.sort()

    print(f"Datasets found: {ds_names}")
    for ds in ds_names:
        ds_dir = os.path.join(root, ds)
        train_txt = os.path.join(ds_dir, 'train.txt')
        bases = read_basenames(train_txt)
        splits = build_nested_splits(bases, ds_dir, ratios, seed, ensure_pos_min)
        counts_for_report = []
        for ratio, labeled, unlabeled in splits:
            pct = int(round(ratio * 100))
            lab_txt = os.path.join(ds_dir, f'train_labeled_{pct}.txt')
            unlab_txt = os.path.join(ds_dir, f'train_unlabeled_{pct}.txt')
            write_basenames(lab_txt, labeled)
            write_basenames(unlab_txt, unlabeled)
            print(f"[{ds}] ratio={pct}% labeled={len(labeled)} unlabeled={len(unlabeled)}")
            counts_for_report.append((ratio, len(labeled), len(unlabeled)))
        if update_report and os.path.isfile(report_path):
            update_split_report(report_path, ds, counts_for_report)

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='data', help='data root containing datasets')
    p.add_argument('--ratios', nargs='+', type=float, default=[0.05, 0.10, 0.20], help='label ratios')
    p.add_argument('--seed', type=int, default=42, help='stable split seed')
    p.add_argument('--ensure-pos-min', type=int, default=0, help='min positive masks in labeled set (0 to disable)')
    p.add_argument('--update-report', action='store_true', help='update data/split_report.csv with counts')
    args = p.parse_args()
    main(args.root, args.ratios, args.seed, args.ensure_pos_min, args.update_report)