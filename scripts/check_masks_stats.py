#!/usr/bin/env python3
# scripts/check_masks_stats.py
import os, argparse
from PIL import Image
import numpy as np

IMG_EXTS = ['.png','.jpg','.jpeg','.tif','.tiff','.bmp']

def first_ext(folder):
    if not os.path.isdir(folder): return None
    for fn in sorted(os.listdir(folder)):
        _, ext = os.path.splitext(fn)
        if ext.lower() in IMG_EXTS:
            return ext.lower()
    return None

def find_file_by_basename(dir_path, basename):
    for ext in IMG_EXTS:
        p = os.path.join(dir_path, basename + ext)
        if os.path.exists(p): return p
    # fallback case-insensitive
    low = basename.lower()
    for fn in os.listdir(dir_path):
        if os.path.splitext(fn)[0].lower() == low and os.path.splitext(fn)[1].lower() in IMG_EXTS:
            return os.path.join(dir_path, fn)
    return None

def scan_dataset(ds_dir, split='train'):
    listf = os.path.join(ds_dir, f'{split}.txt')
    imgs = os.path.join(ds_dir, 'images'); masks = os.path.join(ds_dir, 'masks')
    if not os.path.isfile(listf):
        print(f"[WARN] no {listf}")
        return None
    basenames = [line.strip().split('.')[0] for line in open(listf, encoding='utf-8') if line.strip()]
    stats = {'total':0, 'ok':0, 'missing_img':0, 'missing_mask':0,
             'only_zeros':0, 'only_ones_255':0, 'binary_0_255':0, 'multi_value':0}
    for b in basenames:
        stats['total'] += 1
        ip = find_file_by_basename(imgs, b)
        mp = find_file_by_basename(masks, b)
        if ip is None:
            stats['missing_img'] += 1
            continue
        if mp is None:
            stats['missing_mask'] += 1
            continue
        try:
            im = Image.open(mp)
            arr = np.array(im.convert('L'))
            uniq = np.unique(arr)
            if uniq.size == 1:
                if uniq[0] == 0:
                    stats['only_zeros'] += 1
                elif uniq[0] in (1,255):
                    # consider single-value all foreground
                    if uniq[0] == 255:
                        stats['only_ones_255'] += 1
                    else:
                        # 1-case
                        stats['only_ones_255'] += 1
                else:
                    # single but not 0/1/255 -> count as multi_value for safety
                    stats['multi_value'] += 1
                stats['ok'] += 1
            elif set(uniq.tolist()).issubset({0,255}):
                stats['binary_0_255'] += 1
                stats['ok'] += 1
            else:
                stats['multi_value'] += 1
                stats['ok'] += 1
        except Exception as e:
            print(f"[ERR] cannot open mask {mp}: {e}")
    return stats

def main(root, datasets):
    print("Scanning datasets:", datasets)
    for ds in datasets:
        ds_dir = os.path.join(root, ds)
        if not os.path.isdir(ds_dir):
            print(f"[WARN] no folder {ds_dir}")
            continue
        stats = scan_dataset(ds_dir, split='train')
        if stats is None:
            continue
        print(f"== {ds} ==")
        print(f" total listed: {stats['total']}")
        print(f" missing image: {stats['missing_img']}, missing mask: {stats['missing_mask']}")
        print(f" only zeros: {stats['only_zeros']}, only ones(255): {stats['only_ones_255']}")
        print(f" binary (0/255): {stats['binary_0_255']}, multi-value: {stats['multi_value']}")
        print("")

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True, help='data root folder')
    p.add_argument('--datasets', default='bladder,CVC-ClinicDB,ISIC2018,Kvasir-SEG,Kvasir-sessile')
    args = p.parse_args()
    datasets = [d.strip() for d in args.datasets.split(',') if d.strip()]
    main(args.root, datasets)
