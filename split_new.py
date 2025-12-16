#!/usr/bin/env python3
import os
import sys
import csv
import hashlib

def read_basenames(path):
    with open(path, 'r', encoding='utf-8') as f:
        items = [os.path.splitext(line.strip())[0] for line in f if line.strip()]
    return items

def write_basenames(path, basenames):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        for b in basenames:
            f.write(b + '\n')

def select_val(basenames, k, key_prefix=''):
    # 稳定选择：按 sha1 哈希排序，取前 k 个为验证集
    scored = [(int(hashlib.sha1((key_prefix + '/' + b).encode('utf-8')).hexdigest(), 16), b) for b in basenames]
    scored.sort(key=lambda x: x[0])
    val = [b for _, b in scored[:k]]
    val_set = set(val)
    train = [b for b in basenames if b not in val_set]
    return train, val

def main(root):
    report_path = os.path.join(root, 'split_report.csv')
    if not os.path.isfile(report_path):
        print("split_report.csv not found:", report_path)
        sys.exit(1)

    # 读取现有报告，拿到数据集列表（兼容BOM与空行）
    with open(report_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        rows = [row for row in reader if row and row.get('dataset')]
    datasets = [r['dataset'].strip() for r in rows]

    summary = []
    for ds in datasets:
        ds_dir = os.path.join(root, ds)
        train_txt = os.path.join(ds_dir, 'train.txt')
        test_txt = os.path.join(ds_dir, 'test.txt')
        if not os.path.isfile(train_txt):
            print(f"[WARN] {ds} 缺少 train.txt，跳过")
            continue

        train_basenames = read_basenames(train_txt)
        n_train_old = len(train_basenames)
        # n_val = floor(n_train/8)，若样本极少(<8)则不拆分
        k = (n_train_old // 8) if n_train_old >= 8 else 0
        # 如需保证至少1个验证样本，可改为：k = max(1, n_train_old // 8) if n_train_old>=8 else 0

        train_new, val_basenames = select_val(train_basenames, k, key_prefix=ds)
        write_basenames(train_txt, train_new)
        write_basenames(os.path.join(ds_dir, 'val.txt'), val_basenames)

        n_test = 0
        if os.path.isfile(test_txt):
            n_test = len(read_basenames(test_txt))

        summary.append((ds, n_train_old, len(train_new), len(val_basenames), n_test))

    # 更新 split_report.csv，加入/更新 n_val
    fieldnames = list(rows[0].keys()) if rows else ['dataset','n_common','n_train','n_test','n_images_dir','n_masks_dir']
    if 'n_val' not in fieldnames:
        if 'n_train' in fieldnames:
            idx = fieldnames.index('n_train') + 1
            fieldnames = fieldnames[:idx] + ['n_val'] + fieldnames[idx:]
        else:
            fieldnames.append('n_val')

    # 按 summary 更新每行
    new_rows = []
    for r in rows:
        ds = (r.get('dataset') or '').strip()
        if not ds:
            new_rows.append(r)
            continue
        m = [s for s in summary if s[0] == ds]
        if m:
            _, old_train, new_train, n_val, n_test = m[0]
            r['n_train'] = str(new_train)
            r['n_test'] = str(n_test)
            r['n_val'] = str(n_val)
        new_rows.append(r)

    with open(report_path, 'w', encoding='utf-8', newline='\n') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in new_rows:
            writer.writerow(r)

    # 控制台汇总
    for ds, old_train, new_train, n_val, n_test in summary:
        print(f"{ds}: train {old_train} -> {new_train}, val {n_val}, test {n_test}")

if __name__ == "__main__":
    root = "data" if len(sys.argv) < 2 else sys.argv[1]
    main(root)