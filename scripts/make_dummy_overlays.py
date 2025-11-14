#!/usr/bin/env python3
"""
scripts/make_dummy_overlays.py

生成一个示例 val_overlays.png，便于测试 utils/generate_masks_from_val_overlays.py。
输出位置：checkpoints_amp_ddp/DUMMY/val/val_overlays.png

示例内容：
- N=8 个样本，图像大小 128x128（RGB），n_cols=4 -> 2 行网格。
- GT 掩码为简单的几何图形（圆/矩形），预测掩码为稍有偏移的图形。
"""

import os
import sys
import numpy as np
from PIL import Image, ImageDraw

# 将项目根目录加入 sys.path，确保可导入 eval.visualize
ROOT_DIR = os.path.dirname(os.path.abspath(os.path.join(__file__, '..')))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from eval.visualize import save_overlay_grid


def make_sample(h=128, w=128, shape_type='circle', offset=4):
    """
    生成一组 (img, gt_mask, pred_mask)
    - img: 随机背景 + 轻微噪声
    - gt_mask: 固定图形
    - pred_mask: 相同图形但稍有偏移
    """
    # 随机背景
    img = (np.random.rand(h, w, 3) * 255).astype(np.uint8)
    img = Image.fromarray(img)

    # 白色轻微模糊噪声叠加
    draw = ImageDraw.Draw(img)
    for _ in range(30):
        x0 = np.random.randint(0, w)
        y0 = np.random.randint(0, h)
        x1 = min(w - 1, x0 + np.random.randint(3, 10))
        y1 = min(h - 1, y0 + np.random.randint(3, 10))
        draw.rectangle([x0, y0, x1, y1], outline=(255, 255, 255))

    # GT 掩码
    gt = Image.new('L', (w, h), 0)
    gdraw = ImageDraw.Draw(gt)
    cx, cy = w // 2, h // 2
    if shape_type == 'circle':
        r = min(w, h) // 4
        gdraw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    else:
        sz = min(w, h) // 3
        gdraw.rectangle([cx - sz, cy - sz, cx + sz, cy + sz], fill=255)

    # 预测掩码（偏移）
    pred = Image.new('L', (w, h), 0)
    pdraw = ImageDraw.Draw(pred)
    if shape_type == 'circle':
        r = min(w, h) // 4
        pdraw.ellipse([cx - r + offset, cy - r + offset, cx + r + offset, cy + r + offset], fill=255)
    else:
        sz = min(w, h) // 3
        pdraw.rectangle([cx - sz + offset, cy - sz + offset, cx + sz + offset, cy + sz + offset], fill=255)

    return np.array(img), np.array(gt), np.array(pred)


def main():
    out_dir = os.path.join('checkpoints_amp_ddp', 'DUMMY', 'val')
    os.makedirs(out_dir, exist_ok=True)

    N = 8
    imgs, gts, preds = [], [], []
    for i in range(N):
        shape = 'circle' if i % 2 == 0 else 'rect'
        img, gt, pred = make_sample(shape_type=shape, offset=4)
        imgs.append(img)
        gts.append(gt)
        preds.append(pred)

    overlay_path = os.path.join(out_dir, 'val_overlays.png')
    save_overlay_grid(imgs, gts, preds, overlay_path, n_cols=4)
    print('Created example overlays at:', overlay_path)


if __name__ == '__main__':
    main()