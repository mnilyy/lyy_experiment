#!/usr/bin/env python3
"""
utils/generate_masks_from_val_overlays.py

任务：
- 读取 checkpoints_amp_ddp/<dataset>/val/val_overlays.png（由 eval.visualize.save_overlay_grid 生成的拼图）。
- 原拼图每个样本是一格 cell，cell 宽度为 3*w、高度为 h，包含三张并排子图：原图、GT 叠加（绿）、预测叠加（红）。
- 将每个 cell 转换为三列：原图、GT 二值掩码图、预测二值掩码图（黑白，白=前景）。
- 保存新的拼图到同级目录，文件名：val_overlays_masks.png。

依赖：Pillow、numpy。

用法示例：
- 按数据集批量处理：
  python utils/generate_masks_from_val_overlays.py --root checkpoints_amp_ddp --datasets ISIC2018 Kvasir-SEG CVC-ClinicDB
- 单文件处理：
  python utils/generate_masks_from_val_overlays.py --overlay_path checkpoints_amp_ddp/ISIC2018/val/val_overlays.png --n_cols 4
"""

import os
import argparse
from typing import Tuple, Optional, List

import numpy as np
from PIL import Image


def _load_png(path: str) -> Optional[Image.Image]:
    try:
        return Image.open(path).convert('RGB')
    except Exception:
        return None


def _split_grid(img: Image.Image, n_cols: int) -> List[Image.Image]:
    """
    将整张拼图切分为若干 cell（逐行、逐列）。
    - 已知列数 n_cols，先取 cell_w = W // n_cols。
    - 由于 save_overlay_grid 的 cell 宽高为 (3*w, h)，多数情况下 w≈h（数据集统一缩放），因此近似 cell_h = round(cell_w/3)。
    - 若 H 不能被该 cell_h 整除，则回退为按可能的行数整除寻找。
    """
    W, H = img.size
    cell_w = W // max(1, int(n_cols))
    if cell_w <= 0:
        return []

    # 首选估计：cell_h ≈ cell_w/3
    cell_h_est = int(round(cell_w / 3.0))
    if cell_h_est > 0 and H % cell_h_est == 0:
        n_rows = H // cell_h_est
        cell_h = cell_h_est
    else:
        # 回退：寻找能整除 H 的行数
        n_rows = None
        for r in range(1, 256):
            if H % r == 0:
                ch = H // r
                if ch > 0:
                    n_rows = r
                    cell_h = ch
                    break
        if n_rows is None:
            # 兜底：单行
            n_rows = 1
            cell_h = H

    cells = []
    for r in range(n_rows):
        y0 = r * cell_h
        for c in range(n_cols):
            x0 = c * cell_w
            box = (x0, y0, x0 + cell_w, y0 + cell_h)
            cells.append(img.crop(box))
    return cells


def _split_cell_into_subimages(cell: Image.Image) -> Tuple[Image.Image, Image.Image, Image.Image]:
    """将一个 cell（宽=3*w，高=h）切成三张子图：original、gt_overlay、pred_overlay。"""
    cw, ch = cell.size
    w = cw // 3
    if w <= 0:
        w = max(1, int(round(cw / 3.0)))
    orig = cell.crop((0, 0, w, ch))
    gt = cell.crop((w, 0, 2 * w, ch))
    pred = cell.crop((2 * w, 0, 3 * w, ch))
    return orig, gt, pred


def _extract_pred_mask_from_overlay(orig: Image.Image, pred_overlay: Image.Image,
                                    red_ratio_thr: float = 0.55,
                                    delta_r_thr: int = 35,
                                    delta_gb_thr: int = 20) -> np.ndarray:
    """
    从第三列预测叠加图中解析红色叠加区域为预测掩码。
    - 混合像素模型：out = (1-alpha)*orig + alpha*color，其中预测叠加 color=(255,0,0), alpha≈0.45。
    - 采用两类证据：
      1) 颜色主导：R/(R+G+B) > red_ratio_thr；
      2) 与原图差分：R_pred - R_orig > delta_r_thr 或 (G_orig - G_pred)+(B_orig - B_pred) > delta_gb_thr。
    返回：二值 numpy 数组 HxW，dtype=np.uint8，取值 {0,1}
    """
    A = np.array(pred_overlay).astype(np.int16)
    O = np.array(orig).astype(np.int16)
    R, G, B = A[..., 0], A[..., 1], A[..., 2]
    Ro, Go, Bo = O[..., 0], O[..., 1], O[..., 2]

    S = np.clip(R + G + B, 1, 765)
    cond_ratio = (R / S) > float(red_ratio_thr)

    dR = R - Ro
    dG = Go - G
    dB = Bo - B
    cond_diff = (dR > int(delta_r_thr)) | ((dG + dB) > int(delta_gb_thr))

    mask = (cond_ratio & cond_diff).astype(np.uint8)
    return mask


def _extract_gt_mask_from_overlay(orig: Image.Image, gt_overlay: Image.Image,
                                  green_ratio_thr: float = 0.55,
                                  delta_g_thr: int = 35,
                                  delta_rb_thr: int = 20) -> np.ndarray:
    """
    从第二列 GT 叠加图中解析绿色叠加区域为 GT 掩码。
    - GT 叠加 color=(0,255,0), alpha≈0.5。
    - 证据：
      1) 颜色主导：G/(R+G+B) > green_ratio_thr；
      2) 与原图差分：G_gt - G_orig > delta_g_thr 或 (R_orig - R_gt)+(B_orig - B_gt) > delta_rb_thr。
    返回：二值 numpy 数组 HxW，dtype=np.uint8，取值 {0,1}
    """
    A = np.array(gt_overlay).astype(np.int16)
    O = np.array(orig).astype(np.int16)
    R, G, B = A[..., 0], A[..., 1], A[..., 2]
    Ro, Go, Bo = O[..., 0], O[..., 1], O[..., 2]

    S = np.clip(R + G + B, 1, 765)
    cond_ratio = (G / S) > float(green_ratio_thr)

    dG = G - Go
    dR = Ro - R
    dB = Bo - B
    cond_diff = (dG > int(delta_g_thr)) | ((dR + dB) > int(delta_rb_thr))

    mask = (cond_ratio & cond_diff).astype(np.uint8)
    return mask


def _mask_to_rgb(mask_bin: np.ndarray) -> Image.Image:
    """将 {0,1} 掩码转为黑白 RGB（白=1）。"""
    img_l = (mask_bin.astype(np.uint8) * 255)
    return Image.fromarray(img_l, mode='L').convert('RGB')


def process_one_overlay_png(png_path: str, n_cols: int = 4) -> Optional[str]:
    """
    读取一个拼图 PNG，解析每个样本的 GT/预测叠加，生成新的三列拼图：原图、GT二值、预测二值。
    返回输出路径或 None（失败）。
    """
    img = _load_png(png_path)
    if img is None:
        print(f"[WARN] 无法打开拼图：{png_path}")
        return None

    # 切分为 cell
    cells = _split_grid(img, n_cols=n_cols)
    if not cells:
        print(f"[WARN] 文件中没有 cell：{png_path}")
        return None

    new_cells = []
    for ci, cell in enumerate(cells):
        # 将 cell 切成三张子图
        orig, gt_overlay, pred_overlay = _split_cell_into_subimages(cell)

        # 提取 GT/Pred 掩码
        gt_mask = _extract_gt_mask_from_overlay(orig, gt_overlay)
        pred_mask = _extract_pred_mask_from_overlay(orig, pred_overlay)

        gt_mask_img = _mask_to_rgb(gt_mask)
        pred_mask_img = _mask_to_rgb(pred_mask)

        # 拼接新 cell：原图、GT 掩码、Pred 掩码
        w = orig.size[0]
        h = orig.size[1]
        combined = Image.new('RGB', (w * 3, h))
        combined.paste(orig, (0, 0))
        combined.paste(gt_mask_img, (w, 0))
        combined.paste(pred_mask_img, (2 * w, 0))
        new_cells.append(combined)

    # 组装新网格
    n_rows = int(np.ceil(len(new_cells) / n_cols))
    cell_w_new, cell_h_new = new_cells[0].size
    grid_new = Image.new('RGB', (cell_w_new * n_cols, cell_h_new * n_rows), color=(255, 255, 255))
    for idx, cell in enumerate(new_cells):
        r = idx // n_cols
        c = idx % n_cols
        grid_new.paste(cell, (c * cell_w_new, r * cell_h_new))

    out_path = os.path.join(os.path.dirname(png_path), 'val_overlays_masks.png')
    try:
        grid_new.save(out_path)
        print(f"[OK] 生成新拼图：{out_path}")
        return out_path
    except Exception as e:
        print(f"[ERR] 保存失败：{out_path} -> {e}")
        return None


def process_datasets(root: str, datasets: List[str], n_cols: int = 4) -> List[str]:
    """遍历数据集，处理各自的 val_overlays.png。返回成功生成的输出路径列表。"""
    outputs = []
    for ds in datasets:
        ov_path = os.path.join(root, ds, 'val', 'val_overlays.png')
        if not os.path.isfile(ov_path):
            print(f"[WARN] 缺少拼图文件：{ov_path}（跳过）")
            continue
        out = process_one_overlay_png(ov_path, n_cols=n_cols)
        if out:
            outputs.append(out)
    return outputs


def parse_args():
    p = argparse.ArgumentParser(description='从 val_overlays.png 生成原图+GT二值+预测二值拼图')
    p.add_argument('--root', default='checkpoints_amp_ddp', help='包含各数据集子目录的根路径')
    p.add_argument('--datasets', nargs='+', default=['ISIC2018', 'Kvasir-SEG', 'CVC-ClinicDB', 'Kvasir-sessile', 'bladder'],
                   help='需要处理的数据集目录名（位于 root 下）')
    p.add_argument('--n_cols', type=int, default=4, help='原始拼图的样本列数（engine.py 中默认 4）')
    p.add_argument('--overlay_path', type=str, default=None, help='直接指定某个 val_overlays.png 的路径（单文件模式）')
    return p.parse_args()


def main():
    args = parse_args()
    if args.overlay_path:
        # 单文件模式
        out = process_one_overlay_png(args.overlay_path, n_cols=args.n_cols)
        if not out:
            print('[WARN] 未生成新拼图。请检查 overlay_path 与 n_cols 是否正确。')
        else:
            print('输出：', out)
        return

    # 数据集批量模式
    outs = process_datasets(args.root, args.datasets, n_cols=args.n_cols)
    if outs:
        print('生成的拼图：')
        for pth in outs:
            print('  ', pth)
    else:
        print('[WARN] 未生成任何新拼图。请检查输入路径与 val_overlays.png 是否存在。')


if __name__ == '__main__':
    main()