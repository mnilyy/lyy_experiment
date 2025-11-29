#!/usr/bin/env python3
import os
import argparse
from typing import Tuple, Optional, List

import numpy as np
from PIL import Image

# 依赖：scikit-image 与 scipy
from skimage.morphology import (
    remove_small_objects,
    disk,
    binary_closing,
    binary_dilation,
    binary_erosion,
)
from scipy.ndimage import binary_fill_holes
from scipy.ndimage import distance_transform_edt as edt


def _load_png(path: str) -> Optional[Image.Image]:
    try:
        return Image.open(path).convert('RGB')
    except Exception:
        return None


def _split_grid(img: Image.Image, n_cols: int) -> List[Image.Image]:
    W, H = img.size
    n_cols = max(1, int(n_cols))
    cell_w = W // n_cols
    if cell_w <= 0:
        return []

    cell_h_est = int(round(cell_w / 3.0))
    if cell_h_est > 0 and H % cell_h_est == 0:
        n_rows = H // cell_h_est
        cell_h = cell_h_est
    else:
        n_rows = None
        for r in range(1, 256):
            if H % r == 0:
                ch = H // r
                if ch > 0:
                    n_rows = r
                    cell_h = ch
                    break
        if n_rows is None:
            n_rows = 1
            cell_h = H

    cells = []
    for r in range(n_rows):
        y0 = r * cell_h
        for c in range(n_cols):
            x0 = c * cell_w
            cells.append(img.crop((x0, y0, x0 + cell_w, y0 + cell_h)))
    return cells


def _split_cell_into_subimages(cell: Image.Image) -> Tuple[Image.Image, Image.Image, Image.Image]:
    cw, ch = cell.size
    w = cw // 3
    if w <= 0:
        w = max(1, int(round(cw / 3.0)))
    orig = cell.crop((0, 0, w, ch))
    gt_mask_img = cell.crop((w, 0, 2 * w, ch))
    pred_mask_img = cell.crop((2 * w, 0, 3 * w, ch))
    return orig, gt_mask_img, pred_mask_img


def _rgb_mask_to_binary(mask_img: Image.Image, threshold: int = 128) -> np.ndarray:
    arr = np.array(mask_img)
    if arr.ndim == 3:
        arr = arr.mean(axis=-1)
    arr = arr.astype(np.uint8)
    return (arr > int(threshold)).astype(np.uint8)


def _binary_dilation(mask_bin: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask_bin.astype(np.uint8)
    se = disk(radius)
    return binary_dilation(mask_bin.astype(bool), se).astype(np.uint8)


def _binary_erosion(mask_bin: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask_bin.astype(np.uint8)
    se = disk(radius)
    return binary_erosion(mask_bin.astype(bool), se).astype(np.uint8)


def _fill_holes(mask_bin: np.ndarray) -> np.ndarray:
    return binary_fill_holes(mask_bin.astype(bool)).astype(np.uint8)


def _closing(mask_bin: np.ndarray, radius: int = 2) -> np.ndarray:
    if radius <= 0:
        return mask_bin.astype(np.uint8)
    se = disk(radius)
    return binary_closing(mask_bin.astype(bool), se).astype(np.uint8)


def _remove_small_components(mask_bin: np.ndarray, min_size: int) -> np.ndarray:
    if not isinstance(min_size, int) or min_size <= 0:
        return mask_bin.astype(np.uint8)
    return remove_small_objects(mask_bin.astype(bool), min_size=min_size).astype(np.uint8)


def _compute_signed_distance(mask_bin: np.ndarray, pad: int = 0) -> np.ndarray:
    """计算带符号的距离图：前景为正，背景为负。
    mask_bin: uint8 {0,1}
    pad: 可选的四周零填充像素数（提高贴边目标的稳健性）。
    返回 float32 距离数组，形状 (H, W)。
    """
    mask_bool = mask_bin.astype(bool)
    if pad and pad > 0:
        mask_p = np.pad(mask_bool, pad_width=pad, mode='constant', constant_values=False)
        inside_p = edt(mask_p)
        outside_p = edt(~mask_p)
        inside = inside_p[pad:-pad, pad:-pad]
        outside = outside_p[pad:-pad, pad:-pad]
    else:
        inside = edt(mask_bool)
        outside = edt(~mask_bool)
    signed = np.where(mask_bool, inside, -outside).astype(np.float32)
    return signed


def _signed_to_gray(signed: np.ndarray) -> np.ndarray:
    """将带符号距离映射到 0..255 灰度，127 近似表示“零”。"""
    if signed.size == 0:
        return np.zeros_like(signed, dtype=np.uint8)
    pos_max = float(signed[signed > 0].max()) if np.any(signed > 0) else 1.0
    neg_max = float((-signed[signed < 0]).max()) if np.any(signed < 0) else 1.0
    out = np.empty_like(signed, dtype=np.float32)
    pos_scale = 127.0 / pos_max
    neg_scale = 127.0 / neg_max
    out[signed >= 0] = 127.0 + signed[signed >= 0] * pos_scale
    out[signed < 0] = 127.0 - (-signed[signed < 0]) * neg_scale
    return np.clip(out, 0, 255).astype(np.uint8)


def _prior_from_signed(signed: np.ndarray, tau: float = 5.0, gamma: float = 1.0,
                       d_max: float = 10.0, eps: float = 0.02) -> np.ndarray:
    """对称 S 形映射，将带符号距离转换为前景概率先验。
    p_prior(d) = sigmoid( sign(d) * (|d|/tau)^gamma )
    - tau: 像素尺度，控制从边界到内部/外部的变化速度
    - gamma: 非线性强化，>1 强化“核心”与“外部”差异
    - d_max: 距离截断，防极端值主导
    - eps: 概率夹取，防止 0/1 导致梯度消失
    返回 float32 概率数组，范围约在 [eps, 1-eps]
    """
    if signed.size == 0:
        return np.zeros_like(signed, dtype=np.float32)
    tau = float(max(1e-6, tau))
    gamma = float(max(1e-6, gamma))
    d_max = float(max(0.0, d_max))
    eps = float(np.clip(eps, 0.0, 0.49))

    d = signed.astype(np.float32)
    if d_max > 0:
        d = np.clip(d, -d_max, d_max)
    # sign(d) * (|d|/tau)^gamma
    s = np.sign(d) * np.power(np.abs(d) / tau, gamma)
    p = 1.0 / (1.0 + np.exp(-s))
    # 夹取到 (eps, 1-eps)
    p = np.clip(p, eps, 1.0 - eps).astype(np.float32)
    return p


def _prior_to_gray(prior: np.ndarray) -> np.ndarray:
    """将概率先验映射到 0..255 灰度"""
    prior = np.clip(prior, 0.0, 1.0)
    return (prior * 255.0).astype(np.uint8)


def process_one_masks_png(png_path: str, n_cols: int = 4, threshold: int = 128,
                          close_radius: int = 0, small_obj_min: int = 0,
                          pad: int = 0, tau: float = 5.0, gamma: float = 1.0,
                          d_max: float = 10.0, eps: float = 0.02) -> Optional[str]:
    img = _load_png(png_path)
    if img is None:
        print(f"[WARN] 无法打开拼图：{png_path}")
        return None

    cells = _split_grid(img, n_cols=n_cols)
    if not cells:
        print(f"[WARN] 文件中没有 cell：{png_path}")
        return None

    new_cells = []
    for cell in cells:
        orig, gt_mask_img, pred_mask_img = _split_cell_into_subimages(cell)
        # 清理流程：二值化 → 去小块 → 闭合 → 填孔 → 再去小块
        pred_bin = _rgb_mask_to_binary(pred_mask_img, threshold=threshold)
        if small_obj_min and small_obj_min > 0:
            pred_bin = _remove_small_components(pred_bin, min_size=small_obj_min)
        if close_radius and close_radius > 0:
            pred_bin = _closing(pred_bin, radius=close_radius)
        pred_bin = _fill_holes(pred_bin)
        if small_obj_min and small_obj_min > 0:
            pred_bin = _remove_small_components(pred_bin, min_size=small_obj_min)

        # 距离图（来自清理后的掩码）
        signed = _compute_signed_distance(pred_bin, pad=pad)
        dist_gray = _signed_to_gray(signed)
        dist_img = Image.fromarray(dist_gray, mode='L').convert('RGB')

        # Prior 概率图（对称 S 形映射）
        prior = _prior_from_signed(signed, tau=tau, gamma=gamma, d_max=d_max, eps=eps)
        prior_gray = _prior_to_gray(prior)
        prior_img = Image.fromarray(prior_gray, mode='L').convert('RGB')

        w = orig.size[0]
        h = orig.size[1]
        # 四列：原图、GT、预测、Prior；若需要保留距离图，则改为五列
        combined = Image.new('RGB', (w * 5, h))
        combined.paste(orig, (0, 0))
        combined.paste(gt_mask_img, (w, 0))
        combined.paste(pred_mask_img, (2 * w, 0))
        combined.paste(prior_img, (3 * w, 0))
        combined.paste(dist_img, (4 * w, 0))
        new_cells.append(combined)

    n_rows = int(np.ceil(len(new_cells) / n_cols))
    cell_w_new, cell_h_new = new_cells[0].size
    grid_new = Image.new('RGB', (cell_w_new * n_cols, cell_h_new * n_rows), color=(255, 255, 255))
    for idx, cell in enumerate(new_cells):
        r = idx // n_cols
        c = idx % n_cols
        grid_new.paste(cell, (c * cell_w_new, r * cell_h_new))

    out_path = os.path.join(os.path.dirname(png_path), 'val_masks_with_prior_and_distance.png')
    try:
        grid_new.save(out_path)
        print(f"[OK] 生成 prior+distance 拼图：{out_path}")
        return out_path
    except Exception as e:
        print(f"[ERR] 保存失败：{out_path} -> {e}")
        return None


def process_datasets(roots: List[str], datasets: List[str], n_cols: int = 4,
                     threshold: int = 128, close_radius: int = 0,
                     small_obj_min: int = 0, pad: int = 0,
                     tau: float = 5.0, gamma: float = 1.0,
                     d_max: float = 10.0, eps: float = 0.02) -> List[str]:
    outputs = []
    for root in roots:
        for ds in datasets:
            p = _find_masks_png(root, ds)
            if not p:
                print(f"[WARN] 数据集 {ds} 在 {root} 下未找到任何可用的掩码拼图（跳过）")
                continue
            out = process_one_masks_png(p, n_cols=n_cols, threshold=threshold,
                                        close_radius=close_radius, small_obj_min=small_obj_min,
                                        pad=pad, tau=tau, gamma=gamma, d_max=d_max, eps=eps)
            if out:
                outputs.append(out)
    return outputs


def _find_masks_png(root: str, ds: str) -> Optional[str]:
    """在数据集目录下尝试找到掩码拼图文件。
    优先顺序：
    - {root}/{ds}/val/val_masks.png
    - {root}/{ds}/val_masks.png
    - {root}/{ds}/val_masks_best_mcf.png
    - {root}/{ds}/val_masks_best.png
    - {root}/{ds}/val_masks_epoch_XXX.png（取最大XXX）
    """
    candidates = [
        os.path.join(root, ds, 'val', 'val_masks.png'),
        os.path.join(root, ds, 'val_masks.png'),
        os.path.join(root, ds, 'val_masks_best_mcf.png'),
        os.path.join(root, ds, 'val_masks_best.png'),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    # 查找 epoch 形式
    ds_dir = os.path.join(root, ds)
    if os.path.isdir(ds_dir):
        files = [f for f in os.listdir(ds_dir) if f.startswith('val_masks_epoch_') and f.endswith('.png')]
        if files:
            def _epoch_num(name: str) -> int:
                try:
                    base = name.replace('val_masks_epoch_', '').replace('.png', '')
                    return int(base)
                except Exception:
                    return -1
            files_sorted = sorted(files, key=_epoch_num, reverse=True)
            p = os.path.join(ds_dir, files_sorted[0])
            if os.path.isfile(p):
                return p
    return None


def parse_args():
    p = argparse.ArgumentParser(description='从 val_masks.png 生成包含 Prior 与距离图的拼图')
    p.add_argument('--roots', nargs='+', default=['checkpoints_amp_ddp', 'checkpoints_mcf_ddp'], help='包含数据集子目录的根路径列表')
    p.add_argument('--datasets', nargs='+', default=['ISIC2018', 'Kvasir-SEG', 'CVC-ClinicDB', 'Kvasir-sessile', 'bladder', 'DUMMY'],
                   help='需要处理的数据集目录名（位于 roots 下）')
    p.add_argument('--n_cols', type=int, default=4, help='原始拼图的样本列数')
    p.add_argument('--masks_path', type=str, default=None, help='直接指定某个 val_masks.png 的路径（单文件模式）')
    p.add_argument('--threshold', type=int, default=128, help='将像素视为白前景的阈值')
    p.add_argument('--close_radius', type=int, default=0, help='闭合操作半径（>0 启用）')
    p.add_argument('--small_obj_min', type=int, default=0, help='移除小连通域的最小像素阈值（>0 启用）')
    p.add_argument('--pad', type=int, default=0, help='距离变换前四周零填充像素数（>0 启用）')
    p.add_argument('--tau', type=float, default=5.0, help='Prior 对称 S 映射的像素尺度')
    p.add_argument('--gamma', type=float, default=1.0, help='Prior 对称 S 映射的非线性强化系数')
    p.add_argument('--d_max', type=float, default=10.0, help='距离截断的最大值（像素）')
    p.add_argument('--eps', type=float, default=0.02, help='概率夹取下限（防止 0/1 导致梯度消失）')
    return p.parse_args()


def main():
    args = parse_args()
    if args.masks_path:
        out = process_one_masks_png(args.masks_path, n_cols=args.n_cols, threshold=args.threshold,
                                    close_radius=args.close_radius, small_obj_min=args.small_obj_min,
                                    pad=args.pad, tau=args.tau, gamma=args.gamma, d_max=args.d_max, eps=args.eps)
        if not out:
            print('[WARN] 未生成新拼图。请检查 masks_path 与 n_cols 是否正确。')
        else:
            print('输出：', out)
        return

    outs = process_datasets(args.roots, args.datasets, n_cols=args.n_cols,
                            threshold=args.threshold, close_radius=args.close_radius,
                            small_obj_min=args.small_obj_min, pad=args.pad,
                            tau=args.tau, gamma=args.gamma, d_max=args.d_max, eps=args.eps)
    if outs:
        print('生成的拼图：')
        for pth in outs:
            print('  ', pth)
    else:
        print('[WARN] 未生成任何新拼图。请检查输入路径与 val_masks.png 是否存在。')


if __name__ == '__main__':
    main()