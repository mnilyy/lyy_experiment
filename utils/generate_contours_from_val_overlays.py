#!/usr/bin/env python3
"""
utils/generate_contours_from_val_overlays.py

任务：
- 读取 checkpoints_amp_ddp/<dataset>/val/val_overlays.png（由 eval.visualize.save_overlay_grid 生成的拼图）。
- 该拼图每个样本是一格 cell，cell 宽度为 3*w，高度为 h，包含三张并排子图：原图、GT 叠加（绿）、预测叠加（红）。
- 从每个 cell 的第三张预测叠加子图中提取预测掩码（视为伪标签），进行形态学清理（填孔、轻微闭合），生成黑白轮廓图（白=轮廓，黑=其他）。
- 输出新的拼图文件：在原三列基础上追加第四列（轮廓），保存到同级目录下的 val_overlays_with_contours.png。

依赖：Pillow、numpy（可选：scikit-image、scipy；若不可用，将使用简易的 numpy/PIL 方案作为回退）。
"""

import os
import argparse
from typing import Tuple, Optional, List

import numpy as np
from PIL import Image

# 可选依赖：scikit-image / scipy；若不可用，回退到简易实现
_HAVE_SKIMAGE = False
_HAVE_SCIPY = False
try:
    from skimage.morphology import remove_small_objects, remove_small_holes, disk, binary_closing, binary_dilation, binary_erosion
    _HAVE_SKIMAGE = True
except Exception:
    _HAVE_SKIMAGE = False
try:
    from scipy.ndimage import binary_fill_holes
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False


def _load_png(path: str) -> Optional[Image.Image]:
    try:
        return Image.open(path).convert('RGB')
    except Exception:
        return None


def _split_grid(img: Image.Image, n_cols: int) -> List[Image.Image]:
    """
    将整张拼图切分为若干 cell（逐行、逐列）。
    - 已知列数 n_cols，先取 cell_w = W // n_cols。
    - 由于 save_overlay_grid 的 cell 宽高为 (3*w, h)，多数情况下 w==h（数据集经统一缩放），因此近似 cell_h = round(cell_w/3)。
    - 若 H 不能被该 cell_h 整除，则回退为按可能的行数整除寻找。
    """
    W, H = img.size
    cell_w = W // n_cols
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
        for r in range(1, 128):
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
    # 容错：若不能整除，取近似
    if w <= 0:
        w = max(1, int(round(cw / 3.0)))
    orig = cell.crop((0, 0, w, ch))
    gt = cell.crop((w, 0, 2 * w, ch))
    pred = cell.crop((2 * w, 0, 3 * w, ch))
    return orig, gt, pred


def _extract_pred_mask_from_overlay(orig: Image.Image, pred_overlay: Image.Image,
                                    red_ratio_thr: float = 0.60,
                                    delta_r_thr: int = 40,
                                    delta_gb_thr: int = 25) -> np.ndarray:
    """
    从第三列预测叠加图中解析红色叠加区域为预测掩码。
    - 使用两种证据融合：
      1) 颜色比率：R/(R+G+B) > red_ratio_thr（红色主导）
      2) 与原图差分：R_pred - R_orig > delta_r_thr 或 (G_orig - G_pred)+(B_orig - B_pred) > delta_gb_thr
    返回：二值 numpy 数组 HxW，dtype=np.uint8，取值 {0,1}
    """
    A = np.array(pred_overlay).astype(np.int16)
    O = np.array(orig).astype(np.int16)
    R, G, B = A[..., 0], A[..., 1], A[..., 2]
    Ro, Go, Bo = O[..., 0], O[..., 1], O[..., 2]

    S = np.clip(R + G + B, 1, 765)
    red_ratio = R / S
    cond_ratio = red_ratio > red_ratio_thr

    dR = R - Ro
    dG = Go - G  # 绿色降低
    dB = Bo - B  # 蓝色降低
    cond_diff = (dR > delta_r_thr) | ((dG + dB) > delta_gb_thr)

    mask = (cond_ratio & cond_diff).astype(np.uint8)
    return mask


def _fill_holes(mask_bin: np.ndarray) -> np.ndarray:
    """填充掩码中的内部孔洞。返回 np.uint8 {0,1}。"""
    if _HAVE_SCIPY:
        filled = binary_fill_holes(mask_bin.astype(bool)).astype(np.uint8)
        return filled
    # 简易回退：使用 PIL 的 flood fill 近似（从边界作为背景，填充取反）
    h, w = mask_bin.shape
    # 构造带边框的图，加一圈 0，避免边缘泄漏
    pad = np.pad(mask_bin, 1, mode='constant', constant_values=0)
    img = Image.fromarray((pad * 255).astype(np.uint8), mode='L')
    # Flood fill 从 (0,0) 背景起
    try:
        Image.Image.floodfill(img, (0, 0), 128, thresh=10)
    except Exception:
        # 某些 Pillow 版本无 floodfill，回退到原始
        return mask_bin.astype(np.uint8)
    arr = np.array(img)
    # 背景被标记为 128，其余保持 0/255
    # 孔洞是原来 0 且不与边界连通的区域 => 不是 128 的 0 都视为孔洞，填为 1
    holes = (arr == 0)
    out = (mask_bin | holes).astype(np.uint8)
    return out


def _closing(mask_bin: np.ndarray, radius: int = 2) -> np.ndarray:
    """轻微闭合操作（膨胀后腐蚀），平滑细缝。返回 np.uint8 {0,1}。"""
    if _HAVE_SKIMAGE:
        se = disk(radius)
        closed = binary_closing(mask_bin.astype(bool), se).astype(np.uint8)
        return closed
    # 简易回退：用均值卷积近似闭合
    k = int(max(1, radius))
    size = 2 * k + 1
    # 构造盒滤核
    kernel = np.ones((size, size), dtype=np.float32)
    conv = _convolve2d(mask_bin.astype(np.float32), kernel)
    # 若邻域内有足够前景像素，则视为填充（阈值为半数）
    thr = 0.5 * kernel.sum()
    filled = (conv >= thr).astype(np.uint8)
    # 再做一次同样操作作为腐蚀近似（稳定边缘）
    conv2 = _convolve2d(filled.astype(np.float32), kernel)
    eroded_like = (conv2 >= thr).astype(np.uint8)
    return eroded_like


def _disk_struct(radius: int) -> np.ndarray:
    size = max(1, 2 * int(radius) + 1)
    y, x = np.ogrid[-size//2+1:size//2+1, -size//2+1:size//2+1]
    rsq = x * x + y * y
    r = (radius if radius >= 0 else 0)
    return (rsq <= r * r).astype(np.uint8)


def _binary_dilation(mask_bin: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask_bin.astype(np.uint8)
    if _HAVE_SKIMAGE:
        se = disk(radius)
        return binary_dilation(mask_bin.astype(bool), se).astype(np.uint8)
    kernel = _disk_struct(radius)
    conv = _convolve2d(mask_bin.astype(np.float32), kernel.astype(np.float32))
    return (conv > 0.0).astype(np.uint8)


def _binary_erosion(mask_bin: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask_bin.astype(np.uint8)
    if _HAVE_SKIMAGE:
        se = disk(radius)
        return binary_erosion(mask_bin.astype(bool), se).astype(np.uint8)
    kernel = _disk_struct(radius)
    conv = _convolve2d(mask_bin.astype(np.float32), kernel.astype(np.float32))
    thr = float(kernel.sum()) - 1e-6
    return (conv >= thr).astype(np.uint8)


# --- numpy 简易连通域过滤（无 skimage 时的回退） ---
def _remove_small_components_numpy(mask_bin: np.ndarray, min_size: int) -> np.ndarray:
    if not isinstance(min_size, int) or min_size <= 0:
        return mask_bin.astype(np.uint8)
    h, w = mask_bin.shape
    visited = np.zeros_like(mask_bin, dtype=np.uint8)
    out = mask_bin.copy().astype(np.uint8)

    def neighbors(y, x):
        for dy, dx in ((1,0),(-1,0),(0,1),(0,-1)):
            ny, nx = y+dy, x+dx
            if 0 <= ny < h and 0 <= nx < w:
                yield ny, nx

    for y in range(h):
        for x in range(w):
            if mask_bin[y, x] and not visited[y, x]:
                # BFS 收集该连通域
                q = [(y, x)]
                visited[y, x] = 1
                comp = [(y, x)]
                while q:
                    cy, cx = q.pop(0)
                    for ny, nx in neighbors(cy, cx):
                        if mask_bin[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = 1
                            q.append((ny, nx))
                            comp.append((ny, nx))
                if len(comp) < min_size:
                    # 清除该连通域
                    for (py, px) in comp:
                        out[py, px] = 0
    return out.astype(np.uint8)


def _convolve2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """简易 2D 卷积（无 padding，使用边界镜像）。"""
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode='reflect')
    out = np.zeros_like(img, dtype=np.float32)
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            region = padded[i:i + kh, j:j + kw]
            out[i, j] = float((region * kernel).sum())
    return out


def _make_contour(mask_bin: np.ndarray, thickness: int = 15) -> np.ndarray:
    """
    生成厚度为 thickness 的闭合轮廓：
    - 先对闭合后的 mask 做轻度腐蚀得到内部，边界为 mask - eroded。
    - 再对边界做膨胀以获得指定厚度。
    返回 np.uint8 {0,255}。
    """
    # 先使用半径1的腐蚀得到单像素边界近似
    eroded1 = _binary_erosion(mask_bin, radius=1)
    boundary = (mask_bin & (~eroded1)).astype(np.uint8)
    # 再膨胀到目标厚度（近似以半径 thickness//2）
    rad = max(1, int(round(thickness / 2.0)))
    thick = _binary_dilation(boundary, radius=rad)
    return (thick.astype(np.uint8) * 255)


def process_one_overlay_png(png_path: str, n_cols: int = 4,
                            close_radius: int = 8,
                            small_obj_min: int = 900,
                            contour_width: int = 15) -> Optional[str]:
    """
    读取一个拼图 PNG，解析每个样本的预测叠加，生成轮廓列，输出新的拼图。
    返回输出路径或 None（失败）。
    """
    img = _load_png(png_path)
    if img is None:
        print(f"[WARN] 无法打开拼图：{png_path}")
        return None

    # 切分为 cell
    cells = _split_grid(img, n_cols=n_cols)
    # 推断每行 cell 的高度（统一）：
    # 直接从第一格尺寸读取
    if not cells:
        print(f"[WARN] 文件中没有 cell：{png_path}")
        return None
    cell_w, cell_h = cells[0].size

    new_cells = []
    for ci, cell in enumerate(cells):
        # 将 cell 切成三张子图
        orig, gt, pred = _split_cell_into_subimages(cell)

        # 从预测叠加中提取掩码
        mask = _extract_pred_mask_from_overlay(orig, pred)

        # 形态学清理：增大闭合并确保完全闭合；填孔；去小噪
        mask2 = _closing(mask, radius=close_radius)           # 先闭合裂缝
        mask3 = _fill_holes(mask2)                             # 填充所有内部孔洞，确保无内环
        # 再次闭合以稳定边界（可选）
        mask4 = _closing(mask3, radius=max(1, close_radius // 2))
        # 去除小连通域（阈值为 900 像素 = 30x30 以下）
        if _HAVE_SKIMAGE and small_obj_min and small_obj_min > 0:
            try:
                mask4 = remove_small_objects(mask4.astype(bool), min_size=small_obj_min).astype(np.uint8)
            except Exception:
                pass
        else:
            # 简易回退：计算连通域面积并过滤（4连通近似）
            mask4 = _remove_small_components_numpy(mask4, min_size=small_obj_min)

        # 生成加厚的闭合轮廓图（黑白）
        contour = _make_contour(mask4, thickness=contour_width)
        contour_img = Image.fromarray(contour, mode='L').convert('RGB')

        # 拼接新 cell：原三列 + 轮廓列
        w3 = orig.size[0]
        combined = Image.new('RGB', (w3 * 4, orig.size[1]))
        combined.paste(orig, (0, 0))
        combined.paste(gt, (w3, 0))
        combined.paste(pred, (2 * w3, 0))
        combined.paste(contour_img, (3 * w3, 0))
        new_cells.append(combined)

    # 组装新网格
    n_rows = int(np.ceil(len(new_cells) / n_cols))
    cell_w_new, cell_h_new = new_cells[0].size
    grid_new = Image.new('RGB', (cell_w_new * n_cols, cell_h_new * n_rows), color=(255, 255, 255))
    for idx, cell in enumerate(new_cells):
        r = idx // n_cols
        c = idx % n_cols
        grid_new.paste(cell, (c * cell_w_new, r * cell_h_new))

    out_path = os.path.join(os.path.dirname(png_path), 'val_overlays_with_contours.png')
    try:
        grid_new.save(out_path)
        print(f"[OK] 生成新拼图：{out_path}")
        return out_path
    except Exception as e:
        print(f"[ERR] 保存失败：{out_path} -> {e}")
        return None


def process_datasets(root: str, datasets: List[str], n_cols: int = 4,
                     close_radius: int = 8, small_obj_min: int = 900,
                     contour_width: int = 15) -> List[str]:
    """遍历数据集，处理各自的 val_overlays.png。返回成功生成的输出路径列表。"""
    outputs = []
    for ds in datasets:
        ov_path = os.path.join(root, ds, 'val', 'val_overlays.png')
        if not os.path.isfile(ov_path):
            print(f"[WARN] 缺少拼图文件：{ov_path}（跳过）")
            continue
        out = process_one_overlay_png(ov_path, n_cols=n_cols,
                                      close_radius=close_radius,
                                      small_obj_min=small_obj_min,
                                      contour_width=contour_width)
        if out:
            outputs.append(out)
    return outputs


def parse_args():
    p = argparse.ArgumentParser(description='从 val_overlays.png 生成轮廓列并保存新拼图')
    p.add_argument('--root', default='checkpoints_amp_ddp', help='包含各数据集子目录的根路径')
    p.add_argument('--datasets', nargs='+', default=['ISIC2018', 'Kvasir-SEG', 'CVC-ClinicDB', 'Kvasir-sessile', 'bladder'],
                   help='需要处理的数据集目录名（位于 root 下）')
    p.add_argument('--n_cols', type=int, default=4, help='原始拼图的样本列数（engine.py 中默认为 4）')
    p.add_argument('--close_radius', type=int, default=8, help='闭合操作半径（加大以填补缝隙）')
    p.add_argument('--small_obj_min', type=int, default=900, help='移除小连通域的最小像素阈值（例如 900≈30x30）')
    p.add_argument('--contour_width', type=int, default=15, help='轮廓厚度（像素）')
    return p.parse_args()


def main():
    args = parse_args()
    outs = process_datasets(args.root, args.datasets, n_cols=args.n_cols,
                           close_radius=args.close_radius,
                           small_obj_min=args.small_obj_min,
                           contour_width=args.contour_width)
    if outs:
        print("生成的拼图：")
        for p in outs:
            print("  ", p)
    else:
        print("[WARN] 未生成任何新拼图。请检查输入路径与 val_overlays.png 是否存在。")


if __name__ == '__main__':
    main()
