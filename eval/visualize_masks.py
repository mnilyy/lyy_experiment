"""
eval/visualize_masks.py

生成一个网格拼图：每个样本一个 cell，包含三张并排子图：
- 原图（RGB）
- GT 二值掩码图（黑白，白=前景）
- 预测二值掩码图（黑白，白=前景）

复用 eval/visualize.py 的图像归一化与网格布局思路，但不做彩色叠加，仅输出纯二值掩码图。
"""

from PIL import Image
import numpy as np
import os

from .visualize import _to_uint8_image


def _mask_binary_to_rgb(mask_np):
    """
    将 HxW 的二值掩码(0/1 或 0/255)转换为黑白 RGB 图像，白=前景。
    """
    arr = np.array(mask_np)
    if arr.ndim == 3:
        arr = arr[..., 0]
    # 归一化到 0 或 255
    maxv = arr.max() if arr.size > 0 else 0
    if maxv <= 1:
        arr = (arr.astype(np.uint8) * 255)
    else:
        arr = arr.astype(np.uint8)
        arr = np.where(arr > 0, 255, 0).astype(np.uint8)
    img_l = Image.fromarray(arr, mode='L')
    return img_l.convert('RGB')


def save_masks_grid(imgs, gts, preds, out_path, n_cols=4, titles=None):
    """
    保存包含三列（原图、GT掩码、预测掩码）的网格拼图。
    - imgs: list/ndarray of N HxWx3 或 (C,H,W) 图像，支持 float/uint8
    - gts: list/ndarray of N HxW 二值掩码
    - preds: list/ndarray of N HxW 二值掩码
    - out_path: 输出 PNG 路径
    - n_cols: 每行包含的样本数量
    - titles: 可选标题列表（在每个 cell 左上角标注）
    返回：out_path
    """
    assert len(imgs) == len(gts) == len(preds), "imgs/gts/preds must have same length"
    N = len(imgs)
    if N == 0:
        raise ValueError("No images to save.")

    sample_images = []
    for i in range(N):
        img = _to_uint8_image(imgs[i])
        gt_mask_img = _mask_binary_to_rgb(gts[i])
        pred_mask_img = _mask_binary_to_rgb(preds[i])

        w, h = img.shape[1], img.shape[0]
        combined = Image.new('RGB', (w * 3, h))
        combined.paste(Image.fromarray(img), (0, 0))
        combined.paste(gt_mask_img, (w, 0))
        combined.paste(pred_mask_img, (2 * w, 0))
        sample_images.append(combined)

    n_cols = int(n_cols)
    n_rows = int(np.ceil(N / n_cols))
    cell_w, cell_h = sample_images[0].size
    grid = Image.new('RGB', (cell_w * n_cols, cell_h * n_rows), color=(255, 255, 255))

    for idx, cell in enumerate(sample_images):
        r = idx // n_cols
        c = idx % n_cols
        grid.paste(cell, (c * cell_w, r * cell_h))

    if titles:
        # 轻量需求：在每个 cell 左上角标注标题
        from PIL import ImageDraw, ImageFont
        draw = ImageDraw.Draw(grid)
        try:
            font = ImageFont.load_default()
        except Exception:
            font = None
        for idx, t in enumerate(titles):
            if idx >= n_cols:
                break
            x = idx * cell_w + 5
            y = 5
            draw.text((x, y), str(t), fill=(0, 0, 0), font=font)

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    grid.save(out_path)
    return out_path