# eval/visualize.py
# Utilities to create overlays of segmentation masks on images and save a grid.
# Depends only on Pillow and numpy.
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import os

def _to_uint8_image(img):
    """
    Accept several formats and return HxWx3 uint8 numpy array.
    - img can be numpy array (C,H,W) or (H,W,C) or torch tensor (handled upstream).
    - Values in img can be in [0,1], [0,255], or [-1,1].
    """
    arr = np.array(img)
    # If channel-first (C,H,W)
    if arr.ndim == 3 and arr.shape[0] in (1,3):
        arr = arr.transpose(1,2,0)
    # If grayscale, convert to 3 channels
    if arr.ndim == 2:
        arr = np.stack([arr]*3, axis=-1)
    # Now arr should be H x W x C
    if arr.dtype == np.uint8:
        return arr
    # float-like: rescale
    arr = arr.astype(np.float32)
    mn, mx = arr.min(), arr.max()
    if mn < -0.1 and mx <= 1.0:
        # likely in [-1,1]
        arr = (arr + 1.0) * 127.5
    elif mx <= 1.0:
        # likely in [0,1]
        arr = arr * 255.0
    # else: assume already in 0..255 but maybe float
    arr = np.clip(arr, 0, 255)
    return arr.astype(np.uint8)

def overlay_mask_on_image(img_np, mask_np, color=(255,0,0), alpha=0.4):
    """
    Overlay a binary mask on an RGB image.
    - img_np: HxWx3 uint8 OR floats (0..1 or -1..1). Will be converted.
    - mask_np: HxW, values 0/1 or 0/255. Nonzero considered foreground.
    - color: RGB tuple for overlay color.
    - alpha: transparency of color overlay (0..1)
    Returns: PIL.Image RGB
    """
    img_arr = _to_uint8_image(img_np)
    h,w,_ = img_arr.shape
    mask = np.array(mask_np)
    if mask.ndim == 3:
        # if mask accidentally has channel dim, squeeze
        mask = mask[...,0]
    mask_bin = (mask != 0).astype(np.uint8) * 255  # 0 or 255
    img = Image.fromarray(img_arr).convert('RGBA')

    # create colored overlay image
    color_img = Image.new('RGBA', (w,h), color + (0,))
    mask_img = Image.fromarray(mask_bin).convert('L')
    # create a colored layer where mask is present, with alpha
    colored_layer = Image.composite(Image.new('RGBA', (w,h), color + (int(255*alpha),)), Image.new('RGBA', (w,h)), mask_img)
    # composite: put colored_layer over original img where mask is true
    out = Image.alpha_composite(img, colored_layer)
    return out.convert('RGB')

def save_overlay_grid(imgs, gts, preds, out_path, n_cols=4, titles=None):
    """
    Save grid of comparisons. Each sample produces three columns:
      [original | gt-overlay | pred-overlay]
    - imgs: list/ndarray of N HxWx3 images (uint8 or floats)
    - gts: list/ndarray of N HxW binary masks (0/1 or 0/255)
    - preds: list/ndarray of N HxW binary masks
    - out_path: file path to save PNG
    - n_cols: number of sample columns (each column contains the 3 images horizontally)
    - titles: optional list of strings for a small title row (ignored if None)
    Returns: out_path
    """
    assert len(imgs) == len(gts) == len(preds), "imgs/gts/preds must have same length"
    N = len(imgs)
    if N == 0:
        raise ValueError("No images to save.")

    # prepare per-sample combined images
    sample_images = []
    for i in range(N):
        img = _to_uint8_image(imgs[i])
        gt = np.array(gts[i]).astype(np.uint8)
        pred = np.array(preds[i]).astype(np.uint8)
        gt_overlay = overlay_mask_on_image(img, gt, color=(0,255,0), alpha=0.5)
        pred_overlay = overlay_mask_on_image(img, pred, color=(255,0,0), alpha=0.45)

        # paste original, gt_overlay, pred_overlay side-by-side
        w,h = img.shape[1], img.shape[0]
        combined = Image.new('RGB', (w*3, h))
        combined.paste(Image.fromarray(img), (0,0))
        combined.paste(gt_overlay, (w,0))
        combined.paste(pred_overlay, (w*2,0))
        sample_images.append(combined)

    # grid layout
    n_cols = int(n_cols)
    n_rows = int(np.ceil(N / n_cols))
    cell_w, cell_h = sample_images[0].size
    grid = Image.new('RGB', (cell_w * n_cols, cell_h * n_rows), color=(255,255,255))

    for idx, cell in enumerate(sample_images):
        r = idx // n_cols
        c = idx % n_cols
        grid.paste(cell, (c * cell_w, r * cell_h))

    # Optionally add titles row (simple)
    if titles:
        # naive: draw titles at top-left of each sample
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
            draw.text((x,y), t, fill=(0,0,0), font=font)

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    grid.save(out_path)
    return out_path

def save_individual_overlays(imgs, gts, preds, basenames, out_dir, prefix='overlay'):
    """
    Save each sample overlay as separate PNG using its basename.
    """
    os.makedirs(out_dir, exist_ok=True)
    for i, base in enumerate(basenames):
        img = imgs[i]
        gt = gts[i]
        pred = preds[i]
        over = overlay_mask_on_image(img, gt, color=(0,255,0), alpha=0.5)
        over = overlay_mask_on_image(np.array(over), pred, color=(255,0,0), alpha=0.45)
        fname = f"{prefix}_{base}.png"
        out_path = os.path.join(out_dir, fname)
        Image.fromarray(np.array(over)).save(out_path)
