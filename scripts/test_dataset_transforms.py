#!/usr/bin/env python3
"""
验证 datasets/transforms.py 与 datasets/dataset.py 的脚本：
 - 检查单样本 shape/dtype/掩码值
 - 检查 DataLoader batch 输出
 - 检查 build_pipeline_from_list + apply_pipeline 在无 ToTensorV2 情况下也能返回 tensor
"""
import sys
import argparse
import traceback
from PIL import Image
import numpy as np
import torch
from torch.utils.data import DataLoader

def make_palette_mask(w,h):
    arr = np.random.choice([0,255], size=(h,w), p=[0.8,0.2]).astype(np.uint8)
    img = Image.fromarray(arr, mode='L').convert('P')
    palette = []
    palette += [0,0,0]
    palette += [255,0,0]
    palette = (palette + [0]*768)[:768]
    img.putpalette(palette)
    return img

def make_rgb_pil(w,h):
    arr = np.random.randint(0,256, size=(h,w,3), dtype=np.uint8)
    return Image.fromarray(arr)

def fail(msg):
    print("ERROR:", msg)
    sys.exit(2)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/ISIC2018', help='dataset folder to test (dataset_dir)')
    p.add_argument('--split', default='train', help='split to test (train/test)')
    p.add_argument('--n_samples', type=int, default=10)
    p.add_argument('--img_size', type=int, default=512)
    p.add_argument('--batch_size', type=int, default=4)
    args = p.parse_args()

    # imports from project (may raise if modules missing)
    try:
        from datasets.dataset import BasenameSegDataset
        from datasets.transforms import default_train_pipeline, default_val_pipeline, apply_pipeline, build_pipeline_from_list
        # also try to import A_Resize if provided
        try:
            from datasets.transforms import A_Resize
        except Exception:
            A_Resize = None
    except Exception:
        traceback.print_exc()
        fail("无法导入 datasets.dataset 或 datasets.transforms —— 检查文件路径和 pythonpath（需在项目根运行）")

    print("Using dataset:", args.data, "split:", args.split, "img_size:", args.img_size)

    # 1) 单样本检查
    ds = BasenameSegDataset(args.data, split=args.split, img_size=(args.img_size, args.img_size))
    n_check = min(args.n_samples, len(ds))
    print(f"Dataset length: {len(ds)}. Checking first {n_check} samples...")

    for i in range(n_check):
        try:
            img, mask, base = ds[i]
        except Exception as e:
            traceback.print_exc()
            fail(f"读取样本失败 index={i}: {e}")

        # img checks
        if not isinstance(img, torch.Tensor):
            fail(f"样本{i}({base}) img 不是 torch.Tensor 而是 {type(img)}")
        if img.dtype != torch.float32:
            fail(f"样本{i}({base}) img dtype 不是 float32，而是 {img.dtype}")
        if img.dim() != 3:
            fail(f"样本{i}({base}) img 维度不是 3 (C,H,W)，而是 shape={tuple(img.shape)}")
        if img.shape[0] not in (1,3,4):
            print(f"[WARN] 样本{i}({base}) img 通道数为 {img.shape[0]}（非 1/3/4）")

        # mask checks
        if not isinstance(mask, torch.Tensor):
            fail(f"样本{i}({base}) mask 不是 torch.Tensor 而是 {type(mask)}")
        if mask.dtype not in (torch.int64, torch.int32, torch.uint8):
            print(f"[WARN] 样本{i}({base}) mask dtype={mask.dtype}（应该为 int/long/uint8）")
        if mask.dim() != 2:
            fail(f"样本{i}({base}) mask 不是二维 (H,W)，而是 shape={tuple(mask.shape)}")
        # check mask unique values
        vals = torch.unique(mask).cpu().numpy().tolist()
        vals_set = set(int(v) for v in vals)
        allowed = [{0,1}, {0,255}, {0}, {1}, {255}]
        if not any(vals_set <= s for s in allowed):
            print(f"[ERROR] 样本{i}({base}) mask 包含非预期值 {vals_set}，应为 0/1 或 0/255")
            fail("掩码值检查失败")

    print("Single-sample checks passed.")

    # 2) DataLoader batch check
    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=2, pin_memory=True, shuffle=False)
    try:
        batch = next(iter(loader))
    except Exception as e:
        traceback.print_exc()
        fail(f"DataLoader 取 batch 失败: {e}")

    imgs_b, masks_b, bases_b = batch
    if not isinstance(imgs_b, torch.Tensor) or not isinstance(masks_b, torch.Tensor):
        fail("DataLoader 返回的 batch imgs/masks 不是 tensor")
    if imgs_b.dim() != 4:
        fail(f"batch imgs 维度不是 4 (B,C,H,W)，而是 {tuple(imgs_b.shape)}")
    if masks_b.dim() != 3:
        fail(f"batch masks 维度不是 3 (B,H,W)，而是 {tuple(masks_b.shape)}")
    print("Batch check passed. batch imgs shape:", imgs_b.shape, "batch masks shape:", masks_b.shape)

    # 3) apply_pipeline/build_pipeline_from_list 自测（custom pipeline without ToTensorV2）
    print("Testing build_pipeline_from_list + apply_pipeline (no ToTensorV2 case)...")
    try:
        if A_Resize is not None:
            custom_pipe = build_pipeline_from_list([A_Resize(args.img_size, args.img_size)])
        else:
            # fallback: try building with Resize factory name if available
            custom_pipe = build_pipeline_from_list([build_pipeline_from_list])  # unlikely; will fail and be caught
    except Exception as e:
        # try alternative: if A_Resize not available attempt small Resize via build list produced by default_val_pipeline
        try:
            custom_pipe = build_pipeline_from_list([ (lambda im, m: (im.resize((args.img_size,args.img_size)), m.resize((args.img_size,args.img_size)))) ])
        except Exception as e2:
            traceback.print_exc()
            fail("无法构造 custom pipeline 用于兼容性测试")

    # test apply_pipeline on synthetic PIL pair
    pil_img = make_rgb_pil(100,80)
    pil_mask = make_palette_mask(100,80)
    try:
        img_t, mask_t = apply_pipeline(custom_pipe, pil_img, pil_mask)
    except Exception as e:
        traceback.print_exc()
        fail(f"apply_pipeline(custom_pipe, pil) 抛出异常: {e}")

    if not isinstance(img_t, torch.Tensor) or not isinstance(mask_t, torch.Tensor):
        fail("apply_pipeline 返回的 img_t 或 mask_t 不是 tensor（需要 ToTensor 兼容）")

    if img_t.dim() != 3 or mask_t.dim() not in (2,3):
        fail(f"apply_pipeline 返回的形状异常 img {tuple(img_t.shape)} mask {tuple(mask_t.shape)}")

    print("apply_pipeline compatibility test passed.")

    print("\nALL TRANSFORMS & DATASET CHECKS PASSED ✅")
    print(f"Checked {n_check} samples and one batch of size {args.batch_size}.")
    sys.exit(0)


if __name__ == '__main__':
    main()
