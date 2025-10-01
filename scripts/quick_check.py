# # scripts/quick_check.py
# import os
# from datasets.dataset import BasenameSegDataset
# import torch
# import numpy as np
# from PIL import Image
#
# def save_overlay(img_t, mask_t, out_path):
#     # img_t: Tensor C,H,W float 0..1  ; mask_t: Tensor H,W long
#     img = (img_t.numpy().transpose(1,2,0) * 255).astype(np.uint8)
#     mask = mask_t.numpy().astype(np.uint8)
#     # colorize mask simple: mask>0 red
#     color = np.zeros_like(img)
#     color[:,:,0] = (mask > 0) * 255
#     overlay = (0.6 * img + 0.4 * color).clip(0,255).astype(np.uint8)
#     Image.fromarray(overlay).save(out_path)
#
# def quick_check(dataset_dir, n=20, img_size=(512,512), out_dir='quick_check_out'):
#     os.makedirs(out_dir, exist_ok=True)
#     ds = BasenameSegDataset(dataset_dir, split='train', img_size=img_size)
#     print("dataset len:", len(ds))
#     cnt = 0
#     for i in range(min(len(ds), n)):
#         img, mask, base = ds[i]
#         print(f"{i}: {base} | image {tuple(img.shape)} mask {tuple(mask.shape)} unique_mask_vals {torch.unique(mask)}")
#         save_overlay(img, mask, os.path.join(out_dir, f"{base}_ov.png"))
#         cnt += 1
#     print("saved overlays to", out_dir)
#
# # example usage:
# # quick_check(r"D:\desktop\... \data\ISIC2018", n=30, img_size=(512,512))

# from datasets.dataset import BasenameSegDataset
# # ds = BasenameSegDataset('data/ISIC2018', split='train', img_size=(512,512))
# ds = BasenameSegDataset('/home/lyy/my_projects/my_experiment/data/ISIC2018', split='train', img_size=(512,512))
# img, mask, base = ds[0]
# print(img.shape, img.dtype, img.min(), img.max())
# print(mask.shape, mask.dtype, mask.unique()[:10])

from datasets.dataset import BasenameSegDataset
ds = BasenameSegDataset('/home/lyy/my_projects/my_experiment/data/ISIC2018', split='train', img_size=(512,512))
for i in range(10):
    img, mask, base = ds[i]
    print(i, base, img.shape, img.dtype, float(img.min()), float(img.max()), mask.unique().tolist())
    import matplotlib.pyplot as plt
    import numpy as np

    # 假设 img (3,H,W) float, mask (H,W) long, 且 pipeline 使用了 A.Normalize with default mean/std
    img_np = img.cpu().numpy().transpose(1, 2, 0)  # H W C
    # 如果用了 albumentations.Normalize with mean/std，反归一化（根据你 pipeline 的 mean/std 修改）
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_disp = (img_np * std) + mean
    img_disp = np.clip(img_disp, 0, 1)

    plt.figure(figsize=(6, 6))
    plt.imshow(img_disp)
    plt.imshow(mask.cpu().numpy(), alpha=0.4, cmap='Reds')  # 半透明叠加
    plt.title(base)
    plt.axis('off')
    plt.show()