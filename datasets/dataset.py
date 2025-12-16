# # datasets/dataset.py
# import os
# import torch
# from torch.utils.data import Dataset
# import numpy as np
# from utils.io import find_file_by_basename, open_image, open_mask, pil_to_numpy, palette_to_ids
# # simplest transform function: resize + to_tensor (user can replace with albumentations)
# from PIL import Image
#
# def resize_image(img_pil, size):
#     return img_pil.resize(size, Image.BILINEAR)
#
# def resize_mask(mask_pil, size):
#     return mask_pil.resize(size, Image.NEAREST)
#
# class BasenameSegDataset(Dataset):
#     """
#     Dataset expects:
#       - root/dataset_name/images/
#       - root/dataset_name/masks/
#       - root/dataset_name/train.txt (each line basename without ext)
#     Returns:
#       - image: torch.float32 tensor, shape (C,H,W), values in [0,1]
#       - mask:  torch.long  tensor, shape (H,W), values in {0,1}  <-- 注意这里是 long 类型，用于 CrossEntropy
#       - base:  basename string
#     """
#     def __init__(self, dataset_dir, split='train', img_size=None, max_samples=None):
#         self.dataset_dir = dataset_dir
#         self.images_dir = os.path.join(dataset_dir, 'images')
#         self.masks_dir = os.path.join(dataset_dir, 'masks')
#         list_file = os.path.join(dataset_dir, f'{split}.txt')
#         if not os.path.isfile(list_file):
#             raise FileNotFoundError(f"split file not found: {list_file}")
#         with open(list_file, encoding='utf-8') as f:
#             basenames = [os.path.splitext(l.strip())[0] for l in f if l.strip()]
#         if max_samples:
#             basenames = basenames[:max_samples]
#         self.basenames = basenames
#         self.img_size = tuple(img_size) if img_size is not None else None
#
#     def __len__(self):
#         return len(self.basenames)
#
#     def __getitem__(self, idx):
#         base = self.basenames[idx]
#         img_path = find_file_by_basename(self.images_dir, base)
#         mask_path = find_file_by_basename(self.masks_dir, base)
#         if img_path is None or mask_path is None:
#             raise FileNotFoundError(f"Cannot find img/mask for basename {base}: img={img_path} mask={mask_path}")
#         pil_img = open_image(img_path)
#         pil_mask = open_mask(mask_path)
#         if pil_img is None or pil_mask is None:
#             raise RuntimeError(f"Failed to open img or mask for {base}")
#
#         if self.img_size:
#             pil_img = resize_image(pil_img, self.img_size)
#             pil_mask = resize_mask(pil_mask, self.img_size)
#
#         img_np = pil_to_numpy(pil_img)                # HWC, RGB, uint8
#         mask_np = palette_to_ids(pil_mask)           # HxW (could be indices or L converted), dtype depends on PIL -> numpy
#
#         # --- normalize image to float32 CHW 0..1
#         img = torch.from_numpy(img_np.transpose(2,0,1)).float() / 255.0
#
#         # --- convert mask to binary {0,1}
#         # Use threshold >=128 so it's robust to 0/255 or slight artifacts
#         mask_arr = np.array(mask_np)                  # H x W, numpy array
#         mask_bin = (mask_arr >= 128).astype(np.uint8) # now values {0,1}
#
#         # Return mask as long for CrossEntropy (shape H x W)
#         mask = torch.from_numpy(mask_bin).long()
#
#         return img, mask, base
#
#         # -------------------------
#         # If you prefer to use BCEWithLogitsLoss (single-channel), return mask as float with channel:
#         # mask_float = torch.from_numpy(mask_bin.astype(np.float32)).unsqueeze(0)  # shape (1,H,W)
#         # return img, mask_float, base
#         # And then in training use BCEWithLogitsLoss on model outputs of shape (N,1,H,W).


# datasets/dataset.py
import os
from torch.utils.data import Dataset
from utils.io import find_file_by_basename, open_image, open_mask
from PIL import Image

# 直接导入 transforms 中的函数（不做 try/except）
from datasets.transforms import apply_pipeline, default_train_pipeline, default_val_pipeline

class BasenameSegDataset(Dataset):
    """
    Minimal dataset that **does not** perform tensorization / normalization.
    这些工作必须由 datasets.transforms 中的 pipeline 完成（推荐使用 Albumentations 的 ToTensorV2）。
    返回:
      - image: (C,H,W) torch.Tensor  --- pipeline 应返回 tensor
      - mask : (H,W) torch.Tensor      --- pipeline 应返回 long/int 类型的 mask
      - base : basename string
    要点:
      - 如果你构造该类时不传 pipeline，则会使用默认的 train/val pipeline（default_*_pipeline）。
      - 本类不再对 pipeline 的返回值做任何转换或缩放，直接返回 apply_pipeline 的输出。
    """
    def __init__(self, dataset_dir, split='train', img_size=None, max_samples=None, pipeline=None, mean=None, std=None):
        self.dataset_dir = dataset_dir
        self.images_dir = os.path.join(dataset_dir, 'images')
        self.masks_dir = os.path.join(dataset_dir, 'masks')
        list_file = os.path.join(dataset_dir, f'{split}.txt')
        if not os.path.isfile(list_file):
            raise FileNotFoundError(f"split file not found: {list_file}")
        with open(list_file, encoding='utf-8') as f:
            basenames = [os.path.splitext(l.strip())[0] for l in f if l.strip()]
        if max_samples:
            basenames = basenames[:max_samples]
        self.basenames = basenames
        self.img_size = tuple(img_size) if img_size is not None else None
        self.mean = mean
        self.std = std

        # pipeline selection: 如果没有显式传入 pipeline，使用 transforms 中的默认 pipeline（train / val）
        if pipeline is not None:
            self.pipeline = pipeline
        else:
            if split == 'train':
                self.pipeline = default_train_pipeline(self.img_size, mean=self.mean, std=self.std) if self.img_size is not None else default_train_pipeline(mean=self.mean, std=self.std)
            else:
                self.pipeline = default_val_pipeline(self.img_size, mean=self.mean, std=self.std) if self.img_size is not None else default_val_pipeline(mean=self.mean, std=self.std)

        # 明确指出：本类假定 pipeline 会返回已经张量化的结果
        if self.pipeline is None:
            raise RuntimeError("No pipeline available: dataset expects transforms pipeline to be provided (use default_*_pipeline or supply pipeline).")

    def __len__(self):
        return len(self.basenames)

    def __getitem__(self, idx):
        base = self.basenames[idx]
        img_path = find_file_by_basename(self.images_dir, base)
        mask_path = find_file_by_basename(self.masks_dir, base)
        if img_path is None or mask_path is None:
            raise FileNotFoundError(f"Cannot find img/mask for basename {base}: img={img_path} mask={mask_path}")

        pil_img = open_image(img_path)   # 应返回 PIL.Image (RGB)
        pil_mask = open_mask(mask_path)  # 应返回 PIL.Image (L/palette)

        if pil_img is None or pil_mask is None:
            raise RuntimeError(f"Failed to open img or mask for {base}")

        # 关键点：不做本地转换，直接调用 transforms.apply_pipeline
        # apply_pipeline 应返回 (img_tensor, mask_tensor)
        img_t, mask_t = apply_pipeline(self.pipeline, pil_img, pil_mask)

        # 直接返回 pipeline 的结果（不进行额外处理）
        # img类型：img <class 'torch.Tensor'> torch.Size([3, 512, 512]) dtype torch.float32
        # mask类型：mask <class 'torch.Tensor'> torch.Size([512, 512]) dtype torch.int64
        # base：是txt文件里面的名字，比如ISIC_0015219
        return img_t, mask_t, base





