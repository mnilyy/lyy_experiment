# datasets/transforms.py
"""
数据增强模块（针对 albumentations 2.0.8）
说明：
 - 本文件假定你已经安装 albumentations（例如你环境中为 2.0.8）。
 - 不再做多重版本适配判断：使用你本机已验证可用的调用签名：
     RandomResizedCrop(size=(h,w), ...)
     Resize(height=h, width=w)
 - 设计风格：每个变换是一个 factory（一个函数一个功能），
   pipeline 由这些变换按顺序组合而成（A.Compose）。
 - mask 保持二值，albumentations 会自动对 mask 使用 nearest 插值，
   并保证 image/mask 的同步几何变换。
 - 使用 ImageNet 的 mean/std 作为默认 Normalize 参数（你之前同意）。
"""

from typing import List, Any, Tuple
import numpy as np
import torch

# 强制使用 albumentations（2.0.8）
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ---------- 小工具 ----------
def _to_hw(img_size):
    """标准化 img_size 输入：None / int / (h,w) -> 返回 (h,w) 或 None"""
    if img_size is None:
        return None
    if isinstance(img_size, int):
        return (img_size, img_size)
    if isinstance(img_size, (list, tuple)) and len(img_size) == 2:
        return (int(img_size[0]), int(img_size[1]))
    raise ValueError("img_size 必须为 None, int 或 长度为2的 tuple/list")

# ---------- 单个变换工厂（一个函数一个功能） ----------
def A_HFlip(p: float = 0.5):
    """水平翻转（image + mask）"""
    return A.HorizontalFlip(p=p)

def A_VFlip(p: float = 0.0):
    """垂直翻转（image + mask）"""
    return A.VerticalFlip(p=p)

def A_RandomResizedCrop(h: int, w: int, scale=(0.8, 1.0), ratio=(0.75, 1.33), p: float = 0.7):
    """
    随机裁剪并缩放到目标大小（image + mask）。
    注意：针对 albumentations 2.0.8 我们使用 size=(h,w) 的签名。
    """
    return A.RandomResizedCrop(size=(h, w), scale=scale, ratio=ratio, p=p)

def A_Resize(h: int, w: int):
    """确定性 resize（image 用双线性插值，mask 用 nearest，albumentations 内部处理）。"""
    return A.Resize(height=h, width=w)

def A_RandomRotate90(p: float = 0.3):
    """随机 90 度倍数旋转（image + mask）"""
    return A.RandomRotate90(p=p)

def A_ShiftScaleRotate(shift_limit=0.0, scale_limit=0.1, rotate_limit=15, p: float = 0.5):
    """平移/缩放/旋转组合（小幅度）"""
    return A.ShiftScaleRotate(shift_limit=shift_limit, scale_limit=scale_limit,
                              rotate_limit=rotate_limit, p=p, border_mode=0)

def A_GaussNoise(p: float = 0.2):
    """添加高斯噪声（仅 image）"""
    # return A.GaussNoise(var_limit=(10.0, 50.0), p=p)
    return A.GaussNoise(p=p)

def A_ColorJitter(p: float = 0.3):
    """颜色扰动（亮度/对比度/饱和度/色相）"""
    # albumentations 的 ColorJitter 接受默认参数即可
    return A.ColorJitter(p=p)

def A_RandomGamma(p: float = 0.2):
    """随机 gamma 变换"""
    return A.RandomGamma(p=p)

def A_Blur_or_Noise(p: float = 0.2):
    """模糊或噪声的组合"""
    return A.OneOf([A.MotionBlur(blur_limit=3), A.MedianBlur(3), A.Blur(3)], p=p)

def A_CoarseDropout(max_holes=8, max_height=32, max_width=32, p: float = 0.3):
    """
    粗糙抠洞（在 image 上抠洞，mask 对应区域会变为 0）
    注意：对医学任务谨慎使用
    """
    return A.CoarseDropout(max_holes=max_holes, max_height=max_height, max_width=max_width, p=p)

def A_Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)):
    """
    标准化。albumentations 的 Normalize 接受 mean/std（ImageNet 风格），
    它会把输入从 [0,255] -> float 并使用 mean/std 做归一化（与 torchvision 一致的效果）。
    """
    return A.Normalize(mean=mean, std=std)

def A_ToTensorV2():
    """把 numpy -> torch.Tensor (C,H,W)，同时把 mask 变成 tensor（H,W）"""
    return ToTensorV2()

# ---------- pipeline 构造与应用 ----------
def build_pipeline_from_list(transforms_list: List[Any]):
    """
    将若干 albumentations transform 对象按顺序 compose 成 pipeline。
    注意：transforms_list 中元素应为 albumentations 的 transform（A.*），
    最后请确保包含 Normalize() 与 ToTensorV2()（或等价流程）。
    返回 A.Compose(...) 对象（调用方式： out = pipeline(image=img_np, mask=mask_np)）。
    """
    return A.Compose(transforms_list, additional_targets={'mask': 'mask'})

def apply_pipeline(pipeline, pil_img, pil_mask):
    """
    执行 pipeline（albumentations.Compose）并返回标准化的 torch 张量：
      - img_tensor: torch.float32, (C,H,W), 已归一化（依据 Normalize）
      - mask_tensor: torch.long, (H,W), 二值 {0,1}
    说明：
      - 输入应为 PIL.Image（或可转换为 numpy 的对象），函数会把它们转换为 numpy 后交给 albumentations。
      - albumentations 的 ToTensorV2 会把 image -> torch.Tensor(C,H,W, float)，mask -> torch.Tensor(H,W)
    """
    # 将 PIL -> numpy
    img_np = np.array(pil_img)      # HWC uint8
    mask_np = np.array(pil_mask)    # HW (或 HWC, 但 alb 会处理)
    out = pipeline(image=img_np, mask=mask_np)
    img_o = out['image']
    mask_o = out['mask']

    # 确保类型：如果 ToTensorV2 已经把 image 转为 tensor，则保持
    if isinstance(img_o, np.ndarray):
        # 作为兜底：将 HWC(uint8) -> CHW float 0..1
        img_o = torch.from_numpy(img_o).permute(2,0,1).float() / 255.0
    # mask -> long, 若 mask 是 np.ndarray（H,W）
    if isinstance(mask_o, np.ndarray):
        mask_o = torch.from_numpy(mask_o).long()
    else:
        mask_o = mask_o.long()

    # 对 mask 做二值化保护（保证只有 0/1）
    # 有时 mask 可能是 0/255 或带轻微噪点，这里用 >=128 做阈值以保证二值性
    if mask_o.max() > 1:
        mask_o = (mask_o >= 128).long()
    else:
        mask_o = mask_o.long()

    return img_o, mask_o

# ---------- 默认训练/验证流水线（为你的 albumentations 2.0.8 量身定制） ----------
def default_train_pipeline(img_size=None):
    """
    默认训练流水线（适用于 albumentations==2.0.8）
    步骤（按顺序）：
      1) RandomResizedCrop(size=(h,w), ...) ：对大图先随机裁剪并缩放到目标尺度（保留更多原图信息）
      2) Horizontal flip / rotate90 / noise / photometric jitter 等随机增强（只作用于 image）
      3) Resize 确保输出精确为目标 (h,w)（兜底）
      4) Normalize（ImageNet mean/std）
      5) ToTensorV2 -> 返回 torch.Tensor
    说明：
      - 我们在 RandomResizedCrop 中使用 size=(h,w)（这是 albumentations 2.0.8 推荐的签名）
      - 使用 ToTensorV2 使得输出直接适配训练网络（C,H,W float），mask 为 (H,W) long
    """
    hw = _to_hw(img_size) or (512, 512)
    h, w = hw
    seq = [
        A_RandomResizedCrop(h, w, scale=(0.8, 1.0), ratio=(0.75, 1.33), p=0.7),
        A_HFlip(p=0.5),
        A_RandomRotate90(p=0.3),
        A_GaussNoise(p=0.2),
        A_OneOf := A.OneOf([A.ColorJitter(), A_RandomGamma()]) if False else None  # placeholder (不会被执行)
        # 上面只为代码风格演示；下面用实际组合
    ]
    # 为了清晰不使用占位符，直接写实际 seq：
    seq = [
        A_RandomResizedCrop(h, w, scale=(0.8, 1.0), ratio=(0.75, 1.33), p=0.7),
        A_HFlip(p=0.5),
        A_RandomRotate90(p=0.3),
        A_GaussNoise(p=0.2),
        A.OneOf([A_ColorJitter(p=0.3), A_RandomGamma(p=0.2)], p=0.3),
        # 兜底 resize 确保输出尺寸
        A_Resize(h, w),
        A_Normalize(mean=(0.0,0.0,0.0),std=(1.0,1.0,1.0)),   # ImageNet mean/std
        A_ToTensorV2()
    ]
    return build_pipeline_from_list(seq)

def default_val_pipeline(img_size=(512,512)):
    """
    验证/测试流水线（确定性）： Resize -> Normalize -> ToTensorV2
    注意：输出尺寸为 img_size 指定值
    """
    hw = _to_hw(img_size) or (512,512)
    h, w = hw
    seq = [
        A_Resize(h, w),
        A_Normalize(mean=(0.0,0.0,0.0),std=(1.0,1.0,1.0)),
        A_ToTensorV2()
    ]
    return build_pipeline_from_list(seq)

# End of file

