import matplotlib.pyplot as plt
import numpy as np

# 假设 img (3,H,W) float, mask (H,W) long, 且 pipeline 使用了 A.Normalize with default mean/std
img_np = img.cpu().numpy().transpose(1,2,0)  # H W C
# 如果用了 albumentations.Normalize with mean/std，反归一化（根据你 pipeline 的 mean/std 修改）
mean = np.array([0.485, 0.456, 0.406])
std  = np.array([0.229, 0.224, 0.225])
img_disp = (img_np * std) + mean
img_disp = np.clip(img_disp, 0, 1)

plt.figure(figsize=(6,6))
plt.imshow(img_disp)
plt.imshow(mask.cpu().numpy(), alpha=0.4, cmap='Reds')  # 半透明叠加
plt.title(base)
plt.axis('off')
plt.show()
