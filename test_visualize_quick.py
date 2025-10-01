# test_visualize_quick.py
import numpy as np
from eval.visualize import save_overlay_grid

# make 4 dummy RGB images and masks
imgs = []
gts = []
preds = []
for i in range(4):
    img = np.zeros((128,128,3), dtype=np.uint8)
    img[...,0] = 60 + i*40  # vary red
    imgs.append(img)
    gt = np.zeros((128,128), dtype=np.uint8)
    pred = np.zeros((128,128), dtype=np.uint8)
    # draw rectangles
    gt[30:80, 30:80] = 1
    pred[35:85, 35:85] = 1 if i%2==0 else 0
    gts.append(gt)
    preds.append(pred)

save_overlay_grid(imgs, gts, preds, 'tmp_overlay.png', n_cols=2)
print("wrote tmp_overlay.png")
