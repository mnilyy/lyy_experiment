# test_engine_validate.py
"""
Integration test for validate_one_epoch + visualize + metrics integration.

This script constructs a tiny synthetic dataloader and a deterministic model,
then calls validate_one_epoch(...) and checks outputs:
 - validate returns sensible loss/dice/time and writes CSV (logs/test_val/val_metrics_epoch.csv)
 - overlays saved (logs/test_val/val_overlays.png) if visualization enabled
 - per-sample dice values match expectations (we create a model that predicts masks exactly)
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn import BCEWithLogitsLoss

# Change these imports if your project paths differ
from trainers.engine import validate_one_epoch

# Synthetic Dataset: returns (img_tensor, mask_tensor, basename)
class SyntheticSegDataset(Dataset):
    def __init__(self, imgs, masks, basenames):
        # imgs: list of HxWx3 uint8 or float arrays (we'll convert to tensor CHW float 0..1)
        # masks: list of HxW binary arrays (0/1)
        self.imgs = imgs
        self.masks = masks
        self.basenames = basenames

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        img = self.imgs[idx]
        mask = self.masks[idx]
        # convert to tensor
        img_t = torch.from_numpy(np.array(img).astype(np.float32).transpose(2,0,1) / 255.0)  # C,H,W float 0..1
        mask_t = torch.from_numpy(np.array(mask).astype(np.int64))  # H,W long (0/1)
        return img_t, mask_t, self.basenames[idx]

def build_synthetic_data():
    # make 4 small 64x64 samples
    imgs = []
    masks = []
    names = []
    for i in range(4):
        # gray background
        img = np.ones((64,64,3), dtype=np.uint8) * 200
        # create simple mask: square offset by i
        mask = np.zeros((64,64), dtype=np.uint8)
        y0 = 10 + (i%2)*5
        x0 = 10 + (i//2)*5
        mask[y0:y0+20, x0:x0+20] = 1
        imgs.append(img)
        masks.append(mask)
        names.append(f"synthetic_{i}")
    return imgs, masks, names

# Deterministic model: returns logits that match the mask (perfect prediction)
class PerfectPredictor(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        # x shape (N,3,H,W). We'll produce logits = mask*10 - (1-mask)*10
        # But dataset does not give mask to model; instead we embed mask in channel 0 of input for test.
        # Simpler: we'll expect x contains original image; but we'll create a variant of dataset where
        # we put mask into the alpha channel. For simplicity here we hack: assume input first channel encodes mask.
        # To keep it simple, we will read mask from x[:,0] > 0.5
        mask_approx = (x[:,0,:,:] > 0.5).float()  # only valid for how we prepare x below
        logits = (mask_approx * 10.0).unsqueeze(1)  # shape (N,1,H,W)
        return logits

def prepare_loader(batch_size=2):
    imgs, masks, names = build_synthetic_data()
    # To make PerfectPredictor work (reads mask from channel 0), we pack mask info into the first channel:
    # create an input where channel 0 contains the mask (0/1), channels 1-2 contain gray
    imgs_packed = []
    for img, mask in zip(imgs, masks):
        img_f = img.astype(np.float32) / 255.0
        ch0 = mask.astype(np.float32)  # 0/1
        # combine: [mask, gray, gray]
        gray = np.mean(img_f, axis=2)
        arr = np.stack([ch0, gray, gray], axis=-1)
        arr_uint8 = (arr * 255.0).astype(np.uint8)
        imgs_packed.append(arr_uint8)
    ds = SyntheticSegDataset(imgs_packed, masks, names)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    return loader

def run_test():
    device = torch.device('cpu')
    loader = prepare_loader(batch_size=2)
    model = PerfectPredictor().to(device)
    loss_fn = BCEWithLogitsLoss()

    out_dir = 'logs/test_val'
    # ensure clean
    if os.path.exists(out_dir):
        import shutil
        shutil.rmtree(out_dir)

    # call validate_one_epoch with compute_slow_metrics=False for speed
    res = validate_one_epoch(model, device, loader, loss_fn,
                             n_save=0, out_dir=out_dir, compute_slow_metrics=False, max_visualize=4)

    print("validate_one_epoch returned:", res)
    # check CSV exists
    csv_path = os.path.join(out_dir, 'val_metrics_epoch.csv')
    if not os.path.exists(csv_path):
        print("ERROR: CSV not found at", csv_path)
        return 1
    else:
        print("CSV written:", csv_path)
        # print first 10 lines
        with open(csv_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        print("CSV head:\n", "".join(lines[:8]))

    # check overlay exists
    overlay_path = os.path.join(out_dir, 'val_overlays.png')
    if os.path.exists(overlay_path):
        print("Overlay saved:", overlay_path)
    else:
        print("Overlay NOT found (this is OK if max_visualize==0).")

    # Load CSV and check dice values: since model predicts mask exactly (we constructed it that way),
    # dice for each sample should be very close to 1.0
    import numpy as np
    arr = np.genfromtxt(csv_path, delimiter=',', dtype=str, encoding='utf-8', skip_header=1)
    dice_vals = arr[:,1].astype(float)
    print("dice values:", dice_vals)
    # Expect all dice values near 1.0 (>=0.99)
    if np.all(dice_vals >= 0.99):
        print("PASS: dice values are near 1.0 as expected for perfect predictor.")
        return 0
    else:
        print("FAIL: some dice values are low:", dice_vals)
        return 2

if __name__ == '__main__':
    code = run_test()
    if code == 0:
        print("TEST PASSED")
    else:
        print("TEST FAILED - code", code)
    exit(code)
