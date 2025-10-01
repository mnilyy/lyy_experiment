# scripts/test_transforms_local.py
import sys, os
import traceback
from PIL import Image
import numpy as np
import torch

# import pipeline from your project
try:
    from datasets.transforms import default_train_pipeline, default_val_pipeline, apply_pipeline, build_pipeline_from_list, A_Resize
except Exception as e:
    print("ERROR: 无法导入 datasets.transforms，检查 albumentations 是否安装以及文件是否替换正确。")
    traceback.print_exc()
    sys.exit(2)

def make_rgb_pil(w,h):
    arr = np.random.randint(0,256, size=(h,w,3), dtype=np.uint8)
    return Image.fromarray(arr)

def make_gray_pil(w,h):
    arr = np.random.randint(0,256, size=(h,w), dtype=np.uint8)
    return Image.fromarray(arr)

def make_palette_mask(w,h):
    # 制造 palette 模式（'P'）单通道 mask，随机包含 0/255 两类
    arr = np.random.choice([0,255], size=(h,w), p=[0.8,0.2]).astype(np.uint8)
    img = Image.fromarray(arr, mode='L').convert('P')
    # create simple palette (black, red)
    palette = []
    palette += [0,0,0]  # idx 0 -> black
    palette += [255,0,0] # idx 1 -> red (unused probably)
    palette += [0,255,0] # ...
    # pad palette to 768 length
    palette = (palette + [0]*768)[:768]
    img.putpalette(palette)
    return img

def test_pipeline_on_pair(pipeline, pil_img, pil_mask, name="test", expect_hw=None):
    try:
        img_t, mask_t = apply_pipeline(pipeline, pil_img, pil_mask)
    except Exception as e:
        print(f"[{name}] APPLY FAILED: exception during apply_pipeline:")
        traceback.print_exc()
        return False

    # checks
    ok = True
    # img type
    if not isinstance(img_t, torch.Tensor):
        print(f"[{name}] FAIL: img_t not a torch.Tensor but {type(img_t)}")
        ok = False
    else:
        if img_t.dim() != 3:
            print(f"[{name}] FAIL: img_t dim != 3 (C,H,W) got shape {tuple(img_t.shape)}")
            ok = False
        else:
            C,H,W = img_t.shape
            # dtype
            if not img_t.is_floating_point():
                print(f"[{name}] WARN: img_t is not float (dtype={img_t.dtype})")
            # check finite
            if not torch.isfinite(img_t).all():
                print(f"[{name}] FAIL: img_t contains non-finite values")
                ok = False
            # optionally check range: if Normalize in pipeline, values may be outside [0,1]
    # mask checks
    if not isinstance(mask_t, torch.Tensor):
        print(f"[{name}] FAIL: mask_t not a torch.Tensor but {type(mask_t)}")
        ok = False
    else:
        if mask_t.dim() == 3 and mask_t.shape[0] == 1:
            mask_flat = mask_t.squeeze(0)
        else:
            mask_flat = mask_t
        if mask_flat.dim() != 2:
            print(f"[{name}] FAIL: mask not 2D after squeeze, got shape {tuple(mask_t.shape)}")
            ok = False
        else:
            # check integer type
            if not torch.is_floating_point(mask_flat) and mask_flat.dtype not in (torch.int64, torch.int32, torch.uint8):
                print(f"[{name}] WARN: mask dtype unexpected: {mask_flat.dtype}")
            # check values are integers & reasonable (0/1 or 0..255)
            vals = torch.unique(mask_flat)
            vals_list = vals.cpu().numpy().tolist()
            if all((v in (0,1) or v in (0,255)) for v in vals_list):
                pass
            else:
                # still acceptable (multi-class), but warn
                print(f"[{name}] NOTE: mask contains values: {vals_list} (may be multi-class)")

    # shape expectation
    if expect_hw is not None and isinstance(img_t, torch.Tensor):
        C,H,W = img_t.shape
        if (H,W) != expect_hw:
            print(f"[{name}] FAIL: expected output HW {expect_hw} but got {(H,W)}")
            ok = False

    if ok:
        print(f"[{name}] OK: img shape {tuple(img_t.shape)} dtype={img_t.dtype}, mask shape {tuple(mask_t.shape)} dtype={mask_t.dtype}")
    return ok

def main():
    all_ok = True
    # pipelines
    train_pipe = default_train_pipeline((256,256))
    val_pipe = default_val_pipeline((128,128))

    # synthetic pairs
    pairs = []
    pairs.append( (make_rgb_pil(400,300), make_gray_pil(400,300), "RGB+GRAY (400x300)") )
    pairs.append( (make_rgb_pil(800,600), make_gray_pil(800,600), "RGB+GRAY (800x600)") )
    pairs.append( (make_rgb_pil(512,512), make_gray_pil(512,512), "RGB+GRAY (512x512)") )
    pairs.append( (make_rgb_pil(2000,1500), make_gray_pil(2000,1500), "Large RGB+GRAY (2000x1500)") )
    pairs.append( (make_rgb_pil(400,300), make_palette_mask(400,300), "RGB+PALETTE") )
    pairs.append( (make_rgb_pil(300,400), make_palette_mask(300,400), "RGB+PALETTE-vert") )

    print("=== Running default_train_pipeline tests (expect output 256x256) ===")
    for img_p, mask_p, name in pairs:
        ok = test_pipeline_on_pair(train_pipe, img_p, mask_p, name=f"train:{name}", expect_hw=(256,256))
        all_ok = all_ok and ok

    print("\n=== Running default_val_pipeline tests (expect output 128x128) ===")
    for img_p, mask_p, name in pairs[:4]:
        ok = test_pipeline_on_pair(val_pipe, img_p, mask_p, name=f"val:{name}", expect_hw=(128,128))
        all_ok = all_ok and ok

    # test custom pipeline without ToTensorV2 -> ensure apply_pipeline still converts correctly
    print("\n=== Testing custom pipeline WITHOUT ToTensorV2 (should still produce tensors) ===")
    try:
        # build minimal pipeline but intentionally omit ToTensorV2
        custom_seq = [A_Resize(64,64)]
        custom_pipe = build_pipeline_from_list(custom_seq)
        ok = test_pipeline_on_pair(custom_pipe, make_rgb_pil(100,80), make_gray_pil(100,80), name="custom_no_tensor", expect_hw=(64,64))
        all_ok = all_ok and ok
    except Exception as e:
        print("custom pipeline creation failed:", e)
        traceback.print_exc()
        all_ok = False

    if all_ok:
        print("\nALL TRANSFORM TESTS PASSED")
        sys.exit(0)
    else:
        print("\nSOME TRANSFORM TESTS FAILED (see messages above).")
        sys.exit(3)

if __name__ == '__main__':
    main()
