# 文件名: tools/detect_alb_signatures.py
# 用法: 在项目根运行： python tools/detect_alb_signatures.py
# 或者： python -c "import albumentations as A; print(A.__version__)"
import importlib
import traceback

def try_rrc_form(h, w):
    import albumentations as A
    ok = []
    errors = {}
    # try size=(h,w)
    try:
        A.RandomResizedCrop(size=(h, w), scale=(0.8,1.0), ratio=(0.75,1.33), p=0.0)
        ok.append("size=(h,w)")
    except Exception as e:
        errors["size=(h,w)"] = repr(e)
    # try height=..., width=...
    try:
        A.RandomResizedCrop(height=h, width=w, scale=(0.8,1.0), ratio=(0.75,1.33), p=0.0)
        ok.append("height=..., width=...")
    except Exception as e:
        errors["height=..., width=..."] = repr(e)
    # try positional (h, w)
    try:
        A.RandomResizedCrop(h, w, scale=(0.8,1.0), ratio=(0.75,1.33), p=0.0)
        ok.append("positional (h,w)")
    except Exception as e:
        errors["positional (h,w)"] = repr(e)

    return ok, errors

def try_resize_form(h, w):
    import albumentations as A
    ok = []
    errors = {}
    # try Resize(height=..., width=...)
    try:
        A.Resize(height=h, width=w)
        ok.append("Resize(height=..., width=...)")
    except Exception as e:
        errors["Resize(height=..., width=...)"] = repr(e)
    # try Resize(h,w)
    try:
        A.Resize(h, w)
        ok.append("Resize(h,w)")
    except Exception as e:
        errors["Resize(h,w)"] = repr(e)
    # try Resize(size=(h,w))
    try:
        A.Resize(size=(h,w))
        ok.append("Resize(size=(h,w))")
    except Exception as e:
        errors["Resize(size=(h,w))"] = repr(e)
    return ok, errors

def main():
    h, w = 256, 256
    try:
        import albumentations as A
        print("albumentations version:", getattr(A, "__version__", "unknown"))
    except Exception as e:
        print("无法导入 albumentations，请先安装：pip install albumentations")
        print("错误：", e)
        return

    print("检测 RandomResizedCrop 签名...")
    ok_rrc, err_rrc = try_rrc_form(h, w)
    print("  可用签名 (RandomResizedCrop):", ok_rrc)
    for k in err_rrc:
        if k not in ok_rrc:
            print(f"   - {k} 报错: {err_rrc[k]}")

    print("\n检测 Resize 签名...")
    ok_resize, err_resize = try_resize_form(h, w)
    print("  可用签名 (Resize):", ok_resize)
    for k in err_resize:
        if k not in ok_resize:
            print(f"   - {k} 报错: {err_resize[k]}")

    # Decide recommended forms:
    # prefer size=(h,w) for RRC, else height,width, else positional
    recommended_rrc = None
    if "size=(h,w)" in ok_rrc:
        recommended_rrc = "size=(h,w)"
    elif "height=..., width=..." in ok_rrc:
        recommended_rrc = "height=width"
    elif "positional (h,w)" in ok_rrc:
        recommended_rrc = "positional"
    else:
        recommended_rrc = "none"

    recommended_resize = None
    if "Resize(height=..., width=...)" in ok_resize:
        recommended_resize = "height_width"
    elif "Resize(h,w)" in ok_resize:
        recommended_resize = "positional"
    elif "Resize(size=(h,w))" in ok_resize:
        recommended_resize = "size_tuple"
    else:
        recommended_resize = "none"

    print("\n*** 推荐使用 (RRC, Resize):", recommended_rrc, ",", recommended_resize)
    print("根据上面的推荐，把 transforms.py 中的 default_train_pipeline/default_val_pipeline 替换成相应的实现（我会提供三种实现供你选）")

if __name__ == '__main__':
    main()
