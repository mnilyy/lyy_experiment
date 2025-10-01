# utils/io.py
import os
from PIL import Image, ImageFile
import numpy as np

ImageFile.LOAD_TRUNCATED_IMAGES = True
IMG_EXTS = ['.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp']

def find_file_by_basename(dir_path, basename):
    """Return first path that exists for basename + known extension, or None."""
    if not os.path.isdir(dir_path):
        return None
    for ext in IMG_EXTS:
        p = os.path.join(dir_path, basename + ext)
        if os.path.exists(p):
            return p
    # fallback: case-insensitive search
    low = basename.lower()
    for fn in os.listdir(dir_path):
        name_noext = os.path.splitext(fn)[0].lower()
        if name_noext == low and os.path.splitext(fn)[1].lower() in IMG_EXTS:
            return os.path.join(dir_path, fn)
    return None

def open_image(path):
    """Open image as RGB PIL.Image (or return None on error)."""
    try:
        im = Image.open(path)
        im = im.convert('RGB')
        return im
    except Exception as e:
        return None

def open_mask(path):
    """Open mask as PIL.Image (preserve mode, caller decides conversion)."""
    try:
        im = Image.open(path)
        return im
    except Exception as e:
        return None

def pil_to_numpy(img):
    """PIL -> numpy HWC"""
    return np.array(img)

def palette_to_ids(pil_img):
    """
    If pil_img.mode == 'P' (palette), return a 2D numpy array of palette indices (0..255).
    Otherwise return pil_img converted to 'L' as numpy.
    """
    if pil_img.mode == 'P':
        return np.array(pil_img)  # indices
    else:
        # convert to L to get single-channel; note this may collapse RGB-coded labels unless you have a mapping
        return np.array(pil_img.convert('L'))
