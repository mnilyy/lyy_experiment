# metrics/metrics.py
"""
Compute common segmentation metrics:
- dice_binary / dice_batch
- iou_binary / iou_batch
- hausdorff95 (symmetric, uses surface points + KDTree)
- assd (average symmetric surface distance)

API:
  dice = dice_binary(pred, gt)
  iou = iou_binary(pred, gt)
  hd95 = hausdorff95(pred, gt)
  assd_val = assd(pred, gt)
  summary = evaluate_batch(preds, gts)  # preds/gts are arrays (N,H,W) or lists
"""
import numpy as np

try:
    from scipy.spatial import cKDTree
    from scipy.ndimage import binary_erosion
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False

EPS = 1e-6

def _to_numpy(x):
    if hasattr(x, 'cpu'):
        x = x.detach().cpu().numpy()
    return np.array(x)

# ----------------------
# Dice & IoU (binary)
# ----------------------
def dice_binary(pred, target, eps=EPS):
    """
    pred, target: binary arrays (H,W) or flattened 1D arrays
    returns scalar dice
    """
    p = _to_numpy(pred).astype(bool).ravel()
    t = _to_numpy(target).astype(bool).ravel()
    if p.size == 0 or t.size == 0:
        # define dice: if both empty -> 1.0, else -> 0.0
        if p.size == 0 and t.size == 0:
            return 1.0
        return 0.0
    inter = np.logical_and(p, t).sum()
    denom = p.sum() + t.sum()
    return float((2.0 * inter + eps) / (denom + eps))

def iou_binary(pred, target, eps=EPS):
    p = _to_numpy(pred).astype(bool).ravel()
    t = _to_numpy(target).astype(bool).ravel()
    if p.size == 0 or t.size == 0:
        if p.size == 0 and t.size == 0:
            return 1.0
        return 0.0
    inter = np.logical_and(p, t).sum()
    union = np.logical_or(p, t).sum()
    return float((inter + eps) / (union + eps))

def dice_batch(preds, targets):
    """
    preds, targets: arrays shape (N,H,W) or lists of 2D arrays
    returns np.array of shape (N,) with per-sample dice
    """
    preds = _to_numpy(preds)
    targets = _to_numpy(targets)
    if preds.ndim == 2:
        preds = preds[None, ...]
        targets = targets[None, ...]
    N = preds.shape[0]
    out = np.zeros(N, dtype=float)
    for i in range(N):
        out[i] = dice_binary(preds[i], targets[i])
    return out

def iou_batch(preds, targets):
    preds = _to_numpy(preds)
    targets = _to_numpy(targets)
    if preds.ndim == 2:
        preds = preds[None, ...]
        targets = targets[None, ...]
    N = preds.shape[0]
    out = np.zeros(N, dtype=float)
    for i in range(N):
        out[i] = iou_binary(preds[i], targets[i])
    return out

# ----------------------
# Surface extraction
# ----------------------
def _surface_voxels(mask):
    """
    Return coordinates of surface pixels (rows of (y,x) coords).
    surface = mask & ~eroded(mask)
    """
    if not SCIPY_AVAILABLE:
        raise RuntimeError("scipy is required for surface extraction (install scipy).")
    mask = _to_numpy(mask).astype(bool)
    if mask.sum() == 0:
        return np.zeros((0,2), dtype=int)
    # use a 3x3 structure for erosion (2D)
    struct = np.ones((3,3), dtype=bool)
    eroded = binary_erosion(mask, structure=struct, iterations=1)
    surface = np.logical_and(mask, ~eroded)
    coords = np.argwhere(surface)  # (row, col)
    return coords

# ----------------------
# HD95 & ASSD
# ----------------------
def _surface_distances(a_mask, b_mask):
    """
    Compute distances from surface points of a_mask to nearest surface point of b_mask.
    Returns 1D array of distances (float) for each surface point in a_mask.
    This version is robust to SciPy versions: tries to use parallel 'workers' or 'n_jobs'
    if supported, otherwise falls back to single-threaded query.
    """
    if not SCIPY_AVAILABLE:
        raise RuntimeError("scipy is required for hausdorff/assd (install scipy).")
    a_surf = _surface_voxels(a_mask)
    b_surf = _surface_voxels(b_mask)
    if a_surf.size == 0:
        return np.array([])  # no surface points
    if b_surf.size == 0:
        # per common practice, return array of infinities (caller will handle)
        return np.full((a_surf.shape[0],), np.inf, dtype=float)
    # use KDTree for nearest neighbor lookup
    tree = cKDTree(b_surf)
    # Try various keyword names for parallel workers depending on SciPy version
    try:
        # newer SciPy: 'workers' argument
        dists, _ = tree.query(a_surf, k=1, workers=-1)
    except TypeError:
        try:
            # older attempts / some builds: 'n_jobs'
            dists, _ = tree.query(a_surf, k=1, n_jobs=-1)
        except TypeError:
            # fallback: single-threaded call (always supported)
            dists, _ = tree.query(a_surf, k=1)
    return dists

def hausdorff95(pred, target):
    """
    Symmetric Hausdorff 95 percentile between binary pred and target.
    - If both masks empty -> return 0.0
    - If one empty -> return np.inf
    """
    pred = _to_numpy(pred).astype(bool)
    target = _to_numpy(target).astype(bool)
    if pred.sum() == 0 and target.sum() == 0:
        return 0.0
    if pred.sum() == 0 or target.sum() == 0:
        return np.inf

    d_pred_to_gt = _surface_distances(pred, target)
    d_gt_to_pred = _surface_distances(target, pred)
    # if either contains inf (due to missing surface), handle
    if np.isinf(d_pred_to_gt).any() or np.isinf(d_gt_to_pred).any():
        return np.inf
    # 95th percentile in each direction, then take max
    hd95_a = np.percentile(d_pred_to_gt, 95)
    hd95_b = np.percentile(d_gt_to_pred, 95)
    return float(max(hd95_a, hd95_b))

def assd(pred, target):
    """
    Average symmetric surface distance:
    ASSD = ( sum(distances from pred surface to gt surface) + sum(distances from gt surface to pred surface) ) /
           (num_points_pred_surface + num_points_gt_surface)
    If both empty -> 0.0; if one empty -> inf
    """
    pred = _to_numpy(pred).astype(bool)
    target = _to_numpy(target).astype(bool)
    if pred.sum() == 0 and target.sum() == 0:
        return 0.0
    if pred.sum() == 0 or target.sum() == 0:
        return np.inf

    d_pred_to_gt = _surface_distances(pred, target)
    d_gt_to_pred = _surface_distances(target, pred)
    # handle inf
    if np.isinf(d_pred_to_gt).any() or np.isinf(d_gt_to_pred).any():
        return np.inf
    sum_dist = d_pred_to_gt.sum() + d_gt_to_pred.sum()
    n = d_pred_to_gt.size + d_gt_to_pred.size
    if n == 0:
        return np.inf
    return float(sum_dist / n)

# ----------------------
# Batch evaluate helper
# ----------------------
def evaluate_batch(preds, gts, metrics=('dice','iou','hd95','assd')):
    """
    preds, gts: arrays of shape (N,H,W) or lists. preds/gts should be binary (0/1).
    metrics: tuple containing any of 'dice','iou','hd95','assd'
    Returns: dict mapping metric -> np.array of per-sample values, plus 'summary' (mean/std/median)
    """
    preds = _to_numpy(preds)
    gts = _to_numpy(gts)
    if preds.ndim == 2:
        preds = preds[None, ...]
        gts = gts[None, ...]
    N = preds.shape[0]
    out = {}
    for m in metrics:
        vals = np.zeros(N, dtype=float)
        if m == 'dice':
            for i in range(N):
                vals[i] = dice_binary(preds[i], gts[i])
        elif m == 'iou':
            for i in range(N):
                vals[i] = iou_binary(preds[i], gts[i])
        elif m == 'hd95':
            if not SCIPY_AVAILABLE:
                raise RuntimeError("scipy required for hd95")
            for i in range(N):
                vals[i] = hausdorff95(preds[i], gts[i])
        elif m == 'assd':
            if not SCIPY_AVAILABLE:
                raise RuntimeError("scipy required for assd")
            for i in range(N):
                vals[i] = assd(preds[i], gts[i])
        else:
            raise ValueError("unknown metric: "+str(m))
        out[m] = vals
        out[f'{m}_summary'] = {
            'mean': float(np.nanmean(vals[np.isfinite(vals)])) if np.any(np.isfinite(vals)) else np.nan,
            'std': float(np.nanstd(vals[np.isfinite(vals)])) if np.any(np.isfinite(vals)) else np.nan,
            'median': float(np.nanmedian(vals[np.isfinite(vals)])) if np.any(np.isfinite(vals)) else np.nan,
            'n': int(N)
        }
    return out
