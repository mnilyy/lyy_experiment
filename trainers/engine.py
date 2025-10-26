# trainers/engine.py
import time
from tqdm import tqdm
import torch
from metrics.metrics import evaluate_batch
import csv
import os
import numpy as np
import torch.nn.functional as F
from eval.visualize import save_overlay_grid

def dice_score(pred, target, eps=1e-6):
    """
    Binary dice. pred and target are tensors (N,H,W) or (N,1,H,W) with 0/1 values or probabilities.
    If pred is float(prob), call with (pred>0.5).long() or pass probs and compute soft dice.
    This function computes mean dice over batch.
    """
    # ensure shape (N, H, W)
    if pred.dim() == 4:
        pred = pred.squeeze(1)
    if target.dim() == 4:
        target = target.squeeze(1)
    pred_f = pred.float()
    target_f = target.float()
    inter = (pred_f * target_f).view(pred.shape[0], -1).sum(dim=1)
    union = (pred_f + target_f).view(pred.shape[0], -1).sum(dim=1)
    dice = (2.0 * inter + eps) / (union + eps)
    return dice.mean().item()

def train_one_epoch(model, device, loader, optimizer, loss_fn, scaler=None, log_every=50):
    """
    Run a training epoch.
    - model: nn.Module
    - device: torch.device
    - loader: DataLoader -> yields (imgs, masks, basename)
    - optimizer: optimizer
    - loss_fn: callable (logits, targets) -> loss
    - scaler: torch.cuda.amp.GradScaler or None
    Returns: dict with avg_loss and avg_dice
    """
    model.train()
    running_loss = 0.0
    running_dice = 0.0
    n_batches = 0
    t0 = time.time()

    pbar = tqdm(enumerate(loader), total=len(loader), desc='train', ncols=120)
    for i, batch in pbar:
        imgs, masks, _ = batch
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)  # long (N,H,W)

        # prepare target for BCE: (N,1,H,W) float
        target = masks.unsqueeze(1).float()

        optimizer.zero_grad()
        if scaler is not None:
            with torch.amp.autocast('cuda'):
                logits = model(imgs)
                loss = loss_fn(logits, target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(imgs)
            loss = loss_fn(logits, target)
            loss.backward()
            optimizer.step()

        # compute dice on predictions (use probs)
        with torch.no_grad():
            if logits.shape[1] == 1:
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).long()
            else:
                preds = torch.argmax(logits, dim=1)  # (N,H,W)
            batch_dice = dice_score(preds, masks)

        running_loss += loss.item()
        running_dice += batch_dice
        n_batches += 1

        if (i + 1) % log_every == 0 or (i + 1) == len(loader):
            pbar.set_postfix({'loss': f"{running_loss / n_batches:.4f}",
                              'dice': f"{running_dice / n_batches:.4f}"})

    elapsed = time.time() - t0
    return {'loss': running_loss / max(1, n_batches), 'dice': running_dice / max(1, n_batches), 'time': elapsed}

@torch.no_grad()
def validate_one_epoch(model, device, loader, loss_fn, n_save=0, out_dir=None,
                       compute_slow_metrics=True, max_visualize=16):
    """
    Validation loop (no grads).
    - compute_slow_metrics: if True, compute hd95/assd (slower). If False only dice/iou.
    - max_visualize: how many samples to keep for overlay saving (0 = disable)
    - out_dir: directory to save CSV / overlays (if None, no files saved)
    Returns: dict with loss, dice, time, and metrics_summary (if computed)
    """
    model.eval()
    running_loss = 0.0
    running_dice = 0.0
    n_batches = 0
    t0 = time.time()

    # prepare CSV writer if out_dir specified
    os.makedirs(out_dir, exist_ok=True) if out_dir else None
    csv_path = os.path.join(out_dir, f'val_metrics_epoch.csv') if out_dir else None
    csv_file = open(csv_path, 'w', newline='', encoding='utf-8') if csv_path else None
    csv_writer = csv.writer(csv_file) if csv_file else None
    if csv_writer:
        csv_writer.writerow(['basename','dice','iou','hd95','assd'])  # hd95/assd may be 'inf' if undefined

    # for visualization, keep a small pool (sampled)
    vis_imgs = []
    vis_gts = []
    vis_preds = []
    vis_basenames = []

    pbar = tqdm(enumerate(loader), total=len(loader), desc='val', ncols=120)
    for i, batch in pbar:
        # expect batch to be (imgs, masks, basenames) — be flexible if basenames not provided
        if len(batch) == 3:
            imgs, masks, basenames = batch
        else:
            imgs, masks = batch[0], batch[1]
            basenames = [f'idx_{i}_{j}' for j in range(imgs.shape[0])]

        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)  # (N,H,W) long

        target = masks.unsqueeze(1).float()  # for loss
        logits = model(imgs)
        loss = loss_fn(logits, target)

        # get binary predictions (N,H,W) as uint8 on cpu
        if logits.shape[1] == 1:
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).long()  # shape (N,1,H,W)
            preds_np = preds.squeeze(1).detach().cpu().numpy().astype(np.uint8)
        else:
            preds = torch.argmax(logits, dim=1)  # (N,H,W)
            preds_np = preds.detach().cpu().numpy().astype(np.uint8)

        masks_np = masks.detach().cpu().numpy().astype(np.uint8)  # (N,H,W)

        # compute batch-level dice (fast) for progress display (mean over batch)
        batch_dice_vals = evaluate_batch(preds_np, masks_np, metrics=('dice','iou'))  # returns arrays + summaries
        # evaluate_batch returns arrays under keys 'dice' and 'iou'
        # batch-level mean:
        batch_dice_mean = float(np.mean(batch_dice_vals['dice']))

        # optionally compute slow metrics (hd95/assd) per batch
        if compute_slow_metrics:
            try:
                slow_vals = evaluate_batch(preds_np, masks_np, metrics=('hd95','assd'))
                # slow_vals['hd95'] is per-sample array
                batch_hd95 = slow_vals['hd95']
                batch_assd = slow_vals['assd']
            except Exception as e:
                # if scipy missing or error, fallback: mark as inf and continue
                print(f"[WARN] failed to compute hd95/assd for batch (continuing): {e}")
                batch_hd95 = np.array([np.inf] * preds_np.shape[0])
                batch_assd = np.array([np.inf] * preds_np.shape[0])
        else:
            batch_hd95 = np.array([np.nan] * preds_np.shape[0])
            batch_assd = np.array([np.nan] * preds_np.shape[0])

        # write per-sample metrics row-by-row to CSV if requested
        if csv_writer:
            for j, base in enumerate(basenames):
                d = float(batch_dice_vals['dice'][j])
                iou = float(batch_dice_vals['iou'][j])
                hd = batch_hd95[j]
                asd = batch_assd[j]

                # hd_out: finite -> float, inf -> 'inf', otherwise -> 'nan'
                if np.isfinite(hd):
                    hd_out = float(hd)
                elif np.isinf(hd):
                    hd_out = 'inf'
                else:
                    hd_out = 'nan'

                # asd_out: same logic
                if np.isfinite(asd):
                    asd_out = float(asd)
                elif np.isinf(asd):
                    asd_out = 'inf'
                else:
                    asd_out = 'nan'

                csv_writer.writerow([base, d, iou, hd_out, asd_out])

        # collect a few items for visualization (sample uniformly until max_visualize)
        if max_visualize > 0:
            # convert imgs to uint8 HWC (assumes imgs in 0..1 float or 0..255)
            imgs_cpu = imgs.detach().cpu().numpy()
            # imgs shape expected (N,C,H,W)
            # try to handle both 0..1 and 0..255 ranges robustly
            img_min, img_max = imgs_cpu.min(), imgs_cpu.max()
            if img_max <= 1.0:
                imgs_cpu = (imgs_cpu * 255.0).astype(np.uint8)
            else:
                imgs_cpu = imgs_cpu.astype(np.uint8)
            imgs_hwc = imgs_cpu.transpose(0,2,3,1)  # (N,H,W,C)
            # append until we reach max_visualize
            for j in range(imgs_hwc.shape[0]):
                if len(vis_imgs) < max_visualize:
                    vis_imgs.append(imgs_hwc[j])
                    vis_gts.append(masks_np[j])
                    vis_preds.append(preds_np[j])
                    vis_basenames.append(basenames[j])

        running_loss += loss.item()
        running_dice += batch_dice_mean
        n_batches += 1

        if (i + 1) % 50 == 0 or (i + 1) == len(loader):
            pbar.set_postfix({'val_loss': f"{running_loss / n_batches:.4f}",
                              'val_dice': f"{running_dice / n_batches:.4f}"})

    # close csv file
    if csv_file:
        csv_file.close()
        print("Saved per-sample validation CSV to:", csv_path)

    elapsed = time.time() - t0

    # compute overall summaries: if csv saved, you can read it later; we also compute summary here using evaluate_batch on collected vis if needed
    metrics_summary = None
    try:
        # optional: compute overall metrics by reading CSV or summarizing batches (simple approach: recompute on full set if memory allows)
        # Here we'll compute overall dice/iou summaries by reading the CSV (faster if many samples).
        if csv_path:
            arr = np.genfromtxt(csv_path, delimiter=',', dtype=str, encoding='utf-8', skip_header=1)
            # arr shape (N,5): basename,dice,iou,hd95,assd (strings)
            dice_all = arr[:,1].astype(float)
            iou_all = arr[:,2].astype(float)
            # for hd95/assd handle 'inf' gracefully
            hd_all = np.array([float(x) if x != 'inf' and x != '' else np.inf for x in arr[:,3]])
            asd_all = np.array([float(x) if x != 'inf' and x != '' else np.inf for x in arr[:,4]])
            metrics_summary = {
                'dice': {'mean': float(np.mean(dice_all)), 'median': float(np.median(dice_all))},
                'iou': {'mean': float(np.mean(iou_all)), 'median': float(np.median(iou_all))},
                'hd95': {'mean': float(np.nanmean(hd_all[np.isfinite(hd_all)])) if np.any(np.isfinite(hd_all)) else np.nan},
                'assd': {'mean': float(np.nanmean(asd_all[np.isfinite(asd_all)])) if np.any(np.isfinite(asd_all)) else np.nan}
            }
    except Exception as e:
        print("[WARN] failed to compute overall summary from CSV:", e)
        metrics_summary = None

    # save overlay grid if requested
    if out_dir and len(vis_imgs) > 0:
        overlay_path = os.path.join(out_dir, f'val_overlays.png')
        save_overlay_grid(vis_imgs, vis_gts, vis_preds, overlay_path, n_cols=4)
        print("Saved overlays to:", overlay_path)

    return {'loss': running_loss / max(1, n_batches),
            'dice': running_dice / max(1, n_batches),
            'time': elapsed,
            'metrics_summary': metrics_summary,
            'csv_path': csv_path if csv_path else None}