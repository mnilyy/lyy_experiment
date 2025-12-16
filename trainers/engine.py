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
from eval.visualize_masks import save_masks_grid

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
    
    # 处理NaN和无穷大值
    dice = torch.clamp(dice, 0.0, 1.0)
    dice = torch.nan_to_num(dice, nan=0.0, posinf=1.0, neginf=0.0)
    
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

    # 检测是否为主进程 (DDP环境下只在rank=0显示进度条)
    is_main_process = not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
    
    if is_main_process:
        pbar = tqdm(enumerate(loader), total=len(loader), desc='train', ncols=120)
    else:
        pbar = enumerate(loader)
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
            if is_main_process:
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
    if out_dir:
        base = os.path.basename(out_dir)
        if 'test' in base:
            csv_path = os.path.join(out_dir, 'test_metrics_epoch.csv')
        elif 'val' in base:
            csv_path = os.path.join(out_dir, 'val_metrics_epoch.csv')
        else:
            csv_path = os.path.join(out_dir, 'metrics_epoch.csv')
    else:
        csv_path = None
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
        base = os.path.basename(out_dir)
        if 'test' in base:
            overlay_name = 'test_overlays.png'
            masks_name = 'test_masks.png'
        elif 'val' in base:
            overlay_name = 'val_overlays.png'
            masks_name = 'val_masks.png'
        else:
            overlay_name = 'eval_overlays.png'
            masks_name = 'eval_masks.png'
        overlay_path = os.path.join(out_dir, overlay_name)
        save_overlay_grid(vis_imgs, vis_gts, vis_preds, overlay_path, n_cols=4)
        print("Saved overlays to:", overlay_path)

        masks_path = os.path.join(out_dir, masks_name)
        try:
            save_masks_grid(vis_imgs, vis_gts, vis_preds, masks_path, n_cols=4)
            print("Saved masks grid to:", masks_path)
        except Exception as e:
            print("[WARN] failed to save masks grid:", e)

    return {'loss': running_loss / max(1, n_batches),
            'dice': running_dice / max(1, n_batches),
            'time': elapsed,
            'metrics_summary': metrics_summary,
            'csv_path': csv_path if csv_path else None}


def train_one_epoch_cps_binary(model, device, loader, optimizer, loss_fn, scaler=None, 
                               cps_lambda=1.0, labeled_frac=0.5, pseudo_logit_threshold=0.0, 
                               log_every=50):
    """
    CPS (Cross Pseudo Supervision) 训练函数，适用于二值分割任务
    
    Args:
        model: DualUNet 模型
        device: 设备
        loader: DataLoader -> yields (imgs, masks, basename)
        optimizer: 优化器
        loss_fn: 监督损失函数 (logits, targets) -> loss
        scaler: AMP scaler
        cps_lambda: CPS 损失权重
        labeled_frac: 每个 batch 中有监督样本的比例
        pseudo_logit_threshold: 伪标签生成的 logit 阈值
        log_every: 日志打印间隔
    
    Returns:
        dict with avg_sup_loss, avg_cps_loss, avg_total_loss, avg_dice
    """
    model.train()
    running_sup_loss = 0.0
    running_cps_loss = 0.0
    running_total_loss = 0.0
    running_dice = 0.0
    n_batches = 0
    t0 = time.time()
    
    # CPS 损失函数 (固定使用 BCEWithLogitsLoss)
    cps_loss_fn = torch.nn.BCEWithLogitsLoss()

    is_main_process = (not torch.distributed.is_initialized()) or (torch.distributed.get_rank() == 0)
    pbar = tqdm(enumerate(loader), total=len(loader), desc='train_cps', ncols=140) if is_main_process else enumerate(loader)
    for i, batch in pbar:
        imgs, masks, _ = batch
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)  # long (N,H,W)
        
        batch_size = imgs.shape[0]
        labeled_size = int(batch_size * labeled_frac)
        
        # 分割有监督和无监督样本
        imgs_lab = imgs[:labeled_size]
        masks_lab = masks[:labeled_size]
        
        # 准备有监督目标: (N,1,H,W) float
        target_lab = masks_lab.unsqueeze(1).float()

        optimizer.zero_grad()
        
        if scaler is not None:
            with torch.amp.autocast('cuda'):
                # 对所有数据进行前向传播
                logits1_all, logits2_all = model(imgs, branch='both')
                
                # 1. 有监督损失 (仅在有标签数据上)
                if labeled_size > 0:
                    logits1_lab = logits1_all[:labeled_size]
                    logits2_lab = logits2_all[:labeled_size]
                    sup_loss1 = loss_fn(logits1_lab, target_lab)
                    sup_loss2 = loss_fn(logits2_lab, target_lab)
                    sup_loss = sup_loss1 + sup_loss2  # 改为求和，不除以2
                else:
                    sup_loss = torch.tensor(0.0, device=device)
                
                # 2. CPS 损失在全部样本上（对齐原始CPS实现）
                with torch.no_grad():
                    pseudo1 = (logits1_all.detach() >= pseudo_logit_threshold).float()
                    pseudo2 = (logits2_all.detach() >= pseudo_logit_threshold).float()
                cps_loss1 = cps_loss_fn(logits1_all, pseudo2)
                cps_loss2 = cps_loss_fn(logits2_all, pseudo1)
                cps_loss = cps_loss1 + cps_loss2
                
                # 3. 总损失
                total_loss = sup_loss + cps_lambda * cps_loss
            
            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            # 对所有数据进行前向传播
            logits1_all, logits2_all = model(imgs, branch='both')
            
            # 1. 有监督损失 (仅在有标签数据上)
            if labeled_size > 0:
                logits1_lab = logits1_all[:labeled_size]
                logits2_lab = logits2_all[:labeled_size]
                sup_loss1 = loss_fn(logits1_lab, target_lab)
                sup_loss2 = loss_fn(logits2_lab, target_lab)
                sup_loss = sup_loss1 + sup_loss2  # 改为求和，不除以2
            else:
                sup_loss = torch.tensor(0.0, device=device)
            
            # 2. CPS 损失 (在所有数据上，遵循原始实现)
            # 生成伪标签 (硬标签，使用logit域阈值)
            with torch.no_grad():
                pseudo1 = (logits1_all.detach() >= pseudo_logit_threshold).float()
                pseudo2 = (logits2_all.detach() >= pseudo_logit_threshold).float()
            
            # 交叉监督: branch1 用 pseudo2 监督, branch2 用 pseudo1 监督
            cps_loss1 = cps_loss_fn(logits1_all, pseudo2)
            cps_loss2 = cps_loss_fn(logits2_all, pseudo1)
            cps_loss = cps_loss1 + cps_loss2  # 改为求和，不除以2
            
            # 3. 总损失
            total_loss = sup_loss + cps_lambda * cps_loss
            total_loss.backward()
            optimizer.step()

        # 计算 Dice (使用分支1在有监督数据上，避免重复前向)
        with torch.no_grad():
            if labeled_size > 0:
                logits1_lab_eval = logits1_all[:labeled_size]
                probs = torch.sigmoid(logits1_lab_eval)
                preds = (probs > 0.5).long()
                batch_dice = dice_score(preds, masks_lab)
            else:
                batch_dice = 0.0

        running_sup_loss += sup_loss.item()
        running_cps_loss += cps_loss.item()
        running_total_loss += total_loss.item()
        running_dice += batch_dice
        n_batches += 1

        if (i + 1) % log_every == 0 or (i + 1) == len(loader):
            pbar.set_postfix({
                'sup': f"{running_sup_loss / n_batches:.4f}",
                'cps': f"{running_cps_loss / n_batches:.4f}",
                'total': f"{running_total_loss / n_batches:.4f}",
                'dice': f"{running_dice / n_batches:.4f}"
            })

    elapsed = time.time() - t0
    return {
        'sup_loss': running_sup_loss / max(1, n_batches),
        'cps_loss': running_cps_loss / max(1, n_batches), 
        'total_loss': running_total_loss / max(1, n_batches),
        'dice': running_dice / max(1, n_batches),
        'time': elapsed
    }

def train_one_epoch_mcf_binary(model, device, loader, optimizer, loss_fn, scaler=None,
                               cps_w=1.0, rectification_weight=0.1, labeled_frac=0.5, 
                               pseudo_prob_threshold=0.75, ramp_up_epoch=0, current_epoch=0,
                               log_every=50):
    """
    MCF (Mutual Consistency Framework) 训练函数，适用于二值分割任务
    
    Args:
        model: DualHeteroUNet 模型 (UNet + UNet++)
        device: 设备
        loader: DataLoader -> yields (imgs, masks, basename)
        optimizer: 优化器
        loss_fn: 监督损失函数 (logits, targets) -> loss
        scaler: AMP scaler
        cps_w: 一致性损失权重
        rectification_weight: 纠偏损失权重
        labeled_frac: 每个 batch 中有监督样本的比例
        pseudo_prob_threshold: 伪标签生成的概率阈值
        ramp_up_epoch: ramp-up 周期数
        current_epoch: 当前训练轮次
        log_every: 日志打印间隔
    
    Returns:
        dict with avg_sup_loss, avg_consistency_loss, avg_rectification_loss, avg_total_loss, avg_dice
    """
    model.train()
    running_sup_loss = 0.0
    running_consistency_loss = 0.0
    running_rectification_loss = 0.0
    running_total_loss = 0.0
    running_dice = 0.0
    n_batches = 0
    t0 = time.time()
    
    # 计算 ramp-up 权重
    if ramp_up_epoch > 0:
        ramp_up_weight = min(1.0, current_epoch / ramp_up_epoch)
    else:
        ramp_up_weight = 1.0
    
    # MCF 损失函数
    consistency_loss_fn = torch.nn.MSELoss()  # 一致性损失使用 MSE
    rectification_loss_fn = torch.nn.MSELoss()  # 纠偏损失使用 MSE

    # 检测是否为主进程 (DDP环境下只在rank=0显示进度条)
    is_main_process = not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
    
    if is_main_process:
        pbar = tqdm(enumerate(loader), total=len(loader), desc='train_mcf', ncols=150)
    else:
        pbar = enumerate(loader)
    for i, batch in pbar:
        imgs, masks, _ = batch
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)  # long (N,H,W)
        
        batch_size = imgs.shape[0]
        labeled_size = int(batch_size * labeled_frac)
        
        # 分割有监督和无监督样本
        imgs_lab = imgs[:labeled_size]  # 保留用于可能的调试
        masks_lab = masks[:labeled_size]
        
        # 准备有监督目标: (N,1,H,W) float
        target_lab = masks_lab.unsqueeze(1).float()

        optimizer.zero_grad()
        
        if scaler is not None:
            with torch.amp.autocast('cuda'):
                # 对所有数据进行一次前向传播 (参考CPS的高效实现)
                if hasattr(model, 'module'):
                    logits1_all, logits2_all = model.module.get_branch_outputs(imgs)
                else:
                    logits1_all, logits2_all = model.get_branch_outputs(imgs)
                
                # 1. 监督损失 (仅在有标签数据上)
                sup_loss = torch.tensor(0.0, device=device, requires_grad=True)
                if labeled_size > 0:
                    # 通过切片获取有标签数据的输出
                    logits1_lab = logits1_all[:labeled_size]
                    logits2_lab = logits2_all[:labeled_size]
                    sup_loss1 = loss_fn(logits1_lab, target_lab)
                    sup_loss2 = loss_fn(logits2_lab, target_lab)
                    sup_loss = sup_loss1 + sup_loss2
                
                # 2. MCF 一致性损失和纠偏损失 (在无标签数据上)
                consistency_loss = torch.tensor(0.0, device=device, requires_grad=True)
                rectification_loss = torch.tensor(0.0, device=device, requires_grad=True)
                
                if batch_size > labeled_size:
                    # 通过切片获取无标签数据的输出
                    logits1_unlab = logits1_all[labeled_size:]
                    logits2_unlab = logits2_all[labeled_size:]
                    
                    # 转换为概率
                    probs1_unlab = torch.sigmoid(logits1_unlab)
                    probs2_unlab = torch.sigmoid(logits2_unlab)
                    
                    # 计算 Dice 损失用于"好学生"选择
                    with torch.no_grad():
                        # 生成硬伪标签用于 Dice 计算
                        pseudo1_hard = (probs1_unlab > pseudo_prob_threshold).float()
                        pseudo2_hard = (probs2_unlab > pseudo_prob_threshold).float()
                        
                        # 计算每个样本的 Dice 损失 (batch-wise)
                        dice_loss1 = []
                        dice_loss2 = []
                        for b in range(logits1_unlab.shape[0]):
                            # 使用对方的伪标签计算 Dice，添加数值稳定性检查
                            d1 = 1.0 - dice_score(pseudo1_hard[b:b+1], pseudo2_hard[b:b+1])
                            d2 = 1.0 - dice_score(pseudo2_hard[b:b+1], pseudo1_hard[b:b+1])
                            
                            # 确保损失值在合理范围内
                            d1 = max(0.0, min(1.0, d1))
                            d2 = max(0.0, min(1.0, d2))
                            
                            dice_loss1.append(d1)
                            dice_loss2.append(d2)
                        
                        dice_loss1 = torch.tensor(dice_loss1, device=device)
                        dice_loss2 = torch.tensor(dice_loss2, device=device)
                        
                        # 选择"好学生" (Dice损失更小的分支)
                        good_student_mask = dice_loss1 <= dice_loss2  # True表示分支1更好
                    
                    # 3. 纠偏损失 (在分歧区域)
                    # 计算分歧区域 (异或操作)
                    disagreement = torch.abs(probs1_unlab - probs2_unlab)  # 分歧强度
                    disagreement_mask = disagreement > 0.1  # 分歧区域阈值
                    
                    if disagreement_mask.sum() > 0:
                        # 只在有分歧的区域计算纠偏损失
                        masked_probs1 = probs1_unlab[disagreement_mask]
                        masked_probs2 = probs2_unlab[disagreement_mask]
                        if masked_probs1.numel() > 0:  # 确保有元素
                            rectification_loss = rectification_loss_fn(masked_probs1, masked_probs2)
                            # 检查并处理NaN
                            if torch.isnan(rectification_loss) or torch.isinf(rectification_loss):
                                rectification_loss = torch.tensor(0.0, device=device, requires_grad=True)
                        else:
                            rectification_loss = torch.tensor(0.0, device=device, requires_grad=True)
                    else:
                        rectification_loss = torch.tensor(0.0, device=device, requires_grad=True)
                    
                    # 4. 一致性损失 (好学生指导)
                    consistency_losses = []
                    for b in range(len(imgs_unlab)):
                        if good_student_mask[b]:
                            # 分支1是好学生，指导分支2
                            teacher_probs = probs1_unlab[b:b+1].detach()
                            student_probs = probs2_unlab[b:b+1]
                        else:
                            # 分支2是好学生，指导分支1
                            teacher_probs = probs2_unlab[b:b+1].detach()
                            student_probs = probs1_unlab[b:b+1]
                        
                        # 使用概率域的 MSE 损失
                        cons_loss = consistency_loss_fn(student_probs, teacher_probs)
                        # 检查并处理NaN
                        if not (torch.isnan(cons_loss) or torch.isinf(cons_loss)):
                            consistency_losses.append(cons_loss)
                    
                    if consistency_losses:
                        consistency_loss = torch.stack(consistency_losses).mean()
                    else:
                        consistency_loss = torch.tensor(0.0, device=device, requires_grad=True)
                
                # 5. 总损失
                total_loss = (sup_loss + 
                             ramp_up_weight * cps_w * consistency_loss + 
                             rectification_weight * rectification_loss)
                
                # 检查损失值是否为NaN或无穷大
                if torch.isnan(total_loss) or torch.isinf(total_loss):
                    print(f"Warning: Invalid loss detected - sup_loss: {sup_loss}, cons_loss: {consistency_loss}, rect_loss: {rectification_loss}")
                    # 确保监督损失有梯度
                    if torch.isnan(sup_loss) or torch.isinf(sup_loss):
                        total_loss = torch.tensor(0.0, device=device, requires_grad=True)
                    else:
                        total_loss = sup_loss  # 只使用监督损失
            
            # 只有当total_loss需要梯度时才进行反向传播
            if total_loss.requires_grad:
                scaler.scale(total_loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                # 如果没有梯度，跳过这个batch
                print("Warning: Skipping batch due to no gradient requirement")
                scaler.update()
        else:
            # 非 AMP 版本
            # 对所有数据进行一次前向传播 (参考CPS的高效实现)
            if hasattr(model, 'module'):
                logits1_all, logits2_all = model.module.get_branch_outputs(imgs)
            else:
                logits1_all, logits2_all = model.get_branch_outputs(imgs)
            
            # 1. 监督损失
            sup_loss = torch.tensor(0.0, device=device, requires_grad=True)
            if labeled_size > 0:
                # 通过切片获取有标签数据的输出
                logits1_lab = logits1_all[:labeled_size]
                logits2_lab = logits2_all[:labeled_size]
                sup_loss1 = loss_fn(logits1_lab, target_lab)
                sup_loss2 = loss_fn(logits2_lab, target_lab)
                sup_loss = sup_loss1 + sup_loss2
            
            # 2. MCF 一致性损失和纠偏损失
            consistency_loss = torch.tensor(0.0, device=device, requires_grad=True)
            rectification_loss = torch.tensor(0.0, device=device, requires_grad=True)
            
            if batch_size > labeled_size:
                # 通过切片获取无标签数据的输出
                logits1_unlab = logits1_all[labeled_size:]
                logits2_unlab = logits2_all[labeled_size:]
                probs1_unlab = torch.sigmoid(logits1_unlab)
                probs2_unlab = torch.sigmoid(logits2_unlab)
                
                # 好学生选择
                with torch.no_grad():
                    pseudo1_hard = (probs1_unlab > pseudo_prob_threshold).float()
                    pseudo2_hard = (probs2_unlab > pseudo_prob_threshold).float()
                    
                    dice_loss1 = []
                    dice_loss2 = []
                    for b in range(len(imgs_unlab)):
                        d1 = 1.0 - dice_score(pseudo1_hard[b:b+1], pseudo2_hard[b:b+1])
                        d2 = 1.0 - dice_score(pseudo2_hard[b:b+1], pseudo1_hard[b:b+1])
                        
                        # 确保损失值在合理范围内
                        d1 = max(0.0, min(1.0, d1))
                        d2 = max(0.0, min(1.0, d2))
                        
                        dice_loss1.append(d1)
                        dice_loss2.append(d2)
                    
                    dice_loss1 = torch.tensor(dice_loss1, device=device)
                    dice_loss2 = torch.tensor(dice_loss2, device=device)
                    good_student_mask = dice_loss1 <= dice_loss2
                
                # 纠偏损失
                disagreement = torch.abs(probs1_unlab - probs2_unlab)
                disagreement_mask = disagreement > 0.1
                
                if disagreement_mask.sum() > 0:
                    # 只在有分歧的区域计算纠偏损失
                    masked_probs1 = probs1_unlab[disagreement_mask]
                    masked_probs2 = probs2_unlab[disagreement_mask]
                    if masked_probs1.numel() > 0:  # 确保有元素
                        rectification_loss = rectification_loss_fn(masked_probs1, masked_probs2)
                        # 检查并处理NaN
                        if torch.isnan(rectification_loss) or torch.isinf(rectification_loss):
                            rectification_loss = torch.tensor(0.0, device=device, requires_grad=True)
                    else:
                        rectification_loss = torch.tensor(0.0, device=device, requires_grad=True)
                else:
                    rectification_loss = torch.tensor(0.0, device=device, requires_grad=True)
                
                # 一致性损失
                consistency_losses = []
                for b in range(len(imgs_unlab)):
                    if good_student_mask[b]:
                        teacher_probs = probs1_unlab[b:b+1].detach()
                        student_probs = probs2_unlab[b:b+1]
                    else:
                        teacher_probs = probs2_unlab[b:b+1].detach()
                        student_probs = probs1_unlab[b:b+1]
                    
                    cons_loss = consistency_loss_fn(student_probs, teacher_probs)
                    # 检查并处理NaN
                    if not (torch.isnan(cons_loss) or torch.isinf(cons_loss)):
                        consistency_losses.append(cons_loss)
                
                if consistency_losses:
                    consistency_loss = torch.stack(consistency_losses).mean()
                else:
                    consistency_loss = torch.tensor(0.0, device=device, requires_grad=True)
            
            # 总损失
            total_loss = (sup_loss + 
                         ramp_up_weight * cps_w * consistency_loss + 
                         rectification_weight * rectification_loss)
            
            # 检查损失值是否为NaN或无穷大
            if torch.isnan(total_loss) or torch.isinf(total_loss):
                print(f"Warning: Invalid loss detected - sup_loss: {sup_loss}, cons_loss: {consistency_loss}, rect_loss: {rectification_loss}")
                # 确保监督损失有梯度
                if torch.isnan(sup_loss) or torch.isinf(sup_loss):
                    total_loss = torch.tensor(0.0, device=device, requires_grad=True)
                else:
                    total_loss = sup_loss  # 只使用监督损失
            
            # 只有当total_loss需要梯度时才进行反向传播
            if total_loss.requires_grad:
                total_loss.backward()
                optimizer.step()
            else:
                # 如果没有梯度，跳过这个batch
                print("Warning: Skipping batch due to no gradient requirement")

        # 计算 Dice (使用分支1在有监督数据上)
        with torch.no_grad():
            if labeled_size > 0:
                # 检查是否为 DDP 模型
                if hasattr(model, 'module'):
                    logits1_lab_eval = model.module.forward_branch1(imgs_lab)
                else:
                    logits1_lab_eval = model.forward_branch1(imgs_lab)
                probs = torch.sigmoid(logits1_lab_eval)
                preds = (probs > 0.5).long()
                batch_dice = dice_score(preds, masks_lab)
            else:
                batch_dice = 0.0

        running_sup_loss += sup_loss.item()
        running_consistency_loss += consistency_loss.item()
        running_rectification_loss += rectification_loss.item()
        running_total_loss += total_loss.item()
        running_dice += batch_dice
        n_batches += 1

        if (i + 1) % log_every == 0 or (i + 1) == len(loader):
            if is_main_process:
                pbar.set_postfix({
                    'sup': f"{running_sup_loss / n_batches:.4f}",
                    'cons': f"{running_consistency_loss / n_batches:.4f}",
                    'rect': f"{running_rectification_loss / n_batches:.4f}",
                    'total': f"{running_total_loss / n_batches:.4f}",
                    'dice': f"{running_dice / n_batches:.4f}",
                    'ramp': f"{ramp_up_weight:.3f}"
                })

    elapsed = time.time() - t0
    return {
        'sup_loss': running_sup_loss / max(1, n_batches),
        'consistency_loss': running_consistency_loss / max(1, n_batches),
        'rectification_loss': running_rectification_loss / max(1, n_batches),
        'total_loss': running_total_loss / max(1, n_batches),
        'dice': running_dice / max(1, n_batches),
        'ramp_up_weight': ramp_up_weight,
        'time': elapsed
    }
