#!/usr/bin/env python3
"""
CPS (Cross Pseudo Supervision) trainer for semi-supervised learning.

Usage examples:
  # train with CPS using labeled and unlabeled data
  python -m trainers.train_cps --config config/default.yaml --dataset ISIC2018 --labeled_ratio 0.1

  # resume CPS training from checkpoint
  python -m trainers.train_cps --config config/default.yaml --dataset ISIC2018 --labeled_ratio 0.1 --resume checkpoints/ISIC2018_cps/best.pth
"""
import os
import argparse
import yaml
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader, Subset
import numpy as np
from tqdm import tqdm

from datasets.dataset import BasenameSegDataset
from models.unet import UNet
from losses.losses import get_loss
from trainers.engine import validate_one_epoch
from datasets.transforms import build_pipeline_from_list, A_Resize, A_HFlip, A_Normalize, A_ToTensorV2, A_VFlip
from metrics.metrics import evaluate_batch

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='config/default.yaml', help='path to config yaml')
    p.add_argument('--dataset', required=True, help='dataset name to train')
    p.add_argument('--labeled_ratio', type=float, default=0.1, help='ratio of labeled data (0.1 = 10 percent)')
    p.add_argument('--out_root', default=None, help='root folder to save checkpoints')
    p.add_argument('--device', default=None, help="device (e.g. 'cuda' or 'cpu')")
    p.add_argument('--gpu_ids', type=str, default=None, help='comma-separated GPU IDs to use')
    p.add_argument('--resume', default=None, help='checkpoint path to resume')
    p.add_argument('--max_samples', type=int, default=None, help='limit number of samples')
    p.add_argument('--num_workers', type=int, default=None, help='override num_workers from config')
    p.add_argument('--confidence_threshold', type=float, default=0.95, help='confidence threshold for pseudo labels')
    p.add_argument('--unsup_weight', type=float, default=1.0, help='weight for unsupervised loss')
    return p.parse_args()

def load_config(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def split_labeled_unlabeled(dataset, labeled_ratio, seed=42):
    """Split dataset into labeled and unlabeled subsets"""
    np.random.seed(seed)
    n_total = len(dataset)
    n_labeled = int(n_total * labeled_ratio)
    
    indices = np.random.permutation(n_total)
    labeled_indices = indices[:n_labeled]
    unlabeled_indices = indices[n_labeled:]
    
    labeled_subset = Subset(dataset, labeled_indices)
    unlabeled_subset = Subset(dataset, unlabeled_indices)
    
    return labeled_subset, unlabeled_subset

def build_dataloader_for_dataset(ds_dir, split, img_size, batch_size, num_workers, max_samples=None, shuffle=False, pipeline=None):
    ds = BasenameSegDataset(ds_dir, split=split, img_size=tuple(img_size), max_samples=max_samples, pipeline=pipeline)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                        num_workers=num_workers, pin_memory=True,
                        drop_last=(split=='train'))
    return ds, loader

def build_cps_dataloaders(ds_dir, img_size, batch_size, num_workers, labeled_ratio, seed=42, pipeline=None):
    """
    构建CPS训练所需的数据加载器，遵循官方CPS实现的标准做法
    """
    # 加载完整数据集
    full_dataset = BasenameSegDataset(ds_dir, split='train', img_size=tuple(img_size), pipeline=pipeline)
    
    # 分割labeled和unlabeled数据
    labeled_subset, unlabeled_subset = split_labeled_unlabeled(full_dataset, labeled_ratio, seed)
    
    n_labeled = len(labeled_subset)
    n_unlabeled = len(unlabeled_subset)
    
    print(f"Dataset split: {n_labeled} labeled, {n_unlabeled} unlabeled")
    
    # 计算max_samples，决定epoch长度（遵循官方CPS实现）
    max_samples = max(n_labeled, n_unlabeled)
    niters_per_epoch = max_samples // batch_size
    
    print(f"Max samples: {max_samples}, Iterations per epoch: {niters_per_epoch}")
    
    # 创建重复采样的数据集
    # 如果labeled数据较少，需要重复采样来匹配unlabeled数据的数量
    if n_labeled < max_samples:
        # 计算需要重复的次数
        repeat_factor = max_samples // n_labeled
        remainder = max_samples % n_labeled
        
        # 创建重复的索引
        labeled_indices = list(labeled_subset.indices)
        repeated_labeled_indices = labeled_indices * repeat_factor
        if remainder > 0:
            # 随机选择剩余的样本
            np.random.seed(seed)
            additional_indices = np.random.choice(labeled_indices, remainder, replace=False)
            repeated_labeled_indices.extend(additional_indices)
        
        labeled_subset = Subset(full_dataset, repeated_labeled_indices)
        print(f"Labeled data repeated to {len(labeled_subset)} samples")
    
    # 如果unlabeled数据较少，需要重复采样来匹配labeled数据的数量
    if n_unlabeled < max_samples:
        repeat_factor = max_samples // n_unlabeled
        remainder = max_samples % n_unlabeled
        
        unlabeled_indices = list(unlabeled_subset.indices)
        repeated_unlabeled_indices = unlabeled_indices * repeat_factor
        if remainder > 0:
            np.random.seed(seed + 1)  # 使用不同的seed
            additional_indices = np.random.choice(unlabeled_indices, remainder, replace=False)
            repeated_unlabeled_indices.extend(additional_indices)
        
        unlabeled_subset = Subset(full_dataset, repeated_unlabeled_indices)
        print(f"Unlabeled data repeated to {len(unlabeled_subset)} samples")
    
    # 创建数据加载器
    labeled_loader = DataLoader(
        labeled_subset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=num_workers, 
        pin_memory=True, 
        drop_last=True
    )
    
    unlabeled_loader = DataLoader(
        unlabeled_subset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=num_workers, 
        pin_memory=True, 
        drop_last=True
    )
    
    return labeled_loader, unlabeled_loader, niters_per_epoch

# 数据增强管道
my_custom_train_transforms = [
    A_HFlip(p=0.5),
    A_VFlip(p=0.5),
    A_Resize(512, 512),
    A_Normalize(mean=(0.0,0.0,0.0), std=(1.0,1.0,1.0)),
    A_ToTensorV2()
]
my_custom_pipeline = build_pipeline_from_list(my_custom_train_transforms)

def generate_pseudo_labels(model, images, confidence_threshold=0.95):
    """
    Generate pseudo labels using model predictions
    Returns: pseudo_masks, confidence_mask (indicating which pixels are confident)
    """
    model.eval()
    with torch.no_grad():
        logits = model(images)
        probs = torch.sigmoid(logits)
        
        # 生成伪标签：概率>0.5为正类，否则为负类
        pseudo_masks = (probs > 0.5).float()
        
        # 置信度掩码：只有高置信度的像素才参与训练
        confidence_mask = ((probs > confidence_threshold) | (probs < (1 - confidence_threshold))).float()
        
    return pseudo_masks, confidence_mask

def dice_score(pred, target, eps=1e-6):
    """计算Dice分数"""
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

def train_cps_epoch(model1, model2, device, labeled_loader, unlabeled_loader, 
                   optimizer1, optimizer2, loss_fn, confidence_threshold=0.95, 
                   unsup_weight=1.0, scaler=None, log_every=50, niters_per_epoch=None):
    """
    CPS训练一个epoch，遵循官方CPS实现的标准做法
    """
    model1.train()
    model2.train()
    
    running_sup_loss = 0.0
    running_unsup_loss = 0.0
    running_dice = 0.0
    n_batches = 0
    t0 = time.time()
    
    # 使用niters_per_epoch来控制epoch长度，而不是labeled_loader的长度
    if niters_per_epoch is None:
        niters_per_epoch = len(labeled_loader)
    
    # 创建数据迭代器
    labeled_iter = iter(labeled_loader)
    unlabeled_iter = iter(unlabeled_loader)
    
    pbar = tqdm(range(niters_per_epoch), desc='CPS Train', ncols=120)
    
    for i in pbar:
        # 获取labeled数据
        try:
            labeled_batch = next(labeled_iter)
        except StopIteration:
            labeled_iter = iter(labeled_loader)
            labeled_batch = next(labeled_iter)
        
        labeled_imgs, labeled_masks, _ = labeled_batch
        labeled_imgs = labeled_imgs.to(device, non_blocking=True)
        labeled_masks = labeled_masks.to(device, non_blocking=True)
        
        # 获取unlabeled数据
        try:
            unlabeled_batch = next(unlabeled_iter)
        except StopIteration:
            unlabeled_iter = iter(unlabeled_loader)
            unlabeled_batch = next(unlabeled_iter)
        
        unlabeled_imgs, _, _ = unlabeled_batch
        unlabeled_imgs = unlabeled_imgs.to(device, non_blocking=True)
        
        # === 监督学习部分 ===
        # 两个模型都在标注数据上训练
        if scaler:
            with torch.cuda.amp.autocast():
                logits1_sup = model1(labeled_imgs)
                logits2_sup = model2(labeled_imgs)
                sup_loss1 = loss_fn(logits1_sup, labeled_masks)
                sup_loss2 = loss_fn(logits2_sup, labeled_masks)
        else:
            logits1_sup = model1(labeled_imgs)
            logits2_sup = model2(labeled_imgs)
            sup_loss1 = loss_fn(logits1_sup, labeled_masks)
            sup_loss2 = loss_fn(logits2_sup, labeled_masks)
        
        # === 无监督学习部分（CPS核心，二分类对齐版本） ===
        # 在标注+无标注合并批次上做交叉监督：用另一分支的硬伪标签（0/1）监督本分支 logits
        # 注意：逐像素加权需要使用无归约损失，再乘置信度掩码后做归约

        # 先得到两分支在无标注上的预测（logits）
        if scaler:
            with torch.cuda.amp.autocast():
                logits1_unsup = model1(unlabeled_imgs)
                logits2_unsup = model2(unlabeled_imgs)
        else:
            logits1_unsup = model1(unlabeled_imgs)
            logits2_unsup = model2(unlabeled_imgs)

        # 合并标注与无标注的预测，用于 CPS
        pred_l = torch.cat([logits1_sup, logits1_unsup], dim=0)  # 来自分支1
        pred_r = torch.cat([logits2_sup, logits2_unsup], dim=0)  # 来自分支2

        with torch.no_grad():
            probs_r = torch.sigmoid(pred_r)
            probs_l = torch.sigmoid(pred_l)
            pseudo_from_r = (probs_r > 0.5).float()
            pseudo_from_l = (probs_l > 0.5).float()
            # 置信度掩码：远离0.5的像素参与训练
            conf_mask_r = ((probs_r >= confidence_threshold) | (probs_r <= (1 - confidence_threshold))).float()
            conf_mask_l = ((probs_l >= confidence_threshold) | (probs_l <= (1 - confidence_threshold))).float()

        # 逐像素 BCE（不做归约），再用置信度掩码加权，最后求均值
        bce_unsup = nn.BCEWithLogitsLoss(reduction='none')

        # 分支1用分支2的伪标签监督
        cps_loss1_map = bce_unsup(pred_l, pseudo_from_r)
        mask1_sum = conf_mask_r.sum()
        cps_loss1 = (cps_loss1_map * conf_mask_r).sum() / (mask1_sum + 1e-6)

        # 分支2用分支1的伪标签监督
        cps_loss2_map = bce_unsup(pred_r, pseudo_from_l)
        mask2_sum = conf_mask_l.sum()
        cps_loss2 = (cps_loss2_map * conf_mask_l).sum() / (mask2_sum + 1e-6)

        # 取平均作为 CPS 损失（你也可以改为求和，并在外侧用权重控制）
        unsup_loss1 = cps_loss1
        unsup_loss2 = cps_loss2
        
        # 总损失
        total_loss1 = sup_loss1 + unsup_weight * unsup_loss1
        total_loss2 = sup_loss2 + unsup_weight * unsup_loss2
        
        # 反向传播和优化
        optimizer1.zero_grad()
        optimizer2.zero_grad()
        
        if scaler:
            scaler.scale(total_loss1).backward()
            scaler.scale(total_loss2).backward()
            scaler.step(optimizer1)
            scaler.step(optimizer2)
            scaler.update()
        else:
            total_loss1.backward()
            total_loss2.backward()
            optimizer1.step()
            optimizer2.step()
        
        # 统计
        running_sup_loss += (sup_loss1.item() + sup_loss2.item()) / 2
        running_unsup_loss += (unsup_loss1.item() + unsup_loss2.item()) / 2
        
        # 计算Dice（使用模型1的预测）
        with torch.no_grad():
            pred_masks = torch.sigmoid(logits1_sup) > 0.5
            batch_dice = dice_score(pred_masks, labeled_masks)
            running_dice += batch_dice
        
        n_batches += 1
        
        if (i + 1) % log_every == 0:
            avg_sup_loss = running_sup_loss / n_batches
            avg_unsup_loss = running_unsup_loss / n_batches
            avg_dice = running_dice / n_batches
            pbar.set_postfix({
                'sup_loss': f'{avg_sup_loss:.4f}',
                'unsup_loss': f'{avg_unsup_loss:.4f}',
                'dice': f'{avg_dice:.4f}'
            })
    
    elapsed = time.time() - t0
    return {
        'sup_loss': running_sup_loss / n_batches,
        'unsup_loss': running_unsup_loss / n_batches,
        'total_loss': (running_sup_loss + running_unsup_loss) / n_batches,
        'dice': running_dice / n_batches,
        'time': elapsed
    }

def main():
    args = parse_args()
    cfg = load_config(args.config)
    
    # 设备配置
    if args.device:
        device = torch.device(args.device)
        gpu_ids = None
        use_multi_gpu = False
    elif args.gpu_ids:
        gpu_ids = [int(x.strip()) for x in args.gpu_ids.split(',')]
        device = torch.device(f'cuda:{gpu_ids[0]}')
        use_multi_gpu = len(gpu_ids) > 1
        print(f"Using GPUs: {gpu_ids}")
    else:
        # 默认使用两张GPU卡进行训练
        if torch.cuda.device_count() >= 2:
            gpu_ids = [0, 1]  # 使用GPU 0和1
            device = torch.device('cuda:0')
            use_multi_gpu = True
            print(f"Auto-detected multi-GPU setup, using GPUs: {gpu_ids}")
        elif torch.cuda.is_available():
            device = torch.device('cuda')
            gpu_ids = None
            use_multi_gpu = False
            print("Only one GPU available, using single GPU")
        else:
            device = torch.device('cpu')
            gpu_ids = None
            use_multi_gpu = False
            print("No GPU available, using CPU")
    
    print("Device:", device)
    if use_multi_gpu:
        print(f"Multi-GPU training enabled with {len(gpu_ids)} GPUs: {gpu_ids}")
    
    # 配置参数
    data_root = cfg['data']['root']
    ds_name = args.dataset
    ds_dir = os.path.join(data_root, ds_name)
    
    if not os.path.isdir(ds_dir):
        raise RuntimeError(f"Dataset folder not found: {ds_dir}")
    
    img_size = tuple(cfg['data'].get('img_size')) if cfg['data'].get('img_size') else None
    train_cfg = cfg.get('train', {})
    batch_size = train_cfg.get('batch_size', 4)
    num_workers_cfg = train_cfg.get('num_workers', 4)
    num_workers = args.num_workers if args.num_workers is not None else num_workers_cfg
    epochs = train_cfg.get('epochs', 10)
    lr = train_cfg.get('lr', 1e-4)
    out_root = args.out_root if args.out_root is not None else cfg.get('out_dir', 'checkpoints')
    
    print(f"\n=== CPS Training: {ds_name} (labeled_ratio={args.labeled_ratio}) ===")
    
    # 构建CPS数据加载器（使用新的标准实现）
    try:
        labeled_loader, unlabeled_loader, niters_per_epoch = build_cps_dataloaders(
            ds_dir, img_size, batch_size, num_workers, args.labeled_ratio, 
            seed=42, pipeline=my_custom_pipeline
        )
        
        val_ds, val_loader = build_dataloader_for_dataset(
            ds_dir, 'test', img_size, batch_size, num_workers, 
            max_samples=None, shuffle=False
        )
    except FileNotFoundError as e:
        raise RuntimeError(f"Failed to create dataset for {ds_name}: {e}")
    
    print(f"Validation dataset: {len(val_ds)} samples")
    
    # 创建两个独立的UNet模型
    model_cfg = cfg.get('model', {})
    
    # 模型1
    torch.manual_seed(42)  # 不同的随机种子确保不同初始化
    model1 = UNet(in_channels=model_cfg.get('in_channels', 3),
                  num_classes=model_cfg.get('num_classes', 1),
                  base_c=model_cfg.get('base_c', 64),
                  bilinear=model_cfg.get('bilinear', True),
                  norm=model_cfg.get('norm', 'in'))
    model1 = model1.to(device)
    
    # 模型2
    torch.manual_seed(123)  # 不同的随机种子
    model2 = UNet(in_channels=model_cfg.get('in_channels', 3),
                  num_classes=model_cfg.get('num_classes', 1),
                  base_c=model_cfg.get('base_c', 64),
                  bilinear=model_cfg.get('bilinear', True),
                  norm=model_cfg.get('norm', 'in'))
    model2 = model2.to(device)
    
    # 多GPU支持
    if use_multi_gpu and gpu_ids:
        model1 = torch.nn.DataParallel(model1, device_ids=gpu_ids)
        model2 = torch.nn.DataParallel(model2, device_ids=gpu_ids)
        print(f"Models wrapped with DataParallel using GPUs: {gpu_ids}")
    
    print("Model1 params:", model1.module.num_params() if use_multi_gpu else model1.num_params())
    print("Model2 params:", model2.module.num_params() if use_multi_gpu else model2.num_params())
    
    # 损失函数和优化器
    loss_cfg = cfg.get('loss', None)
    loss_fn = get_loss(loss_cfg)
    
    optimizer1 = torch.optim.Adam(model1.parameters(), lr=lr)
    optimizer2 = torch.optim.Adam(model2.parameters(), lr=lr)
    
    # 学习率调度器
    scheduler1 = scheduler2 = None
    if train_cfg.get('scheduler', None):
        sch = train_cfg['scheduler']
        scheduler1 = torch.optim.lr_scheduler.StepLR(optimizer1, step_size=sch.get('step_size',10), gamma=sch.get('gamma',0.1))
        scheduler2 = torch.optim.lr_scheduler.StepLR(optimizer2, step_size=sch.get('step_size',10), gamma=sch.get('gamma',0.1))
    
    scaler = GradScaler() if (device.type == 'cuda' and train_cfg.get('use_amp', False)) else None
    
    # 输出目录
    ds_out = os.path.join(out_root, f"{ds_name}_cps")
    os.makedirs(ds_out, exist_ok=True)
    
    # 可选的恢复训练
    if args.resume and os.path.isfile(args.resume):
        print("Resuming from:", args.resume)
        ckpt = torch.load(args.resume, map_location=device)
        
        # 加载模型状态
        if 'model1_state' in ckpt:
            target_model1 = model1.module if use_multi_gpu else model1
            target_model1.load_state_dict(ckpt['model1_state'], strict=False)
        if 'model2_state' in ckpt:
            target_model2 = model2.module if use_multi_gpu else model2
            target_model2.load_state_dict(ckpt['model2_state'], strict=False)
        
        print("Loaded CPS models from checkpoint.")
    
    # 训练循环
    best_metric = -1.0
    start_epoch = 1
    
    for epoch in range(start_epoch, epochs + 1):
        print(f"\n[{ds_name}_CPS] Epoch {epoch}/{epochs}")
        
        # CPS训练
        train_res = train_cps_epoch(
            model1, model2, device, labeled_loader, unlabeled_loader,
            optimizer1, optimizer2, loss_fn, 
            confidence_threshold=args.confidence_threshold,
            unsup_weight=args.unsup_weight,
            scaler=scaler, log_every=train_cfg.get('log_every', 50),
            niters_per_epoch=niters_per_epoch
        )
        
        print(f"[{ds_name}_CPS] Train: sup_loss={train_res['sup_loss']:.4f} "
              f"unsup_loss={train_res['unsup_loss']:.4f} dice={train_res['dice']:.4f} "
              f"time={train_res['time']:.1f}s")
        
        # 验证（使用模型1）
        val_res = validate_one_epoch(
            model1, device, val_loader, loss_fn, n_save=0,
            out_dir=os.path.join(ds_out, 'val'), compute_slow_metrics=False, max_visualize=16
        )
        print(f"[{ds_name}_CPS] Val: loss={val_res['loss']:.4f} dice={val_res['dice']:.4f} time={val_res['time']:.1f}s")
        
        # 学习率调度
        if scheduler1 is not None:
            scheduler1.step()
        if scheduler2 is not None:
            scheduler2.step()
        
        # 保存检查点
        ckpt_path = os.path.join(ds_out, f"epoch_{epoch:03d}.pth")
        model1_state = model1.module.state_dict() if use_multi_gpu else model1.state_dict()
        model2_state = model2.module.state_dict() if use_multi_gpu else model2.state_dict()
        
        state = {
            'epoch': epoch,
            'model1_state': model1_state,
            'model2_state': model2_state,
            'optim1_state': optimizer1.state_dict(),
            'optim2_state': optimizer2.state_dict(),
            'labeled_ratio': args.labeled_ratio,
            'confidence_threshold': args.confidence_threshold
        }
        torch.save(state, ckpt_path)
        print(f"[{ds_name}_CPS] Saved {ckpt_path}")
        
        # 保存最佳模型
        if val_res.get('dice', -1.0) > best_metric:
            best_metric = val_res['dice']
            best_path = os.path.join(ds_out, 'best.pth')
            torch.save(state, best_path)
            print(f"[{ds_name}_CPS] New best. Saved {best_path}")
    
    print(f"\nFinished CPS training: {ds_name}. Best dice = {best_metric:.4f}")

if __name__ == '__main__':
    main()