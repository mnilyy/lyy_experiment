# losses.py
import torch
import torch.nn as nn
import torch.nn.functional as F

"""
Loss utilities for binary segmentation.

Provides:
- DiceLoss (works for single-channel logits or multi-channel logits)
- BinaryBCEWithLogits (wrapper around BCEWithLogitsLoss)
- DiceBCE (combined loss)
- CE + Dice variant for multi-class (2-class) if desired
"""

def _flatten_probs_and_targets_from_logits(logits, targets, eps=1e-6):
    """
    logits: tensor (N, C, H, W) or (N,1,H,W) -- raw logits
    targets: if binary mask float: (N,1,H,W) or (N,H,W) long/float (0/1)
    returns: probs (N,C,H,W) and one-hot targets (N,C,H,W) or (N,1,H,W)
    """
    if logits.dim() != 4:
        raise ValueError("logits must be 4D (N,C,H,W)")

    # binary single-channel case
    if logits.shape[1] == 1:
        probs = torch.sigmoid(logits)           # (N,1,H,W)
        # normalize targets to float (N,1,H,W)
        if targets.dim() == 3:                 # (N,H,W)
            t = targets.unsqueeze(1).float()
        else:
            t = targets.float()
        return probs, t
    else:
        # multi-class: use softmax and one-hot targets
        probs = torch.softmax(logits, dim=1)   # (N,C,H,W)
        if targets.dim() == 3:
            t = targets.long()
        else:
            t = targets.squeeze(1).long()
        # one-hot
        t_onehot = F.one_hot(t, num_classes=logits.shape[1]).permute(0,3,1,2).float()
        return probs, t_onehot

class DiceLoss(nn.Module):
    """
    Dice loss implemented for binary (C=1) or multi-class (C>1) by using softmax probs.
    loss = 1 - (2 * intersection + smooth) / (union + smooth)
    """
    def __init__(self, smooth=1.0, p=1, reduction='mean'):
        super().__init__()
        self.smooth = float(smooth)
        self.p = p
        self.reduction = reduction

    def forward(self, logits, targets):
        """
        logits: (N,C,H,W) or (N,1,H,W) raw logits
        targets: (N,H,W) long (0/1) or (N,1,H,W) float 0/1
        """
        probs, t = _flatten_probs_and_targets_from_logits(logits, targets)
        # flatten per class
        N, C, H, W = probs.shape
        probs_flat = probs.view(N, C, -1)
        t_flat = t.view(N, C, -1)

        intersection = (probs_flat * t_flat).sum(-1)
        cardinality = (probs_flat + t_flat).sum(-1)

        dice_score = (2. * intersection + self.smooth) / (cardinality + self.smooth)
        dice_loss = 1. - dice_score

        if self.reduction == 'mean':
            return dice_loss.mean()
        elif self.reduction == 'sum':
            return dice_loss.sum()
        else:
            return dice_loss  # shape (N,C)

class BinaryBCEWithLogits(nn.Module):
    """ Wrapper over BCEWithLogitsLoss to make API uniform """
    def __init__(self, pos_weight=None, reduction='mean'):
        super().__init__()
        if pos_weight is not None:
            pos_weight = torch.tensor(pos_weight)
        self.crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction=reduction)

    def forward(self, logits, targets):
        # logits: (N,1,H,W), targets: (N,1,H,W) float (0/1)
        if targets.dim() == 3:
            targets = targets.unsqueeze(1).float()
        else:
            targets = targets.float()
        return self.crit(logits, targets)

class DiceBCE(nn.Module):
    """ Combined loss: BCEWithLogits + alpha * DiceLoss """
    def __init__(self, alpha=1.0, dice_smooth=1.0, pos_weight=None):
        super().__init__()
        self.bce = BinaryBCEWithLogits(pos_weight=pos_weight)
        self.dice = DiceLoss(smooth=dice_smooth)
        self.alpha = alpha

    def forward(self, logits, targets):
        # BCE
        b = self.bce(logits, targets)
        d = self.dice(logits, targets)
        return b + self.alpha * d

class CEDice(nn.Module):
    """ CrossEntropy (for multi-class) + Dice (multi-class) """
    def __init__(self, weight=None, dice_smooth=1.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=weight)
        self.dice = DiceLoss(smooth=dice_smooth)
    def forward(self, logits, targets):
        # logits: (N,C,H,W), targets: (N,H,W) long
        ce_loss = self.ce(logits, targets)
        dice_loss = self.dice(logits, targets)
        return ce_loss + dice_loss

# convenience factory
def get_loss(cfg=None):
    """
    cfg: dict-like or None. Example:
      cfg = {'type':'dice_bce', 'alpha':1.0}
      cfg = {'type':'bce', 'pos_weight':1.0}
      cfg = {'type':'ce_dice'}
    """
    if cfg is None:
        return DiceBCE(alpha=1.0)
    t = cfg.get('type','dice_bce')
    if t == 'dice_bce':
        return DiceBCE(alpha=cfg.get('alpha',1.0), dice_smooth=cfg.get('dice_smooth',1.0),
                       pos_weight=cfg.get('pos_weight', None))
    if t == 'bce':
        return BinaryBCEWithLogits(pos_weight=cfg.get('pos_weight', None))
    if t == 'ce_dice':
        return CEDice(weight=cfg.get('ce_weight', None), dice_smooth=cfg.get('dice_smooth',1.0))
    if t == 'dice':
        return DiceLoss(smooth=cfg.get('dice_smooth',1.0))
    raise ValueError("unknown loss type: "+str(t))

class MaskedBinaryBCEWithLogits(nn.Module):
    def __init__(self, pos_weight=None):
        super().__init__()
        if pos_weight is not None:
            pos_weight = torch.tensor(pos_weight)
        self.crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction='none')
    def forward(self, logits, targets, mask):
        if targets.dim() == 3:
            targets = targets.unsqueeze(1).float()
        else:
            targets = targets.float()
        if mask.dim() == 3:
            m = mask.unsqueeze(1).float()
        else:
            m = mask.float()
        loss = self.crit(logits, targets)
        loss = (loss * m).sum() / (m.sum() + 1e-16)
        return loss

class MaskedDiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = float(smooth)
    def forward(self, logits, targets, mask):
        probs, t = _flatten_probs_and_targets_from_logits(logits, targets)
        N, C, H, W = probs.shape
        if mask.dim() == 3:
            m = mask.unsqueeze(1).float().expand(N, C, H, W)
        else:
            m = mask.float().expand(N, C, H, W)
        probs_flat = (probs * m).view(N, C, -1)
        t_flat = (t * m).view(N, C, -1)
        inter = (probs_flat * t_flat).sum(-1)
        union = (probs_flat + t_flat).sum(-1)
        dice_score = (2. * inter + self.smooth) / (union + self.smooth)
        dice_loss = 1. - dice_score
        return dice_loss.mean()

class MaskedDiceBCE(nn.Module):
    def __init__(self, alpha=1.0, dice_smooth=1.0, pos_weight=None):
        super().__init__()
        self.bce = MaskedBinaryBCEWithLogits(pos_weight=pos_weight)
        self.dice = MaskedDiceLoss(smooth=dice_smooth)
        self.alpha = alpha
    def forward(self, logits, targets, mask):
        b = self.bce(logits, targets, mask)
        d = self.dice(logits, targets, mask)
        return b + self.alpha * d
