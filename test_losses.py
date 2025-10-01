# test_losses.py
import torch
from models.unet import UNet
from losses.losses import DiceBCE, BinaryBCEWithLogits, DiceLoss, CEDice
import numpy as np

torch.manual_seed(0)

def show_header(s):
    print("\n" + "="*10 + " " + s + " " + "="*10)

# 1) smoke test: use UNet to produce logits, use DiceBCE on single-channel logits
def test_bce_dice_with_unet():
    show_header("BCE + Dice (single-channel logits)")
    model = UNet(in_channels=3, num_classes=1, base_c=16, bilinear=True, norm='in')  # smaller model
    model.eval()
    # create a tiny batch
    N, C, H, W = 2, 3, 128, 128
    x = torch.randn(N, C, H, W)
    with torch.no_grad():
        logits = model(x)   # shape (N,1,H,W)
    print("logits.shape:", logits.shape)

    # Create targets: one full foreground, one full background
    t_all0 = torch.zeros(N, H, W, dtype=torch.long)   # shape (N,H,W)
    t_all1 = torch.ones(N, H, W, dtype=torch.long)
    # make a mixed target for realistic test
    t_mixed = torch.zeros_like(t_all0)
    t_mixed[:, H//4:3*H//4, W//4:3*W//4] = 1

    # For BCE-based loss we want float (N,1,H,W)
    targets = (t_mixed.unsqueeze(1).float())

    loss_fn = DiceBCE(alpha=1.0)  # BCE + Dice
    logits_rand = torch.randn_like(logits)  # random logits
    loss = loss_fn(logits_rand, targets)
    print("loss(random logits):", float(loss))

    # perfect prediction (simulate logits -> very positive where mask==1, very negative where 0)
    perfect_logits = torch.zeros_like(logits)
    perfect_logits[:,0] = (targets[:,0] * 20.0) + ((1-targets[:,0]) * -20.0)  # large margin
    loss_perfect = loss_fn(perfect_logits, targets)
    print("loss(perfect logits):", float(loss_perfect))

    # opposite prediction
    opp_logits = -perfect_logits
    loss_opp = loss_fn(opp_logits, targets)
    print("loss(opposite logits):", float(loss_opp))

    # backward test
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    logits_train = model(x)         # requires_grad True
    targets_train = t_mixed.unsqueeze(1).float()
    loss_train = loss_fn(logits_train, targets_train)
    loss_train.backward()
    grads_exist = any((p.grad is not None and p.grad.abs().sum() > 0).item() for p in model.parameters() if p.requires_grad)
    print("backward produced grads:", grads_exist)
    opt.zero_grad()

# 2) test DiceLoss alone (works for multi-class or binary shapes)
def test_dice_alone():
    show_header("DiceLoss only")
    loss_dice = DiceLoss(smooth=1.0)
    # binary single-channel case: logits shape (N,1,H,W), targets (N,H,W) or (N,1,H,W)
    N, H, W = 2, 64, 64
    logits = torch.randn(N, 1, H, W)
    targets = torch.randint(0, 2, (N, H, W)).long()
    l = loss_dice(logits, targets)
    print("dice loss (random):", float(l))

# 3) CrossEntropy + Dice (multi-class) test
def test_ce_dice_multi():
    show_header("CrossEntropy + Dice (multi-class, C=2)")
    loss_ce_dice = CEDice()
    N, C, H, W = 2, 2, 64, 64
    logits = torch.randn(N, C, H, W)
    targets = torch.randint(0, C, (N, H, W)).long()
    loss_val = loss_ce_dice(logits, targets)
    print("ce+dice loss(random):", float(loss_val))

# 4) additional shape/dtype checks and helpful hints
def test_shape_mismatch_warnings():
    show_header("Shape / dtype expectations (hints)")
    print(" - BCEWithLogits: logits (N,1,H,W), targets -> float (N,1,H,W) or (N,H,W) then unsqueeze")
    print(" - CEDice: logits (N,C,H,W), targets -> long (N,H,W)")
    print(" - DiceLoss: accepts both (binary single-channel or multi-class)")

if __name__ == '__main__':
    test_bce_dice_with_unet()
    test_dice_alone()
    test_ce_dice_multi()
    test_shape_mismatch_warnings()
    print("\nAll tests done.")
