# models/unet.py
import torch
import torch.nn as nn
import torch.nn.functional as F

def _get_norm_layer(norm):
    if norm == 'bn':
        return lambda channels: nn.BatchNorm2d(channels)
    elif norm == 'in':
        return lambda channels: nn.InstanceNorm2d(channels, affine=True)
    elif norm == 'gn':
        return lambda channels: nn.GroupNorm(num_groups=min(8, max(1, channels//2)), num_channels=channels)
    else:
        return lambda channels: nn.Identity()

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, mid_ch=None, norm='bn'):
        super().__init__()
        if mid_ch is None:
            mid_ch = out_ch
        Norm = _get_norm_layer(norm)
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            Norm(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, kernel_size=3, padding=1, bias=False),
            Norm(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class Down(nn.Module):
    def __init__(self, in_ch, out_ch, norm='bn'):
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch, norm=norm)
        )
    def forward(self, x):
        return self.pool_conv(x)

class Up(nn.Module):
    """
    Up module that accepts:
      in_ch   : channels of decoder input (from previous layer)
      skip_ch : channels of encoder skip connection
      out_ch  : desired output channels after this up-block
    bilinear=True -> Upsample + 1x1 conv to reduce channels (in_ch -> in_ch//2), then concat with skip_ch
    bilinear=False -> ConvTranspose2d(in_ch, in_ch//2) then concat
    After concat channels = in_ch//2 + skip_ch, pass through DoubleConv(...)
    """
    def __init__(self, in_ch, skip_ch, out_ch, bilinear=True, norm='bn'):
        super().__init__()
        self.bilinear = bilinear
        self.skip_ch = skip_ch
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.norm = norm

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            # reduce channels after upsample: in_ch -> in_ch//2
            self.reduce = nn.Conv2d(in_ch, in_ch // 2, kernel_size=1, bias=False)
            # concatenated channels = in_ch//2 + skip_ch
            self.conv = DoubleConv(in_ch // 2 + skip_ch, out_ch, mid_ch=(in_ch // 2), norm=norm)
        else:
            # ConvTranspose halves channels: in_ch -> in_ch//2
            self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_ch // 2 + skip_ch, out_ch, norm=norm)

    def forward(self, x1, x2):
        # x1: decoder feature (in_ch), x2: encoder skip (skip_ch)
        x1 = self.up(x1)
        if self.bilinear:
            x1 = self.reduce(x1)
        # pad if needed
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        if diffY != 0 or diffX != 0:
            x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                            diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class OutConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1)
    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=1, base_c=64, bilinear=True, norm='bn'):
        super().__init__()
        self.inc = DoubleConv(in_channels, base_c, norm=norm)
        self.down1 = Down(base_c, base_c*2, norm=norm)
        self.down2 = Down(base_c*2, base_c*4, norm=norm)
        self.down3 = Down(base_c*4, base_c*8, norm=norm)
        self.down4 = Down(base_c*8, base_c*16, norm=norm)

        # Up blocks: specify in_ch (decoder input channels), skip_ch (encoder channels), out_ch
        self.up1 = Up(base_c*16, base_c*8, base_c*8, bilinear=bilinear, norm=norm)
        self.up2 = Up(base_c*8, base_c*4, base_c*4, bilinear=bilinear, norm=norm)
        self.up3 = Up(base_c*4, base_c*2, base_c*2, bilinear=bilinear, norm=norm)
        self.up4 = Up(base_c*2, base_c, base_c, bilinear=bilinear, norm=norm)

        self.outc = OutConv(base_c, num_classes)
        self._init_weights()

    def forward(self, x):
        x1 = self.inc(x)      # base_c
        x2 = self.down1(x1)   # base_c*2
        x3 = self.down2(x2)   # base_c*4
        x4 = self.down3(x3)   # base_c*8
        x5 = self.down4(x4)   # base_c*16
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if getattr(m, 'bias', None) is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d, nn.GroupNorm)):
                if hasattr(m, 'weight') and m.weight is not None:
                    nn.init.ones_(m.weight)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.zeros_(m.bias)

    def num_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def predict(self, x, threshold=0.5):
        logits = self.forward(x)
        if logits.shape[1] == 1:
            probs = torch.sigmoid(logits)
            return (probs > threshold).long()
        else:
            probs = torch.softmax(logits, dim=1)
            return torch.argmax(probs, dim=1)
