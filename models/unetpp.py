"""
UNet++ (UNet Plus Plus) implementation for medical image segmentation.
Based on the paper: "UNet++: A Nested U-Net Architecture for Medical Image Segmentation"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None, norm_type='batch'):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        
        # Get normalization layer
        if norm_type == 'batch':
            norm_layer = nn.BatchNorm2d
        elif norm_type == 'instance':
            norm_layer = nn.InstanceNorm2d
        elif norm_type == 'group':
            norm_layer = lambda channels: nn.GroupNorm(8, channels)
        else:
            norm_layer = nn.Identity
        
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            norm_layer(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            norm_layer(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""

    def __init__(self, in_channels, out_channels, norm_type='batch'):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels, norm_type=norm_type)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class UpPlus(nn.Module):
    """Upscaling for UNet++ with multiple skip connections"""

    def __init__(self, in_channels, out_channels, norm_type='batch', bilinear=True):
        super().__init__()

        # if bilinear, use the normal convolutions to reduce the number of channels
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2, norm_type=norm_type)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels, norm_type=norm_type)

    def forward(self, x1, *skip_connections):
        """
        x1: feature from lower level
        skip_connections: multiple skip connections from same level
        """
        x1 = self.up(x1)
        
        # Concatenate all skip connections
        inputs = [x1] + list(skip_connections)
        
        # Ensure all tensors have the same spatial dimensions
        target_size = x1.shape[2:]
        aligned_inputs = []
        for inp in inputs:
            if inp.shape[2:] != target_size:
                inp = F.interpolate(inp, size=target_size, mode='bilinear', align_corners=True)
            aligned_inputs.append(inp)
        
        x = torch.cat(aligned_inputs, dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class UNetPP(nn.Module):
    """
    UNet++ implementation with nested skip pathways and deep supervision.
    
    Args:
        n_channels (int): Number of input channels
        n_classes (int): Number of output classes
        bilinear (bool): Whether to use bilinear upsampling
        norm_type (str): Type of normalization ('batch', 'instance', 'group', 'none')
        deep_supervision (bool): Whether to use deep supervision
    """
    
    def __init__(self, n_channels=3, n_classes=1, bilinear=False, norm_type='batch', deep_supervision=False):
        super(UNetPP, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.deep_supervision = deep_supervision

        # Encoder
        self.inc = DoubleConv(n_channels, 64, norm_type=norm_type)
        self.down1 = Down(64, 128, norm_type=norm_type)
        self.down2 = Down(128, 256, norm_type=norm_type)
        self.down3 = Down(256, 512, norm_type=norm_type)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor, norm_type=norm_type)

        # Nested skip pathways (UNet++ specific)
        # Level 0 (skip connections at encoder level 0)
        self.up1_0 = UpPlus(128 + 64, 64, norm_type=norm_type, bilinear=bilinear)
        self.up2_0 = UpPlus(256 + 128, 128, norm_type=norm_type, bilinear=bilinear)
        self.up3_0 = UpPlus(512 + 256, 256, norm_type=norm_type, bilinear=bilinear)
        self.up4_0 = UpPlus((1024 // factor) + 512, 512, norm_type=norm_type, bilinear=bilinear)
        
        # Level 1 (skip connections with 1 intermediate node)
        self.up1_1 = UpPlus(128 + 64 + 64, 64, norm_type=norm_type, bilinear=bilinear)
        self.up2_1 = UpPlus(256 + 128 + 128, 128, norm_type=norm_type, bilinear=bilinear)
        self.up3_1 = UpPlus(512 + 256 + 256, 256, norm_type=norm_type, bilinear=bilinear)
        
        # Level 2 (skip connections with 2 intermediate nodes)
        self.up1_2 = UpPlus(128 + 64 + 64 + 64, 64, norm_type=norm_type, bilinear=bilinear)
        self.up2_2 = UpPlus(256 + 128 + 128 + 128, 128, norm_type=norm_type, bilinear=bilinear)
        
        # Level 3 (skip connections with 3 intermediate nodes)
        self.up1_3 = UpPlus(128 + 64 + 64 + 64 + 64, 64, norm_type=norm_type, bilinear=bilinear)

        # Output layers for deep supervision
        if deep_supervision:
            self.out1 = OutConv(64, n_classes)
            self.out2 = OutConv(64, n_classes)
            self.out3 = OutConv(64, n_classes)
            self.out4 = OutConv(64, n_classes)
        else:
            self.outc = OutConv(64, n_classes)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize model weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # Encoder path
        x0_0 = self.inc(x)      # 64 channels
        x1_0 = self.down1(x0_0) # 128 channels
        x2_0 = self.down2(x1_0) # 256 channels
        x3_0 = self.down3(x2_0) # 512 channels
        x4_0 = self.down4(x3_0) # 1024 channels (or 512 if bilinear)

        # Nested skip pathways
        # Column 0 (standard U-Net skip connections)
        x3_1 = self.up4_0(x4_0, x3_0)
        x2_1 = self.up3_0(x3_1, x2_0)
        x1_1 = self.up2_0(x2_1, x1_0)
        x0_1 = self.up1_0(x1_1, x0_0)

        # Column 1 (skip connections with 1 intermediate node)
        x2_2 = self.up3_1(x3_1, x2_0, x2_1)
        x1_2 = self.up2_1(x2_2, x1_0, x1_1)
        x0_2 = self.up1_1(x1_2, x0_0, x0_1)

        # Column 2 (skip connections with 2 intermediate nodes)
        x1_3 = self.up2_2(x2_2, x1_0, x1_1, x1_2)
        x0_3 = self.up1_2(x1_3, x0_0, x0_1, x0_2)

        # Column 3 (skip connections with 3 intermediate nodes)
        x0_4 = self.up1_3(x1_3, x0_0, x0_1, x0_2, x0_3)

        if self.deep_supervision:
            # Deep supervision: return outputs from multiple levels
            out1 = self.out1(x0_1)
            out2 = self.out2(x0_2)
            out3 = self.out3(x0_3)
            out4 = self.out4(x0_4)
            return [out4, out3, out2, out1]  # Return in order of importance
        else:
            # Standard output from the deepest path
            logits = self.outc(x0_4)
            return logits

    def predict(self, x):
        """Prediction method for inference"""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            if self.deep_supervision:
                # Use the main output (first in list)
                logits = logits[0]
            
            if self.n_classes == 1:
                # Binary segmentation
                probs = torch.sigmoid(logits)
            else:
                # Multi-class segmentation
                probs = F.softmax(logits, dim=1)
            
            return probs

    def count_parameters(self):
        """Count the number of trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test the model
    model = UNetPP(n_channels=3, n_classes=1, bilinear=True, deep_supervision=False)
    print(f"Model parameters: {model.count_parameters():,}")
    
    # Test forward pass
    x = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        output = model(x)
        print(f"Input shape: {x.shape}")
        print(f"Output shape: {output.shape}")
        
    # Test with deep supervision
    model_ds = UNetPP(n_channels=3, n_classes=1, deep_supervision=True)
    with torch.no_grad():
        outputs = model_ds(x)
        print(f"Deep supervision outputs: {[out.shape for out in outputs]}")