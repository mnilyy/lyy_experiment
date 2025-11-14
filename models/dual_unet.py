# models/dual_unet.py
import torch
import torch.nn as nn
from .unet import UNet

class DualUNet(nn.Module):
    """
    双分支 UNet 模型，用于 Cross Pseudo Supervision (CPS) 训练
    
    包含两个独立的 UNet 分支：
    - branch1: 主分支，用于推理和验证
    - branch2: 辅助分支，仅用于训练时的 CPS
    """
    
    def __init__(self, in_channels=3, num_classes=1, base_c=64, bilinear=True, norm='bn'):
        super().__init__()
        
        # 创建两个独立的 UNet 分支
        self.branch1 = UNet(
            in_channels=in_channels,
            num_classes=num_classes,
            base_c=base_c,
            bilinear=bilinear,
            norm=norm
        )
        
        self.branch2 = UNet(
            in_channels=in_channels,
            num_classes=num_classes,
            base_c=base_c,
            bilinear=bilinear,
            norm=norm
        )
        
        self.num_classes = num_classes
    
    def forward(self, x, branch='both'):
        """
        前向传播
        
        Args:
            x: 输入张量 [B, C, H, W]
            branch: 指定使用哪个分支
                - 'both': 返回两个分支的输出 (默认，用于训练)
                - 'branch1': 只返回分支1的输出 (用于推理/验证)
                - 'branch2': 只返回分支2的输出
        
        Returns:
            如果 branch='both': (logits1, logits2)
            否则: logits
        """
        if branch == 'both':
            logits1 = self.branch1(x)
            logits2 = self.branch2(x)
            return logits1, logits2
        elif branch == 'branch1':
            return self.branch1(x)
        elif branch == 'branch2':
            return self.branch2(x)
        else:
            raise ValueError(f"Invalid branch: {branch}. Must be 'both', 'branch1', or 'branch2'")
    
    def predict(self, x, threshold=0.5, branch='branch1'):
        """
        预测方法，默认使用分支1进行推理
        
        Args:
            x: 输入张量
            threshold: 二值分割阈值
            branch: 使用哪个分支进行预测
        
        Returns:
            预测结果 (硬标签)
        """
        if branch == 'branch1':
            return self.branch1.predict(x, threshold)
        elif branch == 'branch2':
            return self.branch2.predict(x, threshold)
        else:
            raise ValueError(f"Invalid branch for prediction: {branch}")
    
    def num_params(self):
        """返回模型总参数数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_branch_params(self):
        """返回每个分支的参数数量"""
        branch1_params = self.branch1.num_params()
        branch2_params = self.branch2.num_params()
        return {
            'branch1': branch1_params,
            'branch2': branch2_params,
            'total': branch1_params + branch2_params
        }