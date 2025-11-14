"""
Dual Heterogeneous UNet implementation for MCF (Mutual Consistency Framework).
Combines UNet and UNet++ as two branches for semi-supervised learning.
"""

import torch
import torch.nn as nn
from .unet import UNet
from .unetpp import UNetPP


class DualHeteroUNet(nn.Module):
    """
    Dual Heterogeneous UNet model combining UNet and UNet++ for MCF training.
    
    This model creates two different network architectures:
    - Branch 1: Standard UNet
    - Branch 2: UNet++ (UNet Plus Plus)
    
    The heterogeneous design helps improve robustness in semi-supervised learning
    by providing diverse predictions that can be used for mutual consistency training.
    
    Args:
        n_channels (int): Number of input channels
        n_classes (int): Number of output classes  
        bilinear (bool): Whether to use bilinear upsampling
        norm_type (str): Type of normalization ('batch', 'instance', 'group', 'none')
        unet_deep_supervision (bool): Whether to use deep supervision for UNet
        unetpp_deep_supervision (bool): Whether to use deep supervision for UNet++
    """
    
    def __init__(self, n_channels=3, n_classes=1, bilinear=False, norm_type='batch',
                 unet_deep_supervision=False, unetpp_deep_supervision=False):
        super(DualHeteroUNet, self).__init__()
        
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.norm_type = norm_type
        
        # Branch 1: Standard UNet
        self.branch1 = UNet(
            in_channels=n_channels,
            num_classes=n_classes,
            bilinear=bilinear,
            norm=norm_type
        )
        
        # Branch 2: UNet++
        self.branch2 = UNetPP(
            n_channels=n_channels,
            n_classes=n_classes,
            bilinear=bilinear,
            norm_type=norm_type,
            deep_supervision=unetpp_deep_supervision
        )
        
        self.unet_deep_supervision = unet_deep_supervision
        self.unetpp_deep_supervision = unetpp_deep_supervision

    def forward(self, x, branch=None):
        """
        Forward pass through the dual heterogeneous network.
        
        Args:
            x (torch.Tensor): Input tensor of shape (B, C, H, W)
            branch (str, optional): Which branch to use ('branch1', 'branch2', or None for both)
            
        Returns:
            If branch is specified: output from that branch
            If branch is None: tuple of (branch1_output, branch2_output)
        """
        if branch == 'branch1':
            return self.branch1(x)
        elif branch == 'branch2':
            return self.branch2(x)
        else:
            # Return outputs from both branches
            out1 = self.branch1(x)
            out2 = self.branch2(x)
            return out1, out2

    def forward_branch1(self, x):
        """Forward pass through branch 1 (UNet) only"""
        return self.branch1(x)
    
    def forward_branch2(self, x):
        """Forward pass through branch 2 (UNet++) only"""
        return self.branch2(x)

    def predict(self, x, branch=None):
        """
        Prediction method for inference with probability outputs.
        
        Args:
            x (torch.Tensor): Input tensor
            branch (str, optional): Which branch to use for prediction
            
        Returns:
            Probability predictions (after sigmoid/softmax)
        """
        self.eval()
        with torch.no_grad():
            if branch == 'branch1':
                logits = self.branch1(x)
            elif branch == 'branch2':
                logits = self.branch2(x)
                # Handle deep supervision output
                if self.unetpp_deep_supervision and isinstance(logits, list):
                    logits = logits[0]  # Use main output
            else:
                # Return predictions from both branches
                logits1 = self.branch1(x)
                logits2 = self.branch2(x)
                if self.unetpp_deep_supervision and isinstance(logits2, list):
                    logits2 = logits2[0]
                
                # Convert to probabilities
                if self.n_classes == 1:
                    probs1 = torch.sigmoid(logits1)
                    probs2 = torch.sigmoid(logits2)
                else:
                    probs1 = torch.softmax(logits1, dim=1)
                    probs2 = torch.softmax(logits2, dim=1)
                
                return probs1, probs2
            
            # Convert single branch output to probabilities
            if self.n_classes == 1:
                probs = torch.sigmoid(logits)
            else:
                probs = torch.softmax(logits, dim=1)
            
            return probs

    def get_branch_outputs(self, x):
        """
        Get outputs from both branches separately (useful for MCF training).
        
        Args:
            x (torch.Tensor): Input tensor
            
        Returns:
            tuple: (branch1_logits, branch2_logits)
        """
        branch1_out = self.branch1(x)
        branch2_out = self.branch2(x)
        
        # Handle deep supervision for UNet++
        if self.unetpp_deep_supervision and isinstance(branch2_out, list):
            branch2_out = branch2_out[0]  # Use main output for consistency
            
        return branch1_out, branch2_out

    def count_parameters(self):
        """Count total trainable parameters in both branches"""
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        branch1_params = sum(p.numel() for p in self.branch1.parameters() if p.requires_grad)
        branch2_params = sum(p.numel() for p in self.branch2.parameters() if p.requires_grad)
        
        return {
            'total': total_params,
            'branch1_unet': branch1_params,
            'branch2_unetpp': branch2_params
        }

    def get_branch_models(self):
        """Get the individual branch models (useful for separate optimization)"""
        return self.branch1, self.branch2

    def load_pretrained_branches(self, branch1_path=None, branch2_path=None):
        """
        Load pretrained weights for individual branches.
        
        Args:
            branch1_path (str, optional): Path to UNet pretrained weights
            branch2_path (str, optional): Path to UNet++ pretrained weights
        """
        if branch1_path is not None:
            branch1_state = torch.load(branch1_path, map_location='cpu')
            self.branch1.load_state_dict(branch1_state, strict=False)
            print(f"Loaded pretrained weights for Branch 1 (UNet) from {branch1_path}")
            
        if branch2_path is not None:
            branch2_state = torch.load(branch2_path, map_location='cpu')
            self.branch2.load_state_dict(branch2_state, strict=False)
            print(f"Loaded pretrained weights for Branch 2 (UNet++) from {branch2_path}")

    def freeze_branch(self, branch='branch1'):
        """
        Freeze parameters of a specific branch.
        
        Args:
            branch (str): Which branch to freeze ('branch1' or 'branch2')
        """
        if branch == 'branch1':
            for param in self.branch1.parameters():
                param.requires_grad = False
            print("Frozen Branch 1 (UNet) parameters")
        elif branch == 'branch2':
            for param in self.branch2.parameters():
                param.requires_grad = False
            print("Frozen Branch 2 (UNet++) parameters")

    def unfreeze_branch(self, branch='branch1'):
        """
        Unfreeze parameters of a specific branch.
        
        Args:
            branch (str): Which branch to unfreeze ('branch1' or 'branch2')
        """
        if branch == 'branch1':
            for param in self.branch1.parameters():
                param.requires_grad = True
            print("Unfrozen Branch 1 (UNet) parameters")
        elif branch == 'branch2':
            for param in self.branch2.parameters():
                param.requires_grad = True
            print("Unfrozen Branch 2 (UNet++) parameters")


if __name__ == "__main__":
    # Test the dual heterogeneous model
    model = DualHeteroUNet(n_channels=3, n_classes=1, bilinear=True)
    
    # Print parameter counts
    param_counts = model.count_parameters()
    print("Parameter counts:")
    for key, count in param_counts.items():
        print(f"  {key}: {count:,}")
    
    # Test forward pass
    x = torch.randn(2, 3, 256, 256)
    print(f"\nInput shape: {x.shape}")
    
    # Test both branches
    with torch.no_grad():
        out1, out2 = model(x)
        print(f"Branch 1 (UNet) output shape: {out1.shape}")
        print(f"Branch 2 (UNet++) output shape: {out2.shape}")
        
        # Test individual branch calls
        out_b1 = model(x, branch='branch1')
        out_b2 = model(x, branch='branch2')
        print(f"Individual branch 1 output shape: {out_b1.shape}")
        print(f"Individual branch 2 output shape: {out_b2.shape}")
        
        # Test prediction method
        pred1, pred2 = model.predict(x)
        print(f"Prediction 1 shape: {pred1.shape}, range: [{pred1.min():.3f}, {pred1.max():.3f}]")
        print(f"Prediction 2 shape: {pred2.shape}, range: [{pred2.min():.3f}, {pred2.max():.3f}]")