"""
Model factory for creating different model architectures.
"""

from .unet import UNet
from .dual_unet import DualUNet
from .unetpp import UNetPP
from .dual_hetero_unet import DualHeteroUNet


def create_model(model_type='unet', **kwargs):
    """
    Create model based on model_type.
    
    Args:
        model_type (str): Type of model to create ('unet', 'dual_unet', 'unetpp', 'dual_hetero_unet')
        **kwargs: Model configuration parameters
        
    Returns:
        torch.nn.Module: Created model
    """
    model_type = model_type.lower()
    
    if model_type == 'unet':
        return UNet(**kwargs)
    elif model_type == 'dual_unet':
        return DualUNet(**kwargs)
    elif model_type == 'unetpp':
        return UNetPP(**kwargs)
    elif model_type == 'dual_hetero_unet':
        return DualHeteroUNet(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}. "
                        f"Supported types: ['unet', 'dual_unet', 'unetpp', 'dual_hetero_unet']")


def get_model_from_config(config):
    """
    Create model from configuration dictionary.
    
    Args:
        config (dict): Configuration dictionary containing model parameters
        
    Returns:
        torch.nn.Module: Created model
    """
    model_cfg = config.get('model', {})
    model_type = model_cfg.get('type', 'unet')
    
    # Extract model parameters with proper mapping
    model_params = {}
    
    # Common parameters for all models
    model_params['n_channels'] = model_cfg.get('in_channels', model_cfg.get('n_channels', 3))
    model_params['n_classes'] = model_cfg.get('num_classes', model_cfg.get('n_classes', 1))
    model_params['bilinear'] = model_cfg.get('bilinear', True)
    
    # Handle normalization parameter
    norm_mapping = {'in': 'instance', 'bn': 'batch', 'gn': 'group', 'none': 'none'}
    norm_type = model_cfg.get('norm', model_cfg.get('norm_type', 'batch'))
    if norm_type in norm_mapping:
        norm_type = norm_mapping[norm_type]
    model_params['norm_type'] = norm_type
    
    # Model-specific parameters
    if model_type in ['unet', 'dual_unet']:
        # Legacy parameter mapping for existing models
        if 'base_c' in model_cfg:
            model_params['base_c'] = model_cfg['base_c']
        if 'norm' in model_cfg:
            model_params['norm'] = model_cfg['norm']
    
    elif model_type in ['unetpp', 'dual_hetero_unet']:
        # UNet++ specific parameters
        if model_type == 'unetpp':
            model_params['deep_supervision'] = model_cfg.get('deep_supervision', False)
        elif model_type == 'dual_hetero_unet':
            model_params['unet_deep_supervision'] = model_cfg.get('unet_deep_supervision', False)
            model_params['unetpp_deep_supervision'] = model_cfg.get('unetpp_deep_supervision', False)
    
    return create_model(model_type, **model_params)