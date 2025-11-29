"""
Pluggable Prior (distance-based) module for CPS binary segmentation.

This module converts signed distance maps to a probabilistic prior and then to
logit biases that can be added to model logits when generating pseudo labels.

Key points:
- Expects a signed distance map aligned with the current input (positive inside,
  negative outside), measured in pixels.
- Uses a symmetric S-shaped mapping: p_prior(d) = sigmoid(sign(d) * (|d|/tau)^gamma).
- Converts the prior to a logit bias: b(d) = logit(p_prior(d)), then fuses: z' = z + alpha * b(d).
- Provides a scheduling helper for alpha across epochs.
- Accepts numpy arrays or torch tensors and returns torch tensors with proper device/dtype.

Example (CPS pseudo label generation):
    injector = PriorInjector(tau=5.0, gamma=1.5, schedule={
        'type': 'linear', 'start': 0.0, 'end': 1.0, 'warmup_epochs': 0
    })
    with torch.no_grad():
        # logits: (N, 1, H, W), distance: (N, H, W) or (N, 1, H, W)
        new_logits, p_prior, bias = injector.augment_logits(
            logits.detach(), distance=distance_map,
            epoch=current_epoch, total_epochs=total_epochs,
            return_prior=True
        )
        pseudo_hard = hard_pseudolabel_from_logits(new_logits, threshold_logit=0.0)
        # Or use soft pseudo labels
        pseudo_soft = soft_pseudolabel_from_logits(new_logits)

Notes:
- This module does not compute the distance map; provide a precomputed, aligned
  signed distance for each image.
- For multi-class outputs (C > 1), the same bias can be broadcast to all channels.
"""

from typing import Optional, Tuple, Union, Literal, Dict

import numpy as np
import torch


TensorLike = Union[torch.Tensor, np.ndarray]


def _to_tensor(x: TensorLike, device: Optional[torch.device] = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Convert numpy/torch to torch tensor on the desired device/dtype."""
    if isinstance(x, torch.Tensor):
        return x.to(device=device if device is not None else x.device, dtype=dtype)
    arr = np.asarray(x)
    t = torch.from_numpy(arr)
    return t.to(device=device if device is not None else torch.device('cpu'), dtype=dtype)


def _ensure_4d_channels(t: torch.Tensor) -> torch.Tensor:
    """Ensure tensor has shape (N, C, H, W), adding a channel dim if needed."""
    if t.ndim == 4:
        return t
    if t.ndim == 3:
        return t.unsqueeze(1)
    raise ValueError(f"Expected 3D or 4D tensor, got shape {tuple(t.shape)}")


def compute_prior_symmetric_sigmoid(
    distance: TensorLike,
    tau: float = 5.0,
    gamma: float = 1.5,
    d_max: Optional[float] = None,
    eps: float = 1e-4,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Map signed distance to probabilistic prior via symmetric S-shaped function.

    p_prior(d) = sigmoid(sign(d) * (|d| / tau) ** gamma)

    Args:
        distance: Signed distance map (positive inside, negative outside),
                  shape (N, H, W) or (N, 1, H, W); numpy or torch.
        tau: Pixel scale controlling the slope around the boundary.
        gamma: Nonlinearity to strengthen core/outer zones.
        d_max: Optional clamp for |d| to limit extreme distances.
        eps: Clamp for numerical stability when later taking logit.
        device: Target torch device; if None, inferred from inputs.

    Returns:
        p_prior: torch.Tensor of shape matching input distance, values in (eps, 1-eps).
    """
    d = _to_tensor(distance, device=device, dtype=torch.float32)
    if d_max is not None:
        d = torch.clamp(d, min=-float(d_max), max=float(d_max))

    s = torch.sign(d)
    a = torch.abs(d)
    # Avoid division by zero
    tau_safe = max(float(tau), 1e-6)
    base = (a / tau_safe) ** float(gamma)
    x = s * base
    p = torch.sigmoid(x)
    if eps is not None and eps > 0:
        p = torch.clamp(p, float(eps), 1.0 - float(eps))
    return p


def logit_from_prior(
    p_prior: TensorLike,
    eps: float = 1e-4,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Convert prior probability to logit bias, with stability clamping."""
    p = _to_tensor(p_prior, device=device, dtype=torch.float32)
    if eps is not None and eps > 0:
        p = torch.clamp(p, float(eps), 1.0 - float(eps))
    # Stable logit = log(p) - log(1-p)
    return torch.log(p) - torch.log1p(-p)


def apply_bias_to_logits(
    logits: torch.Tensor,
    distance: Optional[TensorLike] = None,
    prior: Optional[TensorLike] = None,
    alpha: float = 1.0,
    tau: float = 5.0,
    gamma: float = 1.5,
    d_max: Optional[float] = None,
    eps: float = 1e-4,
    detach_bias: bool = True,
    return_prior: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Fuse prior-derived bias into logits: z' = z + alpha * logit(p_prior).

    Args:
        logits: Model logits, shape (N, C, H, W).
        distance: Signed distance map (N, H, W) or (N, 1, H, W). Provide either distance or prior.
        prior: Prior probability (N, H, W) or (N, 1, H, W). If given, distance is ignored.
        alpha: Fusion weight for the bias.
        tau, gamma, d_max, eps: Parameters for prior mapping and stability.
        detach_bias: Detach computed bias to ensure no gradients flow through prior.
        return_prior: If True, also return p_prior alongside new logits.

    Returns:
        (new_logits, p_prior_or_None)
    """
    if prior is None and distance is None:
        raise ValueError("Either 'distance' or 'prior' must be provided.")

    device = logits.device

    if prior is None:
        p = compute_prior_symmetric_sigmoid(distance, tau=tau, gamma=gamma, d_max=d_max, eps=eps, device=device)
    else:
        p = _to_tensor(prior, device=device, dtype=torch.float32)
        if eps is not None and eps > 0:
            p = torch.clamp(p, float(eps), 1.0 - float(eps))

    b = logit_from_prior(p, eps=eps, device=device)
    if detach_bias:
        b = b.detach()

    # Align dimensions and broadcast to channel dim
    b4 = _ensure_4d_channels(b)
    if logits.ndim != 4:
        raise ValueError(f"logits must be 4D (N,C,H,W), got shape {tuple(logits.shape)}")
    if b4.shape[1] == 1 and logits.shape[1] > 1:
        b4 = b4.expand(-1, logits.shape[1], -1, -1)
    elif b4.shape[1] != 1 and b4.shape[1] != logits.shape[1]:
        raise ValueError("Bias channel must be 1 or match logits channels.")

    new_logits = logits + float(alpha) * b4

    if return_prior:
        return new_logits, p
    return new_logits, None


def alpha_schedule(
    epoch: int,
    total_epochs: int,
    schedule: Literal['linear', 'cosine'] = 'linear',
    start: float = 0.0,
    end: float = 1.0,
    warmup_epochs: int = 0,
    power: float = 1.0,
) -> float:
    """Compute alpha according to a simple schedule with optional warmup."""
    e = max(0, min(int(epoch), int(total_epochs)))
    t = max(0, e - int(warmup_epochs))
    T = max(1, int(total_epochs) - int(warmup_epochs))
    if schedule == 'linear':
        frac = t / T
        return float(start + (end - start) * (frac ** power))
    elif schedule == 'cosine':
        import math
        frac = t / T
        cosv = 0.5 * (1.0 - math.cos(math.pi * frac))
        return float(start + (end - start) * cosv)
    # Fallback: step to end after warmup
    return float(end if e >= warmup_epochs else start)


def hard_pseudolabel_from_logits(logits: torch.Tensor, threshold_logit: float = 0.0) -> torch.Tensor:
    """Create hard pseudo labels (uint8) from logits using a logit threshold (default 0)."""
    return (logits > float(threshold_logit)).to(torch.uint8)


def soft_pseudolabel_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Create soft pseudo labels (probabilities) from logits using sigmoid."""
    return torch.sigmoid(logits)


class PriorInjector:
    """
    Stateful helper to inject distance-based prior into logits with optional scheduling.

    Args:
        tau: Pixel scale in the prior mapping.
        gamma: Nonlinearity in prior mapping.
        d_max: Optional clamp for distances.
        eps: Clamp for numerical stability.
        schedule: Dict specifying alpha schedule, e.g.,
            {'type': 'linear', 'start': 0.0, 'end': 1.0, 'warmup_epochs': 0, 'power': 1.0}
        detach_bias: Detach computed bias to keep prior constant wrt model params.
    """

    def __init__(
        self,
        tau: float = 5.0,
        gamma: float = 1.5,
        d_max: Optional[float] = None,
        eps: float = 1e-4,
        schedule: Optional[Dict] = None,
        detach_bias: bool = True,
    ) -> None:
        self.tau = float(tau)
        self.gamma = float(gamma)
        self.d_max = d_max
        self.eps = float(eps)
        self.schedule = schedule or {
            'type': 'linear', 'start': 0.0, 'end': 1.0, 'warmup_epochs': 0, 'power': 1.0
        }
        self.detach_bias = bool(detach_bias)

    def compute_prior(self, distance: TensorLike, device: Optional[torch.device] = None) -> torch.Tensor:
        return compute_prior_symmetric_sigmoid(
            distance, tau=self.tau, gamma=self.gamma, d_max=self.d_max, eps=self.eps, device=device
        )

    def logit_bias(
        self,
        distance: Optional[TensorLike] = None,
        prior: Optional[TensorLike] = None,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        if prior is None:
            prior = self.compute_prior(distance, device=device)
        b = logit_from_prior(prior, eps=self.eps, device=device)
        return b.detach() if self.detach_bias else b

    def augment_logits(
        self,
        logits: torch.Tensor,
        distance: Optional[TensorLike] = None,
        prior: Optional[TensorLike] = None,
        epoch: Optional[int] = None,
        total_epochs: Optional[int] = None,
        alpha_override: Optional[float] = None,
        return_prior: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """
        Add prior-derived bias to logits. Returns (new_logits, prior_or_None, bias).
        If alpha_override is None and epoch/total_epochs are provided, uses schedule.
        """
        device = logits.device
        p = _to_tensor(prior, device=device, dtype=torch.float32) if prior is not None else self.compute_prior(distance, device=device)
        b = logit_from_prior(p, eps=self.eps, device=device)
        if self.detach_bias:
            b = b.detach()

        b4 = _ensure_4d_channels(b)
        if logits.ndim != 4:
            raise ValueError(f"logits must be 4D (N,C,H,W), got shape {tuple(logits.shape)}")
        if b4.shape[1] == 1 and logits.shape[1] > 1:
            b4 = b4.expand(-1, logits.shape[1], -1, -1)
        elif b4.shape[1] != 1 and b4.shape[1] != logits.shape[1]:
            raise ValueError("Bias channel must be 1 or match logits channels.")

        alpha = float(alpha_override) if alpha_override is not None else 1.0
        if alpha_override is None and epoch is not None and total_epochs is not None:
            sched = self.schedule
            alpha = alpha_schedule(
                int(epoch), int(total_epochs),
                schedule=sched.get('type', 'linear'),
                start=sched.get('start', 0.0),
                end=sched.get('end', 1.0),
                warmup_epochs=sched.get('warmup_epochs', 0),
                power=sched.get('power', 1.0),
            )

        new_logits = logits + alpha * b4
        return new_logits, (p if return_prior else None), b4

    def to_dict(self) -> Dict:
        return {
            'tau': self.tau,
            'gamma': self.gamma,
            'd_max': self.d_max,
            'eps': self.eps,
            'schedule': self.schedule,
            'detach_bias': self.detach_bias,
        }

    # --- New: support generating distance from logits and injecting directly ---
    def augment_logits_from_logits(
        self,
        logits: torch.Tensor,
        epoch: Optional[int] = None,
        total_epochs: Optional[int] = None,
        alpha_override: Optional[float] = None,
        threshold_logit: float = 0.0,
        backend: Literal['scipy', 'cv2'] = 'scipy',
        return_prior: bool = False,
        return_distance: bool = False,
        channel: Optional[int] = 0,
        close_radius: int = 0,
        small_obj_min: int = 0,
        pad: int = 0,
        fill_holes: bool = True,
        repeat_small_removal: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
        """
        Compute signed distance from logits via threshold, derive prior and inject bias.
        Returns (new_logits, prior_or_None, bias, distance_or_None).

        Args:
            logits: (N, C, H, W) model logits.
            epoch/total_epochs/alpha_override: same as augment_logits.
            threshold_logit: hard threshold (default 0.0 => p=0.5) for binary mask.
            backend: 'scipy' or 'cv2' backend for distance transform.
            return_prior: whether to return p_prior.
            return_distance: whether to return computed signed distance.
            channel: which channel to use to derive mask when C>1; if None and C>1 -> error.
        """
        if logits.ndim != 4:
            raise ValueError(f"logits must be 4D (N,C,H,W), got {tuple(logits.shape)}")
        N, C, H, W = logits.shape
        if C > 1 and channel is None:
            raise ValueError("For multi-channel logits, specify 'channel' to derive mask.")
        ch = 0 if channel is None else int(channel)
        if ch < 0 or ch >= C:
            raise ValueError(f"channel index out of range: {ch} for C={C}")

        # Derive binary mask from logits on selected channel
        sel = logits[:, ch:ch+1]
        mask = (sel > float(threshold_logit)).to(torch.uint8)

        # Morphological cleaning aligned with generate_prior_from_val_masks.py
        mask_np = mask.detach().cpu().numpy()
        mask_np = morph_clean_binary_mask(
            mask_np,
            close_radius=close_radius,
            small_obj_min=small_obj_min,
            fill_holes=fill_holes,
            repeat_remove=repeat_small_removal,
        )

        # Compute signed distance via backend (CPU), then move to device
        dist = compute_signed_distance_from_mask(mask_np, backend=backend, device=logits.device, pad=pad)

        # Inject using existing path
        # Determine alpha: override or schedule
        alpha = float(alpha_override) if alpha_override is not None else 1.0
        if alpha_override is None and epoch is not None and total_epochs is not None:
            sched = self.schedule
            alpha = alpha_schedule(
                int(epoch), int(total_epochs),
                schedule=sched.get('type', 'linear'),
                start=sched.get('start', 0.0),
                end=sched.get('end', 1.0),
                warmup_epochs=sched.get('warmup_epochs', 0),
                power=sched.get('power', 1.0),
            )

        new_logits, p = apply_bias_to_logits(
            logits, distance=dist, prior=None,
            alpha=alpha,
            tau=self.tau, gamma=self.gamma, d_max=self.d_max, eps=self.eps,
            detach_bias=self.detach_bias, return_prior=return_prior
        )

        # Compute bias used (for visibility)
        b = logit_from_prior(p if p is not None else self.compute_prior(dist, device=logits.device), eps=self.eps, device=logits.device)
        b = _ensure_4d_channels(b).detach() if self.detach_bias else _ensure_4d_channels(b)

        return new_logits, (p if return_prior else None), b, (dist if return_distance else None)


# --- New: distance transform utilities from logits/masks ---
def compute_signed_distance_from_mask(
    mask: TensorLike,
    backend: Literal['scipy', 'cv2'] = 'scipy',
    device: Optional[torch.device] = None,
    pad: int = 0,
) -> torch.Tensor:
    """
    Compute signed distance map from a binary mask using EDT.
    d = edt(mask) - edt(~mask), positive inside, negative outside.

    Args:
        mask: (N, H, W) or (N, 1, H, W); numpy or torch; dtype bool/uint8/int.
        backend: 'scipy' preferred; fallbacks to 'cv2' if scipy not available.
        device: target torch device for output.
        pad: optional zero padding pixels around mask before EDT (robust near borders).

    Returns:
        distance: torch.Tensor with shape (N, H, W), float32, on device.
    """
    # Move to CPU numpy for EDT backends
    m = _to_tensor(mask, device=torch.device('cpu'), dtype=torch.uint8)
    if m.ndim == 4:
        m = m[:, 0]  # (N, H, W)
    elif m.ndim != 3:
        raise ValueError(f"mask must be (N,H,W) or (N,1,H,W), got {tuple(m.shape)}")
    m_bool = (m > 0).numpy()

    use_scipy = backend == 'scipy'
    dt_list = []
    if use_scipy:
        try:
            from scipy import ndimage as ndi
            for i in range(m_bool.shape[0]):
                mi = m_bool[i]
                if pad and pad > 0:
                    mi_p = np.pad(mi, pad_width=pad, mode='constant', constant_values=False)
                    dt_in_p = ndi.distance_transform_edt(mi_p)
                    dt_out_p = ndi.distance_transform_edt(~mi_p)
                    dt_in = dt_in_p[pad:-pad, pad:-pad]
                    dt_out = dt_out_p[pad:-pad, pad:-pad]
                else:
                    dt_in = ndi.distance_transform_edt(mi)
                    dt_out = ndi.distance_transform_edt(~mi)
                d = dt_in - dt_out
                dt_list.append(d.astype(np.float32))
        except Exception:
            use_scipy = False

    if not use_scipy:
        try:
            import cv2
            for i in range(m_bool.shape[0]):
                mi = m_bool[i].astype(np.uint8)
                if pad and pad > 0:
                    mi_p = cv2.copyMakeBorder(mi, pad, pad, pad, pad, borderType=cv2.BORDER_CONSTANT, value=0)
                    dt_in_p = cv2.distanceTransform(mi_p * 255, distanceType=cv2.DIST_L2, maskSize=3)
                    dt_out_p = cv2.distanceTransform((1 - mi_p) * 255, distanceType=cv2.DIST_L2, maskSize=3)
                    dt_in = dt_in_p[pad:-pad, pad:-pad]
                    dt_out = dt_out_p[pad:-pad, pad:-pad]
                else:
                    dt_in = cv2.distanceTransform(mi * 255, distanceType=cv2.DIST_L2, maskSize=3)
                    dt_out = cv2.distanceTransform((1 - mi) * 255, distanceType=cv2.DIST_L2, maskSize=3)
                d = dt_in - dt_out
                dt_list.append(d.astype(np.float32))
        except Exception as e:
            raise RuntimeError("Neither scipy.ndimage nor cv2.distanceTransform is available for EDT.") from e

    arr = np.stack(dt_list, axis=0)  # (N, H, W)
    t = torch.from_numpy(arr)
    return t.to(device=device if device is not None else torch.device('cpu'), dtype=torch.float32)


def prior_from_logits_via_sdf(
    logits: torch.Tensor,
    tau: float = 5.0,
    gamma: float = 1.5,
    threshold_logit: float = 0.0,
    backend: Literal['scipy', 'cv2'] = 'scipy',
    d_max: Optional[float] = None,
    eps: float = 1e-4,
    device: Optional[torch.device] = None,
    channel: Optional[int] = 0,
    close_radius: int = 0,
    small_obj_min: int = 0,
    pad: int = 0,
    fill_holes: bool = True,
    repeat_small_removal: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convenience: derive signed distance from logits and map to prior; returns (p_prior, distance).
    Applies morphological cleaning aligned with generate_prior_from_val_masks.py before EDT.
    """
    if logits.ndim != 4:
        raise ValueError(f"logits must be 4D (N,C,H,W), got {tuple(logits.shape)}")
    N, C, H, W = logits.shape
    ch = 0 if channel is None else int(channel)
    if ch < 0 or ch >= C:
        raise ValueError(f"channel index out of range: {ch} for C={C}")
    device = device or logits.device
    mask = (logits[:, ch:ch+1] > float(threshold_logit)).to(torch.uint8)
    # Morphological cleaning on CPU numpy to align with verified script
    mask_np = mask.detach().cpu().numpy()
    mask_np = morph_clean_binary_mask(
        mask_np,
        close_radius=close_radius,
        small_obj_min=small_obj_min,
        fill_holes=fill_holes,
        repeat_remove=repeat_small_removal,
    )
    dist = compute_signed_distance_from_mask(mask_np, backend=backend, device=device, pad=pad)
    p = compute_prior_symmetric_sigmoid(dist, tau=tau, gamma=gamma, d_max=d_max, eps=eps, device=device)
    return p, dist

# --- Morphological cleaning functions aligned with generate_prior_from_val_masks.py ---
def _np_remove_small_components(mask_bin: np.ndarray, min_size: int) -> np.ndarray:
    if not isinstance(min_size, int) or min_size <= 0:
        return mask_bin.astype(np.uint8)
    try:
        from skimage.morphology import remove_small_objects
    except Exception as e:
        raise RuntimeError("scikit-image is required for remove_small_objects. Please install scikit-image.") from e
    arr = mask_bin.astype(bool)
    if arr.ndim == 2:
        cleaned = remove_small_objects(arr, min_size=min_size)
        return cleaned.astype(np.uint8)
    elif arr.ndim == 3:
        out = np.zeros_like(arr, dtype=bool)
        for i in range(arr.shape[0]):
            out[i] = remove_small_objects(arr[i], min_size=min_size)
        return out.astype(np.uint8)
    else:
        raise ValueError(f"_np_remove_small_components expects 2D or 3D array, got {arr.shape}")


def _np_closing(mask_bin: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask_bin.astype(np.uint8)
    try:
        from skimage.morphology import binary_closing, disk
    except Exception as e:
        raise RuntimeError("scikit-image is required for binary_closing. Please install scikit-image.") from e
    se = disk(int(radius))
    arr = mask_bin.astype(bool)
    if arr.ndim == 2:
        closed = binary_closing(arr, se)
        return closed.astype(np.uint8)
    elif arr.ndim == 3:
        out = np.zeros_like(arr, dtype=bool)
        for i in range(arr.shape[0]):
            out[i] = binary_closing(arr[i], se)
        return out.astype(np.uint8)
    else:
        raise ValueError(f"_np_closing expects 2D or 3D array, got {arr.shape}")


def _np_fill_holes(mask_bin: np.ndarray) -> np.ndarray:
    try:
        from scipy.ndimage import binary_fill_holes
    except Exception as e:
        raise RuntimeError("scipy.ndimage is required for binary_fill_holes. Please install scipy.") from e
    arr = mask_bin.astype(bool)
    if arr.ndim == 2:
        filled = binary_fill_holes(arr)
        return filled.astype(np.uint8)
    elif arr.ndim == 3:
        out = np.zeros_like(arr, dtype=bool)
        for i in range(arr.shape[0]):
            out[i] = binary_fill_holes(arr[i])
        return out.astype(np.uint8)
    else:
        raise ValueError(f"_np_fill_holes expects 2D or 3D array, got {arr.shape}")


def morph_clean_binary_mask(
    mask: np.ndarray,
    close_radius: int = 0,
    small_obj_min: int = 0,
    fill_holes: bool = True,
    repeat_remove: bool = True,
) -> np.ndarray:
    """
    Clean binary mask with the same pipeline validated in generate_prior_from_val_masks.py:
    binary -> remove_small_objects -> closing -> fill_holes -> remove_small_objects.

    Args:
        mask: numpy array of shape (N, 1, H, W) or (N, H, W), values {0,1} or {0,255}.
        close_radius: structuring element radius for closing (>0 to enable).
        small_obj_min: min pixel size for removing small connected components (>0 to enable).
        fill_holes: whether to fill holes in foreground regions.
        repeat_remove: whether to run small component removal again after fill_holes.

    Returns:
        cleaned: numpy uint8 array with same shape as input (foreground=1, background=0).
    """
    arr = mask
    if arr.ndim == 4:
        # Expect (N,1,H,W); squeeze channel
        arr = arr[:, 0]
    if arr.ndim != 3:
        raise ValueError(f"mask must be (N,H,W) or (N,1,H,W), got {arr.shape}")
    # Normalize to {0,1}
    arr01 = (arr > 0).astype(np.uint8)

    out = arr01
    if isinstance(small_obj_min, int) and small_obj_min > 0:
        out = _np_remove_small_components(out, min_size=small_obj_min)
    if isinstance(close_radius, int) and close_radius > 0:
        out = _np_closing(out, radius=close_radius)
    if fill_holes:
        out = _np_fill_holes(out)
    if repeat_remove and isinstance(small_obj_min, int) and small_obj_min > 0:
        out = _np_remove_small_components(out, min_size=small_obj_min)

    # Ensure dtype and shape
    return out.astype(np.uint8)