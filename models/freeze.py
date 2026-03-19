"""
models/freeze.py
─────────────────────────────────────────────────────────────
Model parameter freezing / unfreezing utilities.

Provides:
  - freeze_backbone()         – freeze all backbone layers
  - unfreeze_backbone()       – unfreeze all backbone layers
  - unfreeze_last_block()     – unfreeze only the last residual/dense block
  - select_layers_to_unfreeze() – gradient-magnitude-based auto selection (bonus)
  - get_param_stats()         – report frozen/trainable ratio
"""

import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# ── Basic freeze / unfreeze ───────────────────────────────────

def freeze_backbone(model: nn.Module) -> None:
    """Freeze all parameters in the backbone (everything except .head).

    Args:
        model: Model with a .backbone attribute (from models/backbone.py).
    """
    backbone = model.backbone if hasattr(model, "backbone") else model
    for param in backbone.parameters():
        param.requires_grad = False
    logger.info("Backbone frozen.")


def unfreeze_backbone(model: nn.Module) -> None:
    """Unfreeze all backbone parameters.

    Args:
        model: Model with a .backbone attribute.
    """
    backbone = model.backbone if hasattr(model, "backbone") else model
    for param in backbone.parameters():
        param.requires_grad = True
    logger.info("Backbone fully unfrozen.")


def freeze_head(model: nn.Module) -> None:
    """Freeze the classification head.

    Args:
        model: Model with a .head attribute.
    """
    head = model.head if hasattr(model, "head") else model
    for param in head.parameters():
        param.requires_grad = False


def unfreeze_head(model: nn.Module) -> None:
    """Unfreeze the classification head.

    Args:
        model: Model with a .head attribute.
    """
    head = model.head if hasattr(model, "head") else model
    for param in head.parameters():
        param.requires_grad = True


# ── Last-block unfreezing ─────────────────────────────────────

def unfreeze_last_block(model: nn.Module) -> float:
    """Unfreeze the last *feature* child of the backbone (e.g. layer4 for ResNet).

    Handles different timm architectures by diving into 'features' or 'blocks'
    containers if present (e.g., DenseNet, EfficientNet). Skips parameter-free
    or specialized trailing modules (pools, norms, classifiers, head convs).

    Args:
        model: Wrapped model from build_model().

    Returns:
        Fraction of total parameters now trainable.
    """
    freeze_backbone(model)
    backbone = model.backbone if hasattr(model, "backbone") else model

    # Many timm models wrap their main stages in a 'features' or 'blocks' module.
    container = backbone
    if hasattr(backbone, "features") and isinstance(backbone.features, nn.Sequential):
        container = backbone.features
    elif hasattr(backbone, "blocks") and isinstance(backbone.blocks, nn.Sequential):
        container = backbone.blocks

    # Names that are classifier/pooling heads inside the timm backbone — skip them
    _SKIP_NAMES = {"head", "fc", "classifier", "global_pool", "norm", "bn", "conv_head"}

    last_name, last_module = None, None
    for name, module in reversed(list(container.named_children())):
        if any(skip in name.lower() for skip in _SKIP_NAMES):
            continue
        if sum(p.numel() for p in module.parameters()) > 0:
            last_name, last_module = name, module
            break

    if last_module is None:
        logger.warning("No suitable feature block found; unfreezing entire backbone.")
        unfreeze_backbone(model)
    else:
        for param in last_module.parameters():
            param.requires_grad = True
        logger.info("Last backbone block '%s' unfrozen (%d params).",
                    last_name, sum(p.numel() for p in last_module.parameters()))

    unfreeze_head(model)
    ratio = get_param_stats(model)["trainable_pct"]
    logger.info("Trainable after last-block unfreeze: %.1f%%", ratio * 100)
    return ratio


# ── Selective unfreezing — gradient magnitude ranking (bonus) ──

def _estimate_layer_importance(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    n_batches: int = 5,
) -> Dict[str, float]:
    """Estimate layer importance by gradient magnitude on a few mini-batches.

    Saves and RESTORES the original requires_grad state of every parameter
    so the caller's freeze/unfreeze logic is not disturbed.

    Args:
        model:      Model.
        dataloader: Training dataloader.
        criterion:  Loss function.
        device:     Computation device.
        n_batches:  Number of mini-batches to use.

    Returns:
        Dict mapping parameter name → mean absolute gradient magnitude.
    """
    # Move model to device FIRST — critical to avoid CUDA/CPU mismatch
    model = model.to(device)

    # Save original requires_grad state so we can restore it after
    orig_grad_state = {n: p.requires_grad for n, p in model.named_parameters()}

    model.train()
    for p in model.parameters():
        p.requires_grad_(True)   # temporarily enable all grads

    grad_magnitudes: Dict[str, float] = {}
    batch_idx = 0

    try:
        for batch_idx, (inputs, targets) in enumerate(dataloader):
            if batch_idx >= n_batches:
                break
            inputs  = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            model.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()

            for name, param in model.named_parameters():
                if param.grad is not None:
                    mag = param.grad.abs().mean().item()
                    grad_magnitudes[name] = grad_magnitudes.get(name, 0.0) + mag

        n_done = max(batch_idx + 1, 1)
        for name in grad_magnitudes:
            grad_magnitudes[name] /= n_done
    finally:
        # ALWAYS restore original requires_grad — even if an exception occurs
        model.zero_grad()
        for n, p in model.named_parameters():
            p.requires_grad_(orig_grad_state.get(n, False))

    return grad_magnitudes


def select_layers_to_unfreeze(
    model: nn.Module,
    percentage: float = 0.2,
    dataloader: Optional[torch.utils.data.DataLoader] = None,
    criterion: Optional[nn.Module] = None,
    device: Optional[torch.device] = None,
) -> List[str]:
    """Select which layers to unfreeze, staying within a parameter budget.

    Strategy (bonus):
    1. If dataloader/criterion/device provided: rank by gradient magnitude.
    2. Otherwise: rank by layer depth (later layers first — simple heuristic).

    Always includes the head in the unfrozen set.
    Ensures total trainable params ≤ percentage × total params.

    Args:
        model:       Model from build_model().
        percentage:  Maximum fraction of total params to unfreeze. Default: 0.2.
        dataloader:  Optional dataloader for gradient-based ranking.
        criterion:   Optional loss for gradient computation.
        device:      Device for gradient computation.

    Returns:
        List of parameter names that are/will be set trainable.
    """
    # Start fully frozen
    freeze_backbone(model)
    unfreeze_head(model)

    total_params = sum(p.numel() for p in model.parameters())
    head_params = sum(p.numel() for p in model.head.parameters()) if hasattr(model, "head") else 0
    budget = int(total_params * percentage)
    used = head_params

    unfrozen_names: List[str] = [
        n for n, p in model.named_parameters() if p.requires_grad
    ]

    # Build list of (name, param) for backbone only, sorted by importance
    backbone_params: List[Tuple[str, nn.Parameter]] = [
        (n, p)
        for n, p in model.named_parameters()
        if not p.requires_grad  # still frozen backbone params
    ]

    if dataloader is not None and criterion is not None and device is not None:
        logger.info("Computing gradient magnitudes for layer selection …")
        grad_mags = _estimate_layer_importance(model, dataloader, criterion, device)
        # Sort backbone params by descending gradient magnitude
        backbone_params.sort(
            key=lambda x: grad_mags.get(x[0], 0.0), reverse=True
        )
        strategy = "gradient_magnitude"
    else:
        # Heuristic: reverse order (later = more task-specific)
        backbone_params.reverse()
        strategy = "depth_heuristic"

    logger.info("Layer selection strategy: %s (budget: %.1f%% = %d params)",
                strategy, percentage * 100, budget)

    for name, param in backbone_params:
        if used + param.numel() <= budget:
            param.requires_grad_(True)
            used += param.numel()
            unfrozen_names.append(name)
        # Continue to find smaller layers that still fit

    ratio = used / total_params
    logger.info(
        "Selective unfreeze complete: %.1f%% of params trainable (%d params, %d layers)",
        ratio * 100,
        used,
        len(unfrozen_names),
    )
    return unfrozen_names


# ── Parameter stats ───────────────────────────────────────────

def get_param_stats(model: nn.Module) -> Dict[str, float]:
    """Report trainable/frozen parameter counts and ratios.

    Args:
        model: PyTorch model.

    Returns:
        Dict with 'total', 'trainable', 'frozen', 'trainable_pct', 'frozen_pct'.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return {
        "total": total,
        "trainable": trainable,
        "frozen": frozen,
        "trainable_pct": trainable / total if total > 0 else 0.0,
        "frozen_pct": frozen / total if total > 0 else 0.0,
    }
