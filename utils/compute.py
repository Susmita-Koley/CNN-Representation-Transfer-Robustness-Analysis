"""
utils/compute.py
─────────────────────────────────────────────────────────────
Model efficiency utilities.
- Parameter counting
- FLOPs/MACs estimation (params-based heuristic; avoids thop/fvcore
  which have known compatibility issues with PyTorch >= 2.6 + torchvision)
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count total, trainable, and frozen parameters.

    Args:
        model: PyTorch model.

    Returns:
        Dict with keys 'total', 'trainable', 'frozen'.
    """
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def compute_flops_macs(
    model: nn.Module,
    input_size: Tuple[int, int, int, int] = (1, 3, 224, 224),
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Compute FLOPs / MACs using a safe manual forward-hook approach.

    This implementation avoids `thop` and `fvcore` entirely because both
    libraries register global torchvision hooks that crash on PyTorch >= 2.6
    with the 'operator torchvision::nms does not exist' error.

    Instead, it:
      1. Registers its own lightweight hooks to count multiply-add operations
         for Conv2d, Linear, and BatchNorm2d layers only.
      2. Runs a single forward pass on CPU with a zero tensor.
      3. Always removes hooks afterwards.

    Args:
        model:      PyTorch model (any device).
        input_size: (B, C, H, W) — default (1, 3, 224, 224).
        device:     Ignored (compatibility).

    Returns:
        Dict with keys: 'macs', 'flops', 'params', 'method'.
    """
    import copy

    params_total = sum(p.numel() for p in model.parameters())
    result: Dict[str, object] = {
        "macs": 0.0, "flops": 0.0,
        "params": float(params_total), "method": "manual_hooks",
    }

    macs_counter = [0.0]
    hooks = []

    def _conv2d_hook(module: nn.Conv2d, inp, out):
        # MACs = Cout * Hout * Wout * (Cin/groups * Kh * Kw)
        b, c_out, h_out, w_out = out.shape
        c_in  = module.in_channels // module.groups
        k_h, k_w = module.kernel_size if isinstance(module.kernel_size, tuple) \
                   else (module.kernel_size, module.kernel_size)
        macs_counter[0] += b * c_out * h_out * w_out * c_in * k_h * k_w

    def _linear_hook(module: nn.Linear, inp, out):
        b = inp[0].shape[0] if inp[0].dim() > 1 else 1
        macs_counter[0] += float(b) * module.in_features * module.out_features

    def _bn_hook(module: nn.BatchNorm2d, inp, out):
        # BN: 2 ops per element (scale + shift)
        macs_counter[0] += float(out.numel()) * 2.0

    try:
        cpu_model = copy.deepcopy(model).cpu().eval()

        # Register lightweight hooks
        for m in cpu_model.modules():
            if isinstance(m, nn.Conv2d):
                hooks.append(m.register_forward_hook(_conv2d_hook))
            elif isinstance(m, nn.Linear):
                hooks.append(m.register_forward_hook(_linear_hook))
            elif isinstance(m, nn.BatchNorm2d):
                hooks.append(m.register_forward_hook(_bn_hook))

        dummy = torch.zeros(*input_size)
        with torch.no_grad():
            cpu_model(dummy)

        total_macs  = macs_counter[0]
        total_flops = total_macs * 2.0
        result = {
            "macs":   total_macs,
            "flops":  total_flops,
            "params": float(params_total),
            "method": "manual_hooks",
        }
        logger.info(
            "FLOPs (manual) -- MACs: %.2fG | FLOPs: %.2fG | Params: %.2fM",
            total_macs / 1e9, total_flops / 1e9, params_total / 1e6,
        )

    except Exception as e:
        logger.warning("FLOPs computation skipped (%s: %s). Params only.", type(e).__name__, e)
        result = {
            "macs": 0.0, "flops": 0.0,
            "params": float(params_total), "method": "param_count_only",
        }
    finally:
        for h in hooks:
            h.remove()

    return result  # type: ignore[return-value]


def format_efficiency_report(model: nn.Module, model_name: str = "") -> str:
    """Return a human-readable efficiency summary string."""
    p   = count_parameters(model)
    eff = compute_flops_macs(model)
    lines = [
        f"=== Efficiency: {model_name} ===",
        f"  Total params : {p['total']/1e6:.2f}M",
        f"  Trainable    : {p['trainable']/1e6:.2f}M",
        f"  Frozen       : {p['frozen']/1e6:.2f}M",
        f"  MACs         : {eff['macs']/1e9:.2f}G",
        f"  FLOPs        : {eff['flops']/1e9:.2f}G",
        f"  Method       : {eff['method']}",
        "=" * 36,
    ]
    return "\n".join(lines)
