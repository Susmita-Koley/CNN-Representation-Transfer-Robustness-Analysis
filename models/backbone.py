"""
models/backbone.py
─────────────────────────────────────────────────────────────
CNN backbone creation utilities using timm.

Supported architectures:
    resnet50, densenet121, efficientnet_b0,
    inception_v3, convnext_tiny

Replaces the default classifier head with nn.Linear(feat_dim, num_classes).
"""

from typing import Tuple
import torch
import torch.nn as nn
import timm
import logging

logger = logging.getLogger(__name__)

# Mapping from friendly name → timm model identifier
MODEL_REGISTRY = {
    "resnet50": "resnet50",
    "densenet121": "densenet121",
    "efficientnet_b0": "efficientnet_b0",
    "inception_v3": "inception_v3",
    "convnext_tiny": "convnext_tiny",
}


def _get_feature_dim(model: nn.Module, image_size: int = 224) -> int:
    """Infer the feature dimension by running a dummy forward pass.

    Args:
        model:      Model with head replaced by nn.Identity().
        image_size: Input image size. Default: 224.

    Returns:
        Integer feature dimension.
    """
    model.eval()
    with torch.no_grad():
        dummy = torch.zeros(1, 3, image_size, image_size)
        out = model(dummy)
    return out.shape[-1]


def build_model(
    name: str,
    num_classes: int = 30,
    pretrained: bool = True,
    image_size: int = 224,
) -> nn.Module:
    """Build a pretrained CNN and replace its head with a linear classifier.

    Args:
        name:        Model name (key in MODEL_REGISTRY).
        num_classes: Number of output classes.
        pretrained:  Whether to load ImageNet pretrained weights.
        image_size:  Input resolution (for feature dim probing).

    Returns:
        Modified nn.Module with head = nn.Linear(feat_dim, num_classes).

    Raises:
        ValueError: If model name is not in MODEL_REGISTRY.
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Choose from: {list(MODEL_REGISTRY.keys())}"
        )

    timm_name = MODEL_REGISTRY[name]
    logger.info("Loading %s (pretrained=%s) via timm …", timm_name, pretrained)

    # Create model without the classifier head (num_classes=0 → Identity)
    model = timm.create_model(
        timm_name,
        pretrained=pretrained,
        num_classes=0,  # removes the original head → returns feature vector
    )
    model.eval()

    # Probe feature dimension
    feat_dim = _get_feature_dim(model, image_size)
    logger.info("  Feature dim: %d", feat_dim)

    # Attach new linear head
    model.head = nn.Linear(feat_dim, num_classes)

    # Wrap so forward() returns (logits)
    # timm models with num_classes=0 return raw features; adding .head re-routes them.
    class _ModelWithHead(nn.Module):
        def __init__(self, backbone: nn.Module, head: nn.Linear) -> None:
            super().__init__()
            self.backbone = backbone
            self.head = head
            # Expose model name for downstream utilities
            self.model_name = name

        def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
            features = self.backbone(x)
            return self.head(features)

        def get_features(self, x: torch.Tensor) -> torch.Tensor:
            """Return raw feature vector (before head)."""
            return self.backbone(x)

    wrapped = _ModelWithHead(model, model.head)
    logger.info(
        "Model ready: %s → %d classes", name, num_classes
    )
    return wrapped


def get_feature_extractor(model: nn.Module) -> nn.Module:
    """Return only the backbone (without head) for feature extraction.

    Args:
        model: Model returned by build_model().

    Returns:
        Backbone nn.Module.
    """
    if hasattr(model, "backbone"):
        return model.backbone
    return model
