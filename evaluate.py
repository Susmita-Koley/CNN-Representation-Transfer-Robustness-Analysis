"""
evaluate.py
─────────────────────────────────────────────────────────────
Standalone evaluation script.

Loads a checkpoint and evaluates on clean or corrupted validation data.

Usage:
  # Clean evaluation
  python evaluate.py --model resnet50 --checkpoint results/checkpoints/scenario1_resnet50_best.pth

  # Corrupted evaluation
  python evaluate.py --model resnet50 --checkpoint <path> --corruption gaussian_noise --severity 0.1
"""

import argparse
import json
import os
from pathlib import Path

import torch
from torchvision import datasets

from utils.seed import set_seed, get_device
from utils.config_loader import load_config
from utils.logging_utils import setup_logger
from utils.metrics import corruption_error, relative_robustness
from datasets.aid_dataset import split_dataset, TransformSubset, get_transforms
from models.backbone import build_model
from evaluation.evaluator import Evaluator
from robustness.corruptions import build_corrupted_transform
from plots.plot_confusion import plot_confusion_matrix
from torch.utils.data import DataLoader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained model")
    parser.add_argument("--model", required=True,
                        choices=["resnet50", "densenet121", "efficientnet_b0",
                                 "inception_v3", "convnext_tiny"])
    parser.add_argument("--checkpoint", required=True, help="Path to .pth checkpoint")
    parser.add_argument("--config", default="configs/base_config.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default=None)
    parser.add_argument("--corruption", default=None,
                        choices=["gaussian_noise", "motion_blur", "brightness_shift"])
    parser.add_argument("--severity", type=float, default=0.1)
    parser.add_argument("--save-dir", default="results/metrics")
    parser.add_argument("--plot-confusion", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    logger = setup_logger("evaluate", log_dir="results/logs")

    device = get_device(args.device or "auto")
    seed = cfg.get("dataset", {}).get("seed", 42)
    set_seed(seed)

    data_root = args.data_root or cfg.get("dataset", {}).get("root", "AID")
    image_size = cfg.get("dataset", {}).get("image_size", 224)
    num_classes = cfg.get("dataset", {}).get("num_classes", 30)
    num_workers = cfg.get("dataset", {}).get("num_workers", 4)

    # ── Build val loader ────────────────────────────────────────
    full_dataset = datasets.ImageFolder(root=data_root, transform=None)
    class_names = full_dataset.classes
    _, val_subset = split_dataset(full_dataset, train_fraction=0.8, seed=seed)

    if args.corruption:
        transform = build_corrupted_transform(args.corruption, args.severity, image_size)
        logger.info("Evaluating with corruption: %s @ severity %.3f", args.corruption, args.severity)
    else:
        transform = get_transforms(image_size, is_training=False)

    val_dataset = TransformSubset(val_subset, transform)
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    # ── Load model ──────────────────────────────────────────────
    model = build_model(args.model, num_classes=num_classes, pretrained=False)
    if not os.path.exists(args.checkpoint):
        logger.error("Checkpoint not found: %s", args.checkpoint)
        return
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    logger.info("Loaded checkpoint: %s", args.checkpoint)

    # ── Evaluate ─────────────────────────────────────────────────
    evaluator = Evaluator(model, device, num_classes)
    results = evaluator.evaluate(val_loader, desc="Evaluating")

    top1 = results["top1_acc"]
    top5 = results["top5_acc"]
    logger.info("Top-1 Accuracy: %.2f%%  |  Top-5 Accuracy: %.2f%%", top1, top5)

    out = {
        "model": args.model,
        "checkpoint": args.checkpoint,
        "top1_acc": top1,
        "top5_acc": top5,
        "corruption": args.corruption,
        "severity": args.severity if args.corruption else None,
    }

    if args.corruption:
        # For CE/RR we need clean accuracy; try loading from cache
        clean_cache = os.path.join(args.save_dir, f"clean_{args.model}_acc.json")
        if os.path.exists(clean_cache):
            with open(clean_cache) as f:
                acc_clean = json.load(f)["top1_acc"]
            out["CE"] = corruption_error(top1)
            out["RR"] = relative_robustness(top1, acc_clean)
            logger.info("CE=%.4f | RR=%.4f", out["CE"], out["RR"])
        else:
            logger.warning("No clean accuracy cache found. Run without --corruption first.")

    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    label = f"{args.model}_{args.corruption or 'clean'}_{args.severity}"
    metrics_path = os.path.join(args.save_dir, f"eval_{label}.json")
    with open(metrics_path, "w") as f:
        json.dump(out, f, indent=2)
    logger.info("Results saved to %s", metrics_path)

    # ── Optional confusion matrix ────────────────────────────────
    if args.plot_confusion:
        plot_confusion_matrix(
            cm=results["confusion_matrix"],
            class_names=class_names,
            title=f"Confusion Matrix — {args.model}",
            save_path=os.path.join("plots", f"eval_{label}_confusion.png"),
        )


if __name__ == "__main__":
    main()
