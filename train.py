"""
train.py
─────────────────────────────────────────────────────────────
Generic training entry point.

Usage:
  python train.py --model resnet50 --strategy linear_probe --epochs 30
  python train.py --model densenet121 --strategy full_finetune --dry-run

This script can be used as a standalone alternative to the individual
scenario scripts when only training (not full scenario evaluation) is needed.
"""

import argparse
import json
import os
import logging

from utils.seed import set_seed, get_device
from utils.config_loader import load_config, save_config
from utils.logging_utils import setup_logger
from utils.compute import count_parameters, compute_flops_macs, format_efficiency_report
from datasets.aid_dataset import build_dataloaders
from models.backbone import build_model
from models.freeze import (
    freeze_backbone, unfreeze_backbone, unfreeze_head,
    unfreeze_last_block, select_layers_to_unfreeze, get_param_stats,
)
from experiments.trainer import Trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generic training script")
    parser.add_argument("--model", type=str, default="resnet50",
                        choices=["resnet50", "densenet121", "efficientnet_b0",
                                 "inception_v3", "convnext_tiny"])
    parser.add_argument("--strategy", type=str, default="linear_probe",
                        choices=["linear_probe", "last_block", "full_finetune", "selective"])
    parser.add_argument("--config", default="configs/base_config.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--dry-run", action="store_true",
                        help="Run for 1 epoch on CPU to validate code")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    os.makedirs("results/logs", exist_ok=True)
    logger = setup_logger("train", log_dir="results/logs")

    device = get_device(args.device or cfg.get("training", {}).get("device", "auto"))
    seed = cfg.get("dataset", {}).get("seed", 42)
    set_seed(seed)

    data_root = args.data_root or cfg.get("dataset", {}).get("root", "AID")
    epochs = 1 if args.dry_run else (args.epochs or cfg.get("training", {}).get("epochs", 30))
    batch_size = args.batch_size or cfg.get("training", {}).get("batch_size", 64)
    lr = args.lr or cfg.get("training", {}).get("learning_rate", 1e-3)
    wd = cfg.get("training", {}).get("weight_decay", 1e-4)
    num_workers = 0 if args.dry_run else cfg.get("dataset", {}).get("num_workers", 4)
    image_size = cfg.get("dataset", {}).get("image_size", 224)
    num_classes = cfg.get("dataset", {}).get("num_classes", 30)
    patience = cfg.get("training", {}).get("early_stopping_patience", 7)

    exp_name = args.experiment_name or f"{args.model}_{args.strategy}"
    logger.info("Experiment: %s | Device: %s", exp_name, device)

    train_loader, val_loader, class_names = build_dataloaders(
        root=data_root, batch_size=batch_size,
        num_workers=num_workers, image_size=image_size, seed=seed,
    )

    model = build_model(args.model, num_classes=num_classes, pretrained=True)

    # Apply strategy
    freeze_backbone(model)
    unfreeze_head(model)
    if args.strategy == "last_block":
        unfreeze_last_block(model)
    elif args.strategy == "full_finetune":
        unfreeze_backbone(model)
        unfreeze_head(model)
    elif args.strategy == "selective":
        import torch.nn as nn
        select_layers_to_unfreeze(
            model, percentage=0.2,
            dataloader=train_loader,
            criterion=nn.CrossEntropyLoss(),
            device=device,
        )

    stats = get_param_stats(model)
    logger.info(
        "Trainable: %.1f%% (%dM / %dM total)",
        stats["trainable_pct"] * 100,
        stats["trainable"] // 1_000_000,
        stats["total"] // 1_000_000,
    )
    logger.info(format_efficiency_report(model, args.model))

    trainer = Trainer(
        model=model, train_loader=train_loader, val_loader=val_loader,
        device=device, epochs=epochs, lr=lr, weight_decay=wd,
        early_stopping_patience=patience, experiment_name=exp_name,
        num_classes=num_classes,
    )
    history = trainer.fit()
    logger.info("Done. Best val acc = %.2f%% (epoch %d)",
                history["best_val_acc"], history["best_epoch"])

    # Save metrics
    os.makedirs("results/metrics", exist_ok=True)
    with open(f"results/metrics/{exp_name}_metrics.json", "w") as f:
        json.dump({
            "model": args.model,
            "strategy": args.strategy,
            "best_val_acc": history["best_val_acc"],
            "best_epoch": history["best_epoch"],
            "total_train_time_s": history["total_train_time_s"],
        }, f, indent=2)


if __name__ == "__main__":
    main()
