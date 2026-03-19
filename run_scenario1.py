"""
run_scenario1.py
─────────────────────────────────────────────────────────────
Scenario 1 — Linear Probe Transfer

Output layout:
  results/
    scenario1/
      resnet50/
        checkpoints/  scenario1_resnet50_best.pth, _latest.pth
        logs/         scenario1_resnet50_metrics.jsonl
                      tensorboard/
        metrics/      scenario1_resnet50_metrics.json
        plots/        accuracy.png, loss.png, confusion.png,
                      pca.png, tsne.png, umap.png
      densenet121/    (same layout)
      efficientnet_b0/ (same layout)
      report/
        scenario1_efficiency.csv / .tex
        scenario1_results.csv / .tex
"""

import argparse
import json
import os
import logging
from pathlib import Path
from typing import List, Dict, Any

import torch
import numpy as np

from utils.seed import set_seed
from utils.gpu_utils import get_device, print_gpu_info, get_scenario_dirs
from utils.config_loader import load_config, save_config
from utils.logging_utils import setup_logger
from utils.compute import count_parameters, compute_flops_macs
from datasets.aid_dataset import build_dataloaders
from models.backbone import build_model
from models.freeze import freeze_backbone, unfreeze_head, get_param_stats
from experiments.trainer import Trainer
from evaluation.evaluator import Evaluator
from plots.plot_curves import plot_accuracy_curves, plot_loss_curves
from plots.plot_confusion import plot_confusion_matrix
from plots.plot_embeddings import plot_pca, plot_tsne, plot_umap
from report.export_tables import (
    build_efficiency_table, build_results_table, export_csv, export_latex,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Scenario 1: Linear Probe Transfer")
    p.add_argument("--config",       default="configs/scenario1_config.yaml")
    p.add_argument("--base-config",  default="configs/base_config.yaml")
    p.add_argument("--data-root",    default=None)
    p.add_argument("--models",       nargs="+", default=None)
    p.add_argument("--epochs",       type=int,  default=None)
    p.add_argument("--batch-size",   type=int,  default=None)
    p.add_argument("--device",       default=None)
    p.add_argument("--no-amp",       action="store_true", help="Disable mixed precision")
    p.add_argument("--dry-run",      action="store_true", help="1 epoch, CPU, 0 workers")
    return p.parse_args()


def extract_features(model, dataloader, device, max_batches=50):
    model.eval()
    feats, labels = [], []
    with torch.no_grad():
        for i, (inputs, targets) in enumerate(dataloader):
            if i >= max_batches:
                break
            inputs = inputs.to(device)
            f = model.get_features(inputs) if hasattr(model, "get_features") else model.backbone(inputs)
            feats.append(f.cpu().numpy())
            labels.extend(targets.tolist())
    return np.concatenate(feats, axis=0), np.array(labels)


def run_scenario1(cfg: dict, args: argparse.Namespace) -> None:
    device    = get_device(args.device or cfg.get("training", {}).get("device", "cuda"))
    seed      = cfg.get("dataset", {}).get("seed", 42)
    set_seed(seed)

    # Print GPU info once at startup
    logger_root = logging.getLogger("scenario1")
    print_gpu_info()

    data_root   = args.data_root  or cfg.get("dataset",  {}).get("root",       "AID")
    model_list  = args.models     or cfg.get("models",   ["resnet50", "densenet121", "efficientnet_b0"])
    batch_size  = args.batch_size or cfg.get("training", {}).get("batch_size",  32)
    epochs      = 1          if args.dry_run else (args.epochs or cfg.get("training", {}).get("epochs", 30))
    num_workers = 0          if args.dry_run else cfg.get("dataset", {}).get("num_workers", 4)
    image_size  = cfg.get("dataset",  {}).get("image_size",  224)
    num_classes = cfg.get("dataset",  {}).get("num_classes",  30)
    lr          = cfg.get("training", {}).get("learning_rate", 1e-3)
    wd          = cfg.get("training", {}).get("weight_decay",  1e-4)
    patience    = cfg.get("training", {}).get("early_stopping_patience", 7)
    use_amp     = (not args.no_amp) and cfg.get("training", {}).get("mixed_precision", True)
    results_root = cfg.get("output", {}).get("results_root", "results")

    efficiency_records: List[Dict[str, Any]] = []
    results_records:    List[Dict[str, Any]] = []

    for model_name in model_list:
        dirs = get_scenario_dirs(results_root, scenario_num=1, model_name=model_name)

        # Per-model logger
        logger = setup_logger(
            f"scenario1.{model_name}",
            log_dir=dirs["logs"],
            log_file=f"scenario1_{model_name}.log",
        )
        logger.info("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        logger.info("  SCENARIO 1 — Linear Probe Transfer")
        logger.info("  Model   : %s", model_name)
        logger.info("  Device  : %s | AMP: %s", device, use_amp)
        logger.info("  Epochs  : %d | Batch: %d", epochs, batch_size)
        logger.info("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

        # ── Data ──────────────────────────────────────────────
        train_loader, val_loader, class_names = build_dataloaders(
            root=data_root, batch_size=batch_size,
            num_workers=num_workers, image_size=image_size, seed=seed,
        )
        logger.info("  Dataset: %d train | %d val | %d classes",
                    len(train_loader.dataset), len(val_loader.dataset), num_classes)

        # ── Model ─────────────────────────────────────────────
        model = build_model(model_name, num_classes=num_classes, pretrained=True)
        freeze_backbone(model)
        unfreeze_head(model)
        stats = get_param_stats(model)
        logger.info("  Params: total=%.2fM | trainable=%.2fM (%.1f%%)",
                    stats["total"]/1e6, stats["trainable"]/1e6, stats["trainable_pct"]*100)

        eff = compute_flops_macs(model, device=device)
        efficiency_records.append({"model": model_name, **eff, "params": stats["total"]})

        # ── Train ─────────────────────────────────────────────
        exp_name = f"scenario1_{model_name}"
        trainer = Trainer(
            model=model, train_loader=train_loader, val_loader=val_loader,
            device=device, epochs=epochs, lr=lr, weight_decay=wd,
            early_stopping_patience=patience,
            checkpoint_dir=dirs["checkpoints"],
            experiment_name=exp_name,
            log_dir=dirs["logs"],
            use_tensorboard=True,
            log_gradient_norms=True,
            num_classes=num_classes,
            use_amp=use_amp,
        )
        history = trainer.fit()

        # ── Plots ─────────────────────────────────────────────
        pd = dirs["plots"]
        plot_accuracy_curves(
            history["train_accs"], history["val_accs"],
            title=f"Scenario 1 — Linear Probe ({model_name})",
            save_path=os.path.join(pd, "accuracy.png"),
        )
        plot_loss_curves(
            history["train_losses"],
            title=f"Scenario 1 — Training Loss ({model_name})",
            save_path=os.path.join(pd, "loss.png"),
        )

        # ── Eval / Confusion ───────────────────────────────────
        evaluator = Evaluator(model, device, num_classes)
        eval_res = evaluator.evaluate(val_loader, desc=f"[S1] Final {model_name}")
        plot_confusion_matrix(
            eval_res["confusion_matrix"], class_names,
            title=f"Confusion Matrix — {model_name}",
            save_path=os.path.join(pd, "confusion.png"),
        )

        # ── Embeddings ─────────────────────────────────────────
        logger.info("  Extracting features for embeddings …")
        features, feat_labels = extract_features(model, val_loader, device, max_batches=30)
        np.save(os.path.join(dirs["metrics"], "features.npy"),    features)
        np.save(os.path.join(dirs["metrics"], "feat_labels.npy"), feat_labels)

        embed_kw = dict(features=features, labels=feat_labels,
                        num_classes=num_classes, class_names=class_names)
        plot_pca(**embed_kw, title=f"PCA — {model_name}",  save_path=os.path.join(pd, "pca.png"))
        plot_tsne(**embed_kw, title=f"t-SNE — {model_name}", save_path=os.path.join(pd, "tsne.png"))
        plot_umap(**embed_kw, title=f"UMAP — {model_name}",  save_path=os.path.join(pd, "umap.png"))

        # ── Metrics JSON ────────────────────────────────────────
        metrics = {
            "model": model_name, "scenario": 1, "strategy": "linear_probe",
            "best_val_acc": history["best_val_acc"], "best_epoch": history["best_epoch"],
            "top1_acc_final": eval_res["top1_acc"], "top5_acc_final": eval_res["top5_acc"],
            "train_losses": history["train_losses"],
            "train_accs":   history["train_accs"],
            "val_accs":     history["val_accs"],
            "total_train_time_s": history["total_train_time_s"],
            "params_total":    stats["total"],
            "params_trainable":stats["trainable"],
            "flops":  eff.get("flops", 0),
            "macs":   eff.get("macs",  0),
        }
        with open(os.path.join(dirs["metrics"], "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)

        logger.info("  ✓ Model %s done — Best Val Acc: %.2f%%\n", model_name, history["best_val_acc"])

        results_records.append({
            "model": model_name, "scenario": "1_linear_probe",
            "val_acc": history["best_val_acc"],
            "params": stats["total"], "train_time_s": history["total_train_time_s"],
        })

    # ── Report tables (per-scenario, not per-model) ────────────
    report_dir = os.path.join(results_root, "scenario1", "report")
    os.makedirs(report_dir, exist_ok=True)
    save_config(cfg, os.path.join(report_dir, "scenario1_resolved_config.yaml"))

    eff_df = build_efficiency_table(efficiency_records)
    export_csv(eff_df,   os.path.join(report_dir, "efficiency.csv"))
    export_latex(eff_df, os.path.join(report_dir, "efficiency.tex"), caption="Model Efficiency — Scenario 1")

    res_df = build_results_table(results_records)
    export_csv(res_df,   os.path.join(report_dir, "results.csv"))
    export_latex(res_df, os.path.join(report_dir, "results.tex"), caption="Linear Probe Results — Scenario 1")

    logger_root.info("Scenario 1 complete. Results in %s/scenario1/", results_root)


if __name__ == "__main__":
    args = parse_args()
    cfg  = load_config(args.config, args.base_config)
    log_dir = os.path.join(cfg.get("output", {}).get("results_root", "results"), "scenario1")
    os.makedirs(log_dir, exist_ok=True)
    _logger = setup_logger("scenario1", log_dir=log_dir, log_file="scenario1_main.log")
    run_scenario1(cfg, args)
