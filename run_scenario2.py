"""
run_scenario2.py — Fine-Tuning Strategies

Output layout:
  results/scenario2/{model_name}/
    checkpoints/  scenario2_{model}_{strategy}_best.pth
    logs/         scenario2_{model}_{strategy}_metrics.jsonl
    metrics/      scenario2_{model}_metrics.json
    plots/        acc_vs_unfrozen.png, val_acc_all.png,
                  {strategy}_loss.png, {strategy}_grad_heatmap.png
  results/scenario2/report/
    results.csv / .tex
"""

import argparse
import json
import os
import logging
from typing import Any, Dict, List

import torch
import torch.nn as nn

from utils.seed import set_seed
from utils.gpu_utils import get_device, print_gpu_info, get_scenario_dirs
from utils.config_loader import load_config, save_config
from utils.logging_utils import setup_logger
from utils.compute import count_parameters
from datasets.aid_dataset import build_dataloaders
from models.backbone import build_model
from models.freeze import (
    freeze_backbone, unfreeze_backbone, unfreeze_head,
    unfreeze_last_block, select_layers_to_unfreeze, get_param_stats,
)
from experiments.trainer import Trainer
from plots.plot_curves import plot_accuracy_vs_x, plot_loss_curves, plot_multi_accuracy_curves
from plots.plot_gradients import plot_gradient_heatmap, plot_gradient_norm_bars
from report.export_tables import build_results_table, export_csv, export_latex


def parse_args():
    p = argparse.ArgumentParser(description="Scenario 2: Fine-Tuning Strategies")
    p.add_argument("--config",      default="configs/scenario2_config.yaml")
    p.add_argument("--base-config", default="configs/base_config.yaml")
    p.add_argument("--data-root",   default=None)
    p.add_argument("--models",      nargs="+", default=None)
    p.add_argument("--epochs",      type=int,  default=None)
    p.add_argument("--batch-size",  type=int,  default=None)
    p.add_argument("--device",      default=None)
    p.add_argument("--no-amp",      action="store_true")
    p.add_argument("--dry-run",     action="store_true")
    return p.parse_args()


STRATEGIES = ["linear_probe", "last_block", "full_finetune", "selective"]


def apply_strategy(model, strategy, selective_pct=0.2, train_loader=None, device=None):
    freeze_backbone(model)
    unfreeze_head(model)
    if strategy == "last_block":
        unfreeze_last_block(model)
    elif strategy == "full_finetune":
        unfreeze_backbone(model); unfreeze_head(model)
    elif strategy == "selective":
        select_layers_to_unfreeze(
            model, percentage=selective_pct,
            dataloader=train_loader,
            criterion=nn.CrossEntropyLoss(),
            device=device,
        )
    return get_param_stats(model)["trainable_pct"]


def run_scenario2(cfg, args):
    device = get_device(args.device or cfg.get("training", {}).get("device", "cuda"))
    seed   = cfg.get("dataset", {}).get("seed", 42)
    set_seed(seed)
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

    all_records: List[Dict[str, Any]] = []

    for model_name in model_list:
        dirs = get_scenario_dirs(results_root, 2, model_name)
        logger = setup_logger(
            f"scenario2.{model_name}", log_dir=dirs["logs"],
            log_file=f"scenario2_{model_name}.log",
        )
        logger.info("━━━  SCENARIO 2 — Fine-Tuning Strategies  |  Model: %s  |  Device: %s", model_name, device)

        train_loader, val_loader, _ = build_dataloaders(
            root=data_root, batch_size=batch_size, num_workers=num_workers,
            image_size=image_size, seed=seed,
        )

        strategy_results: Dict[str, Dict] = {}
        unfrozen_pcts, val_accs_per_strategy = [], []
        strategy_val_curves: Dict[str, List[float]] = {}

        for strategy in STRATEGIES:
            logger.info("  ── Strategy: %s ──", strategy)
            set_seed(seed)
            model = build_model(model_name, num_classes=num_classes, pretrained=True)
            pct = apply_strategy(model, strategy, 0.2,
                                  train_loader=(train_loader if strategy == "selective" else None),
                                  device=device)
            unfrozen_pcts.append(pct * 100)
            logger.info("    Trainable: %.1f%%", pct * 100)

            exp_name = f"scenario2_{model_name}_{strategy}"
            trainer = Trainer(
                model=model, train_loader=train_loader, val_loader=val_loader,
                device=device, epochs=epochs, lr=lr, weight_decay=wd,
                early_stopping_patience=patience, checkpoint_dir=dirs["checkpoints"],
                experiment_name=exp_name, log_dir=dirs["logs"],
                num_classes=num_classes, use_amp=use_amp, log_gradient_norms=True,
            )
            history = trainer.fit()
            strategy_results[strategy] = history
            val_accs_per_strategy.append(history["best_val_acc"])
            strategy_val_curves[strategy] = history["val_accs"]

            pd = dirs["plots"]
            plot_loss_curves(
                history["train_losses"],
                title=f"S2 Loss — {model_name}/{strategy}",
                save_path=os.path.join(pd, f"{strategy}_loss.png"),
            )
            if history.get("grad_norms"):
                plot_gradient_heatmap(
                    history["grad_norms"], title=f"Grad Norms — {model_name}/{strategy}",
                    save_path=os.path.join(pd, f"{strategy}_grad_heatmap.png"),
                )
                plot_gradient_norm_bars(
                    history["grad_norms"], title=f"Mean Grad Norms — {model_name}/{strategy}",
                    save_path=os.path.join(pd, f"{strategy}_grad_bars.png"),
                )

            all_records.append({
                "model": model_name, "scenario": f"2_{strategy}",
                "val_acc": history["best_val_acc"],
                "unfrozen_pct": pct * 100,
                "params": count_parameters(model)["total"],
                "train_time_s": history["total_train_time_s"],
            })

        # per-model aggregated plots
        pd = dirs["plots"]
        plot_accuracy_vs_x(
            unfrozen_pcts, val_accs_per_strategy,
            x_label="Trainable Parameters (%)",
            title="Accuracy vs Unfrozen Parameters",
            model_name=model_name,
            save_path=os.path.join(pd, "acc_vs_unfrozen.png"),
        )
        plot_multi_accuracy_curves(
            strategy_val_curves,
            title=f"S2 Val Accuracy — {model_name}",
            save_path=os.path.join(pd, "val_acc_all.png"),
        )

        with open(os.path.join(dirs["metrics"], "metrics.json"), "w") as f:
            json.dump({
                "model": model_name, "scenario": 2,
                "strategies": {s: {"best_val_acc": r["best_val_acc"],
                                   "unfrozen_pct": u,
                                   "val_accs": r["val_accs"]}
                               for (s, r), u in zip(strategy_results.items(), unfrozen_pcts)}
            }, f, indent=2)
        logger.info("  ✓ Model %s done\n", model_name)

    report_dir = os.path.join(results_root, "scenario2", "report")
    os.makedirs(report_dir, exist_ok=True)
    save_config(cfg, os.path.join(report_dir, "scenario2_resolved_config.yaml"))
    res_df = build_results_table(all_records)
    export_csv(res_df,   os.path.join(report_dir, "results.csv"))
    export_latex(res_df, os.path.join(report_dir, "results.tex"), caption="Fine-Tuning Strategies — Scenario 2")
    logging.getLogger("scenario2").info("Scenario 2 complete.")


if __name__ == "__main__":
    args = parse_args()
    cfg  = load_config(args.config, args.base_config)
    log_dir = os.path.join(cfg.get("output", {}).get("results_root", "results"), "scenario2")
    os.makedirs(log_dir, exist_ok=True)
    setup_logger("scenario2", log_dir=log_dir, log_file="scenario2_main.log")
    run_scenario2(cfg, args)
