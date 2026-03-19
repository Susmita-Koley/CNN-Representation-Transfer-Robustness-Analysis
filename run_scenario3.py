"""
run_scenario3.py — Few-Shot Learning

Output layout:
  results/scenario3/{model_name}/
    checkpoints/  scenario3_{model}_{fraction}_best.pth
    logs/         scenario3_{model}.log + .jsonl
    metrics/      metrics.json
    plots/        acc_vs_data.png, val_curves.png
  results/scenario3/report/
    results.csv / .tex
"""

import argparse
import json
import os
import logging
from typing import Any, Dict, List

from utils.seed import set_seed
from utils.gpu_utils import get_device, print_gpu_info, get_scenario_dirs
from utils.config_loader import load_config, save_config
from utils.logging_utils import setup_logger
from utils.compute import count_parameters
from utils.metrics import performance_drop
from datasets.aid_dataset import build_dataloaders
from models.backbone import build_model
from models.freeze import freeze_backbone, unfreeze_head
from experiments.trainer import Trainer
from plots.plot_curves import plot_accuracy_vs_x, plot_multi_accuracy_curves
from report.export_tables import build_results_table, export_csv, export_latex


def parse_args():
    p = argparse.ArgumentParser(description="Scenario 3: Few-Shot Learning")
    p.add_argument("--config",      default="configs/scenario3_config.yaml")
    p.add_argument("--base-config", default="configs/base_config.yaml")
    p.add_argument("--data-root",   default=None)
    p.add_argument("--models",      nargs="+", default=None)
    p.add_argument("--device",      default=None)
    p.add_argument("--batch-size",  type=int, default=None)
    p.add_argument("--no-amp",      action="store_true")
    p.add_argument("--dry-run",     action="store_true")
    return p.parse_args()


def run_scenario3(cfg, args):
    device = get_device(args.device or cfg.get("training", {}).get("device", "cuda"))
    seed   = cfg.get("dataset", {}).get("seed", 42)
    set_seed(seed)
    print_gpu_info()

    data_root   = args.data_root  or cfg.get("dataset",  {}).get("root",       "AID")
    model_list  = args.models     or cfg.get("models",   ["resnet50", "densenet121", "efficientnet_b0"])
    batch_size  = args.batch_size or cfg.get("training", {}).get("batch_size",  32)
    num_workers = 0          if args.dry_run else cfg.get("dataset", {}).get("num_workers", 4)
    image_size  = cfg.get("dataset",  {}).get("image_size",  224)
    num_classes = cfg.get("dataset",  {}).get("num_classes",  30)
    lr          = cfg.get("training", {}).get("learning_rate", 1e-3)
    wd          = cfg.get("training", {}).get("weight_decay",  1e-4)
    patience    = cfg.get("training", {}).get("early_stopping_patience", 5)
    use_amp     = (not args.no_amp) and cfg.get("training", {}).get("mixed_precision", True)
    results_root = cfg.get("output", {}).get("results_root", "results")

    if args.dry_run:
        fractions = [(1.0, 1), (0.2, 1), (0.05, 1)]
    else:
        tcfg = cfg.get("training", {})
        fractions = [
            (1.0,  tcfg.get("full_shot",   {}).get("epochs", 30)),
            (0.20, tcfg.get("twenty_shot", {}).get("epochs", 20)),
            (0.05, tcfg.get("five_shot",   {}).get("epochs", 20)),
        ]

    all_records: List[Dict[str, Any]] = []

    for model_name in model_list:
        dirs = get_scenario_dirs(results_root, 3, model_name)
        logger = setup_logger(
            f"scenario3.{model_name}", log_dir=dirs["logs"],
            log_file=f"scenario3_{model_name}.log",
        )
        logger.info("━━━  SCENARIO 3 — Few-Shot  |  Model: %s  |  Device: %s", model_name, device)

        fraction_results: Dict[float, Dict] = {}
        frac_vals, acc_vals = [], []
        val_curves: Dict[str, List[float]] = {}

        for fraction, max_epochs in fractions:
            logger.info("  ── Data fraction: %.0f%%  |  max_epochs: %d", fraction*100, max_epochs)
            set_seed(seed)

            train_loader, val_loader, _ = build_dataloaders(
                root=data_root, batch_size=batch_size, num_workers=num_workers,
                image_size=image_size, seed=seed, subset_fraction=fraction,
            )
            logger.info("    Train samples: %d | Val: %d", len(train_loader.dataset), len(val_loader.dataset))

            model = build_model(model_name, num_classes=num_classes, pretrained=True)
            freeze_backbone(model); unfreeze_head(model)

            label    = f"{int(fraction*100)}pct"
            exp_name = f"scenario3_{model_name}_{label}"
            trainer  = Trainer(
                model=model, train_loader=train_loader, val_loader=val_loader,
                device=device, epochs=max_epochs, lr=lr, weight_decay=wd,
                early_stopping_patience=patience, checkpoint_dir=dirs["checkpoints"],
                experiment_name=exp_name, log_dir=dirs["logs"],
                num_classes=num_classes, use_amp=use_amp, log_gradient_norms=False,
            )
            history = trainer.fit()
            fraction_results[fraction] = history
            frac_vals.append(fraction * 100)
            acc_vals.append(history["best_val_acc"])
            val_curves[f"{int(fraction*100)}% data"] = history["val_accs"]

            all_records.append({
                "model": model_name, "scenario": f"3_fewshot_{label}",
                "val_acc": history["best_val_acc"], "train_fraction_pct": fraction*100,
                "params": count_parameters(model)["total"],
                "train_time_s": history["total_train_time_s"],
            })

        # aggregated metrics
        acc100 = fraction_results.get(1.0,  {}).get("best_val_acc", 0.0)
        acc5   = fraction_results.get(0.05, {}).get("best_val_acc", 0.0)
        delta  = performance_drop(acc100, acc5)
        acc100_train_last = (fraction_results.get(1.0, {}).get("train_accs") or [0])[-1]
        acc100_val_last   = (fraction_results.get(1.0, {}).get("val_accs")   or [0])[-1]
        gap = acc100_train_last - acc100_val_last

        logger.info("  Δ (Acc100-Acc5)/Acc100 = %.4f  |  Train-Val gap: %.2f%%", delta, gap)

        pd = dirs["plots"]
        plot_accuracy_vs_x(frac_vals, acc_vals, x_label="Training Data (%)",
                           title="Accuracy vs Dataset Size", model_name=model_name,
                           save_path=os.path.join(pd, "acc_vs_data.png"))
        plot_multi_accuracy_curves(val_curves, title=f"S3 Val Accuracy — {model_name}",
                                   save_path=os.path.join(pd, "val_curves.png"))

        with open(os.path.join(dirs["metrics"], "metrics.json"), "w") as f:
            json.dump({
                "model": model_name, "scenario": 3,
                "delta_performance_drop": delta, "train_val_gap_full": gap,
                "fractions": {f"{int(k*100)}pct": {"best_val_acc": v["best_val_acc"],
                                                     "val_accs": v["val_accs"]}
                              for k, v in fraction_results.items()}
            }, f, indent=2)
        logger.info("  ✓ Model %s done\n", model_name)

    report_dir = os.path.join(results_root, "scenario3", "report")
    os.makedirs(report_dir, exist_ok=True)
    save_config(cfg, os.path.join(report_dir, "scenario3_resolved_config.yaml"))
    res_df = build_results_table(all_records)
    export_csv(res_df,   os.path.join(report_dir, "results.csv"))
    export_latex(res_df, os.path.join(report_dir, "results.tex"), caption="Few-Shot Results — Scenario 3")
    logging.getLogger("scenario3").info("Scenario 3 complete.")


if __name__ == "__main__":
    args = parse_args()
    cfg  = load_config(args.config, args.base_config)
    log_dir = os.path.join(cfg.get("output", {}).get("results_root", "results"), "scenario3")
    os.makedirs(log_dir, exist_ok=True)
    setup_logger("scenario3", log_dir=log_dir, log_file="scenario3_main.log")
    run_scenario3(cfg, args)
