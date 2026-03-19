"""
run_scenario4.py — Corruption Robustness

Output layout:
  results/scenario4/{model_name}/
    checkpoints/  (loads from scenario1 checkpoints)
    logs/         scenario4_{model}.log
    metrics/      metrics.json
    plots/        robustness.png
  results/scenario4/report/  results.csv / .tex
"""

import argparse
import json
import os
import logging
from typing import Any, Dict, List

import torch
from torchvision import datasets
from torch.utils.data import DataLoader

from utils.seed import set_seed
from utils.gpu_utils import get_device, print_gpu_info, get_scenario_dirs
from utils.config_loader import load_config, save_config
from utils.logging_utils import setup_logger
from utils.metrics import corruption_error, relative_robustness
from datasets.aid_dataset import split_dataset, TransformSubset, get_transforms
from models.backbone import build_model
from models.freeze import freeze_backbone, unfreeze_head
from evaluation.evaluator import Evaluator
from robustness.corruptions import build_corrupted_transform
from plots.plot_robustness import plot_robustness_curves
from report.export_tables import export_csv, export_latex
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="Scenario 4: Corruption Robustness")
    p.add_argument("--config",          default="configs/scenario4_config.yaml")
    p.add_argument("--base-config",     default="configs/base_config.yaml")
    p.add_argument("--data-root",       default=None)
    p.add_argument("--models",          nargs="+", default=None)
    p.add_argument("--checkpoint-root", default="results",
                   help="Root results dir where scenario1 checkpoints live")
    p.add_argument("--device",          default=None)
    p.add_argument("--batch-size",      type=int, default=None)
    p.add_argument("--dry-run",         action="store_true")
    return p.parse_args()


def load_checkpoint(model_name, checkpoint_root, num_classes, device):
    model   = build_model(model_name, num_classes=num_classes, pretrained=False)
    ckpt    = os.path.join(checkpoint_root, "scenario1", model_name,
                           "checkpoints", f"scenario1_{model_name}_best.pth")
    if os.path.exists(ckpt):
        state = torch.load(ckpt, map_location=device)
        model.load_state_dict(state["model_state_dict"])
        logging.getLogger(__name__).info("    Loaded checkpoint: %s", ckpt)
    else:
        logging.getLogger(__name__).warning(
            "    Checkpoint not found: %s — using pretrained weights", ckpt)
        model = build_model(model_name, num_classes=num_classes, pretrained=True)
        freeze_backbone(model); unfreeze_head(model)
    return model


def build_corrupted_loader(data_root, corruption, severity, batch_size, image_size, num_workers, seed):
    full = datasets.ImageFolder(root=data_root, transform=None)
    _, val_sub = split_dataset(full, 0.8, seed)
    transform = build_corrupted_transform(corruption, float(severity), image_size)
    return DataLoader(TransformSubset(val_sub, transform), batch_size=batch_size,
                      shuffle=False, num_workers=num_workers, pin_memory=True,
                      persistent_workers=(num_workers > 0))


def run_scenario4(cfg, args):
    device = get_device(args.device or cfg.get("training", {}).get("device", "cuda"))
    seed   = cfg.get("dataset", {}).get("seed", 42)
    set_seed(seed)
    print_gpu_info()

    data_root    = args.data_root  or cfg.get("dataset", {}).get("root",       "AID")
    model_list   = args.models     or cfg.get("models",  ["resnet50", "densenet121", "efficientnet_b0"])
    batch_size   = args.batch_size or cfg.get("training",{}).get("batch_size",  32)
    num_workers  = 0 if args.dry_run else cfg.get("dataset",{}).get("num_workers", 4)
    image_size   = cfg.get("dataset", {}).get("image_size",  224)
    num_classes  = cfg.get("dataset", {}).get("num_classes",  30)
    results_root = cfg.get("output", {}).get("results_root", "results")
    ckpt_root    = args.checkpoint_root or results_root

    corr_cfg = cfg.get("corruptions", {})
    corruption_defs = {
        "gaussian_noise":   corr_cfg.get("gaussian_noise",   {}).get("sigmas",       [0.05, 0.1, 0.2]),
        "motion_blur":      corr_cfg.get("motion_blur",      {}).get("kernel_sizes",  [5, 11, 21]),
        "brightness_shift": corr_cfg.get("brightness_shift", {}).get("deltas",       [0.2, 0.4, 0.6]),
    }

    all_records: List[Dict[str, Any]] = []

    # clean val loader
    full_ds = datasets.ImageFolder(root=data_root, transform=None)
    _, val_sub = split_dataset(full_ds, 0.8, seed)
    clean_loader = DataLoader(
        TransformSubset(val_sub, get_transforms(image_size, False)),
        batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=True, persistent_workers=(num_workers>0),
    )

    for model_name in model_list:
        dirs   = get_scenario_dirs(results_root, 4, model_name)
        logger = setup_logger(f"scenario4.{model_name}", log_dir=dirs["logs"],
                              log_file=f"scenario4_{model_name}.log")
        logger.info("━━━  SCENARIO 4 — Corruption Robustness  |  Model: %s", model_name)

        model     = load_checkpoint(model_name, ckpt_root, num_classes, device)
        evaluator = Evaluator(model, device, num_classes)

        clean_res = evaluator.evaluate(clean_loader, f"[S4] Clean {model_name}")
        acc_clean = clean_res["top1_acc"]
        logger.info("  Clean Acc: %.2f%%", acc_clean)

        model_corr: Dict[str, Dict] = {}

        for corr_name, severities in corruption_defs.items():
            if args.dry_run:
                severities = [severities[0]]
            corr_accs, corr_ces, corr_rrs = [], [], []
            for sev in severities:
                loader = build_corrupted_loader(data_root, corr_name, float(sev),
                                                batch_size, image_size, num_workers, seed)
                res   = evaluator.evaluate(loader, f"[S4] {model_name}/{corr_name}@{sev}")
                acc_c = res["top1_acc"]
                ce    = corruption_error(acc_c)
                rr    = relative_robustness(acc_c, acc_clean)
                corr_accs.append(acc_c); corr_ces.append(ce); corr_rrs.append(rr)
                logger.info("    %-20s sev=%-5s | Acc=%6.2f%% | CE=%.4f | RR=%.4f",
                            corr_name, str(sev), acc_c, ce, rr)
                all_records.append({
                    "model": model_name, "corruption": corr_name, "severity": sev,
                    "acc_clean_%": acc_clean, "acc_corrupted_%": acc_c,
                    "CE": round(ce, 4), "RR": round(rr, 4),
                })
            model_corr[corr_name] = {"severities": [float(s) for s in severities],
                                      "accuracies": corr_accs, "CEs": corr_ces, "RRs": corr_rrs}

        plot_robustness_curves(model_corr, model_name,
                               save_path=os.path.join(dirs["plots"], "robustness.png"))
        with open(os.path.join(dirs["metrics"], "metrics.json"), "w") as f:
            json.dump({"model": model_name, "scenario": 4,
                       "acc_clean": acc_clean, "corruptions": model_corr}, f, indent=2)
        logger.info("  ✓ Model %s done\n", model_name)

    report_dir = os.path.join(results_root, "scenario4", "report")
    os.makedirs(report_dir, exist_ok=True)
    save_config(cfg, os.path.join(report_dir, "scenario4_resolved_config.yaml"))
    df = pd.DataFrame(all_records)
    export_csv(df,   os.path.join(report_dir, "results.csv"))
    export_latex(df, os.path.join(report_dir, "results.tex"), caption="Corruption Robustness — Scenario 4")
    logging.getLogger("scenario4").info("Scenario 4 complete.")


if __name__ == "__main__":
    args = parse_args()
    cfg  = load_config(args.config, args.base_config)
    log_dir = os.path.join(cfg.get("output", {}).get("results_root", "results"), "scenario4")
    os.makedirs(log_dir, exist_ok=True)
    setup_logger("scenario4", log_dir=log_dir, log_file="scenario4_main.log")
    run_scenario4(cfg, args)
