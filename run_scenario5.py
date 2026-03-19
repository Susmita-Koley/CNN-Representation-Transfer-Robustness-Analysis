"""
run_scenario5.py — Layer-Wise Feature Probing

Output layout:
  results/scenario5/{model_name}/
    logs/     scenario5_{model}.log
    metrics/  metrics.json
    plots/    layerwise_acc.png, feature_norms.png,
              {early|middle|final}_pca.png
  results/scenario5/
    plots/    all_models_comparison.png
    report/   results.csv / .tex
"""

import argparse
import json
import os
import logging
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from utils.seed import set_seed
from utils.gpu_utils import get_device, print_gpu_info, get_scenario_dirs
from utils.config_loader import load_config, save_config
from utils.logging_utils import setup_logger
from datasets.aid_dataset import build_dataloaders
from models.backbone import build_model
from models.freeze import freeze_backbone, unfreeze_head
from probing.layer_probe import FeatureExtractor, train_linear_probe, compute_feature_norms
from plots.plot_embeddings import plot_pca
from plots.plot_layerwise import plot_layerwise_accuracy, plot_layerwise_multi_model, plot_feature_norms
from report.export_tables import export_csv, export_latex


def parse_args():
    p = argparse.ArgumentParser(description="Scenario 5: Layer-Wise Feature Probing")
    p.add_argument("--config",      default="configs/scenario5_config.yaml")
    p.add_argument("--base-config", default="configs/base_config.yaml")
    p.add_argument("--data-root",   default=None)
    p.add_argument("--models",      nargs="+", default=None)
    p.add_argument("--device",      default=None)
    p.add_argument("--batch-size",  type=int, default=None)
    p.add_argument("--dry-run",     action="store_true")
    return p.parse_args()


DEFAULT_LAYERS: Dict[str, Dict[str, str]] = {
    "resnet50":        {"early": "backbone.layer1", "middle": "backbone.layer3", "final": "backbone.layer4"},
    "densenet121":     {"early": "backbone.features.denseblock1", "middle": "backbone.features.denseblock3", "final": "backbone.features.denseblock4"},
    "efficientnet_b0": {"early": "backbone.blocks.1", "middle": "backbone.blocks.4", "final": "backbone.blocks.6"},
}


def run_scenario5(cfg, args):
    device = get_device(args.device or cfg.get("training", {}).get("device", "cuda"))
    seed   = cfg.get("dataset", {}).get("seed", 42)
    set_seed(seed)
    print_gpu_info()

    data_root       = args.data_root  or cfg.get("dataset",  {}).get("root",            "AID")
    model_list      = args.models     or cfg.get("models",   ["resnet50", "densenet121", "efficientnet_b0"])
    batch_size      = args.batch_size or cfg.get("training", {}).get("batch_size",        32)
    num_workers     = 0 if args.dry_run else cfg.get("dataset", {}).get("num_workers",    4)
    image_size      = cfg.get("dataset",  {}).get("image_size",   224)
    num_classes     = cfg.get("dataset",  {}).get("num_classes",   30)
    n_pca           = cfg.get("n_pca_components", 50)
    samples_per_cls = cfg.get("pca_subset", {}).get("samples_per_class", 30)
    probe_cfg       = cfg.get("probe", {})
    results_root    = cfg.get("output", {}).get("results_root", "results")
    layer_defs_cfg  = cfg.get("layer_definitions", {})

    all_records: List[Dict[str, Any]] = []
    multi_model_results: Dict[str, Dict[str, float]] = {}

    train_loader, val_loader, class_names = build_dataloaders(
        root=data_root, batch_size=batch_size, num_workers=num_workers,
        image_size=image_size, seed=seed,
    )

    for model_name in model_list:
        dirs   = get_scenario_dirs(results_root, 5, model_name)
        logger = setup_logger(f"scenario5.{model_name}", log_dir=dirs["logs"],
                              log_file=f"scenario5_{model_name}.log")
        logger.info("━━━  SCENARIO 5 — Layer-Wise Probing  |  Model: %s  |  Device: %s", model_name, device)

        # Resolve layer map
        cfg_layers = layer_defs_cfg.get(model_name, {})
        layer_map  = {
            "early":  cfg_layers.get("early",  DEFAULT_LAYERS.get(model_name, {}).get("early",  "backbone.layer1")),
            "middle": cfg_layers.get("middle", DEFAULT_LAYERS.get(model_name, {}).get("middle", "backbone.layer3")),
            "final":  cfg_layers.get("final",  DEFAULT_LAYERS.get(model_name, {}).get("final",  "backbone.layer4")),
        }
        layer_keys   = list(layer_map.keys())
        layer_paths  = list(layer_map.values())
        logger.info("  Layers: %s", layer_map)

        model = build_model(model_name, num_classes=num_classes, pretrained=True)
        freeze_backbone(model); unfreeze_head(model)

        max_batches = 5 if args.dry_run else None

        # Build the set of actual module names once
        model_modules = set(dict(model.named_modules()).keys())

        def resolve_layer_paths(requested: List[str]) -> List[str]:
            """Map each requested layer name to an existing module path.

            Tries in order:
              1. Exact match
              2. With 'backbone.' prefix prepended
              3. Without 'backbone.' prefix
            Warns and keeps the original name if nothing matches (FeatureExtractor
            will raise a clear ValueError in that case).
            """
            resolved = []
            for p in requested:
                if p in model_modules:
                    resolved.append(p)
                elif f"backbone.{p}" in model_modules:
                    logger.debug("  Layer '%s' resolved as 'backbone.%s'", p, p)
                    resolved.append(f"backbone.{p}")
                elif p.startswith("backbone.") and p[len("backbone."):] in model_modules:
                    stripped = p[len("backbone."):]
                    logger.debug("  Layer '%s' resolved as '%s'", p, stripped)
                    resolved.append(stripped)
                else:
                    logger.warning("  Layer '%s' not found in model. Keeping as-is.", p)
                    resolved.append(p)
            return resolved

        layer_paths = resolve_layer_paths(layer_paths)
        logger.info("  Resolved layers: %s", dict(zip(layer_keys, layer_paths)))

        extractor = FeatureExtractor(model, layer_paths)
        train_feats, train_labels = extractor.extract(train_loader, device, max_batches)

        extractor = FeatureExtractor(model, layer_paths)
        val_feats,  val_labels  = extractor.extract(val_loader,   device, max_batches)


        layer_accs: Dict[str, float] = {}
        norm_means, norm_stds = [], []

        for key, path in zip(layer_keys, layer_paths):
            if path not in train_feats or path not in val_feats:
                logger.warning("  Skipping layer %s (no features)", path)
                continue

            res = train_linear_probe(
                train_feats[path], train_labels,
                val_feats[path],   val_labels,
                C=probe_cfg.get("C", 1.0), max_iter=probe_cfg.get("max_iter", 1000),
                solver=probe_cfg.get("solver", "lbfgs"),
            )
            layer_accs[key] = res["val_acc"]
            logger.info("  %-8s %-45s Val: %6.2f%%  Train: %6.2f%%", key, f"({path})", res["val_acc"], res["train_acc"])

            norm_stat = compute_feature_norms({path: val_feats[path]}).get(path, {})
            norm_means.append(norm_stat.get("mean_norm", 0.0))
            norm_stds.append( norm_stat.get("std_norm",  0.0))

            # PCA — balanced subset
            pca_idx, pca_lbl = [], []
            counts: Dict[int, int] = {}
            for i, lbl in enumerate(val_labels):
                cls = int(lbl)
                if counts.get(cls, 0) < samples_per_cls:
                    pca_idx.append(i); pca_lbl.append(cls)
                    counts[cls] = counts.get(cls, 0) + 1

            plot_pca(
                features=val_feats[path][pca_idx], labels=np.array(pca_lbl),
                num_classes=num_classes, n_components=n_pca,
                title=f"PCA {model_name}/{key}", class_names=class_names,
                save_path=os.path.join(dirs["plots"], f"{key}_pca.png"),
            )

            all_records.append({
                "model": model_name, "layer_key": key, "layer_path": path,
                "probe_val_acc_%": round(res["val_acc"], 2),
            })

        # per-model plots
        pd_dir = dirs["plots"]
        if layer_accs:
            plot_layerwise_accuracy(
                list(layer_accs.keys()), list(layer_accs.values()),
                model_name=model_name,
                save_path=os.path.join(pd_dir, "layerwise_acc.png"),
            )
            if norm_means:
                plot_feature_norms(
                    list(layer_accs.keys()), norm_means, norm_stds,
                    model_name=model_name,
                    save_path=os.path.join(pd_dir, "feature_norms.png"),
                )
        multi_model_results[model_name] = layer_accs

        with open(os.path.join(dirs["metrics"], "metrics.json"), "w") as f:
            json.dump({"model": model_name, "scenario": 5,
                       "layer_probe_accs": layer_accs,
                       "feature_norm_means": norm_means,
                       "feature_norm_stds":  norm_stds}, f, indent=2)
        logger.info("  ✓ Model %s done\n", model_name)

    # cross-model comparison plot
    s5_plots = os.path.join(results_root, "scenario5", "plots")
    os.makedirs(s5_plots, exist_ok=True)
    if multi_model_results:
        plot_layerwise_multi_model(multi_model_results,
                                   save_path=os.path.join(s5_plots, "all_models_comparison.png"))

    report_dir = os.path.join(results_root, "scenario5", "report")
    os.makedirs(report_dir, exist_ok=True)
    save_config(cfg, os.path.join(report_dir, "scenario5_resolved_config.yaml"))
    df = pd.DataFrame(all_records)
    export_csv(df,   os.path.join(report_dir, "results.csv"))
    export_latex(df, os.path.join(report_dir, "results.tex"), caption="Layer-Wise Probing — Scenario 5")
    logging.getLogger("scenario5").info("Scenario 5 complete.")


if __name__ == "__main__":
    args = parse_args()
    cfg  = load_config(args.config, args.base_config)
    log_dir = os.path.join(cfg.get("output", {}).get("results_root", "results"), "scenario5")
    os.makedirs(log_dir, exist_ok=True)
    setup_logger("scenario5", log_dir=log_dir, log_file="scenario5_main.log")
    run_scenario5(cfg, args)
