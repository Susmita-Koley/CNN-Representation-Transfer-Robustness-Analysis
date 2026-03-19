# GNR638 Assignment 2 — CNN Transfer Learning Research Codebase

> **Pre-trained CNN Representation Transfer and Robustness Analysis**
> Three backbone models: `resnet50`, `densenet121`, `efficientnet_b0`
> Dataset: AID (Aerial Images Dataset, 30 classes)

---

## 📁 Final Project Structure

```
Assgn2/
├── configs/                  # YAML configuration files
│   ├── base_config.yaml
│   └── scenario{1-5}_config.yaml
├── datasets/
│   └── aid_dataset.py        # AID ImageFolder loader, splitting, and normalization
├── models/
│   ├── backbone.py           # timm model factory (head replacement)
│   └── freeze.py             # freeze/unfreeze utilities + Selective unfreezing budget calculation
├── experiments/
│   └── trainer.py            # Generic Trainer (early stopping, LR schedule, AMP)
├── evaluation/
│   └── evaluator.py          # Evaluator class for clean and corrupted data
├── robustness/
│   └── corruptions.py        # Gaussian noise, motion blur, brightness shift
├── probing/
│   └── layer_probe.py        # Abstract syntax tree/hook-based feature extraction + linear probing
├── plots/
│   ├── plot_curves.py        # Accuracy / loss curves
│   ├── plot_confusion.py     # Confusion matrix
│   ├── plot_embeddings.py    # PCA, t-SNE, UMAP
│   ├── plot_robustness.py    # Corruption robustness curves
│   ├── plot_gradients.py     # Gradient norm heatmaps
│   └── plot_layerwise.py     # Layer-wise probe accuracy
├── utils/
│   ├── seed.py               # Deterministic global seed utilities
│   ├── metrics.py            # Accuracy, CE (Corruption Error), RR (Relative Robustness)
│   ├── compute.py            # FLOPs, MACs, parameter counting
│   ├── logging_utils.py      # Standardized Python logging + JSON-lines
│   └── config_loader.py      # YAML deep-merge loader
├── results_from_server/      # Server execution logs and extracted metrics (JSON/JSONL)
├── tmp_aggregate.py          # Custom metric extractor converting JSONs to final txt summaries
├── summary_results.txt       # Aggregated metric dump (Accuracies, CE, RR, Train Times)
├── train.py                  # Generic training entry point
├── evaluate.py               # Standalone evaluation script
├── run_scenario1.py          # Scenario 1: Linear Probe Transfer
├── run_scenario2.py          # Scenario 2: Fine-Tuning Strategies
├── run_scenario3.py          # Scenario 3: Few-Shot Learning (100%, 20%, 5%)
├── run_scenario4.py          # Scenario 4: Corruption Robustness
├── run_scenario5.py          # Scenario 5: Layer-Wise Feature Probing
├── final_report.md           # The comprehensive 8-12 page Final Technical Report 
└── README.md
```

---

## ⚡ Quick Start & Setup

### 1 — Install dependencies

The project relies on `torch`, `torchvision`, `timm`, `scikit-learn` and plotting libraries.
```bash
pip install -r requirements.txt
# Optional: pip install umap-learn (if UMAP embeddings are desired over PCA/t-SNE)
```

### 2 — Place dataset

Unzip the AID dataset so that classes are formatted as subfolders:
```
AID/
  Airport/
    img_001.jpg
  Beach/
    img_002.jpg
  ...
```
Set `dataset.root` in `configs/base_config.yaml`, or pass `--data-root AID` to any script. By default, the `datasets/aid_dataset.py` will deterministically split 80% train / 20% val.

### 3 — Execute Experiments (GPU Highly Recommended)

```bash
# We recommend a dry-run first to verify PyTorch & CUDA status:
python run_scenario1.py --dry-run
python run_scenario2.py --dry-run

# Run full scenarios consecutively (Scenario 4 requires Scenario 1 output checkpoints first)
python run_scenario1.py
python run_scenario2.py
python run_scenario3.py
python run_scenario4.py
python run_scenario5.py
```

---

## 🔬 Experimental Scenarios Overview

| # | Name | Investigated Topic | Key Output / Metrics |
|---|------|-----------|-----------|
| 1 | Linear Probe Transfer | Baseline transferability | Transfer Accuracies, Confusion matrix, t-SNE |
| 2 | Fine-Tuning Strategies | Where to adapt weights | Linear Probe vs Last Block vs ~20% Selective vs 100% |
| 3 | Few-Shot Learning | Data efficiency limits | Acc vs dataset size limits (100% vs 20% vs 5%) |
| 4 | Corruption Robustness | Out-of-distribution generalisation | CE (Corruption Error), RR (Relative Robustness) |
| 5 | Layer-Wise Probing | Representation hierarchies | Early vs Middle vs Final layer linear probes |

---

## 🛠️ Execution Design & Methodologies

### 📦 Gradient-Based Selective Unfreezing (Bonus Implementation)
To implement the requirement to *only unfreeze 20% of parameters with justification*, we utilized **Gradient Magnitude Estimation**:
See `models/freeze.py` (`select_layers_to_unfreeze`).
1. Computes gradient magnitudes recursively across all backbone modules using a preliminary forward/backward probe on 5 mini-batches.
2. Identifies error-sensitivity for all components based on loss gradients.
3. Ranks components by descending gradient magnitude and dynamically adds them to the `trainable_params` set until exactly $\le 20\%$ of the total parameter budget is reached.

### 📊 Results Extraction (`tmp_aggregate.py`)
Because the main scripts log out dense `metrics.json` and `metrics.jsonl` arrays dynamically during training across deep nested folders, we provided a custom aggregation script.

Running `python tmp_aggregate.py` dynamically spiders through the `results_from_server/` folder and mathematically computes the "Best Val Acc", the "Train vs Val Gap", extracts final MACs/FLOPs/Times, and generates the final human-readable `summary_results.txt`.

### 🔁 Reproducibility & Determinism
All scripts utilize `utils.seed.set_seed(42)` at the immediate runtime start, which hardcodes:
- `random.seed`, `numpy.seed`, `torch.manual_seed`, `torch.cuda.manual_seed_all`
- `torch.backends.cudnn.deterministic = True`
- `torch.backends.cudnn.benchmark = False`
- `StratifiedShuffleSplit` logic to guarantee matching class subset distributions across experiments.

---

## 📈 Author Notes & Final Report
The `final_report.md` included in the root directory addresses all core assignment requirements, including architectural justifications, data-efficiency anomalies (DenseNet vs ResNet failures in 5-shot learning), and layer-wise abstraction results.
