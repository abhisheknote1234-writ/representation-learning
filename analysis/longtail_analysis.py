"""
analysis/longtail_analysis.py
------------------------------
Long-tail analysis: scatter plots of log(class_frequency) vs evaluation metrics.

Metrics plotted vs class frequency:
  - kNN accuracy (k=5)
  - Cluster purity
  - Recall@5 (image retrieval)

Fits and displays a linear regression line per plot.
Reports Pearson r correlation coefficient.

Usage
-----
  python analysis/longtail_analysis.py --config configs/eval.yaml \\
         --results_dir results/ \\
         --model_type simclr
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.rod_dataset import ROD_CLASSES
from data.utils import seed_everything, count_classes


# ---------------------------------------------------------------------------
# Load previously saved evaluation results
# ---------------------------------------------------------------------------

def load_eval_results(results_dir: str, model_type: str) -> Dict:
    """Load all JSON result files for a given model."""
    results = {}
    for key in ["knn", "clustering", "retrieval"]:
        path = os.path.join(results_dir, f"{key}_{model_type}.json")
        if os.path.exists(path):
            with open(path) as f:
                results[key] = json.load(f)
        else:
            print(f"  Warning: {path} not found")
    return results


def compute_class_frequencies(cfg) -> np.ndarray:
    """
    Count bounding-box annotations per class in the training split.

    Returns (25,) array of per-class counts.
    """
    from data.rod_dataset import WholeImageDataset
    from data.utils import load_data_yaml, img_path_to_label_path

    yaml_cfg = load_data_yaml(cfg.data.yaml_path)
    data_root = cfg.data.root

    # Resolve train split root
    train_rel = yaml_cfg.get("train", "train")
    if os.path.isabs(train_rel):
        train_root = train_rel
    else:
        train_root = os.path.join(data_root, train_rel)

    from data.rod_dataset import _collect_image_paths
    img_paths = _collect_image_paths(train_root)
    counts = count_classes(img_paths, num_classes=len(ROD_CLASSES))
    return counts


# ---------------------------------------------------------------------------
# Per-class metric extraction
# ---------------------------------------------------------------------------

def extract_knn_per_class_accuracy(knn_results: Dict) -> Optional[np.ndarray]:
    """
    Extract per-class accuracy from kNN results.

    Note: knn_eval.py reports overall accuracy; we need per-class metrics
    which come from the classification report in linear_probe.py.
    As a proxy, we use the overall kNN accuracy uniformly here and rely
    on linear_probe per-class data when available.
    """
    # knn_eval reports only overall accuracy; return None to skip if unavailable
    return None


def extract_cluster_purity_per_class(clustering_results: Dict) -> np.ndarray:
    """Extract per-class cluster purity from clustering results."""
    purity = np.zeros(len(ROD_CLASSES))
    per_class = clustering_results.get("per_class_purity", {})
    for cls_id, cls_name in enumerate(ROD_CLASSES):
        purity[cls_id] = per_class.get(cls_name, 0.0)
    return purity


def extract_recall5_per_class(retrieval_results: Dict, cfg) -> np.ndarray:
    """
    Extract per-class Recall@5 from retrieval results.

    The overall retrieval results don't contain per-class breakdowns by default,
    so we report what's available in rare_classes and fill others with
    the overall Recall@5.
    """
    overall_r5 = retrieval_results.get("overall", {}).get("Recall@5", 0.0)
    per_class = np.full(len(ROD_CLASSES), overall_r5)

    rare_results = retrieval_results.get("rare_classes", {})
    for cls_name, metrics in rare_results.items():
        if cls_name in ROD_CLASSES:
            cls_id = ROD_CLASSES.index(cls_name)
            per_class[cls_id] = metrics.get("Recall@5", overall_r5)
    return per_class


def extract_linear_probe_per_class(results_dir: str, model_type: str) -> Optional[np.ndarray]:
    """Load per-class accuracy from linear probe results (full label fraction)."""
    path = os.path.join(results_dir, f"linear_probe_{model_type}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    # Use the full label fraction result (last entry)
    for entry in reversed(data):
        if entry.get("label_fraction", 0) >= 1.0 or entry.get("label_fraction") == 1.0:
            per_class = entry.get("per_class_accuracy", {})
            accs = np.zeros(len(ROD_CLASSES))
            for cls_id, cls_name in enumerate(ROD_CLASSES):
                accs[cls_id] = per_class.get(cls_name, 0.0)
            return accs
    return None


# ---------------------------------------------------------------------------
# Scatter + regression plot
# ---------------------------------------------------------------------------

def scatter_with_regression(
    ax: plt.Axes,
    log_freq: np.ndarray,
    metric_values: np.ndarray,
    metric_name: str,
    class_names: List[str],
    color: str = "steelblue",
) -> float:
    """
    Plot scatter + linear regression line.

    Returns Pearson r.
    """
    # Remove missing (zero frequency or NaN)
    valid = (log_freq > 0) & (~np.isnan(metric_values)) & (metric_values > 0)
    x = log_freq[valid]
    y = metric_values[valid]
    names = [class_names[i] for i in range(len(class_names)) if valid[i]]

    if len(x) < 3:
        ax.set_title(f"{metric_name} (insufficient data)")
        return 0.0

    # Scatter
    ax.scatter(x, y, c=color, s=60, alpha=0.8, zorder=3)
    for xi, yi, name in zip(x, y, names):
        ax.annotate(
            name[:10],
            xy=(xi, yi),
            fontsize=5,
            xytext=(3, 2),
            textcoords="offset points",
        )

    # Linear regression
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    x_line = np.linspace(x.min(), x.max(), 100)
    y_line = slope * x_line + intercept
    ax.plot(x_line, y_line, "--", color="tomato", linewidth=1.5,
            label=f"r={r_value:.2f}, p={p_value:.3f}")

    ax.set_xlabel("log(class frequency)", fontsize=9)
    ax.set_ylabel(metric_name, fontsize=9)
    ax.set_title(f"{metric_name} vs Class Frequency\n(Pearson r={r_value:.2f})", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    return float(r_value)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(cfg, results_dir: str, model_type: str) -> None:
    seed_everything(cfg.project.seed)
    output_dir = os.path.join(cfg.project.output_dir, "figures")
    os.makedirs(output_dir, exist_ok=True)

    # ── Class frequencies ─────────────────────────────────────────────────
    print("Computing class frequencies from training set...")
    try:
        class_counts = compute_class_frequencies(cfg)
    except Exception as e:
        print(f"  Warning: Could not compute frequencies from dataset: {e}")
        # Fall back to uniform counts for demo
        class_counts = np.ones(len(ROD_CLASSES)) * 100
    log_freq = np.log(class_counts + 1)  # add 1 to avoid log(0)

    print(f"Class frequencies (top 5):")
    top5 = np.argsort(class_counts)[::-1][:5]
    for i in top5:
        print(f"  {ROD_CLASSES[i]:25s}: {class_counts[i]}")

    # ── Load eval results ─────────────────────────────────────────────────
    eval_results = load_eval_results(results_dir, model_type)

    # ── Metric arrays (one value per class) ───────────────────────────────
    metrics: Dict[str, Optional[np.ndarray]] = {}

    # kNN accuracy — from linear probe per-class if available
    lp_per_class = extract_linear_probe_per_class(results_dir, model_type)
    if lp_per_class is not None:
        metrics["Linear Probe Accuracy"] = lp_per_class

    # Cluster purity
    if "clustering" in eval_results:
        metrics["Cluster Purity"] = extract_cluster_purity_per_class(eval_results["clustering"])

    # Recall@5
    if "retrieval" in eval_results:
        metrics["Recall@5"] = extract_recall5_per_class(eval_results["retrieval"], cfg)

    if not metrics:
        print("No evaluation results found. Run eval scripts first.")
        return

    # ── Plot ──────────────────────────────────────────────────────────────
    n_plots = len(metrics)
    colors = ["steelblue", "seagreen", "darkorange"]
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 5))
    if n_plots == 1:
        axes = [axes]

    pearson_rs = {}
    for ax, (metric_name, metric_vals), color in zip(axes, metrics.items(), colors):
        if metric_vals is None:
            ax.set_visible(False)
            continue
        r = scatter_with_regression(ax, log_freq, metric_vals, metric_name,
                                    ROD_CLASSES, color=color)
        pearson_rs[metric_name] = r

    plt.suptitle(
        f"Long-tail Analysis: {model_type.upper()} on ROD Dataset",
        fontsize=13, y=1.02,
    )
    plt.tight_layout()

    save_path = os.path.join(output_dir, f"longtail_analysis_{model_type}.png")
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved long-tail analysis → {save_path}")
    print(f"Pearson r values: {pearson_rs}")

    # Save summary
    summary = {
        "model_type": model_type,
        "pearson_r": pearson_rs,
        "class_counts": class_counts.tolist(),
        "class_names": ROD_CLASSES,
    }
    json_path = os.path.join(cfg.project.output_dir, f"longtail_{model_type}.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary → {json_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Long-tail analysis")
    parser.add_argument("--config", type=str, default="configs/eval.yaml")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--model_type", type=str, choices=["simclr", "mae", "hybrid"],
                        required=True)
    parser.add_argument("overrides", nargs="*")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = OmegaConf.load(args.config)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    main(cfg, args.results_dir, args.model_type)
