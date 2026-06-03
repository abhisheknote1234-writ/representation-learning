"""
ablations/run_simclr_ablations.py
----------------------------------
Automated SimCLR ablation study.

Sweeps over:
  - Temperature τ: [0.05, 0.07, 0.10, 0.15, 0.20]
  - Crop scale min: [0.2, 0.35, 0.5, 0.65]
  - Projection head depth: [1, 2, 3]
  - Batch size: [64, 128, 256]

Each ablation trains for a reduced number of epochs (configurable),
then evaluates with k-NN accuracy.

All results logged to W&B and saved to results/simclr_ablations.json.

Usage
-----
  python ablations/run_simclr_ablations.py --config configs/simclr.yaml \\
         --ablation_epochs 50
"""

import os
import sys
import argparse
import json
import copy
from pathlib import Path
from typing import Dict, List, Any

import torch
from omegaconf import OmegaConf, DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.utils import seed_everything
from train.train_simclr import train as train_simclr


# ---------------------------------------------------------------------------
# Ablation grid
# ---------------------------------------------------------------------------

SIMCLR_ABLATIONS: Dict[str, Dict[str, List[Any]]] = {
    "temperature": {
        "key": "loss.temperature",
        "values": [0.05, 0.07, 0.10, 0.15, 0.20],
    },
    "crop_scale_min": {
        "key": "augmentation.crop_scale_min",
        "values": [0.2, 0.35, 0.5, 0.65],
    },
    "proj_head_depth": {
        "key": "model.proj_head_depth",
        "values": [1, 2, 3],
    },
    "batch_size": {
        "key": "training.batch_size",
        "values": [64, 128, 256],
    },
}


# ---------------------------------------------------------------------------
# k-NN quick evaluation (lightweight, no full probe)
# ---------------------------------------------------------------------------

def quick_knn_eval(cfg: DictConfig, ckpt_path: str, k: int = 5) -> float:
    """Run a quick k=5 k-NN evaluation on the val set."""
    try:
        from eval.knn_eval import main as knn_main
        import tempfile, json

        # Build a minimal eval config
        eval_cfg = OmegaConf.load("configs/eval.yaml")
        eval_cfg = OmegaConf.merge(eval_cfg, {
            "data": OmegaConf.to_container(cfg.data, resolve=True),
            "logging": {"wandb": False, "save_metrics_json": ""},
        })
        eval_cfg.knn.k_values = [k]

        model_type = cfg.model.name
        result = knn_main(eval_cfg, ckpt_path, model_type)
        return result.get("knn", {}).get(k, 0.0)
    except Exception as e:
        print(f"  k-NN eval failed: {e}")
        return 0.0


# ---------------------------------------------------------------------------
# Run one ablation condition
# ---------------------------------------------------------------------------

def run_ablation(
    base_cfg: DictConfig,
    ablation_name: str,
    key: str,
    value: Any,
    ablation_epochs: int,
    results_dir: str,
) -> Dict:
    """
    Run a single ablation condition.

    Returns dict with config, training loss, and kNN accuracy.
    """
    cfg = copy.deepcopy(base_cfg)

    # Apply override via dotlist
    override = OmegaConf.from_dotlist([f"{key}={value}"])
    cfg = OmegaConf.merge(cfg, override)

    # Shorten training for ablation and scale warmup epochs proportionally
    original_epochs = base_cfg.training.epochs
    cfg.training.epochs = ablation_epochs
    cfg.training.warmup_epochs = max(1, int(base_cfg.training.warmup_epochs * ablation_epochs / original_epochs))
    cfg.training.save_every = ablation_epochs  # save only at end
    cfg.logging.wandb = True
    cfg.logging.log_alignment_uniformity = False

    # Unique run name
    val_str = str(value).replace(".", "p")
    run_id = f"simclr_abl_{ablation_name}_{val_str}"
    cfg.project.run_name = run_id
    cfg.project.checkpoint_dir = os.path.join("checkpoints", "ablations", run_id)

    print(f"\n{'='*55}")
    print(f"Ablation: {ablation_name} = {value}")
    print(f"  Epochs: {ablation_epochs}")
    print(f"  Ckpt dir: {cfg.project.checkpoint_dir}")
    print('='*55)

    # Train
    try:
        train_simclr(cfg)
    except Exception as e:
        print(f"  Training failed: {e}")
        return {"ablation": ablation_name, "value": value, "error": str(e)}

    # Find best checkpoint
    ckpt_dir = Path(cfg.project.checkpoint_dir)
    best_ckpt = ckpt_dir / "best.pt"
    if not best_ckpt.exists():
        files = sorted(ckpt_dir.glob("epoch_*.pt"))
        best_ckpt = files[-1] if files else None

    knn_acc = 0.0
    if best_ckpt and best_ckpt.exists():
        knn_acc = quick_knn_eval(cfg, str(best_ckpt), k=5)

    result = {
        "ablation_group": ablation_name,
        "key": key,
        "value": value,
        "knn_k5_accuracy": knn_acc,
        "checkpoint": str(best_ckpt) if best_ckpt else None,
    }
    print(f"  k=5 accuracy: {knn_acc:.4f}")

    # Save intermediate result
    os.makedirs(results_dir, exist_ok=True)
    interim_path = os.path.join(results_dir, f"abl_{run_id}.json")
    with open(interim_path, "w") as f:
        json.dump(result, f, indent=2)

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(cfg: DictConfig, ablation_epochs: int = 50) -> None:
    seed_everything(cfg.project.seed)
    results_dir = os.path.join(cfg.project.output_dir, "ablations", "simclr")
    os.makedirs(results_dir, exist_ok=True)

    all_results = []

    for ablation_name, spec in SIMCLR_ABLATIONS.items():
        key = spec["key"]
        values = spec["values"]
        print(f"\n{'#'*60}")
        print(f"# Ablation group: {ablation_name}")
        print(f"# Values: {values}")
        print('#'*60)

        for value in values:
            result = run_ablation(cfg, ablation_name, key, value,
                                  ablation_epochs, results_dir)
            all_results.append(result)

    # Save all results
    out_path = os.path.join(results_dir, "simclr_ablations_summary.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nAll ablation results saved → {out_path}")

    # Print summary table
    print("\n" + "="*60)
    print(f"{'Ablation':<20} {'Value':<10} {'k=5 Acc':<10}")
    print("="*60)
    for r in all_results:
        if "error" not in r:
            print(f"{r['ablation_group']:<20} {str(r['value']):<10} {r['knn_k5_accuracy']:.4f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="SimCLR ablation study")
    parser.add_argument("--config", type=str, default="configs/simclr.yaml")
    parser.add_argument("--ablation_epochs", type=int, default=50,
                        help="Epochs per ablation run (default 50 for speed)")
    parser.add_argument("overrides", nargs="*")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = OmegaConf.load(args.config)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    main(cfg, ablation_epochs=args.ablation_epochs)
