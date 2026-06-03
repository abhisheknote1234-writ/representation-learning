"""
ablations/run_mae_ablations.py
-------------------------------
Automated MAE ablation study.

Sweeps over:
  - Mask ratio: [0.50, 0.65, 0.75, 0.85]
  - Mask strategy: ["random", "bbox_guided"]
  - Decoder depth: [4, 6, 8]
  - Patch size: [8, 16]

Usage
-----
  python ablations/run_mae_ablations.py --config configs/mae.yaml \\
         --ablation_epochs 100
"""

import os
import sys
import argparse
import json
import copy
from pathlib import Path
from typing import Dict, List, Any

from omegaconf import OmegaConf, DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.utils import seed_everything
from train.train_mae import train as train_mae


# ---------------------------------------------------------------------------
# Ablation grid
# ---------------------------------------------------------------------------

MAE_ABLATIONS: Dict[str, Dict[str, List[Any]]] = {
    "mask_ratio": {
        "key": "model.mask_ratio",
        "values": [0.50, 0.65, 0.75, 0.85],
    },
    "mask_strategy": {
        "key": "model.mask_strategy",
        "values": ["random", "bbox_guided"],
    },
    "decoder_depth": {
        "key": "model.decoder_depth",
        "values": [4, 6, 8],
    },
    "patch_size": {
        "key": "model.patch_size",
        "values": [8, 16],
    },
}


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
    cfg = copy.deepcopy(base_cfg)
    override = OmegaConf.from_dotlist([f"{key}={value}"])
    cfg = OmegaConf.merge(cfg, override)

    # Shorten training for ablation and scale warmup epochs proportionally
    original_epochs = base_cfg.training.epochs
    cfg.training.epochs = ablation_epochs
    cfg.training.warmup_epochs = max(1, int(base_cfg.training.warmup_epochs * ablation_epochs / original_epochs))
    cfg.training.save_every = ablation_epochs
    cfg.logging.wandb = True
    cfg.logging.log_reconstruction_grid = False  # skip grid during ablation for speed

    val_str = str(value).replace(".", "p").replace("/", "_")
    run_id = f"mae_abl_{ablation_name}_{val_str}"
    cfg.project.run_name = run_id
    cfg.project.checkpoint_dir = os.path.join("checkpoints", "ablations", run_id)

    print(f"\n{'='*55}")
    print(f"Ablation: {ablation_name} = {value}")
    print('='*55)

    final_loss = float("inf")
    try:
        train_mae(cfg)
    except Exception as e:
        print(f"  Training failed: {e}")
        return {"ablation": ablation_name, "value": value, "error": str(e)}

    # Read best loss from checkpoint if available
    ckpt_dir = Path(cfg.project.checkpoint_dir)
    best_ckpt = ckpt_dir / "best.pt"
    if not best_ckpt.exists():
        files = sorted(ckpt_dir.glob("epoch_*.pt"))
        best_ckpt = files[-1] if files else None

    if best_ckpt and best_ckpt.exists():
        import torch
        ckpt = torch.load(str(best_ckpt), map_location="cpu")
        final_loss = ckpt.get("loss", float("inf"))

    result = {
        "ablation_group": ablation_name,
        "key": key,
        "value": value,
        "best_reconstruction_loss": float(final_loss),
        "checkpoint": str(best_ckpt) if best_ckpt else None,
    }
    print(f"  Best reconstruction loss: {final_loss:.4f}")

    os.makedirs(results_dir, exist_ok=True)
    interim_path = os.path.join(results_dir, f"abl_{run_id}.json")
    with open(interim_path, "w") as f:
        json.dump(result, f, indent=2)

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(cfg: DictConfig, ablation_epochs: int = 100) -> None:
    seed_everything(cfg.project.seed)
    results_dir = os.path.join(cfg.project.output_dir, "ablations", "mae")
    os.makedirs(results_dir, exist_ok=True)

    all_results = []

    for ablation_name, spec in MAE_ABLATIONS.items():
        key = spec["key"]
        values = spec["values"]
        print(f"\n{'#'*60}")
        print(f"# MAE Ablation: {ablation_name}  Values: {values}")
        print('#'*60)

        for value in values:
            result = run_ablation(cfg, ablation_name, key, value,
                                  ablation_epochs, results_dir)
            all_results.append(result)

    out_path = os.path.join(results_dir, "mae_ablations_summary.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nAll results saved → {out_path}")

    print("\n" + "="*60)
    print(f"{'Ablation':<20} {'Value':<15} {'Best Loss':<12}")
    print("="*60)
    for r in all_results:
        if "error" not in r:
            print(f"{r['ablation_group']:<20} {str(r['value']):<15} {r['best_reconstruction_loss']:.4f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="MAE ablation study")
    parser.add_argument("--config", type=str, default="configs/mae.yaml")
    parser.add_argument("--ablation_epochs", type=int, default=100)
    parser.add_argument("overrides", nargs="*")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = OmegaConf.load(args.config)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    main(cfg, ablation_epochs=args.ablation_epochs)
