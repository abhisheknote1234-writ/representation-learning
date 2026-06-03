"""
analysis/retrieval_grid.py
--------------------------
Nearest-neighbour retrieval grid visualisation.

For 10 selected query images (one per selected class), shows:
  [query image] + top-5 retrieved images from the train set

Each retrieved image is labelled with class name + cosine similarity score.

Usage
-----
  python analysis/retrieval_grid.py --config configs/eval.yaml \\
         --checkpoint checkpoints/simclr/best.pt \\
         --model_type simclr
"""

import os
import sys
import argparse
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from tqdm import tqdm
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.utils import seed_everything
from data.rod_dataset import build_dataset, ROD_CLASSES
from data.augmentations import get_eval_transform


# ---------------------------------------------------------------------------
# Feature extraction with image path tracking
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_features_with_paths(model, loader, device):
    model.eval()
    all_feats, all_labels, all_paths = [], [], []
    for batch in tqdm(loader, desc="Extracting", leave=False):
        imgs = batch["image"].to(device, non_blocking=True)
        feats = model.encode(imgs)
        feats = F.normalize(feats, dim=-1)
        all_feats.append(feats.cpu().float().numpy())
        all_labels.append(batch["label"].numpy())
        all_paths.extend(batch["img_path"])
    return (
        np.concatenate(all_feats, 0),
        np.concatenate(all_labels, 0),
        all_paths,
    )


def load_model(model_type: str, ckpt_path: str, device: torch.device):
    if model_type == "simclr":
        from models.simclr import build_simclr
        cfg = OmegaConf.load("configs/simclr.yaml")
        model = build_simclr(cfg).to(device)
    elif model_type == "mae":
        from models.mae import build_mae
        cfg = OmegaConf.load("configs/mae.yaml")
        model = build_mae(cfg).to(device)
    elif model_type == "hybrid":
        from models.hybrid import build_hybrid
        cfg = OmegaConf.load("configs/hybrid.yaml")
        model = build_hybrid(cfg).to(device)
    else:
        raise ValueError(model_type)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Retrieval grid
# ---------------------------------------------------------------------------

def select_query_images(
    test_labels: np.ndarray,
    test_paths: List[str],
    n_queries: int = 10,
    seed: int = 42,
) -> List[int]:
    """
    Select one query image per class (for the first `n_queries` classes
    that have at least one test sample).
    """
    rng = np.random.RandomState(seed)
    selected = []
    seen_classes = set()
    class_order = list(range(len(ROD_CLASSES)))
    rng.shuffle(class_order)

    for cls_id in class_order:
        if len(selected) >= n_queries:
            break
        if cls_id in seen_classes:
            continue
        idxs = np.where(test_labels == cls_id)[0]
        if len(idxs) == 0:
            continue
        selected.append(int(rng.choice(idxs)))
        seen_classes.add(cls_id)

    return selected


def retrieve_top_k(
    query_feat: np.ndarray,    # (D,)
    index_feats: np.ndarray,   # (N, D)
    index_labels: np.ndarray,  # (N,)
    index_paths: List[str],
    k: int = 5,
    exclude_self: bool = True,
) -> List[dict]:
    """
    Retrieve top-k most similar images by cosine similarity.

    Returns list of dicts: {path, label, similarity}
    """
    sims = index_feats @ query_feat  # (N,) cosine similarities
    if exclude_self:
        sims_sorted = np.argsort(sims)[::-1][1:k + 1]
    else:
        sims_sorted = np.argsort(sims)[::-1][:k]
    results = []
    for idx in sims_sorted:
        results.append({
            "path": index_paths[idx],
            "label": int(index_labels[idx]),
            "similarity": float(sims[idx]),
        })
    return results


def load_and_resize(img_path: str, size: int = 112) -> np.ndarray:
    """Load an image from disk and resize; return (H, W, 3) numpy uint8."""
    try:
        img = Image.open(img_path).convert("RGB")
        img = img.resize((size, size), Image.BICUBIC)
        return np.array(img)
    except Exception:
        return np.zeros((size, size, 3), dtype=np.uint8)


def plot_retrieval_grid(
    queries: List[dict],          # list of {feat, label, path, retrieved}
    save_path: str,
    top_k: int = 5,
    img_size: int = 112,
) -> None:
    """
    Plot grid: each row = 1 query + top-5 retrievals.
    """
    n_queries = len(queries)
    n_cols = top_k + 1  # query + retrievals
    fig, axes = plt.subplots(n_queries, n_cols, figsize=(2.2 * n_cols, 2.5 * n_queries))

    if n_queries == 1:
        axes = axes[None, :]

    for row_idx, q in enumerate(queries):
        # Query image (first column)
        q_img = load_and_resize(q["path"], img_size)
        axes[row_idx, 0].imshow(q_img)
        axes[row_idx, 0].set_title(
            f"QUERY\n{ROD_CLASSES[q['label']]}",
            fontsize=7, fontweight="bold", color="darkblue",
        )
        axes[row_idx, 0].axis("off")
        # Blue border for query
        for spine in axes[row_idx, 0].spines.values():
            spine.set_edgecolor("blue")
            spine.set_linewidth(2)

        # Retrievals
        for col_idx, ret in enumerate(q["retrieved"], start=1):
            r_img = load_and_resize(ret["path"], img_size)
            axes[row_idx, col_idx].imshow(r_img)
            cls_name = ROD_CLASSES[ret["label"]] if ret["label"] >= 0 else "?"
            correct = ret["label"] == q["label"]
            axes[row_idx, col_idx].set_title(
                f"{cls_name}\n{ret['similarity']:.3f}",
                fontsize=6,
                color="green" if correct else "red",
            )
            axes[row_idx, col_idx].axis("off")

    plt.suptitle(
        "Nearest-Neighbour Retrieval (Query + Top-5, green=correct class)",
        fontsize=11, y=1.01,
    )
    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved retrieval grid → {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(cfg, checkpoint_path: str, model_type: str, top_k: int = 5) -> None:
    seed_everything(cfg.project.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = os.path.join(cfg.project.output_dir, "figures")
    os.makedirs(output_dir, exist_ok=True)

    model = load_model(model_type, checkpoint_path, device)

    aug_cfg = OmegaConf.create({
        "crop_size": 224,
        "normalize_mean": [0.485, 0.456, 0.406],
        "normalize_std": [0.229, 0.224, 0.225],
    })
    transform = get_eval_transform(aug_cfg)

    train_ds = build_dataset(cfg, split="train", transform=transform)
    test_ds = build_dataset(cfg, split="test", transform=transform)
    train_loader = DataLoader(train_ds, batch_size=256, num_workers=cfg.data.num_workers)
    test_loader = DataLoader(test_ds, batch_size=256, num_workers=cfg.data.num_workers)

    print("Extracting train (index) features...")
    idx_feats, idx_labels, idx_paths = extract_features_with_paths(model, train_loader, device)

    print("Extracting test (query) features...")
    q_feats, q_labels, q_paths = extract_features_with_paths(model, test_loader, device)

    # Select query images
    query_indices = select_query_images(q_labels, q_paths, n_queries=10, seed=cfg.project.seed)
    print(f"Selected {len(query_indices)} query images")

    # Build retrieval results
    queries = []
    for qi in query_indices:
        retrieved = retrieve_top_k(q_feats[qi], idx_feats, idx_labels, idx_paths, k=top_k)
        queries.append({
            "path": q_paths[qi],
            "label": int(q_labels[qi]),
            "feat": q_feats[qi],
            "retrieved": retrieved,
        })

    # Plot
    save_path = os.path.join(output_dir, f"retrieval_grid_{model_type}.png")
    plot_retrieval_grid(queries, save_path, top_k=top_k)

    try:
        import wandb
        if cfg.logging.wandb:
            wandb.init(project=cfg.project.name, name=f"retrieval_grid_{model_type}", reinit=True)
            wandb.log({"retrieval_grid": wandb.Image(save_path)})
            wandb.finish()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Retrieval grid visualisation")
    parser.add_argument("--config", type=str, default="configs/eval.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--model_type", type=str, choices=["simclr", "mae", "hybrid"],
                        required=True)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("overrides", nargs="*")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = OmegaConf.load(args.config)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    main(cfg, args.checkpoint, args.model_type, args.top_k)
