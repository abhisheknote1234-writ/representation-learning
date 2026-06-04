"""
eval/retrieval.py
-----------------
Image retrieval evaluation using FAISS IndexFlatIP.

- Index: all train set embeddings (L2-normalised → inner product = cosine)
- Queries: test set images
- Metrics: Recall@1, Recall@5, Recall@10, mAP
- Special reporting for rare classes:
    [Bicycle Rack, Fire Hydrant, Stairs, Traffic Barrel]

Usage
-----
  python eval/retrieval.py --config configs/eval.yaml \\
         --checkpoint checkpoints/simclr/best.pt \\
         --model_type simclr
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.utils import seed_everything
from data.rod_dataset import build_dataset, ROD_CLASSES
from data.augmentations import get_eval_transform


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_features(model, loader, device, use_amp=True):
    model.eval()
    all_feats, all_labels = [], []
    for batch in tqdm(loader, desc="Extracting", leave=False):
        imgs = batch["image"].to(device, non_blocking=True)
        labels = batch["label"]
        use_amp_cuda = use_amp and device.type == "cuda"
        with torch.cuda.amp.autocast(enabled=use_amp_cuda):
            feats = model.encode(imgs)
            feats = F.normalize(feats, dim=-1)
        all_feats.append(feats.cpu().float().numpy())
        all_labels.append(labels.numpy())
    return np.concatenate(all_feats, 0), np.concatenate(all_labels, 0)


# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------

def compute_recall_at_k(
    retrieved_labels: np.ndarray,   # (N_queries, max_k)
    query_labels: np.ndarray,       # (N_queries,)
    k: int,
) -> float:
    """Fraction of queries where the correct class appears in top-k results."""
    top_k = retrieved_labels[:, :k]                   # (N, k)
    correct = (top_k == query_labels[:, None]).any(axis=1)
    return float(correct.mean())


def compute_map(
    retrieved_labels: np.ndarray,  # (N_queries, n_index)
    query_labels: np.ndarray,      # (N_queries,)
    index_labels: np.ndarray,      # (N_index,)
) -> float:
    """
    Mean Average Precision across all queries.

    For each query:
      AP = Σ_k P@k × rel(k) / n_relevant
    """
    n_queries = query_labels.shape[0]
    aps = []
    for i in range(n_queries):
        ql = query_labels[i]
        retrieved = retrieved_labels[i]  # (n_index,)
        n_relevant = (index_labels == ql).sum()
        if n_relevant == 0:
            continue
        relevance = (retrieved == ql).astype(float)
        cumrel = np.cumsum(relevance)
        ranks = np.arange(1, len(retrieved) + 1, dtype=float)
        precision_at_k = cumrel / ranks
        ap = (precision_at_k * relevance).sum() / n_relevant
        aps.append(ap)
    return float(np.mean(aps)) if aps else 0.0


# ---------------------------------------------------------------------------
# Main retrieval evaluation
# ---------------------------------------------------------------------------

def run_retrieval(
    index_feats: np.ndarray,   # (N_train, D) L2-normalised
    index_labels: np.ndarray,  # (N_train,)
    query_feats: np.ndarray,   # (N_test, D) L2-normalised
    query_labels: np.ndarray,  # (N_test,)
    recall_k_values: List[int],
    max_k: int = 10,
) -> Dict:
    """
    Build a FAISS index on train embeddings, query with test embeddings.

    Returns a dict of retrieval metrics.
    """
    try:
        import faiss
    except ImportError:
        raise ImportError("faiss-cpu is required: pip install faiss-cpu")

    # Remove unlabelled
    valid_idx = index_labels != -1
    valid_qry = query_labels != -1
    index_feats = index_feats[valid_idx]
    index_labels = index_labels[valid_idx]
    query_feats = query_feats[valid_qry]
    query_labels = query_labels[valid_qry]

    D = index_feats.shape[1]
    # Build flat inner product index (works as cosine since feats are L2-normalised)
    index = faiss.IndexFlatIP(D)
    index.add(index_feats.astype(np.float32))

    # Search for all queries to get complete ranking for mAP
    n_search = len(index_labels)
    sims, retrieved_ids = index.search(query_feats.astype(np.float32), n_search)

    retrieved_labels = index_labels[retrieved_ids]  # (N_q, n_search)

    # ── Overall metrics ───────────────────────────────────────────────────
    results: Dict = {"overall": {}}
    for k in recall_k_values:
        r_at_k = compute_recall_at_k(retrieved_labels, query_labels, k)
        results["overall"][f"Recall@{k}"] = r_at_k
        print(f"  Recall@{k}   = {r_at_k:.4f}")

    map_score = compute_map(retrieved_labels, query_labels, index_labels)
    results["overall"]["mAP"] = map_score
    print(f"  mAP         = {map_score:.4f}")

    # ── Rare class metrics ────────────────────────────────────────────────
    rare_classes = ["Bicycle Rack", "Fire Hydrant", "Stairs", "Traffic Barrel"]
    results["rare_classes"] = {}
    for cls_name in rare_classes:
        if cls_name not in ROD_CLASSES:
            continue
        cls_id = ROD_CLASSES.index(cls_name)
        cls_mask = query_labels == cls_id
        if cls_mask.sum() == 0:
            print(f"  [{cls_name}] no test queries found, skipping")
            continue
        cls_retrieved = retrieved_labels[cls_mask]
        cls_query_lbl = query_labels[cls_mask]
        cls_metrics: Dict = {}
        for k in recall_k_values:
            cls_metrics[f"Recall@{k}"] = compute_recall_at_k(cls_retrieved, cls_query_lbl, k)
        cls_metrics["mAP"] = compute_map(cls_retrieved, cls_query_lbl, index_labels)
        results["rare_classes"][cls_name] = cls_metrics
        print(f"  [{cls_name}] Recall@5={cls_metrics.get('Recall@5', 0):.4f}  mAP={cls_metrics['mAP']:.4f}")

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(cfg, checkpoint_path: str, model_type: str) -> Dict:
    seed_everything(cfg.project.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg.project.output_dir, exist_ok=True)

    # ── Model ────────────────────────────────────────────────────────────
    if model_type == "simclr":
        from models.simclr import build_simclr
        m_cfg = OmegaConf.load("configs/simclr.yaml")
        model = build_simclr(m_cfg).to(device)
    elif model_type == "mae":
        from models.mae import build_mae
        m_cfg = OmegaConf.load("configs/mae.yaml")
        model = build_mae(m_cfg).to(device)
    elif model_type == "hybrid":
        from models.hybrid import build_hybrid
        m_cfg = OmegaConf.load("configs/hybrid.yaml")
        model = build_hybrid(m_cfg).to(device)
    else:
        raise ValueError(model_type)

    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    aug_cfg = OmegaConf.create({"crop_size": 224, "normalize_mean": [0.485, 0.456, 0.406],
                                 "normalize_std": [0.229, 0.224, 0.225]})
    transform = get_eval_transform(aug_cfg)

    train_ds = build_dataset(cfg, split="train", transform=transform)
    test_ds = build_dataset(cfg, split="test", transform=transform)

    train_loader = DataLoader(train_ds, batch_size=256, num_workers=cfg.data.num_workers)
    test_loader = DataLoader(test_ds, batch_size=256, num_workers=cfg.data.num_workers)

    print("Extracting train (index) features...")
    index_feats, index_labels = extract_features(model, train_loader, device)
    print("Extracting test (query) features...")
    query_feats, query_labels = extract_features(model, test_loader, device)

    print(f"\nRetrieval eval | index={index_feats.shape} | queries={query_feats.shape}")
    results = run_retrieval(
        index_feats, index_labels,
        query_feats, query_labels,
        recall_k_values=list(cfg.retrieval.recall_at_k),
    )

    out = {"model_type": model_type, "checkpoint": checkpoint_path, **results}
    out_path = os.path.join(cfg.project.output_dir, f"retrieval_{model_type}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved -> {out_path}")

    try:
        import wandb
        if cfg.logging.wandb:
            wandb.init(project=cfg.project.name, name=f"retrieval_{model_type}", reinit=True)
            for metric, val in results["overall"].items():
                wandb.log({f"retrieval/{model_type}/{metric}": val})
            wandb.finish()
    except Exception:
        pass

    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="FAISS image retrieval evaluation")
    parser.add_argument("--config", type=str, default="configs/eval.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--model_type", type=str, choices=["simclr", "mae", "hybrid"],
                        required=True)
    parser.add_argument("overrides", nargs="*")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = OmegaConf.load(args.config)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    main(cfg, args.checkpoint, args.model_type)
