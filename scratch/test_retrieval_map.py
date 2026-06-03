import torch
import numpy as np
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.simclr import build_simclr
from data.rod_dataset import build_dataset
from data.augmentations import get_eval_transform
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
import faiss

def compute_recall_at_k(retrieved_labels, query_labels, k):
    top_k = retrieved_labels[:, :k]
    correct = (top_k == query_labels[:, None]).any(axis=1)
    return float(correct.mean())

def compute_map(retrieved_labels, query_labels, index_labels):
    n_queries = query_labels.shape[0]
    aps = []
    for i in range(n_queries):
        ql = query_labels[i]
        retrieved = retrieved_labels[i]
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

def run():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = OmegaConf.load("configs/eval.yaml")
    simclr_cfg = OmegaConf.load("configs/simclr.yaml")

    # Load model
    model = build_simclr(simclr_cfg).to(device)
    ckpt = torch.load("checkpoints/simclr/epoch_0200.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # Load data
    aug_cfg = OmegaConf.create({"crop_size": 224, "normalize_mean": [0.485, 0.456, 0.406],
                                 "normalize_std": [0.229, 0.224, 0.225]})
    transform = get_eval_transform(aug_cfg)
    train_ds = build_dataset(cfg, split="train", transform=transform)
    test_ds = build_dataset(cfg, split="test", transform=transform)
    
    # Set num_workers=0 to prevent shared memory allocation error on Windows
    train_loader = DataLoader(train_ds, batch_size=256, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=256, num_workers=0)

    # Extract features
    def get_feats(loader):
        feats_list, labels_list = [], []
        with torch.no_grad():
            for batch in loader:
                imgs = batch["image"].to(device)
                lbls = batch["label"]
                feats = model.encode(imgs)
                feats = torch.nn.functional.normalize(feats, dim=-1)
                feats_list.append(feats.cpu().numpy())
                labels_list.append(lbls.numpy())
        return np.concatenate(feats_list, axis=0), np.concatenate(labels_list, axis=0)

    print("Extracting train features...")
    index_feats, index_labels = get_feats(train_loader)
    print("Extracting test features...")
    query_feats, query_labels = get_feats(test_loader)

    # Clean unlabelled
    valid_idx = index_labels != -1
    valid_qry = query_labels != -1
    index_feats = index_feats[valid_idx]
    index_labels = index_labels[valid_idx]
    query_feats = query_feats[valid_qry]
    query_labels = query_labels[valid_qry]

    D = index_feats.shape[1]
    index = faiss.IndexFlatIP(D)
    index.add(index_feats.astype(np.float32))

    # --- 1. Current bugged implementation (n_search = 10) ---
    _, ids_10 = index.search(query_feats.astype(np.float32), 10)
    labels_10 = index_labels[ids_10]
    map_10 = compute_map(labels_10, query_labels, index_labels)
    print(f"\nResults with n_search = 10 (Bugged):")
    print(f"  Recall@1  = {compute_recall_at_k(labels_10, query_labels, 1):.4f}")
    print(f"  Recall@5  = {compute_recall_at_k(labels_10, query_labels, 5):.4f}")
    print(f"  Recall@10 = {compute_recall_at_k(labels_10, query_labels, 10):.4f}")
    print(f"  mAP       = {map_10:.4f}")

    # --- 2. Correct implementation (n_search = N_index) ---
    _, ids_all = index.search(query_feats.astype(np.float32), len(index_labels))
    labels_all = index_labels[ids_all]
    map_all = compute_map(labels_all, query_labels, index_labels)
    print(f"\nResults with n_search = N_index (Corrected):")
    print(f"  mAP       = {map_all:.4f}")

if __name__ == '__main__':
    run()
