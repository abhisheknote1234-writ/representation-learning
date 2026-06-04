"""
scripts/export_ui_data.py
-------------------------
Extracts features, computes UMAP projections, and exports a JSON dataset
along with downsampled thumbnail images for the interactive web UI.
"""

import os
import sys
import json
import shutil
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from tqdm import tqdm
from PIL import Image
import umap

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.utils import seed_everything
from data.rod_dataset import WholeImageDataset, CroppedBoxDataset, ROD_CLASSES
from data.augmentations import get_eval_transform

@torch.no_grad()
def extract_and_export(model, loader, device, model_name, mode_name, max_samples, out_img_dir):
    model.eval()
    all_feats = []
    metadata = []
    
    total = 0
    for batch in tqdm(loader, desc=f"Extracting {model_name} {mode_name}", leave=False):
        if total >= max_samples:
            break
            
        imgs = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].numpy()
        img_paths = batch["img_path"]
        
        feats = model.encode(imgs)
        feats = F.normalize(feats, dim=-1)
        feats_np = feats.cpu().float().numpy()
        
        for i in range(len(imgs)):
            if total >= max_samples:
                break
            
            lbl = int(labels[i])
            if lbl == -1:
                continue # Skip unlabelled
                
            class_name = ROD_CLASSES[lbl]
            src_path = img_paths[i]
            img_id = f"{model_name}_{mode_name}_{total}"
            dest_filename = f"{img_id}.jpg"
            dest_path = os.path.join(out_img_dir, dest_filename)
            
            # Save thumbnail
            try:
                with Image.open(src_path) as img:
                    img = img.convert("RGB")
                    if mode_name == "cropped":
                        x1, y1, x2, y2 = batch["box"]
                        x1, y1, x2, y2 = x1[i].item(), y1[i].item(), x2[i].item(), y2[i].item()
                        img = img.crop((x1, y1, x2, y2))
                    
                    img.thumbnail((150, 150))
                    img.save(dest_path, "JPEG", quality=80)
                    
                all_feats.append(feats_np[i])
                metadata.append({
                    "id": img_id,
                    "class_name": class_name,
                    "model": model_name.upper(),
                    "mode": mode_name.capitalize(),
                    "image_url": f"/images/{dest_filename}"
                })
                total += 1
            except Exception as e:
                print(f"Error processing image {src_path}: {e}")
                continue
                
    return np.array(all_feats), metadata

def load_model(model_type: str, checkpoint_path: str, device: torch.device):
    if model_type == "simclr":
        from models.simclr import build_simclr
        cfg = OmegaConf.load("configs/simclr.yaml")
        model = build_simclr(cfg).to(device)
    elif model_type == "mae":
        from models.mae import build_mae
        cfg = OmegaConf.load("configs/mae.yaml")
        model = build_mae(cfg).to(device)
    else:
        raise ValueError(model_type)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model

def build_loader(cfg, split: str, mode: str, transform, batch_size: int = 128):
    data_root = cfg.data.root
    yaml_path = cfg.data.yaml_path
    if mode == "whole":
        ds = WholeImageDataset(data_root, yaml_path, split=split, transform=transform)
    else:
        ds = CroppedBoxDataset(data_root, yaml_path, split=split, transform=transform,
                               box_padding=cfg.data.box_padding)
    return DataLoader(ds, batch_size=batch_size, shuffle=True,
                      num_workers=0, drop_last=False) # num_workers=0 for windows compat

def main():
    cfg = OmegaConf.load("configs/eval.yaml")
    seed_everything(cfg.project.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    ui_public_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "explorer-ui", "public")
    out_img_dir = os.path.join(ui_public_dir, "images")
    os.makedirs(out_img_dir, exist_ok=True)
    
    aug_cfg = OmegaConf.create({"crop_size": 224, "normalize_mean": [0.485, 0.456, 0.406],
                                 "normalize_std": [0.229, 0.224, 0.225]})
    transform = get_eval_transform(aug_cfg)
    
    simclr_ckpt = "checkpoints/simclr/epoch_0200.pt"
    mae_ckpt = None
    if os.path.exists("checkpoints/mae/epoch_0200.pt"):
        mae_ckpt = "checkpoints/mae/epoch_0200.pt"
    elif os.path.exists("checkpoints/mae/best.pt"):
        mae_ckpt = "checkpoints/mae/best.pt"
        
    checkpoints = [("simclr", simclr_ckpt)]
    if mae_ckpt:
        checkpoints.append(("mae", mae_ckpt))
        
    all_metadata = []
    
    # Process
    samples_per_set = 1500
    
    for model_type, ckpt_path in checkpoints:
        if not os.path.exists(ckpt_path):
            print(f"Skipping {model_type}, checkpoint not found.")
            continue
            
        print(f"Loading {model_type}...")
        model = load_model(model_type, ckpt_path, device)
        
        for mode in ["whole", "cropped"]:
            loader = build_loader(cfg, split="val", mode=mode, transform=transform)
            feats, meta = extract_and_export(
                model, loader, device, model_type, mode, samples_per_set, out_img_dir
            )
            
            print(f"  Running UMAP for {model_type} {mode}...")
            reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=cfg.project.seed)
            emb_2d = reducer.fit_transform(feats)
            
            for i, m in enumerate(meta):
                m["x"] = float(emb_2d[i, 0])
                m["y"] = float(emb_2d[i, 1])
                
            all_metadata.extend(meta)
            
    out_json = os.path.join(ui_public_dir, "ui_data.json")
    with open(out_json, "w") as f:
        json.dump(all_metadata, f)
        
    print(f"Exported {len(all_metadata)} points to {out_json}")

if __name__ == "__main__":
    main()
