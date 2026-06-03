"""
models/hybrid.py
----------------
HybridSSL: shared ViT-Small encoder with:
  - SimCLR head  (projection MLP → NT-Xent on two augmented views)
  - MAE head     (shallow decoder → reconstruction on a masked third view)

Total loss: L = (1 - λ) × L_contrastive + λ × L_reconstruction

λ (lambda_reconstruction) is configurable; sweeping λ ∈ [0, 1] interpolates
between pure SimCLR (λ=0) and pure MAE (λ=1).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Optional

from models.backbones import ViTEncoder, get_2d_sincos_pos_embed, ViTBlock
from models.mae import MAEDecoder, RandomMask, BBoxGuidedMask


# ---------------------------------------------------------------------------
# SimCLR projection head (reused from simclr.py logic, no ResNet dep here)
# ---------------------------------------------------------------------------

class ViTProjectionHead(nn.Module):
    """MLP projection head for a ViT-based SimCLR branch."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


# ---------------------------------------------------------------------------
# HybridSSL
# ---------------------------------------------------------------------------

class HybridSSL(nn.Module):
    """
    Hybrid Self-Supervised Learning model.

    Input per forward call:
      view1, view2  : (B, 3, H, W) — SimCLR augmented views
      view3         : (B, 3, H, W) — MAE view (lightly augmented)
      yolo_boxes    : list[Optional[tuple]] — for bbox_guided masking

    Returns
    -------
    z1, z2        : (B, proj_out_dim) — L2-normalised contrastive projections
    pred          : (B, N, patch_size²×3) — reconstruction predictions
    mae_targets   : (B, N, patch_size²×3) — normalised pixel targets
    keep_mask     : (B, N) bool — True = visible patch
    cls1          : (B, encoder_dim) — [CLS] from view1 (for eval)
    """

    def __init__(self, model_cfg) -> None:
        super().__init__()
        self.lambda_rec: float = model_cfg.lambda_reconstruction
        self.patch_size: int = model_cfg.patch_size
        self.img_size: int = 224

        # ── Shared encoder ────────────────────────────────────────────
        self.encoder = ViTEncoder(
            img_size=self.img_size,
            patch_size=model_cfg.patch_size,
            embed_dim=model_cfg.encoder_embed_dim,
            depth=model_cfg.encoder_depth,
            num_heads=model_cfg.encoder_num_heads,
        )
        enc_dim = model_cfg.encoder_embed_dim
        num_patches = self.encoder.patch_embed.num_patches

        # ── SimCLR projection head ─────────────────────────────────────
        self.projector = ViTProjectionHead(
            in_dim=enc_dim,
            hidden_dim=model_cfg.projection_hidden_dim,
            out_dim=model_cfg.projection_out_dim,
        )

        # ── MAE decoder ───────────────────────────────────────────────
        self.decoder = MAEDecoder(
            num_patches=num_patches,
            encoder_dim=enc_dim,
            decoder_dim=model_cfg.decoder_embed_dim,
            decoder_depth=model_cfg.decoder_depth,
            decoder_num_heads=model_cfg.decoder_num_heads,
            patch_size=model_cfg.patch_size,
            img_size=self.img_size,
        )

        # ── Masking ───────────────────────────────────────────────────
        strategy = model_cfg.mask_strategy
        if strategy == "random":
            self.masker = RandomMask(model_cfg.mask_ratio)
        elif strategy == "bbox_guided":
            self.masker = BBoxGuidedMask(
                mask_ratio=model_cfg.mask_ratio,
                img_size=self.img_size,
                patch_size=model_cfg.patch_size,
            )
        else:
            raise ValueError(f"Unknown mask_strategy: {strategy}")

    # ------------------------------------------------------------------
    # Patch utilities (same as MAE)
    # ------------------------------------------------------------------

    def patchify(self, imgs: torch.Tensor) -> torch.Tensor:
        p = self.patch_size
        h = w = self.img_size // p
        x = imgs.reshape(imgs.shape[0], 3, h, p, w, p)
        x = x.permute(0, 2, 4, 1, 3, 5)
        return x.reshape(imgs.shape[0], h * w, p * p * 3)

    def normalize_targets(self, imgs: torch.Tensor) -> torch.Tensor:
        patches = self.patchify(imgs)
        mean = patches.mean(dim=-1, keepdim=True)
        std = patches.std(dim=-1, keepdim=True) + 1e-6
        return (patches - mean) / std

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        view1: torch.Tensor,
        view2: torch.Tensor,
        view3: torch.Tensor,
        yolo_boxes: Optional[List] = None,
    ) -> Tuple[
        torch.Tensor,  # z1
        torch.Tensor,  # z2
        torch.Tensor,  # pred
        torch.Tensor,  # mae_targets
        torch.Tensor,  # keep_mask
        torch.Tensor,  # cls1
    ]:
        B = view1.shape[0]
        N = self.encoder.patch_embed.num_patches

        # ── SimCLR branch (no masking) ─────────────────────────────────
        enc1, _ = self.encoder(view1, mask=None)   # (B, 1+N, D)
        enc2, _ = self.encoder(view2, mask=None)
        cls1 = enc1[:, 0]   # [CLS] token for eval
        cls2 = enc2[:, 0]
        z1 = self.projector(cls1)
        z2 = self.projector(cls2)

        # ── MAE branch (with masking on view3) ────────────────────────
        if isinstance(self.masker, BBoxGuidedMask):
            keep_mask = self.masker(B, N, view3.device, yolo_boxes)
        else:
            keep_mask = self.masker(B, N, view3.device)

        enc3, ids_restore = self.encoder(view3, mask=keep_mask)
        pred = self.decoder(enc3, ids_restore, keep_mask)
        mae_targets = self.normalize_targets(view3)

        return z1, z2, pred, mae_targets, keep_mask, cls1

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return [CLS] token from a single view (no masking)."""
        was_training = self.training
        self.eval()
        out = self.encoder.get_cls_token(x)
        if was_training:
            self.train()
        return out

    @property
    def encoder_dim(self) -> int:
        return self.encoder.embed_dim


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_hybrid(cfg) -> HybridSSL:
    """Build a HybridSSL model from an OmegaConf config."""
    return HybridSSL(cfg.model)
