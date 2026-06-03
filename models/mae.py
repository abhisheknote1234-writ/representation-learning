"""
models/mae.py
-------------
Masked Autoencoder (MAE) implementation.

Components
----------
  Encoder  : ViT-Base/16 — encodes only VISIBLE patches
  Decoder  : Shallow ViT (embed_dim=512, depth=8, heads=16)
             Receives encoder output + mask tokens, predicts masked patches
  Masking  : random or bbox-guided (BBoxGuidedMasking)

Target normalisation: per-patch mean/std normalised pixel values.
Loss is computed ONLY over masked patches.
"""

import math
from typing import Tuple, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backbones import ViTEncoder, ViTBlock, get_2d_sincos_pos_embed
from data.utils import yolo_norm_to_patch_indices


# ---------------------------------------------------------------------------
# Masking strategies
# ---------------------------------------------------------------------------

class RandomMask(nn.Module):
    """
    Uniformly random patch masking.

    Returns a boolean keep-mask of shape (B, N) where True = visible.
    """

    def __init__(self, mask_ratio: float = 0.75) -> None:
        super().__init__()
        self.mask_ratio = mask_ratio

    @torch.no_grad()
    def forward(self, B: int, N: int, device: torch.device) -> torch.Tensor:
        """
        Parameters
        ----------
        B : batch size
        N : total number of patches
        device : target device

        Returns
        -------
        keep_mask : (B, N) bool — True means the patch is VISIBLE (not masked)
        """
        n_keep = int(N * (1 - self.mask_ratio))
        noise = torch.rand(B, N, device=device)
        ids_shuffle = torch.argsort(noise, dim=1)
        keep_mask = torch.zeros(B, N, dtype=torch.bool, device=device)
        keep_mask.scatter_(1, ids_shuffle[:, :n_keep], True)
        return keep_mask


class BBoxGuidedMask(nn.Module):
    """
    Bounding-box guided masking for MAE.

    Procedure:
      1. Convert the YOLO bounding box (if present) to patch indices.
      2. Force-mask all patches inside the box region.
      3. Fill the remainder randomly until target ratio is reached.

    If no box is found for an image, falls back to random masking.
    """

    def __init__(
        self,
        mask_ratio: float = 0.75,
        img_size: int = 224,
        patch_size: int = 16,
    ) -> None:
        super().__init__()
        self.mask_ratio = mask_ratio
        self.img_size = img_size
        self.patch_size = patch_size
        self._random_mask = RandomMask(mask_ratio)

    @torch.no_grad()
    def forward(
        self,
        B: int,
        N: int,
        device: torch.device,
        yolo_boxes: Optional[List[Optional[Tuple[float, float, float, float]]]] = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        B          : batch size
        N          : total number of patches
        device     : target device
        yolo_boxes : list of length B; each entry is a (cx,cy,w,h) normalised
                     YOLO box or None if no annotation is available.

        Returns
        -------
        keep_mask : (B, N) bool
        """
        if yolo_boxes is None:
            return self._random_mask(B, N, device)

        n_keep = int(N * (1 - self.mask_ratio))
        keep_mask = torch.ones(B, N, dtype=torch.bool, device=device)

        for b, box in enumerate(yolo_boxes):
            if box is None:
                # Fall back to random masking for this sample
                noise = torch.rand(N, device=device)
                ids = torch.argsort(noise)
                sample_mask = torch.zeros(N, dtype=torch.bool, device=device)
                sample_mask[ids[:n_keep]] = True
                keep_mask[b] = sample_mask
                continue

            cx, cy, bw, bh = box
            # Get patch indices that lie inside the box
            box_patch_ids = yolo_norm_to_patch_indices(
                cx, cy, bw, bh, self.img_size, self.patch_size
            )
            box_patch_set = set(box_patch_ids)
            n_box_patches = len(box_patch_set)

            # Start: mask all box patches
            sample_mask = torch.ones(N, dtype=torch.bool, device=device)
            for pid in box_patch_set:
                sample_mask[pid] = False  # masked

            # How many more patches must be masked to reach target ratio?
            n_already_masked = n_box_patches
            n_target_masked = N - n_keep
            n_extra = max(0, n_target_masked - n_already_masked)

            # Randomly mask additional non-box patches
            if n_extra > 0:
                non_box = [i for i in range(N) if i not in box_patch_set]
                perm = torch.randperm(len(non_box), device=device)[:n_extra]
                for idx in perm:
                    sample_mask[non_box[idx]] = False

            # If box was very large, randomly UNMARK some to reach n_keep visible
            n_visible = sample_mask.sum().item()
            if n_visible > n_keep:
                visible_ids = sample_mask.nonzero(as_tuple=True)[0]
                perm = torch.randperm(len(visible_ids), device=device)
                to_mask = visible_ids[perm[: n_visible - n_keep]]
                sample_mask[to_mask] = False

            keep_mask[b] = sample_mask

        return keep_mask


# ---------------------------------------------------------------------------
# MAE Decoder
# ---------------------------------------------------------------------------

class MAEDecoder(nn.Module):
    """
    Shallow ViT decoder for MAE reconstruction.

    Architecture:
      Linear projection: encoder_dim (768) → decoder_dim (512)
      Mask token (learnable) for masked positions
      Sinusoidal 2-D positional embeddings
      depth × ViT transformer blocks
      Linear head: decoder_dim → patch_size² × 3  (pixel prediction)
    """

    def __init__(
        self,
        num_patches: int,
        encoder_dim: int = 768,
        decoder_dim: int = 512,
        decoder_depth: int = 8,
        decoder_num_heads: int = 16,
        patch_size: int = 16,
        img_size: int = 224,
    ) -> None:
        super().__init__()
        self.num_patches = num_patches
        self.patch_size = patch_size
        self.decoder_dim = decoder_dim

        # Project from encoder dim to decoder dim
        self.enc_to_dec = nn.Linear(encoder_dim, decoder_dim, bias=True)

        # Learnable mask token (shared across all masked positions)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))

        # Positional embeddings for decoder (sinusoidal, fixed)
        grid_size = img_size // patch_size
        pos_embed = get_2d_sincos_pos_embed(decoder_dim, grid_size, cls_token=True)
        self.register_buffer("pos_embed", pos_embed.unsqueeze(0))  # (1, 1+N, D)

        # Transformer blocks
        self.blocks = nn.ModuleList(
            [ViTBlock(decoder_dim, decoder_num_heads) for _ in range(decoder_depth)]
        )
        self.norm = nn.LayerNorm(decoder_dim)

        # Prediction head: decoder_dim → patch pixels
        self.pred = nn.Linear(decoder_dim, patch_size * patch_size * 3, bias=True)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.pred.weight, std=0.02)
        nn.init.zeros_(self.pred.bias)

    def forward(
        self,
        encoder_tokens: torch.Tensor,
        ids_restore: torch.Tensor,
        keep_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        encoder_tokens : (B, 1+N_vis, encoder_dim)
        ids_restore    : (B, N) — permutation to restore original patch order
        keep_mask      : (B, N) bool — True = visible

        Returns
        -------
        pred : (B, N, patch_size²×3) — predictions for ALL patches
               (loss is computed only on masked ones externally)
        """
        B, N = ids_restore.shape
        device = encoder_tokens.device

        # Project encoder tokens to decoder dim
        x = self.enc_to_dec(encoder_tokens)  # (B, 1+N_vis, D_dec)

        # Separate CLS token from patch tokens
        cls_tok = x[:, :1, :]        # (B, 1, D_dec)
        vis_tok = x[:, 1:, :]        # (B, N_vis, D_dec)

        N_vis = vis_tok.shape[1]
        N_mask = N - N_vis

        # Expand mask tokens to fill masked positions
        mask_tokens = self.mask_token.expand(B, N_mask, -1)  # (B, N_mask, D)

        # Concatenate visible + mask tokens and restore original order
        full_tokens = torch.cat([vis_tok, mask_tokens], dim=1)  # (B, N, D)

        # Unshuffle back to original patch positions
        # ids_restore[b, i] = original index for position i
        ids_restore_exp = ids_restore.unsqueeze(-1).expand(-1, -1, self.decoder_dim)
        full_tokens = torch.gather(full_tokens, dim=1, index=ids_restore_exp)  # (B, N, D)

        # Prepend CLS token and add positional embeddings
        x = torch.cat([cls_tok, full_tokens], dim=1)     # (B, 1+N, D)
        x = x + self.pos_embed                            # broadcast over batch

        # Transformer blocks
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)

        # Remove CLS token, project to pixel space
        x = x[:, 1:, :]          # (B, N, D)
        pred = self.pred(x)       # (B, N, patch_size²×3)
        return pred


# ---------------------------------------------------------------------------
# MAE model
# ---------------------------------------------------------------------------

class MAE(nn.Module):
    """
    Full Masked Autoencoder model.

    Training forward pass:
      1. Encode visible patches (random or bbox-guided masking)
      2. Decode: fill masked positions with learnable mask token, predict pixels
      3. Return predictions and targets for loss computation

    Evaluation:
      Call encode() to get the [CLS] token representation.
    """

    def __init__(self, model_cfg) -> None:
        super().__init__()
        self.patch_size: int = model_cfg.patch_size
        self.img_size: int = 224  # fixed by augmentation pipeline
        self.mask_ratio: float = model_cfg.mask_ratio
        self.mask_strategy: str = model_cfg.mask_strategy

        # Encoder
        self.encoder = ViTEncoder(
            img_size=self.img_size,
            patch_size=model_cfg.patch_size,
            embed_dim=model_cfg.encoder_embed_dim,
            depth=model_cfg.encoder_depth,
            num_heads=model_cfg.encoder_num_heads,
        )
        num_patches = self.encoder.patch_embed.num_patches

        # Masking strategy
        if model_cfg.mask_strategy == "random":
            self.masker = RandomMask(model_cfg.mask_ratio)
        elif model_cfg.mask_strategy == "bbox_guided":
            self.masker = BBoxGuidedMask(
                mask_ratio=model_cfg.mask_ratio,
                img_size=self.img_size,
                patch_size=model_cfg.patch_size,
            )
        else:
            raise ValueError(f"Unknown mask_strategy: {model_cfg.mask_strategy}")

        # Decoder
        self.decoder = MAEDecoder(
            num_patches=num_patches,
            encoder_dim=model_cfg.encoder_embed_dim,
            decoder_dim=model_cfg.decoder_embed_dim,
            decoder_depth=model_cfg.decoder_depth,
            decoder_num_heads=model_cfg.decoder_num_heads,
            patch_size=model_cfg.patch_size,
            img_size=self.img_size,
        )

    # ------------------------------------------------------------------
    # Patch utilities
    # ------------------------------------------------------------------

    def patchify(self, imgs: torch.Tensor) -> torch.Tensor:
        """
        Split image into patches.

        imgs : (B, 3, H, W)
        → patches : (B, N, patch_size²×3)
        """
        p = self.patch_size
        h = w = self.img_size // p
        x = imgs.reshape(imgs.shape[0], 3, h, p, w, p)
        x = x.permute(0, 2, 4, 1, 3, 5)   # (B, h, w, 3, p, p)
        x = x.reshape(imgs.shape[0], h * w, p * p * 3)
        return x

    def unpatchify(self, patches: torch.Tensor) -> torch.Tensor:
        """
        Reconstruct image from patches.

        patches : (B, N, patch_size²×3)
        → imgs : (B, 3, H, W)
        """
        p = self.patch_size
        h = w = int(patches.shape[1] ** 0.5)
        x = patches.reshape(patches.shape[0], h, w, 3, p, p)
        x = x.permute(0, 3, 1, 4, 2, 5)   # (B, 3, h, p, w, p)
        x = x.reshape(patches.shape[0], 3, h * p, w * p)
        return x

    def normalize_targets(self, imgs: torch.Tensor) -> torch.Tensor:
        """
        Compute per-patch mean/std normalised targets.

        imgs : (B, 3, H, W)
        → targets : (B, N, patch_size²×3) — normalised
        """
        patches = self.patchify(imgs)  # (B, N, D_patch)
        mean = patches.mean(dim=-1, keepdim=True)
        std = patches.std(dim=-1, keepdim=True) + 1e-6
        return (patches - mean) / std

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        imgs: torch.Tensor,
        yolo_boxes: Optional[List] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        imgs       : (B, 3, H, W)
        yolo_boxes : list of length B with normalised (cx,cy,w,h) or None
                     Used only when mask_strategy == 'bbox_guided'.

        Returns
        -------
        pred       : (B, N, patch_size²×3) — pixel predictions for all patches
        targets    : (B, N, patch_size²×3) — normalised targets
        keep_mask  : (B, N) bool — True = visible (for loss masking)
        """
        B, _, H, W = imgs.shape
        N = self.encoder.patch_embed.num_patches

        # ── 1. Masking ──────────────────────────────────────────────────
        if self.mask_strategy == "bbox_guided":
            keep_mask = self.masker(B, N, imgs.device, yolo_boxes)
        else:
            keep_mask = self.masker(B, N, imgs.device)

        # ── 2. Encode visible patches ────────────────────────────────────
        encoder_tokens, ids_restore = self.encoder(imgs, mask=keep_mask)

        # ── 3. Decode ────────────────────────────────────────────────────
        pred = self.decoder(encoder_tokens, ids_restore, keep_mask)

        # ── 4. Targets ───────────────────────────────────────────────────
        targets = self.normalize_targets(imgs)

        return pred, targets, keep_mask

    # ------------------------------------------------------------------
    # Inference / evaluation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full (no masking) encode → [CLS] token.

        Parameters
        ----------
        x : (B, 3, H, W)

        Returns
        -------
        cls : (B, encoder_embed_dim)
        """
        was_training = self.training
        self.eval()
        out = self.encoder.get_cls_token(x)
        if was_training:
            self.train()
        return out

    def get_reconstruction_grid(
        self,
        imgs: torch.Tensor,
        yolo_boxes: Optional[List] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        For visualisation: return (masked_input, reconstruction, original).

        All tensors are (B, 3, H, W) in [0, 1] range (unnormalised).
        """
        self.eval()
        with torch.no_grad():
            pred, targets, keep_mask = self.forward(imgs, yolo_boxes)

        # Reconstruct full image from predictions
        recon = self.unpatchify(pred)

        # Build masked input (visible patches from original, grey for masked)
        patches = self.patchify(imgs)
        masked_patches = patches.clone()
        # Grey value = 0.5 in pixel space
        masked_patches[~keep_mask] = 0.5
        masked_input = self.unpatchify(masked_patches)

        return masked_input, recon, imgs


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_mae(cfg) -> MAE:
    """Build a MAE model from an OmegaConf config."""
    return MAE(cfg.model)
