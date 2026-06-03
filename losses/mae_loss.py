"""
losses/mae_loss.py
------------------
MAE reconstruction loss.

MSE over MASKED patches only, using per-patch mean/std normalised targets.
Targets are pre-computed in the model's forward pass.

Reference: He et al., "Masked Autoencoders Are Scalable Vision Learners",
           CVPR 2022.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MAELoss(nn.Module):
    """
    MSE loss over masked patches only.

    Parameters
    ----------
    normalize_targets : bool
        If True, expect that targets are already per-patch normalised.
        The model.normalize_targets() method handles this.
        If False, use raw pixel values (not recommended).

    Usage
    -----
    loss_fn = MAELoss(normalize_targets=True)
    loss = loss_fn(pred, targets, keep_mask)
    """

    def __init__(self, normalize_targets: bool = True) -> None:
        super().__init__()
        self.normalize_targets = normalize_targets

    def forward(
        self,
        pred: torch.Tensor,
        targets: torch.Tensor,
        keep_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        pred      : (B, N, D_patch) — model predictions for all patches
        targets   : (B, N, D_patch) — (optionally normalised) target patches
        keep_mask : (B, N) bool     — True = visible (NOT masked)
                                       Loss is computed on ~keep_mask positions.

        Returns
        -------
        loss : scalar — mean squared error over masked patches
        """
        # ~keep_mask: True = masked patch (the ones we reconstruct)
        mask = ~keep_mask  # (B, N) bool

        # Per-element squared error
        sq_err = F.mse_loss(pred, targets, reduction="none")  # (B, N, D_patch)

        # Average over patch dimensions
        sq_err = sq_err.mean(dim=-1)  # (B, N)

        # Average over masked patches only
        # Guard against edge case: if mask is all False (shouldn't happen)
        n_masked = mask.float().sum()
        if n_masked == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)

        loss = (sq_err * mask.float()).sum() / n_masked
        return loss


# ---------------------------------------------------------------------------
# Per-batch fraction of masked patches (sanity check during training)
# ---------------------------------------------------------------------------

@torch.no_grad()
def masked_fraction(keep_mask: torch.Tensor) -> float:
    """Return the fraction of patches that are masked (= 1 - visible)."""
    return (~keep_mask).float().mean().item()
