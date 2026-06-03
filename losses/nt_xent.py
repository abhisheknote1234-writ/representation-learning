"""
losses/nt_xent.py
-----------------
NT-Xent (Normalised Temperature-scaled Cross-Entropy) loss for SimCLR.

Given a batch of 2N embeddings (N positive pairs), the loss treats all
other 2N-2 embeddings in the batch as negatives.

Reference: Chen et al., "A Simple Framework for Contrastive Learning"
           (SimCLR), ICML 2020.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class NTXentLoss(nn.Module):
    """
    NT-Xent loss for SimCLR.

    Parameters
    ----------
    temperature : float
        Softmax temperature τ. Lower values produce sharper distributions.
        Typically 0.07 for SimCLR.

    Usage
    -----
    loss_fn = NTXentLoss(temperature=0.07)
    loss = loss_fn(z1, z2)   # z1, z2 shape (B, D), L2-normalised
    """

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        z1, z2 : (B, D) — L2-normalised projections of two views

        Returns
        -------
        loss : scalar — mean NT-Xent loss over the 2B examples
        """
        B = z1.shape[0]
        device = z1.device

        # Concatenate both views: (2B, D)
        z = torch.cat([z1, z2], dim=0)

        # Similarity matrix: (2B, 2B), scaled by temperature
        # z is already L2-normalised, so dot product = cosine similarity
        sim = torch.mm(z, z.t()) / self.temperature  # (2B, 2B)

        # ── Build positive pair labels ─────────────────────────────────
        # For index i in [0, B):  positive = i + B
        # For index i in [B, 2B): positive = i - B
        labels = torch.cat([
            torch.arange(B, 2 * B, device=device),
            torch.arange(0, B, device=device),
        ])  # (2B,)

        # ── Remove self-similarity from logits ─────────────────────────
        # Mask the diagonal with a large negative value so softmax ignores it
        mask = torch.eye(2 * B, dtype=torch.bool, device=device)
        sim = sim.masked_fill(mask, float("-inf"))

        # ── Cross-entropy loss ─────────────────────────────────────────
        loss = F.cross_entropy(sim, labels)
        return loss


# ---------------------------------------------------------------------------
# Convenience: compute alignment and uniformity metrics for logging
# ---------------------------------------------------------------------------

@torch.no_grad()
def alignment_loss(z1: torch.Tensor, z2: torch.Tensor, alpha: int = 2) -> torch.Tensor:
    """
    Alignment: mean ||z1 - z2||² over positive pairs.

    Wang & Isola (2020): "Understanding Contrastive Representation Learning
    through Alignment and Uniformity on the Hypersphere".

    Parameters
    ----------
    z1, z2 : (B, D) — L2-normalised embeddings
    alpha  : exponent (default 2)
    """
    return (z1 - z2).norm(dim=1).pow(alpha).mean()


@torch.no_grad()
def uniformity_loss(z: torch.Tensor, sigma: float = 0.5) -> torch.Tensor:
    """
    Uniformity: log mean pairwise Gaussian kernel on the hypersphere.

    Measures how uniformly embeddings are distributed.
    Lower (more negative) is better.

    Parameters
    ----------
    z     : (N, D) — L2-normalised embeddings
    sigma : Gaussian bandwidth (default 0.5)
    """
    sq_dists = torch.pdist(z, p=2).pow(2)
    return sq_dists.mul(-2 * sigma ** 2).exp().mean().log()
