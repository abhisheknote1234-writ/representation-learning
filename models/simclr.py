"""
models/simclr.py
----------------
SimCLR model: ResNet-50 backbone + MLP projection head.

Architecture
------------
  Encoder  : ResNet-50 (fc removed) → 2048-d representation h
  Projection head : MLP  2048 → 512 → 128
                    BatchNorm + ReLU between layers
                    L2-normalise final output z

The number of MLP layers is configurable (proj_head_depth ∈ {1, 2, 3}).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

from models.backbones import ResNet50Backbone


# ---------------------------------------------------------------------------
# Projection head
# ---------------------------------------------------------------------------

class ProjectionHead(nn.Module):
    """
    MLP projection head with BatchNorm + ReLU between layers.

    Depth 1 → single linear 2048 → 128 (no BN/ReLU)
    Depth 2 → 2048 → 512 → 128  (1 BN+ReLU hidden layer)
    Depth 3 → 2048 → 512 → 512 → 128  (2 BN+ReLU hidden layers)
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        depth: int = 2,
    ) -> None:
        super().__init__()
        assert depth >= 1, "proj_head_depth must be >= 1"

        layers = []
        if depth == 1:
            layers.append(nn.Linear(in_dim, out_dim, bias=False))
        else:
            # First hidden layer
            layers += [
                nn.Linear(in_dim, hidden_dim, bias=False),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
            ]
            # Additional hidden layers (depth - 2 of them)
            for _ in range(depth - 2):
                layers += [
                    nn.Linear(hidden_dim, hidden_dim, bias=False),
                    nn.BatchNorm1d(hidden_dim),
                    nn.ReLU(inplace=True),
                ]
            # Final projection to out_dim (no BN, no ReLU before L2-norm)
            layers.append(nn.Linear(hidden_dim, out_dim, bias=False))

        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        h : (B, in_dim)

        Returns
        -------
        z : (B, out_dim) — L2-normalised
        """
        z = self.net(h)
        return F.normalize(z, dim=-1)


# ---------------------------------------------------------------------------
# Full SimCLR model
# ---------------------------------------------------------------------------

class SimCLR(nn.Module):
    """
    SimCLR self-supervised model.

    forward() accepts a *pair* of augmented views and returns:
      - the normalised projections z1, z2
      - the raw representations h1, h2 (for geometry metrics)

    At inference / eval time, call encode() to get the representation h.
    """

    def __init__(self, model_cfg) -> None:
        super().__init__()
        self.backbone = ResNet50Backbone(pretrained=model_cfg.pretrained)
        self.projector = ProjectionHead(
            in_dim=model_cfg.encoder_dim,
            hidden_dim=model_cfg.projection_hidden_dim,
            out_dim=model_cfg.projection_out_dim,
            depth=model_cfg.proj_head_depth,
        )

    # ------------------------------------------------------------------
    # Training path
    # ------------------------------------------------------------------

    def forward(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x1, x2 : (B, 3, H, W) — two augmented views of the same batch

        Returns
        -------
        z1, z2 : (B, out_dim) — L2-normalised projections
        h1, h2 : (B, 2048)    — raw backbone representations
        """
        h1 = self.backbone(x1)
        h2 = self.backbone(x2)
        z1 = self.projector(h1)
        z2 = self.projector(h2)
        return z1, z2, h1, h2

    # ------------------------------------------------------------------
    # Inference path
    # ------------------------------------------------------------------

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract the backbone representation (no projection).

        Parameters
        ----------
        x : (B, 3, H, W)

        Returns
        -------
        h : (B, 2048) — raw representation
        """
        was_training = self.training
        self.eval()
        out = self.backbone(x)
        if was_training:
            self.train()
        return out

    @torch.no_grad()
    def encode_normalized(self, x: torch.Tensor) -> torch.Tensor:
        """Return L2-normalised backbone representation."""
        h = self.encode(x)
        return F.normalize(h, dim=-1)

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    @property
    def encoder_dim(self) -> int:
        return self.backbone.out_dim


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_simclr(cfg) -> SimCLR:
    """Build a SimCLR model from an OmegaConf config."""
    return SimCLR(cfg.model)
