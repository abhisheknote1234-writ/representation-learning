"""
models/backbones.py
-------------------
Backbone wrappers for SimCLR (ResNet-50) and MAE / HybridSSL (ViT variants).

All backbone constructors accept the model config section of an OmegaConf
config; no hard-coded hyper-parameters.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights
from einops import rearrange


# ---------------------------------------------------------------------------
# ResNet-50 backbone (SimCLR)
# ---------------------------------------------------------------------------

class ResNet50Backbone(nn.Module):
    """
    ResNet-50 with the final fully-connected classification layer removed.

    Output: 2048-dimensional representation vector per image.
    """

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        base = resnet50(weights=weights)
        # Remove the final FC layer; keep everything up to average-pool
        self.encoder = nn.Sequential(*list(base.children())[:-1])
        self.out_dim: int = 2048

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, 3, H, W)

        Returns
        -------
        h : (B, 2048) — global average-pooled representation
        """
        h = self.encoder(x)       # (B, 2048, 1, 1)
        return h.flatten(1)       # (B, 2048)


# ---------------------------------------------------------------------------
# Sinusoidal 2-D positional embeddings (used by ViT)
# ---------------------------------------------------------------------------

def get_2d_sincos_pos_embed(
    embed_dim: int,
    grid_size: int,
    cls_token: bool = False,
) -> torch.Tensor:
    """
    Build sinusoidal 2-D positional embeddings.

    Parameters
    ----------
    embed_dim : embedding dimension (must be divisible by 4)
    grid_size : number of patches per side (e.g. 14 for 224/16)
    cls_token : if True, prepend a zero embedding for the [CLS] token

    Returns
    -------
    Tensor of shape (1 + num_patches, embed_dim) if cls_token else
                    (num_patches, embed_dim)
    """
    grid_h = grid_w = grid_size
    # Build 1-D sin/cos embeddings for each axis
    omega = 1.0 / (10000 ** (torch.arange(embed_dim // 4, dtype=torch.float) / (embed_dim // 4)))
    y_pos = torch.arange(grid_h, dtype=torch.float).unsqueeze(1) * omega.unsqueeze(0)
    x_pos = torch.arange(grid_w, dtype=torch.float).unsqueeze(1) * omega.unsqueeze(0)

    sin_y, cos_y = torch.sin(y_pos), torch.cos(y_pos)  # (H, D/4)
    sin_x, cos_x = torch.sin(x_pos), torch.cos(x_pos)  # (W, D/4)

    # Outer product broadcast → (H*W, D/4) for each
    sin_y = sin_y.unsqueeze(1).expand(-1, grid_w, -1).reshape(grid_h * grid_w, -1)
    cos_y = cos_y.unsqueeze(1).expand(-1, grid_w, -1).reshape(grid_h * grid_w, -1)
    sin_x = sin_x.unsqueeze(0).expand(grid_h, -1, -1).reshape(grid_h * grid_w, -1)
    cos_x = cos_x.unsqueeze(0).expand(grid_h, -1, -1).reshape(grid_h * grid_w, -1)

    pos_embed = torch.cat([sin_y, cos_y, sin_x, cos_x], dim=-1)  # (H*W, D)

    if cls_token:
        cls_embed = torch.zeros(1, embed_dim)
        pos_embed = torch.cat([cls_embed, pos_embed], dim=0)  # (1+H*W, D)

    return pos_embed  # (N, D)


# ---------------------------------------------------------------------------
# ViT multi-head self-attention block
# ---------------------------------------------------------------------------

class ViTBlock(nn.Module):
    """Standard ViT transformer block: LayerNorm → MHA → residual → FFN → residual."""

    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(x)
        x = x + self.attn(normed, normed, normed, need_weights=False)[0]
        x = x + self.mlp(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# ViT patch embedding
# ---------------------------------------------------------------------------

class PatchEmbed(nn.Module):
    """Convert image to sequence of patch embeddings via a convolutional projection."""

    def __init__(self, img_size: int, patch_size: int, in_channels: int, embed_dim: int) -> None:
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, C, H, W)
        → (B, num_patches, embed_dim)
        """
        x = self.proj(x)           # (B, D, H', W')
        x = x.flatten(2).transpose(1, 2)  # (B, N, D)
        return x


# ---------------------------------------------------------------------------
# ViT-Base/16 encoder (used by MAE)
# ---------------------------------------------------------------------------

class ViTEncoder(nn.Module):
    """
    Vision Transformer encoder.

    Can be configured as ViT-Base (embed_dim=768, depth=12, heads=12)
    or ViT-Small (embed_dim=384, depth=12, heads=6).

    Supports:
      - [CLS] token
      - Sinusoidal 2-D positional embeddings (fixed, not learned)
      - Hook registration for layer-wise probing
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches
        self.embed_dim = embed_dim

        # [CLS] token (learnable)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # Sinusoidal positional embeddings (fixed)
        grid_size = img_size // patch_size
        pos_embed = get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=True)
        self.register_buffer("pos_embed", pos_embed.unsqueeze(0))  # (1, 1+N, D)

        # Transformer blocks
        self.blocks = nn.ModuleList(
            [ViTBlock(embed_dim, num_heads, mlp_ratio) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x    : (B, 3, H, W)
        mask : (B, N) boolean mask — True = token is kept (visible).
               If None, all patches are kept (full encoding, no masking).

        Returns
        -------
        tokens       : (B, 1+N_visible, D) — [CLS] + unmasked patch tokens
        ids_restore  : (B, N) long tensor to restore original patch order
                       (all-zeros padding if mask is None)
        """
        B = x.shape[0]
        tokens = self.patch_embed(x)  # (B, N, D)
        N = tokens.shape[1]

        # Add positional embeddings (exclude CLS position for patches)
        tokens = tokens + self.pos_embed[:, 1:, :]

        if mask is not None:
            # mask: True = keep (visible), False = masked
            # ids_shuffle: for each sample, sorted so visible patches come first
            # We achieve this by treating True=0 (keep first) with argsort
            ids_shuffle = torch.argsort((~mask).long(), dim=1, stable=True)  # (B, N) visible first
            ids_restore = torch.argsort(ids_shuffle, dim=1)                  # (B, N) inverse perm

            # Count visible patches per sample (should be the same for all; take first)
            N_vis = int(mask[0].sum().item())

            # Gather only the visible patch tokens
            ids_keep = ids_shuffle[:, :N_vis]                                 # (B, N_vis)
            ids_keep_exp = ids_keep.unsqueeze(-1).expand(-1, -1, tokens.shape[-1])
            tokens = torch.gather(tokens, dim=1, index=ids_keep_exp)          # (B, N_vis, D)
        else:
            # No masking: identity restore (order unchanged)
            ids_restore = torch.arange(N, device=x.device).unsqueeze(0).expand(B, -1).contiguous()

        # Prepend [CLS] token with its positional embedding
        cls = self.cls_token.expand(B, -1, -1) + self.pos_embed[:, :1, :]
        tokens = torch.cat([cls, tokens], dim=1)  # (B, 1+N_vis, D)

        # Transformer blocks
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.norm(tokens)

        return tokens, ids_restore

    def get_cls_token(self, x: torch.Tensor) -> torch.Tensor:
        """Extract the [CLS] token representation (no masking)."""
        tokens, _ = self.forward(x, mask=None)
        return tokens[:, 0]  # (B, D)

    def register_layer_hooks(self, layer_indices: list) -> dict:
        """
        Register forward hooks on specified transformer block indices.

        Returns
        -------
        dict mapping layer_index → list of activations (filled during forward)
        """
        activations: dict = {i: [] for i in layer_indices}

        def make_hook(layer_idx: int):
            def hook(module, inp, out):
                # out is (B, 1+N, D); we extract [CLS] token
                activations[layer_idx].append(out[:, 0].detach().cpu())
            return hook

        handles = []
        for idx in layer_indices:
            handle = self.blocks[idx - 1].register_forward_hook(make_hook(idx))
            handles.append(handle)

        return activations, handles
