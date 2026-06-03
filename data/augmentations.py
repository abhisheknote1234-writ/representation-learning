"""
data/augmentations.py
---------------------
Augmentation pipelines for SimCLR and MAE.

SimCLR: applies the same stochastic pipeline TWICE independently to produce
        two correlated views of each image (positive pairs).

MAE:    simple pipeline — resize + crop + normalize.
        Masking is handled inside the model forward pass, not here.

All parameters are driven by OmegaConf config dicts so nothing is hardcoded.
"""

from typing import Tuple, List

import torch
from torchvision import transforms
from torchvision.transforms import functional as TF
from PIL import Image, ImageFilter
import numpy as np


# ---------------------------------------------------------------------------
# Helper: Gaussian blur (explicit PIL-based, controllable sigma range)
# ---------------------------------------------------------------------------

class GaussianBlur:
    """Apply Gaussian blur with a randomly sampled sigma."""

    def __init__(self, kernel_size: int, sigma_min: float = 0.1, sigma_max: float = 2.0):
        self.kernel_size = kernel_size
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

    def __call__(self, img: Image.Image) -> Image.Image:
        sigma = np.random.uniform(self.sigma_min, self.sigma_max)
        return img.filter(ImageFilter.GaussianBlur(radius=sigma))

    def __repr__(self) -> str:
        return (
            f"GaussianBlur(kernel_size={self.kernel_size}, "
            f"sigma=[{self.sigma_min},{self.sigma_max}])"
        )


# ---------------------------------------------------------------------------
# SimCLR augmentation pair
# ---------------------------------------------------------------------------

class SimCLRAugmentation:
    """
    Wraps a single augmentation pipeline and applies it twice independently.

    Usage
    -----
    aug = SimCLRAugmentation(cfg.augmentation)
    view1, view2 = aug(pil_image)
    """

    def __init__(self, aug_cfg) -> None:
        self.transform = self._build_transform(aug_cfg)

    def _build_transform(self, cfg) -> transforms.Compose:
        """Build the full SimCLR augmentation sequence from config."""
        pipeline = [
            transforms.RandomResizedCrop(
                size=cfg.crop_size,
                scale=(cfg.crop_scale_min, cfg.crop_scale_max),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(p=cfg.hflip_prob),
            transforms.RandomApply(
                [
                    transforms.ColorJitter(
                        brightness=cfg.jitter_brightness,
                        contrast=cfg.jitter_contrast,
                        saturation=cfg.jitter_saturation,
                        hue=cfg.jitter_hue,
                    )
                ],
                p=cfg.jitter_prob,
            ),
            transforms.RandomGrayscale(p=cfg.grayscale_prob),
            transforms.RandomApply(
                [
                    GaussianBlur(
                        kernel_size=cfg.blur_kernel_size,
                        sigma_min=cfg.blur_sigma_min,
                        sigma_max=cfg.blur_sigma_max,
                    )
                ],
                p=cfg.blur_prob,
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=list(cfg.normalize_mean),
                std=list(cfg.normalize_std),
            ),
        ]
        return transforms.Compose(pipeline)

    def __call__(self, img: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply the pipeline twice independently; return (view1, view2)."""
        return self.transform(img), self.transform(img)

    def __repr__(self) -> str:
        return f"SimCLRAugmentation(\n  {self.transform}\n)"


# ---------------------------------------------------------------------------
# MAE augmentation (simple)
# ---------------------------------------------------------------------------

class MAEAugmentation:
    """
    Simple MAE pre-processing pipeline.

    No aggressive augmentations — the masked reconstruction task provides
    the self-supervised signal. We just resize, crop, and normalise.
    """

    def __init__(self, aug_cfg) -> None:
        self.transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    size=aug_cfg.crop_size,
                    scale=(0.2, 1.0),
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=list(aug_cfg.normalize_mean),
                    std=list(aug_cfg.normalize_std),
                ),
            ]
        )

    def __call__(self, img: Image.Image) -> torch.Tensor:
        return self.transform(img)

    def __repr__(self) -> str:
        return f"MAEAugmentation(\n  {self.transform}\n)"


# ---------------------------------------------------------------------------
# Hybrid augmentation — three views: two SimCLR views + one MAE view
# ---------------------------------------------------------------------------

class HybridAugmentation:
    """
    Produces THREE views for the HybridSSL model:
      view1, view2 : SimCLR contrastive views
      view3        : MAE reconstruction view (lightly augmented)
    """

    def __init__(self, aug_cfg) -> None:
        self.simclr_aug = SimCLRAugmentation(aug_cfg)
        self.mae_aug = MAEAugmentation(aug_cfg)

    def __call__(
        self, img: Image.Image
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        view1, view2 = self.simclr_aug(img)
        view3 = self.mae_aug(img)
        return view1, view2, view3


# ---------------------------------------------------------------------------
# Evaluation / inference transform (no augmentation, deterministic)
# ---------------------------------------------------------------------------

def get_eval_transform(aug_cfg) -> transforms.Compose:
    """
    Deterministic transform for feature extraction at eval time.

    Resize to (crop_size x crop_size) with a centre crop, then normalize.
    """
    return transforms.Compose(
        [
            transforms.Resize(
                int(aug_cfg.crop_size * 1.143),  # 256 for 224 crop
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.CenterCrop(aug_cfg.crop_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=list(aug_cfg.normalize_mean),
                std=list(aug_cfg.normalize_std),
            ),
        ]
    )
