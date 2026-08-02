"""Cross-modal MLP projection (the SmolVLA connector).

Bridges the modality gap between the SigLIP vision space (768-d) and the language-model
embedding space (960-d). A 4x4 spatial pixel-unshuffle groups 1024 patch features into 64
tokens of 12288-d, which a single Linear layer projects to 64 language-space tokens (960-d).
Weights match `connector.modality_projection.proj.*` in the checkpoint.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CFG


class CrossModalProjector(nn.Module):
    """Idefics3-style pixel-shuffle connector -> 960-d vision tokens."""

    def __init__(self, cfg: CFG.__class__ = CFG):
        super().__init__()
        self.cfg = cfg
        self.proj = nn.Linear(cfg.connector_in, cfg.connector_out, bias=False)

    def forward(self, image_hidden_states: torch.Tensor) -> torch.Tensor:
        # image_hidden_states: (B, num_patches=1024, vision_hidden=768)
        B, L, _ = image_hidden_states.shape
        h = w = int(L ** 0.5)                       # 32
        x = image_hidden_states.reshape(B, h, w, -1).permute(0, 3, 1, 2)   # (B, C, H, W)
        x = F.pixel_unshuffle(x, self.cfg.pixel_shuffle)                    # (B, C*16, 8, 8)
        x = x.permute(0, 2, 3, 1).reshape(B, -1, x.shape[1])                # (B, 64, 12288)
        return self.proj(x)                                                  # (B, 64, 960)
