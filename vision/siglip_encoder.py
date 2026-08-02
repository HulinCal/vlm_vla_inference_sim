"""SigLIP vision encoder + dynamic-resolution tiling.

The encoder mirrors the `vision_model.*` tensors in the smolvla_libero checkpoint so the
pretrained weights load directly. "Dynamic resolution tiling" is realised by
`resize_with_pad`: any input resolution is resized (preserving aspect ratio) and padded to
the encoder's native 512x512 grid, so the 32x32 / 1024-patch layout is always satisfied.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CFG


def resize_with_pad(img: torch.Tensor, size: int = CFG.resize, pad_value: float = 0.0) -> torch.Tensor:
    """Resize (B,C,H,W) keeping aspect ratio, then pad left/top to `size`x`size`."""
    if img.ndim != 4:
        raise ValueError(f"(B,C,H,W) expected, got {img.shape}")
    h, w = img.shape[2:]
    ratio = max(w / size, h / size)
    nh, nw = int(h / ratio), int(w / ratio)
    out = F.interpolate(img, size=(nh, nw), mode="bilinear", align_corners=False)
    ph, pw = size - nh, size - nw
    return F.pad(out, (pw, 0, ph, 0), value=pad_value)


class SiglipAttention(nn.Module):
    def __init__(self, hidden: int, heads: int, head_dim: int):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5
        self.q_proj = nn.Linear(hidden, heads * head_dim, bias=True)
        self.k_proj = nn.Linear(hidden, heads * head_dim, bias=True)
        self.v_proj = nn.Linear(hidden, heads * head_dim, bias=True)
        self.out_proj = nn.Linear(heads * head_dim, hidden, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        q = self.q_proj(x).view(B, L, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.heads, self.head_dim).transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = attn.softmax(dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, L, -1)
        return self.out_proj(out)


class SiglipMLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden, intermediate, bias=True)
        self.fc2 = nn.Linear(intermediate, hidden, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class SiglipEncoderLayer(nn.Module):
    def __init__(self, cfg: CFG.__class__ = CFG):
        super().__init__()
        H, nh, hd, inter = cfg.vision_hidden, cfg.vision_heads, cfg.vision_head_dim, cfg.vision_intermediate
        self.layer_norm1 = nn.LayerNorm(H, eps=1e-6)
        self.self_attn = SiglipAttention(H, nh, hd)
        self.layer_norm2 = nn.LayerNorm(H, eps=1e-6)
        self.mlp = SiglipMLP(H, inter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.layer_norm1(x))
        x = x + self.mlp(self.layer_norm2(x))
        return x


class SiglipVisionTransformer(nn.Module):
    """SigLIP tower producing per-patch hidden states (B, num_patches, hidden)."""

    def __init__(self, cfg: CFG.__class__ = CFG):
        super().__init__()
        self.cfg = cfg
        H = cfg.vision_hidden
        self.embeddings = nn.Module()
        self.embeddings.patch_embedding = nn.Conv2d(3, H, kernel_size=cfg.vision_patch, stride=cfg.vision_patch, bias=True)
        num_pos = (cfg.resize // cfg.vision_patch) ** 2  # 1024
        self.embeddings.position_embedding = nn.Embedding(num_pos, H)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList([SiglipEncoderLayer(cfg) for _ in range(cfg.vision_layers)])
        self.post_layernorm = nn.LayerNorm(H, eps=1e-6)

    @property
    def dtype(self) -> torch.dtype:
        return self.embeddings.patch_embedding.weight.dtype

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # pixel_values: (B,3,H,W) in [-1,1], already 512x512
        B = pixel_values.shape[0]
        x = self.embeddings.patch_embedding(pixel_values)          # (B,H,h,w)
        x = x.flatten(2).transpose(1, 2)                            # (B, num_patches, H)
        num_patches = x.shape[1]
        pos = torch.arange(num_patches, device=x.device)
        x = x + self.embeddings.position_embedding(pos)
        for layer in self.encoder.layers:
            x = layer(x)
        return self.post_layernorm(x)
