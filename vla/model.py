"""VLA branch: SmolVLA flow-matching action prediction (offline reimplementation).

Loads the smolvla_libero checkpoint directly into a faithful reimplementation of the
lerobot SmolVLA architecture:
  - SigLIP vision encoder + pixel-shuffle connector (vision/)
  - SmolLM2-style Llama text decoder (16 layers, 960-d)
  - Action expert (16 layers, 720-d) with alternating self-/cross-attention
  - Flow-matching sampler producing a chunk of 7-DoF actions

Only the inference path (sample_actions) is implemented. Weight key names match the
checkpoint so loading is a straight remap.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CFG, SMOLVLA_WEIGHTS, SMOLVLM2_DIR, load_norm_stats
from vision import SiglipVisionTransformer, CrossModalProjector


# --------------------------------------------------------------------------- #
# Helpers (ported from lerobot SmolVLA)
# --------------------------------------------------------------------------- #
def apply_rope(x: torch.Tensor, positions: torch.Tensor, max_wavelength: float = 10000.0) -> torch.Tensor:
    """Apply RoPE. x: (B,L,H,D), positions: (B,L)."""
    d_half = x.shape[-1] // 2
    x = x.to(torch.float32)
    freq = (2.0 / x.shape[-1]) * torch.arange(d_half, dtype=torch.float32, device=x.device)
    timescale = max_wavelength ** freq
    radians = positions[..., None].to(torch.float32) / timescale[None, None, :]
    radians = radians[..., None, :]
    sin = torch.sin(radians)
    cos = torch.cos(radians)
    x1, x2 = x.split(d_half, dim=-1)
    res = torch.empty_like(x)
    res[..., :d_half] = x1 * cos - x2 * sin
    res[..., d_half:] = x2 * cos + x1 * sin
    return res.to(x.dtype if x.dtype != torch.float32 else torch.float32)


def make_att_2d_masks(pad_masks: torch.Tensor, att_masks: torch.Tensor) -> torch.Tensor:
    """big_vision-style block-causal mask. pad_masks: (B,L) bool, att_masks: (B,L) int."""
    cumsum = torch.cumsum(att_masks, dim=1)
    att_2d = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d = pad_masks[:, None, :] * pad_masks[:, :, None]
    return att_2d & pad_2d


def pad_vector(vector: torch.Tensor, new_dim: int) -> torch.Tensor:
    if vector.shape[-1] == new_dim:
        return vector
    shape = list(vector.shape)
    cur = shape[-1]
    shape[-1] = new_dim
    out = torch.zeros(*shape, dtype=vector.dtype, device=vector.device)
    out[..., :cur] = vector
    return out


def sinusoidal_pos_emb(time: torch.Tensor, dim: int, min_period: float, max_period: float, device) -> torch.Tensor:
    fraction = torch.linspace(0.0, 1.0, dim // 2, dtype=torch.float64, device=device)
    period = min_period * (max_period / min_period) ** fraction
    scaling = 1.0 / period * 2 * math.pi
    sin_input = scaling[None, :] * time[:, None].double()
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


# --------------------------------------------------------------------------- #
# Decoder layers
# --------------------------------------------------------------------------- #
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return (self.weight * x).to(x.dtype)


class LlamaAttention(nn.Module):
    def __init__(self, hidden: int, kv_input_dim: int, heads: int, kv_heads: int, head_dim: int, bias: bool = False):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(hidden, heads * head_dim, bias=bias)
        self.k_proj = nn.Linear(kv_input_dim, kv_heads * head_dim, bias=bias)
        self.v_proj = nn.Linear(kv_input_dim, kv_heads * head_dim, bias=bias)
        self.o_proj = nn.Linear(heads * head_dim, hidden, bias=bias)

    def forward(self, x: torch.Tensor, kv: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x: (B,L,H) for query. kv: optional (B,Lk,kv_input_dim) for cross-attn; None for self-attn."""
        B, L, _ = x.shape
        q = self.q_proj(x).view(B, L, self.heads, self.head_dim)
        k_in = x if kv is None else kv
        Lk = k_in.shape[1]
        k = self.k_proj(k_in).view(B, Lk, self.kv_heads, self.head_dim)
        v = self.v_proj(k_in).view(B, Lk, self.kv_heads, self.head_dim)
        return q, k, v


class LlamaMLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    """One Llama-style decoder layer. `kv_input_dim` enables cross-attention for expert odd layers."""

    def __init__(self, hidden: int, kv_input_dim: int, heads: int, kv_heads: int, head_dim: int, intermediate: int, eps: float):
        super().__init__()
        self.input_layernorm = RMSNorm(hidden, eps)
        self.self_attn = LlamaAttention(hidden, kv_input_dim, heads, kv_heads, head_dim, bias=False)
        self.post_attention_layernorm = RMSNorm(hidden, eps)
        self.mlp = LlamaMLP(hidden, intermediate)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor, position_ids: torch.Tensor,
                kv: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, L, _ = x.shape
        q, k, v = self.self_attn(self.input_layernorm(x), kv=kv)
        # RoPE
        q = apply_rope(q, position_ids)
        if kv is None:
            k = apply_rope(k, position_ids)
        # else: cross-attn, k already RoPE'd in VLM (cached) — don't re-apply
        # SDPA: expand kv heads to q heads via repeat
        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k = k.repeat_interleave(rep, dim=2)
            v = v.repeat_interleave(rep, dim=2)
        q = q.transpose(1, 2)  # (B,H,L,D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        # attn_mask: (B,L,Lk) bool → SDPA expects additive (B,H,L,Lk) or broadcastable
        mask = torch.where(attn_mask, 0.0, float("-inf")).to(q.dtype)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.unsqueeze(1))
        out = out.transpose(1, 2).reshape(B, L, -1)
        x = x + self.self_attn.o_proj(out)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


# --------------------------------------------------------------------------- #
# SmolVLA model
# --------------------------------------------------------------------------- #
class SmolVLA(nn.Module):
    def __init__(self, cfg: CFG.__class__ = CFG):
        super().__init__()
        self.cfg = cfg
        self.vision_model = SiglipVisionTransformer(cfg)
        self.connector = CrossModalProjector(cfg)

        # Text decoder (VLM)
        H, nh, kh, hd, inter = cfg.text_hidden, cfg.text_heads, cfg.text_kv_heads, cfg.text_head_dim, cfg.text_intermediate
        self.text_model = nn.Module()
        self.text_model.embed_tokens = nn.Embedding(cfg.vocab_size, H)
        self.text_model.layers = nn.ModuleList([
            DecoderLayer(H, H, nh, kh, hd, inter, cfg.rms_eps) for _ in range(cfg.text_layers)
        ])
        self.text_model.norm = RMSNorm(H, cfg.rms_eps)

        # Expert (even= self-attn on expert hidden; odd = cross-attn from VLM K/V space)
        eH, enh, ekh, ehd, einter = cfg.expert_hidden, cfg.text_heads, cfg.text_kv_heads, cfg.text_head_dim, cfg.expert_intermediate
        vlm_kv_dim = cfg.text_kv_heads * cfg.text_head_dim  # 320
        expert_layers = []
        for i in range(cfg.num_expert_layers):
            if cfg.self_attn_every_n_layers > 0 and i % cfg.self_attn_every_n_layers == 0:
                kv_in = eH  # self-attn
            else:
                kv_in = vlm_kv_dim  # cross-attn from VLM K/V
            expert_layers.append(DecoderLayer(eH, kv_in, enh, ekh, ehd, einter, cfg.rms_eps))
        self.lm_expert = nn.Module()
        self.lm_expert.layers = nn.ModuleList(expert_layers)
        self.lm_expert.norm = RMSNorm(eH, cfg.rms_eps)

        # Action / state heads
        self.state_proj = nn.Linear(cfg.max_state_dim, H)
        self.action_in_proj = nn.Linear(cfg.max_action_dim, eH)
        self.action_out_proj = nn.Linear(eH, cfg.max_action_dim)
        self.action_time_mlp_in = nn.Linear(2 * eH, eH)
        self.action_time_mlp_out = nn.Linear(eH, eH)

        # Tokenizer (loaded lazily)
        self._tokenizer = None
        # Normalization stats
        stats = load_norm_stats()
        self.register_buffer("state_mean", stats["observation.state.mean"], persistent=False)
        self.register_buffer("state_std", stats["observation.state.std"], persistent=False)
        self.register_buffer("action_mean", stats["action.mean"], persistent=False)
        self.register_buffer("action_std", stats["action.std"], persistent=False)

    # ----------------------------------------------------------------- #
    # Weight loading
    # ----------------------------------------------------------------- #
    def load_pretrained(self, path: str = SMOLVLA_WEIGHTS):
        from safetensors import safe_open
        raw = {}
        with safe_open(path, framework="pt") as f:
            for k in f.keys():
                raw[k] = f.get_tensor(k)
        # Remap checkpoint keys to this module's parameter names.
        # Checkpoint:  model.vlm_with_expert.vlm.model.{vision_model,connector,text_model}.*
        #              model.vlm_with_expert.lm_expert.*
        #              model.{state_proj,action_*}.*
        sd = {}
        for k, v in raw.items():
            if k.startswith("model.vlm_with_expert.vlm.model."):
                nk = k[len("model.vlm_with_expert.vlm.model."):]
            elif k.startswith("model.vlm_with_expert."):
                nk = k[len("model.vlm_with_expert."):]
            elif k.startswith("model."):
                nk = k[len("model."):]
            else:
                nk = k
            # Connector: checkpoint nests under modality_projection.*
            nk = nk.replace("connector.modality_projection.", "connector.")
            sd[nk] = v
        missing, unexpected = self.load_state_dict(sd, strict=False)
        # Tolerate lm_head (unused at inference) and embed_tokens of expert (removed)
        tolerable = lambda m: "lm_head" in m or "lm_expert.embed_tokens" in m
        missing = [m for m in missing if not tolerable(m)]
        unexpected = [u for u in unexpected if not tolerable(u)]
        if missing:
            raise RuntimeError(f"Missing keys when loading SmolVLA: {missing[:10]}")
        if unexpected:
            log_warning = getattr(__import__("logging"), "warning")
            log_warning("Unexpected keys (ignored): %s", unexpected[:10])
        return self

    # ----------------------------------------------------------------- #
    # Tokenizer
    # ----------------------------------------------------------------- #
    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(SMOLVLM2_DIR)
        return self._tokenizer

    def encode_language(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        enc = self.tokenizer(
            text, max_length=self.cfg.tokenizer_max_length, truncation=True,
            padding="max_length", padding_side="right", return_tensors="pt",
        )
        return enc["input_ids"], enc["attention_mask"].bool()

    # ----------------------------------------------------------------- #
    # Sub-embeddings
    # ----------------------------------------------------------------- #
    def embed_image(self, img: torch.Tensor) -> torch.Tensor:
        """img: (B,3,512,512) in [-1,1] → (B,64,960)."""
        h = self.vision_model(img)
        h = self.connector(h)
        return h * (h.shape[-1] ** 0.5)

    def embed_language(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.text_model.embed_tokens(tokens)
        return h * math.sqrt(h.shape[-1])

    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks, state):
        """Build prefix embeddings: [img_tokens..., lang_tokens..., state_token]."""
        embs, pad_masks, att_masks = [], [], []
        for img, mask in zip(images, img_masks):
            img_emb = self.embed_image(img)
            B, N, _ = img_emb.shape
            embs.append(img_emb)
            pad_masks.append(mask[:, None].expand(B, N))
            att_masks += [0] * N
        lang_emb = self.embed_language(lang_tokens)
        embs.append(lang_emb)
        pad_masks.append(lang_masks)
        att_masks += [0] * lang_emb.shape[1]
        state = pad_vector(state, self.cfg.max_state_dim)
        state_emb = self.state_proj(state)[:, None, :]
        embs.append(state_emb)
        pad_masks.append(torch.ones(state_emb.shape[:2], dtype=torch.bool, device=state_emb.device))
        att_masks += [1]
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.int32, device=embs.device)[None, :].expand(embs.shape[0], -1)
        return embs, pad_masks, att_masks

    def embed_suffix(self, noisy_actions, timestep):
        """Build suffix: action tokens fused with timestep embedding."""
        action_emb = self.action_in_proj(noisy_actions)  # (B, chunk, eH)
        B, C, _ = action_emb.shape
        time_emb = sinusoidal_pos_emb(timestep, self.cfg.expert_hidden, self.cfg.min_period, self.cfg.max_period, action_emb.device)
        time_emb = time_emb[:, None, :].expand(B, C, -1).to(action_emb.dtype)
        at = self.action_time_mlp_in(torch.cat([action_emb, time_emb], dim=-1))
        at = F.silu(at)
        at = self.action_time_mlp_out(at)
        pad_masks = torch.ones(B, C, dtype=torch.bool, device=at.device)
        att_masks = torch.ones(B, C, dtype=torch.int32, device=at.device)
        return at, pad_masks, att_masks

    # ----------------------------------------------------------------- #
    # Forward (prefix cache + per-step denoise)
    # ----------------------------------------------------------------- #
    def _vlm_forward_prefix(self, prefix_embs, prefix_pad_masks, prefix_att_masks):
        """Run VLM text decoder over prefix, fill KV cache for each layer.

        Returns past_key_values: dict[layer_idx] -> (K, V) each (B, prefix_len, kv_heads, head_dim).
        """
        B, L, _ = prefix_embs.shape
        att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)  # (B,L,L)
        position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1  # (B,L)
        x = prefix_embs
        past_kv = {}
        vlm_kv_dim = self.cfg.text_kv_heads * self.cfg.text_head_dim
        for i, layer in enumerate(self.text_model.layers):
            x_norm = layer.input_layernorm(x)
            q, k, v = layer.self_attn(x_norm, kv=None)
            q = apply_rope(q, position_ids)
            k = apply_rope(k, position_ids)
            if self.cfg.text_kv_heads != self.cfg.text_heads:
                rep = self.cfg.text_heads // self.cfg.text_kv_heads
                k_e = k.repeat_interleave(rep, dim=2)
                v_e = v.repeat_interleave(rep, dim=2)
            else:
                k_e, v_e = k, v
            q_e = q.transpose(1, 2)
            k_e = k_e.transpose(1, 2)
            v_e = v_e.transpose(1, 2)
            mask = torch.where(att_2d, 0.0, float("-inf")).to(q_e.dtype)
            out = F.scaled_dot_product_attention(q_e, k_e, v_e, attn_mask=mask.unsqueeze(1))
            out = out.transpose(1, 2).reshape(B, L, -1)
            x = x + layer.self_attn.o_proj(out)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
            past_kv[i] = (k, v)  # cache raw (kv_heads, head_dim), already RoPE'd
        return past_kv

    def _expert_denoise_step(self, suffix_embs, suffix_pad_masks, suffix_att_masks,
                             prefix_pad_masks, past_kv, timestep):
        """One flow-matching denoise step. Returns v_t: (B, chunk, max_action_dim)."""
        B = prefix_pad_masks.shape[0]
        Cp = prefix_pad_masks.shape[1]
        Cs = suffix_embs.shape[1]
        # suffix attends to all valid prefix + causal among suffix
        prefix_pad_2d = prefix_pad_masks[:, None, :].expand(B, Cs, Cp)
        suffix_att_2d = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)  # (B, Cs, Cp+Cs)
        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]  # (B,1)
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1  # (B, Cs)

        vlm_kv_dim = self.cfg.text_kv_heads * self.cfg.text_head_dim
        x = suffix_embs
        for i, layer in enumerate(self.lm_expert.layers):
            x_norm = layer.input_layernorm(x)
            is_self = (self.cfg.self_attn_every_n_layers > 0 and i % self.cfg.self_attn_every_n_layers == 0)
            if is_self:
                # Self-attn: expert Q/K/V from suffix, concat cached VLM K/V (same kv space)
                q, k, v = layer.self_attn(x_norm, kv=None)
                q = apply_rope(q, position_ids)
                k = apply_rope(k, position_ids)
                cached_k, cached_v = past_kv[i]  # (B, Cp, kv_heads, head_dim) VLM
                k = torch.cat([cached_k, k], dim=1)  # (B, Cp+Cs, kv_heads, head_dim)
                v = torch.cat([cached_v, v], dim=1)
                attn_mask = full_att_2d  # (B, Cs, Cp+Cs)
            else:
                # Cross-attn: expert Q from suffix, K/V from VLM cache (re-projected)
                cached_k, cached_v = past_kv[i]  # VLM K/V (B, Cp, kv_heads, head_dim)
                B2, Lk, kh, hd = cached_k.shape
                kv_in = cached_k.reshape(B2, Lk, kh * hd)  # (B, Cp, vlm_kv_dim)
                q, k, v = layer.self_attn(x_norm, kv=kv_in)
                q = apply_rope(q, position_ids)
                # k/v NOT re-RoPE'd (VLM K already had RoPE; cross re-projection is learned)
                attn_mask = full_att_2d[:, :, :Cp]  # suffix attends to prefix only (cross)
            rep = self.cfg.text_heads // self.cfg.text_kv_heads
            k_e = k.repeat_interleave(rep, dim=2)
            v_e = v.repeat_interleave(rep, dim=2)
            q_e = q.transpose(1, 2)
            k_e = k_e.transpose(1, 2)
            v_e = v_e.transpose(1, 2)
            mask = torch.where(attn_mask, 0.0, float("-inf")).to(q_e.dtype)
            out = F.scaled_dot_product_attention(q_e, k_e, v_e, attn_mask=mask.unsqueeze(1))
            out = out.transpose(1, 2).reshape(B, Cs, -1)
            x = x + layer.self_attn.o_proj(out)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        x = self.lm_expert.norm(x)
        suffix_out = x[:, -self.cfg.chunk_size:].to(torch.float32)
        return self.action_out_proj(suffix_out)

    # ----------------------------------------------------------------- #
    # Public API
    # ----------------------------------------------------------------- #
    @torch.no_grad()
    def sample_actions(self, images, img_masks, lang_tokens, lang_masks, state, noise=None) -> torch.Tensor:
        """Returns raw (unnormalized) actions: (B, chunk_size, action_dim)."""
        B = state.shape[0]
        device = state.device
        if noise is None:
            noise = torch.randn(B, self.cfg.chunk_size, self.cfg.max_action_dim, dtype=torch.float32, device=device)
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        past_kv = self._vlm_forward_prefix(prefix_embs, prefix_pad_masks, prefix_att_masks)
        num_steps = self.cfg.num_steps
        dt = -1.0 / num_steps
        x_t = noise
        for step in range(num_steps):
            t = 1.0 + step * dt
            t_tensor = torch.tensor(t, dtype=torch.float32, device=device).expand(B)
            suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(x_t, t_tensor)
            v_t = self._expert_denoise_step(
                suffix_embs, suffix_pad_masks, suffix_att_masks,
                prefix_pad_masks, past_kv, t_tensor,
            )
            x_t = x_t + dt * v_t
        return x_t

    # ----------------------------------------------------------------- #
    # High-level inference helper
    # ----------------------------------------------------------------- #
    @torch.no_grad()
    def predict_actions(self, pil_images, instruction: str, state: torch.Tensor,
                        device: str = "cuda") -> torch.Tensor:
        """Full pipeline: PIL images + text + state → unnormalized 7-DoF action chunk.

        Args:
            pil_images: list of PIL.Images (1-3 cameras; missing ones filled with -1 padded).
            instruction: natural-language task.
            state: (state_dim,) tensor in real units (rad), CPU.
        Returns:
            actions: (chunk_size, action_dim) unnormalized.
        """
        self.eval()
        # Tokenize
        lang_tokens, lang_masks = self.encode_language(instruction)
        lang_tokens = lang_tokens.to(device)
        lang_masks = lang_masks.to(device)
        # Normalize + pad state
        state = state.to(device).to(torch.float32)
        state_norm = (state - self.state_mean.to(device)) / self.state_std.to(device)
        state_norm = pad_vector(state_norm, self.cfg.max_state_dim)
        # Images: resize_with_pad to 512, normalize [-1,1]
        from vision import resize_with_pad
        images, img_masks = [], []
        for img in pil_images:
            import numpy as np
            arr = torch.from_numpy(np.array(img.convert("RGB"))).permute(2, 0, 1).float() / 255.0
            arr = arr.unsqueeze(0).to(device)
            arr = resize_with_pad(arr, self.cfg.resize, pad_value=0.0)
            arr = arr * 2.0 - 1.0
            images.append(arr)
            img_masks.append(torch.ones(1, dtype=torch.bool, device=device))
        # Add empty cameras up to 3
        while len(images) < 3:
            empty = torch.ones_like(images[0]) * -1
            images.append(empty)
            img_masks.append(torch.zeros(1, dtype=torch.bool, device=device))
        state_in = state_norm.unsqueeze(0)
        actions = self.sample_actions(images, img_masks, lang_tokens, lang_masks, state_in)
        actions = actions[0, :, :self.cfg.action_dim]
        # Unnormalize
        actions = actions * self.action_std.to(device) + self.action_mean.to(device)
        return actions
