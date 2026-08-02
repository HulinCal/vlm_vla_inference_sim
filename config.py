"""Central configuration: model paths, architecture constants, normalization stats.

All architecture constants are derived from the SmolVLM2 config.json (located at
/usr/models/SmolVLM2-500M-Video-Instruct) and verified against the smolvla_libero
checkpoint tensors.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache

# --------------------------------------------------------------------------- #
# Model paths
# --------------------------------------------------------------------------- #
QWEN_GGUF = "/usr/models/Qwen2.5-VL-7B-Instruct-IQ4_XS.gguf"
QWEN_MMPROJ = "/usr/models/mmproj-F16.gguf"
SMOLVLA_DIR = "/usr/models/smolvla_libero"
SMOLVLA_WEIGHTS = os.path.join(SMOLVLA_DIR, "model.safetensors")
SMOLVLA_CONFIG = os.path.join(SMOLVLA_DIR, "config.json")
SMOLVLA_PREPROC = os.path.join(SMOLVLA_DIR, "policy_preprocessor.json")
SMOLVLA_NORM_STATS = os.path.join(SMOLVLA_DIR, "policy_preprocessor_step_5_normalizer_processor.safetensors")

# SmolVLM2 tokenizer + image preprocessing (local copy under /usr/models).
SMOLVLM2_DIR = "/usr/models/SmolVLM2-500M-Video-Instruct"


# --------------------------------------------------------------------------- #
# SmolVLA policy constants (from config.json)
# --------------------------------------------------------------------------- #
@dataclass
class SmolVLAConfig:
    chunk_size: int = 50
    num_steps: int = 10          # flow-matching denoising steps
    max_state_dim: int = 32
    max_action_dim: int = 32
    state_dim: int = 8           # real libero state dim (from normalizer stats)
    action_dim: int = 7          # real action dim
    tokenizer_max_length: int = 48
    resize: int = 512
    num_vlm_layers: int = 16
    num_expert_layers: int = 16
    self_attn_every_n_layers: int = 2
    min_period: float = 0.004
    max_period: float = 4.0
    # architecture (from SmolVLM2 config.json)
    vision_hidden: int = 768
    vision_layers: int = 12
    vision_heads: int = 12
    vision_head_dim: int = 64
    vision_patch: int = 16
    vision_intermediate: int = 3072
    text_hidden: int = 960
    text_layers: int = 16
    text_heads: int = 15
    text_kv_heads: int = 5
    text_head_dim: int = 64
    text_intermediate: int = 2560
    vocab_size: int = 49280
    rope_theta: float = 100000.0
    rms_eps: float = 1e-5
    expert_hidden: int = 720
    expert_intermediate: int = 2048
    connector_in: int = 12288   # 768 * 16
    connector_out: int = 960
    pixel_shuffle: int = 4


CFG = SmolVLAConfig()


@lru_cache(maxsize=1)
def load_smolvla_config() -> dict:
    with open(SMOLVLA_CONFIG) as f:
        return json.load(f)


@lru_cache(maxsize=1)
def load_norm_stats() -> dict:
    """Load mean/std for state (8) and action (7) from the normalizer safetensors."""
    from safetensors import safe_open
    stats = {}
    with safe_open(SMOLVLA_NORM_STATS, framework="pt") as f:
        for k in ["observation.state.mean", "observation.state.std", "action.mean", "action.std"]:
            stats[k] = f.get_tensor(k)
    return stats
