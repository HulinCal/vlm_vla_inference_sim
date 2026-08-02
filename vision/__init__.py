"""Vision package: SigLIP encoder + cross-modal projection."""
from .siglip_encoder import SiglipVisionTransformer, resize_with_pad
from .projection import CrossModalProjector

__all__ = ["SiglipVisionTransformer", "CrossModalProjector", "resize_with_pad"]
