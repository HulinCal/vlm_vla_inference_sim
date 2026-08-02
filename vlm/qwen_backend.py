"""VLM branch: Qwen2.5-VL (GGUF, IQ4_XS) quantized inference via llama-cpp-python.

Handles image-grounded VQA. Hallucination is mitigated by (1) a grounding system prompt
that forces only-observable-content answers, (2) low sampling temperature + frequency /
presence penalties, and (3) an optional "abstain if uncertain" instruction.
"""
from __future__ import annotations

import base64
import io
import logging
from typing import Optional

from PIL import Image

from config import QWEN_GGUF, QWEN_MMPROJ

log = logging.getLogger("vlm")

SYSTEM_PROMPT = (
    "You are a precise robot vision assistant. Answer ONLY based on what is directly visible "
    "in the provided image. Do not speculate, do not invent objects or colors, and do not "
    "describe what is occluded. If something cannot be determined from the image, reply "
    "'I cannot determine this from the image.' Keep answers concise and factual."
)


def _pil_to_data_uri(img: Image.Image) -> str:
    if img.mode != "RGB":
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


class QwenVLBackend:
    """Lazy-loaded Qwen2.5-VL GGUF backend."""

    def __init__(
        self,
        n_gpu_layers: int = -1,
        n_ctx: int = 4096,
        n_threads: Optional[int] = None,
    ):
        self.n_gpu_layers = n_gpu_layers
        self.n_ctx = n_ctx
        self.n_threads = n_threads
        self._llm = None

    def _ensure_loaded(self):
        if self._llm is not None:
            return
        from llama_cpp import Llama
        from llama_cpp.llama_chat_format import Qwen25VLChatHandler

        log.info("Loading Qwen2.5-VL GGUF: %s (mmproj=%s)", QWEN_GGUF, QWEN_MMPROJ)
        # Qwen2.5-VL needs a dedicated multimodal chat handler (the string
        # chat_format="qwen2-vl" is not registered in llama-cpp-python 0.3.x).
        handler = Qwen25VLChatHandler(clip_model_path=QWEN_MMPROJ, verbose=False)
        kwargs = dict(
            model_path=QWEN_GGUF,
            chat_handler=handler,
            n_gpu_layers=self.n_gpu_layers,
            n_ctx=self.n_ctx,
            verbose=False,
        )
        if self.n_threads is not None:
            kwargs["n_threads"] = self.n_threads
        self._llm = Llama(**kwargs)
        log.info("Qwen2.5-VL loaded.")

    def chat(
        self,
        image: Image.Image,
        question: str,
        max_tokens: int = 384,
        temperature: float = 0.2,
    ) -> str:
        """Answer a question about `image` with hallucination-mitigated sampling."""
        self._ensure_loaded()
        data_uri = _pil_to_data_uri(image)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            },
        ]
        resp = self._llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=0.8,
            frequency_penalty=0.3,   # discourage repeating (hallucination) tokens
            presence_penalty=0.2,
            stop=None,
        )
        try:
            return resp["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError):
            return ""
