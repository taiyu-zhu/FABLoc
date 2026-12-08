"""Frozen Qwen3 step encoder."""

import torch
from transformers import AutoModel, AutoTokenizer
from transformers.utils import is_flash_attn_2_available


DEFAULT_MODEL = "Qwen/Qwen3-Embedding-0.6B"
CONTENT_DIM = 128
MAX_LENGTH = 8192


class Qwen3Embedding:
    def __init__(self, device, revision=None):
        self.device = torch.device(device)
        cuda = self.device.type == "cuda"
        model_kwargs = {"torch_dtype": torch.float16 if cuda else torch.float32}
        if cuda and is_flash_attn_2_available():
            model_kwargs["attn_implementation"] = "flash_attention_2"
        self.model = AutoModel.from_pretrained(DEFAULT_MODEL, revision=revision, **model_kwargs)
        self.model.to(self.device).eval()
        self.model.requires_grad_(False)
        self.revision = getattr(self.model.config, "_commit_hash", None)
        self.tokenizer = AutoTokenizer.from_pretrained(
            DEFAULT_MODEL, padding_side="left", revision=self.revision or revision
        )

    @torch.inference_mode()
    def encode(self, text):
        inputs = self.tokenizer(
            [text],
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        ).to(self.device)
        hidden = self.model(**inputs).last_hidden_state
        return hidden[0, -1, :CONTENT_DIM].to(device="cpu", dtype=torch.float32)
