"""MedGemma-specific loading, feature extraction and multimodal prompt handling."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


MODEL_ID = "google/medgemma-1.5-4b-it"


@dataclass
class EncodedPrompt:
    """Frozen features for the adapter and original prompt embeddings for decoding."""

    prompt_hidden: torch.Tensor         # H, [batch, prompt tokens, d_h]
    vision_tokens: torch.Tensor         # V, [batch, visual tokens, d_v]
    prompt_mask: torch.Tensor           # m, valid prompt positions
    multimodal_embeddings: torch.Tensor
    token_type_ids: torch.Tensor | None = None


class MedGemmaBridge(nn.Module):
    """Section 3.2. Keep the entire host, including its output head, frozen."""

    def __init__(self, model, processor, device: str):
        super().__init__()
        self.model = model.requires_grad_(False)
        self.eval()
        self.processor = processor
        self.device = device

    def train(self, mode=True):
        # A call to train() on the combined model must leave MedGemma in eval mode.
        return super().train(False)

    @classmethod
    def load(cls, *, use_4bit: bool = True, device: str | None = None):
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        processor = AutoProcessor.from_pretrained(MODEL_ID)
        kwargs = {"dtype": dtype}
        if device == "cuda":
            kwargs["device_map"] = "auto"
            if use_4bit:
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_quant_type="nf4",
                )
        model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, **kwargs)
        return cls(model, processor, device)

    @property
    def tokenizer(self):
        return self.processor.tokenizer

    def prepare_inputs(self, image, question: str):
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": str(question).strip()},
            ],
        }]
        try:
            inputs = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
        except (TypeError, ValueError):
            # Some processors expect the image separately from the formatted text.
            messages[0]["content"][0] = {"type": "image"}
            prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(text=prompt, images=[image], return_tensors="pt")
        return inputs.to(self.device)

    @torch.no_grad()
    def encode_prompt(self, image, question: str) -> EncodedPrompt:
        """Eq. 1. Read V and H from a single unmodified Gemma 3 forward pass."""
        inputs = self.prepare_inputs(image, question)
        backbone = self.model.model
        features = {}

        def capture_vision(module, args, output):
            features["vision"] = output.last_hidden_state

        def capture_prompt(module, args, kwargs):
            # The host has already replaced image placeholders with projected patches.
            features["prompt"] = kwargs["inputs_embeds"]

        vision_hook = backbone.vision_tower.register_forward_hook(capture_vision)
        prompt_hook = backbone.language_model.register_forward_pre_hook(
            capture_prompt, with_kwargs=True
        )
        try:
            output = backbone(**inputs, return_dict=True, use_cache=False)
        finally:
            vision_hook.remove()
            prompt_hook.remove()

        return EncodedPrompt(
            prompt_hidden=output.last_hidden_state,
            vision_tokens=features["vision"],
            prompt_mask=inputs["attention_mask"].bool(),
            multimodal_embeddings=features["prompt"],
            token_type_ids=inputs.get("token_type_ids"),
        )

    def language_hidden(self, encoded: EncodedPrompt, answer_ids, soft_prefix):
        """Compute h_t^G from [G, image–query prompt, answer history]."""
        embed = self.model.get_input_embeddings()
        answer = embed(answer_ids.to(embed.weight.device))
        prompt = encoded.multimodal_embeddings.to(answer)
        prefix = soft_prefix.to(prompt)[None].expand(prompt.size(0), -1, -1)
        inputs = torch.cat([prefix, prompt, answer], dim=1)

        # Prefix and answer are valid text tokens. Preserve the image attention blocks.
        padding = (prefix.size(1), answer.size(1))
        attention = F.pad(encoded.prompt_mask.to(prompt.device, torch.long), padding, value=1)
        token_types = encoded.token_type_ids
        if token_types is not None:
            token_types = F.pad(token_types.to(prompt.device), padding, value=0)

        # Gradients must flow through the frozen decoder to the learned prefix G.
        output = self.model.model(
            inputs_embeds=inputs,
            attention_mask=attention,
            token_type_ids=token_types,
            use_cache=False,
            return_dict=True,
        )
        return output.last_hidden_state
