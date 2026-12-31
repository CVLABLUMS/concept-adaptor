"""Figure 2. Frozen MedGemma with a trainable Concept Adapter."""

from __future__ import annotations

import torch
from torch import nn

from .adapter import ConceptAdapter, ConceptAdapterConfig
from .medgemma import EncodedPrompt, MedGemmaBridge


class MedGemmaWithConceptAdapter(nn.Module):
    """Compute concepts once per image–query pair and reuse them at every answer step."""

    def __init__(self, host: MedGemmaBridge, adapter: ConceptAdapter):
        super().__init__()
        self.host = host
        self.adapter = adapter

    @classmethod
    def from_pretrained(
        cls,
        vocabulary_size: int,
        no_concept_id: int,
        config: ConceptAdapterConfig = ConceptAdapterConfig(),
        *,
        use_4bit: bool = True,
    ) -> MedGemmaWithConceptAdapter:
        host = MedGemmaBridge.load(use_4bit=use_4bit)
        adapter = ConceptAdapter(
            hidden_dim=host.model.config.text_config.hidden_size,
            vision_dim=host.model.config.vision_config.hidden_size,
            vocabulary_size=vocabulary_size,
            no_concept_id=no_concept_id,
            config=config,
        ).to(host.device)
        return cls(host, adapter)

    def forward(self, image, question: str) -> tuple[EncodedPrompt, dict[str, torch.Tensor]]:
        # Eq. 1. Extract visual tokens V and multimodal prompt states H.
        prompt = self.host.encode_prompt(image, question)

        # Eqs. 2–10. Predict concepts and masks, then fuse their evidence.
        concepts = self.adapter(
            vision_tokens=prompt.vision_tokens,
            prompt_hidden=prompt.prompt_hidden,
            prompt_mask=prompt.prompt_mask,
        )
        return prompt, concepts

    def answer_logits(self, prompt, concepts, answer_ids, *, teacher_forcing=False):
        """Eq. 11. Add the same α e_f to each answer state before the frozen head."""
        hidden = self.host.language_hidden(prompt, answer_ids, self.adapter.soft_prefix)
        if teacher_forcing:
            # The final prompt state predicts the first answer token.
            start = self.adapter.soft_prefix.size(0) + prompt.prompt_mask.size(1) - 1
            hidden = hidden[:, start:-1]
        else:
            hidden = hidden[:, -1:]

        alpha = concepts["alpha"].to(hidden)
        fused_evidence = concepts["fused_evidence"].to(hidden)
        conditioned = hidden + alpha * fused_evidence[:, None, :]
        head = self.host.model.get_output_embeddings()
        return head(conditioned.to(head.weight)).float()
