"""Standalone Concept Adapter. All trainable parameters live in this module."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ConceptAdapterConfig:
    """Section 3.7. K, d_c, d_e, d_b and L_g set the adapter dimensions."""

    concept_count: int = 4
    concept_dim: int = 512
    decoder_layers: int = 1
    decoder_heads: int = 8
    decoder_ffn: int = 1024
    evidence_dim: int = 256
    evidence_bottleneck: int = 256
    soft_prefix_tokens: int = 8
    mask_size: tuple[int, int] = (256, 256)
    min_alpha: float = 0.1
    max_alpha: float = 0.5


class ConceptAdapter(nn.Module):
    """Sections 3.3–3.5. Map frozen prompt and visual features to concepts and fused evidence."""

    def __init__(
        self,
        hidden_dim: int,
        vision_dim: int,
        vocabulary_size: int,
        no_concept_id: int,
        config: ConceptAdapterConfig = ConceptAdapterConfig(),
    ):
        super().__init__()
        if config.concept_dim % config.decoder_heads:
            raise ValueError("concept_dim must be divisible by decoder_heads")
        self.config = config
        self.no_concept_id = int(no_concept_id)

        # Global soft prefix G and scalar gate α for answer conditioning (Eq. 11).
        self.raw_alpha = nn.Parameter(torch.tensor(-2.2))
        self.soft_prefix = nn.Parameter(
            torch.randn(config.soft_prefix_tokens, hidden_dim) * 0.02
        )

        # Query-relevant concept construction (Eqs. 2–6).
        self.concept_embeddings = nn.Parameter(
            torch.randn(config.concept_count, config.concept_dim) * 0.02
        )
        self.prompt_projection = nn.Linear(hidden_dim, config.concept_dim)
        self.vision_projection = nn.Linear(vision_dim, config.concept_dim)
        self.memory_norm = nn.LayerNorm(config.concept_dim)
        layer = nn.TransformerDecoderLayer(
            d_model=config.concept_dim,
            nhead=config.decoder_heads,
            dim_feedforward=config.decoder_ffn,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=config.decoder_layers)
        self.spatial_decoder = SpatialEvidenceDecoder(
            config.concept_dim, vision_dim, config.evidence_dim
        )

        # Classification and localization share the same c_j (Eqs. 7–8).
        joint_dim = 2 * config.concept_dim + config.evidence_dim
        self.mask_decoder = ConceptMaskDecoder(joint_dim, config.evidence_dim)
        self.concept_projection = nn.Sequential(
            nn.LayerNorm(joint_dim),
            nn.Linear(joint_dim, config.concept_dim),
            nn.GELU(),
            nn.LayerNorm(config.concept_dim),
        )
        self.concept_classifier = nn.Linear(config.concept_dim, vocabulary_size)

        # P_e projects each c_j into the language model space (Eq. 9).
        self.answer_projection = nn.Sequential(
            nn.LayerNorm(joint_dim),
            nn.Linear(joint_dim, config.evidence_bottleneck),
            nn.GELU(),
            nn.Linear(config.evidence_bottleneck, hidden_dim),
        )
        nn.init.normal_(self.answer_projection[-1].weight, mean=0.0, std=1e-4)
        nn.init.zeros_(self.answer_projection[-1].bias)

    @property
    def alpha(self) -> torch.Tensor:
        width = self.config.max_alpha - self.config.min_alpha
        return self.config.min_alpha + width * torch.sigmoid(self.raw_alpha)

    def forward(
        self,
        prompt_hidden: torch.Tensor,
        vision_tokens: torch.Tensor,
        prompt_mask: torch.Tensor,
        vision_grid_hw: tuple[int, int] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Use H, V and m to predict K concepts, masks and answer evidence."""
        # Eq. 2. Refine K learned concept embeddings Q against [P_v(V), P_h(H)].
        projected_vision = self.vision_projection(vision_tokens.float())
        projected_prompt = self.prompt_projection(prompt_hidden.float())
        memory = torch.cat([projected_vision, projected_prompt], dim=1)
        queries = self.concept_embeddings[None].expand(prompt_hidden.size(0), -1, -1)
        refined_concepts = self.decoder(queries, self.memory_norm(memory))

        # Eq. 3. Pool the same projected prompt over valid positions to obtain h.
        valid = prompt_mask.bool().unsqueeze(-1)
        query = (projected_prompt * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
        query = query[:, None].expand_as(refined_concepts)

        # Eqs. 4–6. Residual FiLM produces F_j and v_j. Form c_j = [z_j, h, v_j].
        evidence_maps, visual_evidence = self.spatial_decoder(
            vision_tokens, refined_concepts, vision_grid_hw
        )
        concepts = torch.cat([refined_concepts, query, visual_evidence.float()], dim=-1)

        # Eqs. 7–8. Predict identity, relevance and mask logits from each c_j.
        concept_logits = self.concept_classifier(self.concept_projection(concepts))
        probabilities = concept_logits.softmax(dim=-1)
        relevance = 1.0 - probabilities[..., self.no_concept_id]
        mask_logits = self.mask_decoder(concepts, self.config.mask_size)

        # Eqs. 9–10. Fuse evidence and mask logits before any mask sigmoid.
        answer_evidence = self.answer_projection(concepts)
        return {
            "concept_representations": concepts,
            "concept_logits": concept_logits,
            "concept_probabilities": probabilities,
            "relevance": relevance,
            "concept_mask_logits": mask_logits,
            "concept_evidence_maps": evidence_maps,
            "fused_evidence": relevance_weighted_mean(answer_evidence, relevance),
            "fused_mask_logits": relevance_weighted_mean(mask_logits, relevance),
            "alpha": self.alpha,
        }


def relevance_weighted_mean(values: torch.Tensor, relevance: torch.Tensor) -> torch.Tensor:
    """Eq. 10. Reduce the K candidates in a [batch, K, ...] tensor."""
    weights = relevance
    while weights.ndim < values.ndim:
        weights = weights.unsqueeze(-1)
    return (weights * values).sum(dim=1) / weights.sum(dim=1).clamp_min(1e-6)


class SpatialEvidenceDecoder(nn.Module):
    """Eqs. 4–5. Modulate the shared map S with candidate-specific γ and β."""

    def __init__(self, concept_dim: int, vision_dim: int, evidence_dim: int):
        super().__init__()
        self.spatial_projection = nn.Conv2d(vision_dim, evidence_dim, 1)
        self.scale = nn.Linear(concept_dim, evidence_dim)
        self.shift = nn.Linear(concept_dim, evidence_dim)

    def forward(self, vision_tokens, concepts, grid_hw=None):
        spatial = self.spatial_projection(tokens_to_map(vision_tokens.float(), grid_hw))
        gamma = self.scale(concepts)[..., None, None]
        beta = self.shift(concepts)[..., None, None]
        maps = spatial[:, None] * (1 + gamma) + beta
        return maps, maps.mean(dim=(-1, -2))


class ConceptMaskDecoder(nn.Module):
    """Eq. 8. Decode each joint vector c_j independently with shared weights."""

    def __init__(self, joint_dim: int, width: int):
        super().__init__()
        mid, low = max(1, width // 2), max(1, width // 4)
        self.projection = nn.Sequential(
            nn.Conv2d(joint_dim, width, 1),
            nn.GELU(),
            # Lift the 1x1 representation to a learned 4x4 spatial grid.
            nn.ConvTranspose2d(width, mid, kernel_size=4),
            nn.GELU(),
            nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
            nn.Conv2d(mid, low, 3, padding=1),
            nn.GELU(),
            nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
            nn.Conv2d(low, low, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(low, 1, 1),
        )

    def forward(self, joint, output_size):
        batch, count, channels = joint.shape
        logits = self.projection(joint.reshape(batch * count, channels, 1, 1))
        logits = F.interpolate(
            logits, size=output_size, mode="bilinear", align_corners=False
        )
        return logits.reshape(batch, count, 1, *output_size)


def _factor_grid(token_count: int) -> tuple[int, int]:
    root = int(token_count**0.5)
    for height in range(root, 0, -1):
        if token_count % height == 0:
            return height, token_count // height
    raise ValueError(f"Cannot form a grid from {token_count} visual tokens")


def tokens_to_map(
    tokens: torch.Tensor,
    grid_hw: tuple[int, int] | None = None,
) -> torch.Tensor:
    batch, count, channels = tokens.shape
    if grid_hw is not None:
        height, width = map(int, grid_hw)
        tokens = tokens[:, -height * width :, :]
    else:
        prefix = 0
        for candidate in range(min(8, count - 1) + 1):
            height, width = _factor_grid(count - candidate)
            if max(height, width) / max(min(height, width), 1) <= 2:
                prefix = candidate
                break
        tokens = tokens[:, prefix:, :]
        height, width = _factor_grid(tokens.size(1))
    return tokens.transpose(1, 2).reshape(batch, channels, height, width)
