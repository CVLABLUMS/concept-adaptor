"""Section 3.6. Set matching and spatial losses for one image–query pair."""

from __future__ import annotations

import itertools

import torch
import torch.nn.functional as F


def bce_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target = target.to(logits.device, dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probability = logits.sigmoid()
    intersection = (probability * target).sum()
    dice_loss = 1 - (2 * intersection + 1) / (
        probability.sum() + target.sum() + 1
    )
    return bce + dice_loss


def match_concepts(
    output: dict,
    concept_ids: torch.Tensor,
    target_masks: torch.Tensor,
    has_localization: torch.Tensor,
    *,
    concept_weight: float,
    mask_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact minimum-cost matching for the four unordered predictions."""

    logits = output["concept_logits"][0]
    masks = output["concept_mask_logits"][0]
    targets = concept_ids[0]
    count = logits.size(0)
    # Rows are predictions and columns are targets, including <no_concept>.
    concept_cost = -logits.log_softmax(dim=-1)[:, targets]
    mask_cost = logits.new_zeros(count, count)
    for j in range(count):
        if has_localization[0, j]:
            for i in range(count):
                mask_cost[i, j] = bce_dice_loss(masks[i], target_masks[0, j])

    # Search all K! assignments. Only the selected costs contribute gradients.
    with torch.no_grad():
        cost = concept_weight * concept_cost + mask_weight * mask_cost
        rows = torch.arange(count, device=logits.device)
        orders = torch.tensor(list(itertools.permutations(range(count))), device=logits.device)
        totals = cost[rows, orders].sum(dim=1)
        assignment = orders[totals.argmin()]

    concept_loss = concept_cost[rows, assignment].mean()
    localized = has_localization[0, assignment].bool()
    matched_masks = mask_cost[rows, assignment][localized]
    mask_loss = matched_masks.mean() if matched_masks.numel() else logits.sum() * 0.0
    return concept_loss, mask_loss


def fused_mask_loss(output, target_masks, has_localization):
    """Eq. 15. Supervise the union of all available concept masks."""
    present = has_localization.bool()
    if not present.any():
        return output["concept_logits"].sum() * 0.0
    target = target_masks[present].amax(dim=0, keepdim=True)
    return bce_dice_loss(output["fused_mask_logits"], target)


def diversity_loss(output):
    """Eq. 14. Penalize relevance-weighted cosine similarity between mask pairs."""
    masks = F.normalize(output["concept_mask_logits"].sigmoid().flatten(2), dim=-1)
    similarity = masks @ masks.transpose(1, 2)
    relevance = output["relevance"]
    pair_weight = relevance[:, :, None] * relevance[:, None, :]
    upper = torch.triu(torch.ones_like(similarity), diagonal=1)
    denominator = (pair_weight * upper).sum().clamp_min(1e-6)
    return (similarity * pair_weight * upper).sum() / denominator
