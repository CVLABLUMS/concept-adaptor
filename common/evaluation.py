from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from tqdm.auto import tqdm

from .checkpoint import load_model
from .data import NO_CONCEPT, UNKNOWN_CONCEPT, iter_questions
from .model import MedGemmaWithConceptAdapter


def _predicted_concepts(output, vocabulary, threshold):
    identifiers = output["concept_logits"].argmax(dim=-1)[0].detach().cpu().tolist()
    relevance = output["relevance"][0].detach().cpu().tolist()
    predicted = []
    for identifier, score in zip(identifiers, relevance):
        text = vocabulary[int(identifier)]
        if (
            score >= threshold
            and text not in {NO_CONCEPT, UNKNOWN_CONCEPT}
            and text not in predicted
        ):
            predicted.append(text)
    return predicted


@torch.inference_mode()
def evaluate_test_split(
    checkpoint_path: str | Path,
    *,
    concept_threshold: float = 0.5,
    max_examples: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model, vocabulary = load_model(checkpoint_path)
    return evaluate_model(
        model, vocabulary, concept_threshold=concept_threshold, max_examples=max_examples
    )


@torch.inference_mode()
def evaluate_model(
    model: MedGemmaWithConceptAdapter,
    vocabulary: list[str],
    *,
    concept_threshold: float = 0.5,
    max_examples: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate an already loaded model on the ConceptMed-VQA test split."""
    config = model.adapter.config
    rows = []
    examples = iter_questions(
        "test", concept_count=config.concept_count, mask_size=config.mask_size
    )
    for index, item in enumerate(tqdm(examples, desc="MedGemma test")):
        if max_examples is not None and index >= max_examples:
            break
        _, output = model(item["image"], item["question"])
        predicted = _predicted_concepts(output, vocabulary, concept_threshold)
        target = [value for value in item["target_concepts"] if value != NO_CONCEPT]
        precision, recall, f1 = concept_set_metrics(predicted, target)
        localized = item["has_localization"].bool()
        dice = None
        if localized.any():
            target_mask = item["target_masks"][localized, 0].amax(dim=0)
            fused_mask = output["fused_mask_logits"][0, 0].sigmoid().cpu()
            dice = dice_score(fused_mask, target_mask)
        rows.append(
            {
                "sample_id": item["sample_id"],
                "category": item["category"],
                "concept_precision": precision,
                "concept_recall": recall,
                "concept_f1": f1,
                "dice": dice,
            }
        )
    details = pd.DataFrame(rows)
    if details.empty:
        raise RuntimeError("No test examples were evaluated")
    summary = pd.DataFrame(
        [
            {
                "test_examples": len(details),
                "localized_examples": int(details["dice"].notna().sum()),
                "concept_precision": details["concept_precision"].mean(),
                "concept_recall": details["concept_recall"].mean(),
                "concept_f1": details["concept_f1"].mean(),
                "dice": details["dice"].mean(),
            }
        ]
    )
    return summary, details


def concept_set_metrics(predicted, target) -> tuple[float, float, float]:
    predicted_set, target_set = set(predicted), set(target)
    true_positive = len(predicted_set & target_set)
    precision = true_positive / max(len(predicted_set), 1)
    recall = true_positive / max(len(target_set), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return precision, recall, f1


def dice_score(prediction: torch.Tensor, target: torch.Tensor) -> float:
    prediction = prediction >= 0.5
    target = target >= 0.5
    intersection = (prediction & target).sum().item()
    denominator = prediction.sum().item() + target.sum().item()
    return 2 * intersection / max(denominator, 1)
