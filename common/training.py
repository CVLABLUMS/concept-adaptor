"""Train the Concept Adapter using the joint objective in Section 3.6."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .adapter import ConceptAdapterConfig
from .checkpoint import CHECKPOINT_FORMAT, save_checkpoint
from .data import NO_CONCEPT, UNKNOWN_CONCEPT, build_training_vocabulary, iter_questions
from .losses import diversity_loss, fused_mask_loss, match_concepts
from .model import MedGemmaWithConceptAdapter


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 3
    learning_rate: float = 1e-4
    gradient_accumulation: int = 4
    concept_weight: float = 0.5
    mask_weight: float = 1.0
    fused_mask_weight: float = 1.0
    diversity_weight: float = 0.3
    answer_weight: float = 1.0
    max_answer_tokens: int = 96
    use_4bit: bool = True
    seed: int = 17


def training_objective(model, item, concept_to_id, config):
    """Compute the five loss terms for one image, query and ground-truth answer."""
    prompt, concepts = model(item["image"], item["question"])
    device = concepts["concept_logits"].device

    # Eq. 12. Unordered target identities, spatial availability and masks.
    unknown = concept_to_id[UNKNOWN_CONCEPT]
    ids = [concept_to_id.get(label, unknown) for label in item["target_concepts"]]
    concept_ids = torch.tensor(ids, dtype=torch.long, device=device)[None]
    localized = item["has_localization"][None].to(device)
    target_masks = item["target_masks"][None].to(device)

    # Eq. 14. Concept learning.
    concept, mask = match_concepts(
        concepts, concept_ids, target_masks, localized,
        concept_weight=config.concept_weight,
        mask_weight=config.mask_weight,
    )
    diversity = diversity_loss(concepts)
    learn = (
        config.concept_weight * concept
        + config.mask_weight * mask
        + config.diversity_weight * diversity
    )

    # Eq. 15. Integration learning.
    fused_mask = fused_mask_loss(concepts, target_masks, localized)
    answer = answer_loss(model, prompt, concepts, item["answer"], config.max_answer_tokens)
    integrate = config.fused_mask_weight * fused_mask + config.answer_weight * answer

    return {
        "loss": learn + integrate,  # Eq. 13
        "concept": concept,
        "mask": mask,
        "fused_mask": fused_mask,
        "diversity": diversity,
        "answer": answer,
        "alpha": concepts["alpha"],
    }


def answer_loss(model, prompt, concepts, answer, max_tokens):
    """Next-token cross-entropy over just the ground-truth answer and EOS."""
    if max_tokens < 1:
        raise ValueError("max_answer_tokens must be positive")
    tokenizer = model.host.tokenizer
    text = str(answer).strip() + (tokenizer.eos_token or "")
    ids = tokenizer(text, add_special_tokens=False)["input_ids"][:max_tokens]
    if not ids:
        raise ValueError("The answer must contain at least one token")
    answer_ids = torch.tensor(ids, dtype=torch.long, device=model.host.device)[None]
    logits = model.answer_logits(prompt, concepts, answer_ids, teacher_forcing=True)
    return F.cross_entropy(logits[0], answer_ids[0].to(logits.device))


def train_medgemma(
    qa_path: str | Path,
    checkpoint_path: str | Path,
    *,
    training: TrainingConfig = TrainingConfig(),
    adapter_config: ConceptAdapterConfig = ConceptAdapterConfig(),
    max_train_examples: int | None = None,
    max_validation_examples: int | None = None,
):
    """Train only the adapter and keep the checkpoint with lowest validation loss."""
    if adapter_config.concept_count != 4:
        raise ValueError("The paper-aligned experiment requires four concept representations")
    torch.manual_seed(training.seed)
    vocabulary, counts = build_training_vocabulary(qa_path)
    model = MedGemmaWithConceptAdapter.from_pretrained(
        vocabulary_size=len(vocabulary),
        no_concept_id=vocabulary.index(NO_CONCEPT),
        config=adapter_config,
        use_4bit=training.use_4bit,
    )
    optimizer = torch.optim.AdamW(
        model.adapter.parameters(), lr=training.learning_rate, weight_decay=1e-4
    )
    return fit_adapter(
        model, optimizer, vocabulary, counts, checkpoint_path,
        training=training,
        max_train_examples=max_train_examples,
        max_validation_examples=max_validation_examples,
    )


def fit_adapter(
    model: MedGemmaWithConceptAdapter,
    optimizer: torch.optim.Optimizer,
    vocabulary: list[str],
    counts: dict[str, int],
    checkpoint_path: str | Path,
    *,
    training: TrainingConfig,
    max_train_examples: int | None = None,
    max_validation_examples: int | None = None,
):
    """Train the supplied model in place, saving the best validation checkpoint."""
    concept_to_id = {label: i for i, label in enumerate(vocabulary)}
    history, best = [], float("inf")
    for epoch in range(training.epochs):
        train = _run_phase(
            "train", model, concept_to_id, training, epoch, max_train_examples, optimizer
        )
        validation = _run_phase(
            "validation", model, concept_to_id, training, epoch, max_validation_examples
        )
        history.append({"epoch": epoch + 1, "train": train, "validation": validation})
        if not math.isfinite(validation["loss"]):
            raise FloatingPointError("Validation loss is not finite")
        if validation["loss"] < best:
            best = validation["loss"]
            save_checkpoint(checkpoint_path, model, training, vocabulary, counts, history)
    return history


def _run_phase(split, model, concept_to_id, config, epoch, limit, optimizer=None):
    is_training = optimizer is not None
    model.train(is_training)
    examples = iter_questions(
        split,
        concept_count=model.adapter.config.concept_count,
        mask_size=model.adapter.config.mask_size,
        shuffle=is_training,
        seed=config.seed + epoch,
    )
    progress = tqdm(islice(examples, limit), desc=f"{split} epoch {epoch + 1}")
    totals = Counter()
    count = 0
    if is_training:
        optimizer.zero_grad(set_to_none=True)

    with torch.set_grad_enabled(is_training):
        for count, item in enumerate(progress, 1):
            metrics = training_objective(model, item, concept_to_id, config)
            if is_training:
                (metrics["loss"] / config.gradient_accumulation).backward()
                if count % config.gradient_accumulation == 0:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
            for name, value in metrics.items():
                totals[name] += value.detach().item()
            progress.set_postfix(loss=f"{totals['loss'] / count:.4f}")

    if is_training and count % config.gradient_accumulation:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    if not count:
        raise RuntimeError(f"No examples were found in {split}")
    return {name: value / count for name, value in totals.items()}
