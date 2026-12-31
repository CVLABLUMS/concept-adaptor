"""Save the adapter alone and restore it on the frozen MedGemma host."""

from dataclasses import asdict, fields
from pathlib import Path

import torch

from .adapter import ConceptAdapterConfig
from .data import DATASET_ID, NO_CONCEPT
from .medgemma import MODEL_ID
from .model import MedGemmaWithConceptAdapter


CHECKPOINT_FORMAT = "paper_aligned_medgemma_concept_adapter_v2"


def save_checkpoint(path, model, training, vocabulary, counts, history):
    adapter = model.adapter
    checkpoint = {
        "format": CHECKPOINT_FORMAT,
        "dataset_id": DATASET_ID,
        "model_id": MODEL_ID,
        "answer_conditioning": "host_multimodal_prompt_plus_adapter",
        "adapter": adapter.state_dict(),
        "adapter_config": asdict(adapter.config),
        "training_config": asdict(training),
        "concept_vocabulary": vocabulary,
        "concept_counts": counts,
        "hidden_dim": adapter.prompt_projection.in_features,
        "vision_dim": adapter.vision_projection.in_features,
        "history": history,
        "completed_epochs": len(history),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def load_model(path: str | Path) -> tuple[MedGemmaWithConceptAdapter, list[str]]:
    """Restore a v2 model and its concept vocabulary for generation or evaluation."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != CHECKPOINT_FORMAT:
        raise ValueError("Expected a v2 MedGemma Concept Adapter checkpoint")

    vocabulary = checkpoint["concept_vocabulary"]
    allowed = {field.name for field in fields(ConceptAdapterConfig)}
    config = ConceptAdapterConfig(
        **{k: v for k, v in checkpoint["adapter_config"].items() if k in allowed}
    )
    model = MedGemmaWithConceptAdapter.from_pretrained(
        vocabulary_size=len(vocabulary),
        no_concept_id=vocabulary.index(NO_CONCEPT),
        config=config,
        use_4bit=checkpoint["training_config"].get("use_4bit", True),
    )
    model.adapter.load_state_dict(checkpoint["adapter"], strict=True)
    return model.eval(), vocabulary
