from __future__ import annotations

import io
import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator

import torch
import torch.nn.functional as F
from PIL import Image


DATASET_ID = "hasan-farooq/conceptmed-vqa"
NO_CONCEPT = "<no_concept>"
UNKNOWN_CONCEPT = "<unk_concept>"
PAPER_CATEGORIES = {
    "modality": "modality",
    "general": "general",
    "finding": "finding",
    "anatomy": "anatomy",
    "localization": "location",
    "finding_localization": "compound",
}


def normalize_text(value: object) -> str:
    return " ".join(str(value or "").strip().lower().split())


def load_private_split(
    split: str,
    dataset_id: str = DATASET_ID,
    *,
    streaming: bool = True,
):
    """Load a private split through the user's saved Hugging Face login.

    ``streaming=True`` is intentional: the experiment does not create a local
    dataset or feature cache. Set ``HF_TOKEN`` or run ``hf auth login`` once.
    """

    from datasets import load_dataset

    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Unknown split: {split}")
    try:
        return load_dataset(
            dataset_id,
            split=split,
            streaming=streaming,
            token=True,
            # Keep short streams from reading the next large Parquet row group
            # in the background while Python is shutting down.
            batch_size=16 if streaming else None,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not access private dataset {dataset_id!r}. Set HF_TOKEN "
            "or authenticate once with `hf auth login`."
        ) from exc


def _to_pil(value) -> Image.Image:
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return Image.open(io.BytesIO(value["bytes"])).convert("RGB")
        if value.get("path"):
            return Image.open(value["path"]).convert("RGB")
    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(value)).convert("RGB")
    raise TypeError(f"Unsupported image value: {type(value)!r}")


def _to_mask(value) -> Image.Image | None:
    if value is None:
        return None
    if isinstance(value, Image.Image):
        return value.convert("L")
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return Image.open(io.BytesIO(value["bytes"])).convert("L")
        if value.get("path"):
            return Image.open(value["path"]).convert("L")
    return None


def _expanded_annotations(row: dict) -> list[dict]:
    """Expose text and position labels as query-relevant concept targets."""

    expanded: list[dict] = []
    for raw in row.get("visual_concepts") or []:
        annotation = dict(raw)
        text = normalize_text(annotation.get("text"))
        if text and text != NO_CONCEPT:
            annotation["text"] = text
            expanded.append(annotation)
        position = normalize_text(annotation.get("position_text"))
        if position and position not in {text, NO_CONCEPT}:
            location = dict(annotation)
            location["source_text"] = text
            location["text"] = position
            location["role"] = "location"
            expanded.append(location)
    return expanded


def select_query_concepts(row: dict, question: dict, count: int = 4) -> list[dict]:
    """Group exact annotations by requested label, preserving query slot order."""
    labels = map(normalize_text, question.get("visual_concepts") or [])
    targets = [label for label in labels if label][:count]
    groups = {target: [] for target in targets}
    for annotation in _expanded_annotations(row):
        if annotation["text"] in groups:
            groups[annotation["text"]].append(annotation)

    for target, matches in groups.items():
        # A location paired with a named entity inherits only that entity's
        # regions. A standalone location covers all its exact matches.
        linked = [a for a in matches if a.get("source_text") in groups]
        if linked:
            groups[target] = linked

    remaining = Counter(targets)
    selected = []
    for target in targets:
        matches = groups[target]
        remaining[target] -= 1
        if not matches:
            selected.append({"text": target, "role": "semantic", "mask": None, "box_xyxy": []})
        elif remaining[target] or len(matches) == 1:
            # Explicitly repeated targets consume distinct annotations as before.
            selected.append(matches.pop(0))
        else:
            selected.append({
                "text": target, "role": matches[0].get("role"), "regions": matches
            })
    while len(selected) < count:
        selected.append(
            {"text": NO_CONCEPT, "role": "unused", "mask": None, "box_xyxy": []}
        )
    return selected


def _mask_tensor(mask: Image.Image, size: tuple[int, int]) -> torch.Tensor:
    import numpy as np

    array = torch.from_numpy(np.asarray(mask).copy()).float()
    if array.numel() and array.max() > 1:
        array = array / 255.0
    return F.interpolate(array[None, None], size=size, mode="nearest")[0]


def _box_tensor(
    box: Iterable[float],
    source_size: tuple[int, int],
    size: tuple[int, int],
) -> torch.Tensor:
    width, height = source_size
    values = torch.as_tensor(list(box), dtype=torch.float32).flatten()[:4].clone()
    if values.numel() != 4:
        return torch.zeros((1, *size), dtype=torch.float32)
    if values.max() <= 1.5:
        values[[0, 2]] *= width
        values[[1, 3]] *= height
    x1, y1, x2, y2 = values.round().long().tolist()
    mask = torch.zeros((height, width), dtype=torch.float32)
    mask[max(0, y1) : min(height, y2), max(0, x1) : min(width, x2)] = 1
    return F.interpolate(mask[None, None], size=size, mode="nearest")[0]


def build_targets(
    concepts: list[dict],
    image_size: tuple[int, int],
    mask_size: tuple[int, int] = (256, 256),
) -> dict:
    """Eq. 12. Keep semantic targets even when spatial supervision is unavailable."""
    masks, localized = [], []
    for concept in concepts:
        union = None
        for region in concept.get("regions", [concept]):
            if not region.get("has_localization", True):
                continue
            mask = _to_mask(region.get("mask"))
            box = region.get("box_xyxy") or []
            if mask is not None:
                pixels = _mask_tensor(mask, mask_size)
            elif len(box) >= 4:
                pixels = _box_tensor(box, image_size, mask_size)
            else:
                continue
            union = pixels if union is None else union.maximum(pixels)
        localized.append(union is not None)
        if union is None:
            union = torch.zeros((1, *mask_size), dtype=torch.float32)
        masks.append(union)
    return {
        "target_concepts": [normalize_text(item.get("text")) for item in concepts],
        "target_masks": torch.stack(masks),
        "has_localization": torch.tensor(localized, dtype=torch.bool),
    }


def iter_questions(
    split: str,
    *,
    dataset_id: str = DATASET_ID,
    concept_count: int = 4,
    mask_size: tuple[int, int] = (256, 256),
    shuffle: bool = False,
    seed: int = 17,
    shuffle_buffer: int = 2048,
) -> Iterator[dict]:
    """Yield the paper's six query categories without persistent caching."""

    dataset = load_private_split(split, dataset_id, streaming=True)
    if shuffle:
        dataset = dataset.shuffle(seed=seed, buffer_size=shuffle_buffer)
    row_index = 0
    for row in dataset:
        image = _to_pil(row["image"])
        for question in row.get("qa_pairs") or []:
            answer_type = normalize_text(question.get("answer_type"))
            if answer_type not in PAPER_CATEGORIES:
                continue
            concepts = select_query_concepts(row, question, concept_count)
            yield {
                "row_index": row_index,
                "sample_id": str(row["sample_id"]),
                "modality": normalize_text(row.get("modality")),
                "category": PAPER_CATEGORIES[answer_type],
                "question": str(question.get("question") or "").strip(),
                "answer": str(question.get("answer") or "").strip(),
                "image": image,
                **build_targets(concepts, image.size, mask_size),
            }
            row_index += 1


def build_training_vocabulary(
    qa_path: str | Path,
    *,
    dataset_id: str = DATASET_ID,
) -> tuple[list[str], dict[str, int]]:
    """Load the packaged vocabulary or build one from the original QA JSONL."""

    if Path(qa_path).suffix == ".json":
        saved = json.loads(Path(qa_path).read_text(encoding="utf-8"))
        if saved["dataset_id"] != dataset_id:
            raise ValueError("Vocabulary belongs to a different dataset")
        return saved["concept_vocabulary"], saved["concept_counts"]

    train_rows = load_private_split("train", dataset_id, streaming=True)
    train_ids = {
        str(row["sample_id"]).zfill(6)
        for row in train_rows.select_columns(["sample_id"])
    }
    counts: Counter[str] = Counter()
    with Path(qa_path).open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if str(row["sample_id"]).zfill(6) not in train_ids:
                continue
            if normalize_text(row.get("answer_type")) not in PAPER_CATEGORIES:
                continue
            for concept in row.get("target_concepts") or []:
                value = normalize_text(concept)
                if value and value != NO_CONCEPT:
                    counts[value] += 1
    vocabulary = [NO_CONCEPT, UNKNOWN_CONCEPT] + sorted(
        counts, key=lambda value: (-counts[value], value)
    )
    return vocabulary, dict(counts)


def summarize_split(split: str, *, dataset_id: str = DATASET_ID) -> dict:
    categories: Counter[str] = Counter()
    modalities: Counter[str] = Counter()
    images: set[str] = set()
    localized = 0
    questions = 0
    for item in iter_questions(split, dataset_id=dataset_id):
        questions += 1
        images.add(item["sample_id"])
        categories[item["category"]] += 1
        modalities[item["modality"]] += 1
        localized += int(item["has_localization"].any())
    return {
        "split": split,
        "images": len(images),
        "questions": questions,
        "localized_questions": localized,
        "categories": dict(categories),
        "modalities": dict(modalities),
    }
