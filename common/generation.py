"""Section 3.5. Greedy answer generation with fixed image–query evidence."""

import torch

from .model import MedGemmaWithConceptAdapter


@torch.inference_mode()
def generate_answer(
    model: MedGemmaWithConceptAdapter,
    image,
    question: str,
    *,
    max_new_tokens: int = 96,
    return_concepts: bool = False,
) -> str | tuple[str, dict[str, torch.Tensor]]:
    """Generate one answer and optionally return the concepts used to condition it."""
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")

    tokenizer = model.host.tokenizer
    stop_ids = set()
    for source in (model.host.model.generation_config, tokenizer):
        ids = source.eos_token_id
        if ids is not None:
            stop_ids.update([ids] if isinstance(ids, int) else ids)

    prompt, concepts = model(image, question)
    history = torch.empty((1, 0), dtype=torch.long, device=model.host.device)
    for _ in range(max_new_tokens):
        logits = model.answer_logits(prompt, concepts, history)
        token = logits.argmax(dim=-1)
        if token.item() in stop_ids:
            break
        history = torch.cat([history, token.to(history.device)], dim=1)

    answer = tokenizer.decode(history[0].tolist(), skip_special_tokens=True).strip()
    return (answer, concepts) if return_concepts else answer
