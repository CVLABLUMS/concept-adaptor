# Reading the Concept Adapter alongside the paper

Start with [model.py](model.py). In Figure 2, the frozen MedGemma prompt feeds two paths. `forward` extracts visual tokens and prompt states for the Concept Adapter. `answer_logits` uses the original multimodal prompt, the learned prefix and the fused concept evidence to predict the answer.

| Paper | Where to look | What to follow |
| --- | --- | --- |
| §3.2, Eq. 1 | [medgemma.py](medgemma.py) · `encode_prompt` | Visual tokens V, multimodal prompt states H and valid positions m |
| §3.3, Eqs. 2–6 | [adapter.py](adapter.py) · `ConceptAdapter.forward` | Refine Q into Z, pool h, apply residual FiLM and form cⱼ = [zⱼ, h, vⱼ] |
| §3.4, Eqs. 7–8 | [adapter.py](adapter.py) · `ConceptMaskDecoder` and classifier | Predict identity, relevance and mask logits from each cⱼ |
| §3.5, Eqs. 9–10 | [adapter.py](adapter.py) · `relevance_weighted_mean` | Fuse evidence vectors and mask logits using the same relevance scores |
| §3.5, Eq. 11 | [model.py](model.py) · `answer_logits` | Add α e_f to each answer state before the frozen output head |
| §3.6, Eq. 12 | [data.py](data.py) · `select_query_concepts` and `build_targets` | Assemble the unordered set of identities, spatial availability flags and masks |
| §3.6, Eqs. 13–15 | [training.py](training.py) · `training_objective` and [losses.py](losses.py) | Match all K! assignments, then combine concept learning and integration learning |
| §3.7 | [adapter.py](adapter.py) · `ConceptAdapterConfig` | K = 4, d_c = 512, d_e = d_b = 256 and L_g = 8 |

## Follow the notebooks

1. [Explore ConceptMed-VQA](../01_conceptmed_vqa_eda.ipynb) to see how an image and question yield concept targets and a fused mask.
2. [Train the adapter](../02_train_adapter.ipynb) to load MedGemma, attach the adapter, check gradients and train with `fit_adapter`.
3. [Generate and inspect an answer](../03_evaluate_adapter.ipynb) to restore the best checkpoint and view the predicted concepts and mask.

## Generate an answer

Run this from the project root with a trained v2 checkpoint and a PIL image named `image`.

```python
from common.checkpoint import load_model
from common.generation import generate_answer

model, vocabulary = load_model("medgemma_concept_adapter.pt")
question = "Which imaging modality was used?"
answer, concepts = generate_answer(model, image, question, return_concepts=True)
print(answer)
```

[Generation](generation.py) calls the adapter once. Each step uses the same fused evidence and the growing answer history. During training, `teacher_forcing=True` scores all ground-truth tokens in one pass through the same conditioning code.

## Inspect the concepts

Use the concepts returned by the same generation call. For text alone, call `generate_answer(model, image, question)`.

```python
ids = concepts["concept_logits"][0].argmax(dim=-1).tolist()
labels = [vocabulary[i] for i in ids]
relevance = concepts["relevance"][0].tolist()
print(list(zip(labels, relevance)))
fused_mask = concepts["fused_mask_logits"][0, 0].sigmoid()
```

The four candidates have no fixed category assignments. A candidate can predict `<no_concept>`. The model normalizes relevance across all candidates for fusion.

