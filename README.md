<h1 align="center">Mitigating Visual Hallucinations in Frozen Medical Vision-Language Models with Query-Relevant Concepts</h1>

<h3 align="center">Hasan Farooq &nbsp;·&nbsp; Murtaza Taj &nbsp;·&nbsp; Arif Mahmood</h3>

<p align="center"><strong>WACV 2027 · Oral Presentation</strong></p>

<p align="center">
  <strong><a href="https://hasan-farooq.github.io/concept-adaptor/">Project Page</a></strong> &nbsp;·&nbsp;
  <a href="https://openaccess.thecvf.com/content/WACV2027/html/Farooq_Mitigating_Visual_Hallucinations_in_Frozen_Medical_Vision-Language_Models_with_Query-Relevant_WACV_2027_paper.html">Paper</a> &nbsp;·&nbsp;
  <a href="https://openaccess.thecvf.com/content/WACV2027/papers/Farooq_Mitigating_Visual_Hallucinations_in_Frozen_Medical_Vision-Language_Models_with_Query-Relevant_WACV_2027_paper.pdf">PDF</a> &nbsp;·&nbsp;
  <a href="https://openaccess.thecvf.com/content/WACV2027/supplemental/Farooq_Mitigating_Visual_Hallucinations_WACV_2027_supplemental.pdf">Supplement</a> &nbsp;·&nbsp;
  <a href="https://wacv.thecvf.com/virtual/2027/oral/4904">WACV Oral</a> &nbsp;·&nbsp;
  <a href="https://wacv.thecvf.com/virtual/2027/poster/2340">Poster</a> &nbsp;·&nbsp;
  <a href="https://youtu.be/ul2xIkCX8cM">Video</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/hasan-farooq/conceptmed-vqa">Dataset</a>
</p>

## Concept Adapter

Concept Adapter helps reduce visual hallucinations in frozen medical vision-language models. It predicts which concepts matter for a question, localizes them where possible, and uses the same concept representations to guide the answer.

This repository includes the MedGemma 1.5 4B IT implementation and a trained adapter. The demo is for research use only and has not been clinically validated.

**Reading along with the paper?** The [code walkthrough](common/README.md) maps Figure 2 and the equations in Section 3 to the Python functions that implement them.

## Try it on your own image

Get access to [MedGemma on Hugging Face](https://huggingface.co/google/medgemma-1.5-4b-it). From the project root, run the following in a Linux shell with Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
hf auth login
python predict.py /path/to/image.png "Which imaging modality was used?"
```

The first run downloads MedGemma. The demo uses the bundled adapter and needs no dataset. CUDA uses 4-bit weights by default. CPU inference uses full precision and requires more memory.

## ConceptMed-VQA

ConceptMed-VQA is a simple pipeline for turning localization datasets into visual question answering examples. Our released dataset illustrates one way to apply it.

1. Select concepts from the source annotations and retain their masks or bounding boxes where available.
2. Derive the answer from the annotations.
3. Use an LLM **only to phrase the question**, with no role in reasoning or answer generation.

## Explore, train, and evaluate

Run `jupyter lab` from the project root. The notebooks stream the public dataset using your Hugging Face login.

- [Explore](01_conceptmed_vqa_eda.ipynb) the questions, concept labels, masks, and dataset splits.
- [Train](02_train_adapter.ipynb) a new adapter and save the best checkpoint to `retrained_adapter.pt`.
- [Run a sanity check](03_evaluate_adapter.ipynb) on the bundled adapter or your own checkpoint by inspecting an answer, predicted concepts, and image regions.

Run offline tests with `python -m unittest discover -s tests -v`.

## Citation

If you use Concept Adapter or ConceptMed-VQA in your research, please cite our paper.

```bibtex
@inproceedings{Farooq_2027_WACV,
  author    = {Farooq, Hasan and Taj, Murtaza and Mahmood, Arif},
  title     = {Mitigating Visual Hallucinations in Frozen Medical Vision-Language Models with Query-Relevant Concepts},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027},
  pages     = {10170--10179}
}
```
