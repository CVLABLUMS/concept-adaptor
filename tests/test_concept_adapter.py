"""Offline tests with a tiny randomly initialized Gemma 3 and one image–query pair."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from transformers import Gemma3Config, Gemma3ForConditionalGeneration

from common import ConceptAdapterConfig, generate_answer, load_model
from common.data import NO_CONCEPT, UNKNOWN_CONCEPT
from common.evaluation import evaluate_test_split
from common.medgemma import MedGemmaBridge
from common.model import MedGemmaWithConceptAdapter
from common.training import TrainingConfig, train_medgemma, training_objective


class ConceptAdapterTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        config = Gemma3Config(
            text_config=dict(
                vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                layer_types=["sliding_attention", "full_attention"],
            ),
            vision_config=dict(
                image_size=16, patch_size=4, hidden_size=12, intermediate_size=24,
                num_hidden_layers=1, num_attention_heads=2,
            ),
            mm_tokens_per_image=4,
            image_token_index=31,
        )
        tokenizer = Mock(return_value={"input_ids": [3, 4, 1]}, eos_token="<eos>", eos_token_id=1)
        tokenizer.decode.side_effect = lambda ids, **kwargs: str(ids)
        self.host = MedGemmaBridge(
            Gemma3ForConditionalGeneration(config), SimpleNamespace(tokenizer=tokenizer), "cpu"
        )
        self.host.prepare_inputs = Mock(return_value={
            "input_ids": torch.tensor([[2, 31, 31, 31, 31, 5]]),
            "attention_mask": torch.ones(1, 6, dtype=torch.long),
            "token_type_ids": torch.tensor([[0, 1, 1, 1, 1, 0]]),
            "pixel_values": torch.randn(1, 3, 16, 16),
        })
        self.config = ConceptAdapterConfig(
            concept_dim=16, decoder_heads=2, decoder_ffn=32, evidence_dim=8,
            evidence_bottleneck=8, soft_prefix_tokens=2, mask_size=(8, 8),
        )
        self.vocabulary = [NO_CONCEPT, UNKNOWN_CONCEPT, "lung", "left"]
        self.ids = {label: i for i, label in enumerate(self.vocabulary)}
        self.item = dict(
            image=None, question="Where?", answer="left", category="location", sample_id="1",
            target_concepts=["lung", "left", NO_CONCEPT, NO_CONCEPT],
            has_localization=torch.tensor([True, True, False, False]),
            target_masks=torch.randint(2, (4, 1, 8, 8)).float(),
        )
        loader = patch.object(MedGemmaBridge, "load", return_value=self.host)
        loader.start()
        self.addCleanup(loader.stop)
        self.model = MedGemmaWithConceptAdapter.from_pretrained(4, 0, self.config)

    def test_answer_conditioning(self):
        model = self.model.train()
        prompt, concepts = model(None, "Where?")
        ids = torch.tensor([[3, 4, 1]])
        logits = model.answer_logits(prompt, concepts, ids, teacher_forcing=True)
        for t in range(ids.size(1)):
            step = model.answer_logits(prompt, concepts, ids[:, :t])
            torch.testing.assert_close(step[:, 0], logits[:, t])
        logits.sum().backward()
        self.assertFalse(model.host.model.training)
        self.assertTrue(all(p.grad is None for p in model.host.parameters()))
        for param in (model.adapter.soft_prefix, model.adapter.raw_alpha, model.adapter.concept_embeddings):
            self.assertGreater(param.grad.norm().item(), 0)

    def test_generation_returns_the_evidence_used_at_each_step(self):
        model = self.model.eval()
        with patch.object(model, "answer_logits", side_effect=[
            torch.tensor([[[0., 0., 1.]]]), torch.tensor([[[0., 1., 0.]]])
        ]) as decode:
            answer, concepts = generate_answer(model, None, "Where?", return_concepts=True)
        self.assertEqual(answer, "[2]")
        self.host.prepare_inputs.assert_called_once()
        self.assertEqual(decode.call_count, 2)
        for step in decode.call_args_list:
            self.assertIs(step.args[1], concepts)

    def test_matching_and_missing_masks(self):
        def objective(item):
            return training_objective(self.model, item, self.ids, TrainingConfig())

        original = objective(self.item)
        order = [3, 1, 0, 2]
        permuted = dict(
            self.item,
            target_concepts=[self.item["target_concepts"][i] for i in order],
            target_masks=self.item["target_masks"][order],
            has_localization=self.item["has_localization"][order],
        )
        torch.testing.assert_close(original, objective(permuted))
        semantic = objective(dict(self.item, has_localization=torch.zeros(4, dtype=torch.bool)))
        for term in ("mask", "fused_mask"):
            self.assertEqual(semantic[term].item(), 0)

    def test_train_reload_generate_and_evaluate(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.pt"
            with (
                patch("common.training.build_training_vocabulary", return_value=(self.vocabulary, {})),
                patch("common.training.iter_questions", return_value=[self.item]),
            ):
                history = train_medgemma(
                    "unused", path, training=TrainingConfig(epochs=1), adapter_config=self.config
                )
            model, vocabulary = load_model(path)
            self.assertEqual(vocabulary, self.vocabulary)
            self.assertFalse(model.training)
            restored = training_objective(model, self.item, self.ids, TrainingConfig())
            self.assertAlmostEqual(restored["loss"].item(), history[0]["validation"]["loss"])

            self.host.prepare_inputs.reset_mock()
            with patch.object(model, "answer_logits", side_effect=[
                torch.tensor([[[0., 0., 1.]]]), torch.tensor([[[0., 1., 0.]]])
            ]):
                self.assertEqual(generate_answer(model, None, "Where?"), "[2]")
            self.host.prepare_inputs.assert_called_once()
            with patch("common.evaluation.iter_questions", return_value=[self.item]):
                summary, _ = evaluate_test_split(path)
            self.assertEqual(summary["test_examples"].item(), 1)
