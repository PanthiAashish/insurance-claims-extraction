"""Compare selected-position loss and gradients against full causal loss."""

import copy
import importlib.util
import unittest
from types import SimpleNamespace

from completion_loss import completion_only_loss


@unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch is required for numerical loss checks')
class CompletionLossTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        torch.manual_seed(17)

        class TinyLanguageModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(13, 6)
                self.projection = torch.nn.Linear(6, 13)
                self.selected_count = None

            def forward(self, input_ids, attention_mask=None, logits_to_keep=0,
                        use_cache=False, return_dict=True):
                hidden = self.embedding(input_ids)
                positions = slice(None) if isinstance(logits_to_keep, int) else logits_to_keep
                hidden = hidden[:, positions, :]
                self.selected_count = hidden.shape[1]
                return SimpleNamespace(logits=self.projection(hidden))

        self.model = TinyLanguageModel()
        self.inputs = {
            'input_ids': torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 0, 0]]),
            'attention_mask': torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]]),
            'labels': torch.tensor([[-100, -100, -100, 4, 5, 6], [-100, -100, 9, 10, -100, -100]]),
        }

    def reference_loss(self, model, inputs):
        torch = self.torch
        logits = model(inputs['input_ids']).logits[:, :-1, :]
        return torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), inputs['labels'][:, 1:].reshape(-1), ignore_index=-100,
        )

    def test_loss_and_gradients_match_full_logits_with_prompt_and_padding_masks(self):
        reference_model = copy.deepcopy(self.model)
        reference = self.reference_loss(reference_model, self.inputs)
        selected, _ = completion_only_loss(self.model, self.inputs)
        self.torch.testing.assert_close(selected, reference)
        reference.backward()
        selected.backward()
        for actual, expected in zip(self.model.parameters(), reference_model.parameters()):
            self.torch.testing.assert_close(actual.grad, expected.grad)
        self.assertLess(self.model.selected_count, self.inputs['input_ids'].shape[1])

    def test_gradient_accumulation_matches_combined_token_weighted_batch(self):
        reference_model = copy.deepcopy(self.model)
        self.reference_loss(reference_model, self.inputs).backward()
        token_count = self.inputs['labels'][:, 1:].ne(-100).sum()
        for index in range(2):
            microbatch = {key: value[index:index + 1] for key, value in self.inputs.items()}
            loss, _ = completion_only_loss(self.model, microbatch, token_count)
            loss.backward()
        for actual, expected in zip(self.model.parameters(), reference_model.parameters()):
            self.torch.testing.assert_close(actual.grad, expected.grad)

    def test_empty_completion_is_rejected(self):
        self.inputs['labels'].fill_(-100)
        with self.assertRaisesRegex(ValueError, 'no supervised'):
            completion_only_loss(self.model, self.inputs)

    @unittest.skipUnless(importlib.util.find_spec('transformers'), 'Transformers is required for Qwen integration checks')
    def test_qwen_forward_loss_and_gradients_match_without_model_download(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=13, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
            attention_dropout=0.0,
        ))
        reference_model = copy.deepcopy(model)
        reference = reference_model(**self.inputs).loss
        selected, _ = completion_only_loss(model, self.inputs)
        self.torch.testing.assert_close(selected, reference)
        reference.backward()
        selected.backward()
        for actual, expected in zip(model.parameters(), reference_model.parameters()):
            self.torch.testing.assert_close(actual.grad, expected.grad)


if __name__ == '__main__':
    unittest.main()
