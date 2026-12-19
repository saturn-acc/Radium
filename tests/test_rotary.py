import runpy
import math
import tempfile
import unittest
from pathlib import Path

import torch

from layers.rotary import apply_rotary
from model_config import ModelConfig, resolve_rope
from model_export import write_model
from radium import compile_model, layer_constructors


class RotaryTests(unittest.TestCase):
    def test_attention_projection_bias_from_checkpoint(self):
        for model_type, bias, qkv_bias in (("qwen2", False, True),
                                           ("llama", False, False),
                                           ("llama", True, True)):
            with self.subTest(model_type=model_type, bias=bias):
                metadata = dict(model_type=model_type, vocab_size=32, hidden_size=16,
                                num_attention_heads=4, num_key_value_heads=2,
                                rope_theta=10000, attention_bias=bias)
                config = ModelConfig.from_mapping(
                    {"layers": ["embedding", "attention", "lm_head"]}, checkpoint_config=metadata)
                graph, _ = compile_model(config)
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "model.py"
                    write_model(path, config, "torch", layer_constructors(config, "torch"))
                    model = runpy.run_path(str(path))["Model"]()
                self.assertEqual(model[1].qkv.bias is not None, qkv_bias)
                self.assertEqual(model[1].output.bias is not None, bias)
                model.load_state_dict(graph.state_dict())
                ids = torch.tensor([[1, 2, 3]])
                torch.testing.assert_close(model(ids), graph(ids))

    def test_frequency_scaling_from_config(self):
        # The three frequencies exercise the high, blended and low bands.
        params = dict(rope_theta=1000, rope_type="llama3", factor=4,
                      low_freq_factor=1, high_freq_factor=3,
                      original_max_position_embeddings=100)
        frequencies = resolve_rope(params, 6)["rotary_frequencies"]
        blend = (100 / (2 * math.pi / 0.1) - 1) / 2
        expected = (1.0, (1 - blend) * 0.025 + blend * 0.1, 0.0025)
        for actual, reference in zip(frequencies, expected):
            self.assertAlmostEqual(actual, reference)
        with self.assertRaisesRegex(ValueError, "Unsupported RoPE"):
            resolve_rope(dict(params, rope_type="unknown"), 6)

    def test_mixed_attention_layers_in_export_and_fx(self):
        metadata = dict(vocab_size=32, hidden_size=32, num_attention_heads=4,
                        num_key_value_heads=2, rope_theta=10000, rope_scaling={"type": "linear", "factor": 2})
        layers = ["embedding", "attention", "attention",
                  {"type": "attention", "rope_parameters": None}, "lm_head"]
        config = ModelConfig.from_mapping({"layers": layers}, checkpoint_config=metadata)
        graph, _ = compile_model(config)
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "model.py"
            write_model(file, config, "torch", layer_constructors(config, "torch"))
            engine = runpy.run_path(str(file))["Model"]()
        engine.load_state_dict(graph.state_dict())
        self.assertEqual(engine[1].rotary_frequencies, (0.5, 0.05, 0.005, 0.0005))
        self.assertEqual(engine[1].rotary_frequencies, engine[2].rotary_frequencies)
        self.assertFalse(engine[3].rotary_frequencies)
        for length in (5, 2, 7):
            tokens = torch.randint(32, (2, length))
            torch.testing.assert_close(engine(tokens), graph(tokens))

    def test_partial_rotation_layouts(self):
        torch.manual_seed(42)
        query = torch.randn(2, 5, 4, 8)
        key = torch.randn(2, 5, 2, 8)
        frequencies = (1.0, 0.125)
        phases = torch.outer(torch.arange(5).float(), torch.tensor(frequencies))
        rotation = torch.polar(torch.ones_like(phases), phases)[None, :, None, :]
        for interleaved in (True, False):
            results = apply_rotary(query, key, frequencies, interleaved, "torch")
            for tensor, result in zip((query, key), results):
                if interleaved:
                    pairs = torch.complex(tensor[..., :4:2], tensor[..., 1:4:2])
                else:
                    pairs = torch.complex(tensor[..., :2], tensor[..., 2:4])
                expected = pairs * rotation
                if interleaved:
                    prefix = torch.view_as_real(expected).flatten(-2)
                else:
                    prefix = torch.cat((expected.real, expected.imag), -1)
                torch.testing.assert_close(result, torch.cat((prefix, tensor[..., 4:]), -1))
