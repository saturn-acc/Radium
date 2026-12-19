"""Small decoder checks. No pretrained weights or network calls are needed."""
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from checkpoint import load_checkpoint
from layers.attention import Attention, windowed_attention
from layers.normalization import VariantRMSNorm
from layers.sampling import LogitHead
from model_cache import decoder_recipe
from model_config import ModelConfig
from model_export import write_model
from radium import BACKENDS, compile_model, layer_constructors
from radium_ui import graph_rows


def tiny_config():
    return dict(model_type="muse_glimmer", text_config=dict(
        model_type="muse_glimmer_text", hidden_size=32, head_dim=8,
        num_attention_heads=4, num_key_value_heads=2, intermediate_size=64,
        num_hidden_layers=4, vocab_size=67, sliding_window=3, eos_token_id=2,
        bos_token_id=1, rope_parameters={"rope_type": "default", "rope_theta": 500000.},
    ))


def resolve(metadata):
    recipe, mapping = decoder_recipe(metadata)
    return ModelConfig.from_spec(recipe, recipe=True, checkpoint_config=metadata), mapping


def export(config, backend):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.py"
        write_model(path, config, backend, layer_constructors(config, backend))
        return runpy.run_path(str(path))


class DecoderOpTests(unittest.TestCase):
    def test_window_boundaries(self):
        torch.manual_seed(1)
        for length, window in ((1, 1), (5, 1), (5, 3), (5, 5), (7, 12), (271, 17)):
            with self.subTest(length=length, window=window):
                q, k, v = torch.randn(3, 2, 4, length, 8)
                # Independent dense reference, including both sides of a chunk boundary.
                mask = torch.ones(length, length, dtype=torch.bool).tril().triu(1 - window)
                expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                torch.testing.assert_close(windowed_attention(q, k, v, window), expected)

    def test_attention_order_and_gate(self):
        torch.manual_seed(2)
        block = Attention(12, 4, kv_heads=2, head_dim=4, qk_norm=True, qk_norm_eps=0.01,
                          query_scale=2.5, gated=True, sliding_window=2)
        x = torch.randn(2, 5, 12)
        q, k, v = block.qkv(x).split((16, 8, 8), -1)
        q, k, v = [t.reshape(2, 5, -1, 4).transpose(1, 2) for t in (q, k, v)]
        q, k = [F.rms_norm(t, (4,), eps=0.01) for t in (q, k)]
        k, v = [t.repeat_interleave(2, 1) for t in (k, v)]
        scores = (q * 2.5) @ k.transpose(-1, -2) / 2
        mask = torch.ones(5, 5, dtype=torch.bool).tril().triu(-1)
        expected = scores.masked_fill(~mask, -torch.inf).softmax(-1) @ v
        expected = expected.transpose(1, 2).reshape(2, 5, 16)
        expected = block.output(expected * block.gate(x).sigmoid())
        torch.testing.assert_close(block.residual_update(x), expected)

    def test_norms_and_softcap(self):
        x = torch.tensor([[2., 4., -3.], [0., 0., 0.]])
        unit = VariantRMSNorm(3, eps=1e-4)
        centered = VariantRMSNorm(3, centered=True, eps=1e-4)
        with torch.no_grad():
            centered.weight.copy_(torch.tensor([-1., 0., 1.]))
        normalized = F.rms_norm(x, (3,), eps=1e-4)
        self.assertFalse(unit.state_dict())
        torch.testing.assert_close(unit(x), normalized)
        torch.testing.assert_close(centered(x), normalized * torch.tensor([0., 1., 2.]))
        head = LogitHead(3, 4, output_multiplier=3., softcap=0.5)
        torch.testing.assert_close(head(x), 0.5 * torch.tanh(6. * F.linear(x, head.weight)))

    def test_recipe_settings_and_validation(self):
        recipe = "tokenizer gated_attention sliding_window=3 qk_norm=true query_scale=2.5 lm_head softcap=20"
        config = ModelConfig.from_spec(recipe, recipe=True)
        self.assertTrue(config.layers[1][1]["gated"])
        self.assertEqual(config.layers[1][1]["sliding_window"], 3)
        self.assertEqual(config.layers[-1][1]["softcap"], 20)
        for bad in ("attention sliding_window=0", "attention qk_norm=1", "lm_head softcap=-1",
                    "attention query_scale=NaN", "centered_rmsnorm eps=0", "lm_head output_multiplier=0",
                    "gated_attention sliding_window=true", "attention sliding_window=1 sliding_window=2"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ModelConfig.from_spec(bad, recipe=True)

    def test_real_dimensions_on_meta(self):
        data = tiny_config()
        data["text_config"].update(hidden_size=6656, intermediate_size=19968, vocab_size=202048,
                                   num_hidden_layers=52, num_attention_heads=32, head_dim=128,
                                   sliding_window=2048)
        config, mapping = resolve(data)
        layers = [s for kind, s in config.layers if kind == "attention"]
        self.assertEqual([s["sliding_window"] for s in layers], [2048, 2048, 2048, None] * 13)
        self.assertEqual(["rotary_frequencies" in s for s in layers], [True, True, True, False] * 13)
        diagram = graph_rows(config, decoder_recipe(data)[0])
        self.assertIn(("", "Repeat", "×13"), [row[0] for row in diagram])
        for backend in BACKENDS:
            with torch.device("meta"):
                model = export(config, backend)["Model"]()
            self.assertEqual(model.state_dict().keys(), mapping.keys())
            self.assertEqual(model[3].gate.weight.shape, (4096, 6656))
            self.assertEqual(model[3].qkv.weight.shape, (4608, 6656))

    def test_explicit_pattern_and_theta(self):
        data = tiny_config()
        text = data["text_config"]
        text.update(num_hidden_layers=2, layer_types=["full_attention", "sliding_attention"],
                    layer_rope_theta=[0, 10000.0])
        config, _ = resolve(data)
        self.assertNotIn("rotary_frequencies", config.layers[3][1])
        self.assertAlmostEqual(config.layers[9][1]["rotary_frequencies"][1], 0.1)
        text["layer_types"] = ["sliding_attention"]
        with self.assertRaisesRegex(ValueError, "layer_types"):
            resolve(data)

    def test_fx_and_independent_exports(self):
        config, mapping = resolve(tiny_config())
        reference, _ = compile_model(config)
        ids = torch.tensor([[1, 6, 2, 4, 8, 9]])
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                graph, _ = compile_model(config, backend=backend)
                standalone = export(config, backend)["Model"]()
                for model in (graph, standalone):
                    self.assertEqual(model.state_dict().keys(), mapping.keys())
                    model.load_state_dict(reference.state_dict())
                    if backend in ("torch", "mps"):
                        torch.testing.assert_close(model(ids), reference(ids))

    def test_exported_window_arguments(self):
        from unittest.mock import Mock
        config, _ = resolve(tiny_config())
        q, k, v = torch.randn(3, 1, 4, 6, 8)
        atomic = export(config, "atomic")
        library = Mock()
        with patch.dict(atomic["atomic_attention"].__globals__, atomic_library=lambda: library,
                        atomic_buffer=torch.Tensor.contiguous):
            atomic["atomic_attention"](q, k, v, 3)
            self.assertEqual(library.poly_attention.call_args.args[-1], 3)
            atomic["atomic_attention"](q, k, v)
            self.assertEqual(library.poly_attention.call_args.args[-1], 6)
        sgl = export(config, "sgl")
        with patch.dict(sgl["sgl_attention"].__globals__, load_kernel_family=lambda _: library):
            sgl["sgl_attention"](q, k, v, 3)
            self.assertEqual(library.flash_attn_with_kvcache.call_args.kwargs["window_size"], (2, 0))
            sgl["sgl_attention"](q, k, v)
            self.assertNotIn("window_size", library.flash_attn_with_kvcache.call_args.kwargs)

    @unittest.skipUnless(torch.backends.mps.is_available(), "Metal required")
    @torch.inference_mode()
    def test_metal_matches_torch(self):
        config, _ = resolve(tiny_config())
        reference, _ = compile_model(config)
        ids = torch.randint(67, (2, 9))
        for backend in ("mps", "atomic"):
            model = export(config, backend)["Model"]()
            model.load_state_dict(reference.state_dict())
            logits = model.to("mps")(ids.to("mps"))
            torch.testing.assert_close(logits.cpu(), reference(ids), atol=3e-4, rtol=1e-3)

    @torch.inference_mode()
    def test_transformers_reference(self):
        try:
            from transformers import (MuseGlimmerConfig, MuseGlimmerTextConfig,
                                      MuseGlimmerForConditionalGeneration, MuseGlimmerVisionConfig)
        except ImportError:
            self.skipTest("Optional Transformers Muse Glimmer implementation unavailable")
        torch.manual_seed(9)
        text = MuseGlimmerTextConfig(**tiny_config()["text_config"])
        vision = MuseGlimmerVisionConfig(num_hidden_layers=1, hidden_size=16, num_attention_heads=2,
                                         intermediate_size=32)
        cfg = MuseGlimmerConfig(text_config=text, vision_config=vision,
                                out_hidden_size=16, projector_hidden_size=32)
        reference = MuseGlimmerForConditionalGeneration(cfg).eval()
        # Exercise nonzero centered offsets, which start at zero in a fresh model.
        for name, param in reference.named_parameters():
            if "language_model" in name and "layernorm" in name:
                param.uniform_(-0.2, 0.2)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "tiny-muse"
            folder.mkdir()
            (folder / "config.json").write_text(json.dumps(cfg.to_dict()))
            save_file(reference.state_dict(), folder / "model.safetensors")
            subprocess.run([sys.executable, Path(__file__).resolve().parents[1] / "radium.py", folder],
                           cwd=tmp, check=True, stdout=subprocess.PIPE)
            engine = runpy.run_path(str(Path(tmp) / "tiny-muse-engine.py"))
            standalone = engine["Model"]().eval()
            config, mapping = resolve(cfg.to_dict())
            graph, _ = compile_model(config)
            load_checkpoint(graph, folder, mapping)
            engine["load_checkpoint"](standalone, folder, engine["DEFAULT_WEIGHT_MAP"])
            for length in (1, 3, 4, 9, 17):
                ids = torch.randint(67, (2, length))
                expected = reference(ids, use_cache=False).logits
                for model in (graph, standalone):
                    torch.testing.assert_close(model(ids), expected, rtol=1e-4, atol=1e-5)

            # Keep the frequency table at its original precision, as in a checkpoint load.
            reference.bfloat16()
            language = reference.model.language_model
            language.rotary_emb = type(language.rotary_emb)(config=text, device="cpu")
            save_file(reference.state_dict(), folder / "model.safetensors")
            with torch.device("meta"):
                native = engine["Model"]()
            engine["load_checkpoint"](native, folder, engine["DEFAULT_WEIGHT_MAP"])
            ids = torch.randint(67, (3, 25))
            expected = reference(ids, use_cache=False).logits
            actual = native(ids)
            torch.testing.assert_close(actual, expected, atol=5e-4, rtol=1e-2)
