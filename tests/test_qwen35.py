"""Hybrid decoder checks. All fixtures are local and use randomly initialized weights."""
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from checkpoint import load_checkpoint
from layers.delta import CausalConv1d, gated_delta_rule
from layers.rotary import apply_rotary
from model_cache import decoder_recipe
from model_config import ModelConfig, resolve_rope
from model_export import write_model
from radium import BACKENDS, compile_model, layer_constructors


def tiny_text():
    return dict(model_type="qwen3_5_text", hidden_size=32, vocab_size=83,
                num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=1,
                head_dim=16, intermediate_size=64, rms_norm_eps=1e-6,
                linear_key_head_dim=4, linear_value_head_dim=8, linear_conv_kernel_dim=4,
                linear_num_key_heads=2, linear_num_value_heads=4,
                rope_parameters=dict(rope_type="default", rope_theta=10000.,
                                     partial_rotary_factor=0.5, mrope_interleaved=True,
                                     mrope_section=[2, 1, 1]))


def resolve(data):
    recipe, mapping = decoder_recipe(data)
    return ModelConfig.from_spec(recipe, recipe=True, checkpoint_config=data), mapping


def export(config, backend):
    with tempfile.TemporaryDirectory() as directory:
        file = Path(directory) / "engine.py"
        write_model(file, config, backend, layer_constructors(config, backend))
        return runpy.run_path(str(file))["Model"]().eval()


class HybridTests(unittest.TestCase):
    def test_causal_convolution(self):
        x = torch.tensor([[[1., 4.], [2., 5.], [3., 6.]]])
        conv = CausalConv1d(2, kernel_size=2)
        with torch.no_grad():
            conv.conv.weight.copy_(torch.tensor([[[1., 2.]], [[-1., 1.]]]))
        torch.testing.assert_close(conv(x), torch.tensor([[[2., 4.], [5., 1.], [8., 1.]]]))
        cfg = ModelConfig.from_spec("causal_conv1d kernel_size=2 bias=true gated_deltanet", recipe=True)
        model, _ = compile_model(cfg)
        engine = export(cfg, "torch")
        engine.load_state_dict(model.state_dict())
        ids = torch.tensor([[1, 2, 3]])
        torch.testing.assert_close(engine(ids), model(ids))

    def test_delta_rule(self):
        # Unit scalar keys. Write 2, retain half, then correct halfway to 5.
        address = torch.ones(1, 3, 1, 1)
        value = torch.tensor([2., 5., -7.]).reshape_as(address)
        decay = torch.tensor([1., .5, 0.]).view(1, 3, 1)
        beta = torch.tensor([1., .5, 0.]).view(1, 3, 1)
        result = gated_delta_rule(address, address, value, decay, beta)
        torch.testing.assert_close(result.flatten(), torch.tensor([2., 3., 0.]))

    def test_multiaxis_partial_rope(self):
        positions = torch.arange(12).reshape(3, 2, 2)
        x = torch.randn(2, 2, 2, 12)
        for weave, axes in [(True, (0, 1, 2, 0)), (False, (0, 0, 1, 2))]:
            settings = resolve_rope(dict(rope_theta=10000, partial_rotary_factor=2/3,
                                         mrope_interleaved=weave, mrope_section=[2, 1, 1]), 12)
            self.assertEqual(settings["rotary_axes"], axes)
            freqs = settings["rotary_frequencies"]
            actual, _ = apply_rotary(x, x, freqs, False, "torch", axes, positions)
            phase = torch.stack([positions[a] * f for a, f in zip(axes, freqs)], -1)
            z = torch.complex(x[..., :4], x[..., 4:8]) * torch.exp(1j * phase.unsqueeze(2))
            torch.testing.assert_close(actual, torch.cat([z.real, z.imag, x[..., 8:]], -1))
        with self.assertRaisesRegex(ValueError, "position_ids"):
            apply_rotary(x, x, freqs, False, "torch", axes, positions[:2])

    def test_invalid_settings(self):
        for recipe in ("causal_conv1d kernel_size=0", "gated_deltanet key_heads=3 value_heads=4",
                       "gated_deltanet eps=0", "attention packed_gate=true",
                       "attention centered_qk_norm=true"):
            with self.subTest(recipe=recipe), self.assertRaises(ValueError):
                ModelConfig.from_spec(recipe, recipe=True)
        for change in (dict(layer_types=["full_attention"]), dict(full_attention_interval=0),
                       dict(linear_num_key_heads=3), dict(linear_conv_kernel_dim=None),
                       dict(quantization_config={"bits": 4}), dict(attn_output_gate=False),
                       dict(rope_parameters=dict(rope_theta=10000, mrope_section=[3, 0, 1]))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                resolve(dict(tiny_text(), **change))

    def test_9b_layout_without_allocating_weights(self):
        text = dict(tiny_text(), hidden_size=4096, vocab_size=248320, num_hidden_layers=32,
                    num_attention_heads=16, num_key_value_heads=4, head_dim=256,
                    intermediate_size=12288, linear_key_head_dim=128, linear_value_head_dim=128,
                    linear_num_key_heads=16, linear_num_value_heads=32,
                    layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 8,
                    rope_parameters=dict(rope_theta=10000000., partial_rotary_factor=0.25,
                                         mrope_interleaved=True, mrope_section=[11, 11, 10]))
        cfg, mapping = resolve(dict(model_type="qwen3_5", text_config=text))
        self.assertEqual(sum(kind == "gated_deltanet" for kind, _ in cfg.layers), 24)
        self.assertEqual(mapping["2.conv1d.conv.weight"], "model.language_model.layers.0.linear_attn.conv1d.weight")
        self.assertEqual(mapping["14.q_norm.weight"], "model.language_model.layers.3.self_attn.q_norm.weight")
        self.assertEqual(len(mapping), 379)
        for backend in BACKENDS:
            with self.subTest(backend=backend), torch.device("meta"):
                model = export(cfg, backend)
                self.assertEqual(model.state_dict().keys(), mapping.keys())
                self.assertEqual(model[2].conv1d.conv.weight.shape, (8192, 1, 4))
                self.assertEqual(model[14].qkv.weight.shape, (10240, 4096))
                self.assertEqual(sum(p.numel() for p in model.parameters()), 8_953_803_264)

    @torch.inference_mode()
    def test_fx_export_and_causality(self):
        text = tiny_text()
        text["layer_types"] = ["full_attention", "linear_attention"] * 2
        cfg, mapping = resolve(text)
        ids = torch.randint(83, (2, 9))
        pos = torch.randint(10, (3, 2, 9))
        ref, _ = compile_model(cfg)
        for backend in BACKENDS:
            graph, _ = compile_model(cfg, backend=backend)
            for model in (graph, export(cfg, backend)):
                self.assertEqual(model.state_dict().keys(), mapping.keys())
                model.load_state_dict(ref.state_dict())
                if backend in ("torch", "mps"):
                    torch.testing.assert_close(model(ids, pos), ref(ids, pos))
                    torch.testing.assert_close(model(ids)[:, :4], ref(ids[:, :4]))
                    torch.testing.assert_close(model(ids), model(ids, torch.arange(9).expand(3, 2, -1)))

    @unittest.skipUnless(torch.backends.mps.is_available(), "Metal required")
    @torch.inference_mode()
    def test_metal(self):
        cfg, _ = resolve(tiny_text())
        ids = torch.randint(83, (2, 7))
        ref, _ = compile_model(cfg)
        for backend in ("mps", "atomic"):
            model = export(cfg, backend)
            model.load_state_dict(ref.state_dict())
            actual = model.to("mps")(ids.to("mps"))
            torch.testing.assert_close(actual.cpu(), ref(ids), atol=3e-4, rtol=1e-3)

    @torch.inference_mode()
    def test_cached_shards_against_transformers(self):
        try:
            from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
        except ImportError:
            self.skipTest("Optional Transformers Qwen3.5 implementation unavailable")
        torch.manual_seed(18)
        text = Qwen3_5TextConfig(**tiny_text())
        ref = Qwen3_5ForCausalLM(text).eval()
        for name, param in ref.named_parameters():
            if "norm" in name:
                param.add_(torch.randn_like(param) * .2)
        # Match the nested names in the multimodal checkpoint without a vision encoder.
        data = dict(model_type="qwen3_5", text_config=text.to_dict())
        state = {k.replace("model.", "model.language_model.", 1): v for k, v in ref.state_dict().items()}
        state["model.visual.unused"] = torch.rand(1)
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp) / "models--example--Hybrid" / "snapshots" / "test"
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").write_text(json.dumps(data))
            index = {}
            for i in range(2):
                shard = f"part-{i}.safetensors"
                tensors = dict(list(state.items())[i::2])
                index.update(dict.fromkeys(tensors, shard))
                save_file(tensors, snapshot / shard)
            (snapshot / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
            subprocess.run([sys.executable, Path(__file__).resolve().parents[1] / "radium.py", "example/Hybrid"],
                           env=dict(os.environ, HF_HUB_CACHE=tmp), cwd=tmp, check=True, stdout=subprocess.PIPE)
            engine = runpy.run_path(str(Path(tmp) / "example--Hybrid-engine.py"))
            with torch.device("meta"):
                standalone = engine["Model"]().eval()
            engine["load_checkpoint"](standalone, snapshot, engine["DEFAULT_WEIGHT_MAP"])
            cfg, mapping = resolve(data)
            graph, _ = compile_model(cfg)
            load_checkpoint(graph, snapshot, mapping)
            for length in (1, 3, 9, 65):
                ids = torch.randint(83, (2, length))
                for pos in (None, torch.randint(50, (3, 2, length))):
                    expected = ref(ids, position_ids=pos, use_cache=False).logits
                    for model in (graph, standalone):
                        torch.testing.assert_close(model(ids, pos), expected, atol=1e-5, rtol=1e-4)
            prompt = [1, 3, 7]
            generated = list(prompt)
            for _ in range(4):
                scores = ref(torch.tensor([generated]), use_cache=False).logits
                generated.append(scores[0, -1].argmax().item())
            tokens = engine["generate"](standalone, prompt, 4)
            self.assertEqual(tokens, generated[len(prompt):])
            check = runpy.run_path(str(Path(__file__).with_name("check_models.py")))
            rows = [{"prompt_ids": prompt, "token_ids": tokens}]
            check["compare_reference"](snapshot, data, rows, native=False)
            self.assertTrue(rows[0]["matches_reference"])

            # The CPU native-weight path keeps the checkpoint's bfloat16 projections.
            # Retain the original float32 frequency table when casting the reference.
            ref.bfloat16()
            ref.model.rotary_emb = type(ref.model.rotary_emb)(config=text, device="cpu")
            native_state = {key: tensor.bfloat16() for key, tensor in state.items()}
            native_file = snapshot / "native.safetensors"
            save_file(native_state, native_file)
            with torch.device("meta"):
                native = engine["Model"]().eval()
            engine["load_checkpoint"](native, native_file, mapping)
            ids = torch.randint(83, (2, 12))
            expected = ref(ids, use_cache=False).logits
            torch.testing.assert_close(native(ids), expected, atol=2e-3, rtol=1e-2)
