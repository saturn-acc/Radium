import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save
from tokenizers import Tokenizer, models

import model_cache
import radium


class CacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.store = self.root / "hub"
        self.start_patch(model_cache.constants, "HF_HUB_CACHE", str(self.store))
        self.addCleanup(os.chdir, Path.cwd())
        work = self.root / "outside"
        work.mkdir()
        os.chdir(work)
        self.config = dict(model_type="llama", num_hidden_layers=1, hidden_size=8,
                           num_attention_heads=2, num_key_value_heads=1, vocab_size=16,
                           intermediate_size=12, rope_theta=10000, tie_word_embeddings=True)
        self.files = {"tokenizer.json": Tokenizer(models.WordLevel({"hello": 0})).to_str().encode()}
        layer = "model.layers.0."
        self.state = {
            "model.embed_tokens.weight": torch.rand(16, 8),
            layer + "input_layernorm.weight": torch.ones(8),
            layer + "self_attn.q_proj.weight": torch.rand(8, 8),
            layer + "self_attn.k_proj.weight": torch.rand(4, 8),
            layer + "self_attn.v_proj.weight": torch.rand(4, 8),
            layer + "self_attn.o_proj.weight": torch.rand(8, 8),
            layer + "post_attention_layernorm.weight": torch.ones(8),
            layer + "mlp.up_proj.weight": torch.rand(12, 8),
            layer + "mlp.gate_proj.weight": torch.rand(12, 8),
            layer + "mlp.down_proj.weight": torch.rand(8, 12),
            "model.norm.weight": torch.ones(8),
        }
        self.files["model.safetensors"] = save(self.state)
        self.files["config.json"] = json.dumps(self.config).encode()
        self.output = io.StringIO()
        self.start_patch(radium, "PROJECT", self.root)
        self.start_patch(sys, "stdout", self.output)
        self.start_patch(sys, "stderr", io.StringIO())

    def start_patch(self, obj, name, *args, **kwargs):
        p = patch.object(obj, name, *args, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def cache(self, repo="owner/TestModel", revision="abc123", main=True):
        entry = self.store / ("models--" + repo.replace("/", "--"))
        folder = entry / "snapshots" / revision
        folder.mkdir(parents=True)
        if main:
            (entry / "refs").mkdir(exist_ok=True)
            (entry / "refs" / "main").write_text(revision)
        for filename, data in self.files.items():
            (folder / filename).write_bytes(data)
        return folder

    def cli(self, *args):
        with patch.object(sys, "argv", ["radium", *args]):
            return radium.main()

    def test_compile_cached_repo_by_full_id_or_name(self):
        folder = self.cache("owner/TestModel-Instruct")
        original = set(folder.iterdir())
        self.cache("owner/TestModel-Instruct", revision="older", main=False)
        self.cli("--list")
        self.assertIn("owner/TestModel-Instruct", self.output.getvalue())
        for name in ("owner/TestModel-Instruct", "TestModel-Instruct", "testmodel"):
            self.cli(name, "--backend", "torch")
            filename = f"{name.replace('/', '--')}-engine.py"
            self.assertEqual(self.output.getvalue().splitlines()[-1], f"python3 {filename}")
            engine = runpy.run_path(filename)
            self.assertEqual(Path(engine["DEFAULT_CHECKPOINT"]).resolve(), folder)
            model = engine["Model"]()
            engine["load_checkpoint"](model, folder, engine["DEFAULT_WEIGHT_MAP"])
            self.assertEqual(model(torch.tensor([[0]])).shape, (1, 1, 16))
            torch.testing.assert_close(model[-1].weight, self.state["model.embed_tokens.weight"])
        self.assertEqual(set(folder.iterdir()), original)
        self.assertFalse((self.root / "models").exists())

    def test_full_ids_keep_same_named_models_separate(self):
        for owner in ("first", "second"):
            self.cache(f"{owner}/TestModel")
            self.cli(f"{owner}/TestModel", "--backend", "atomic")
        for owner in ("first", "second"):
            engine = runpy.run_path(f"{owner}--TestModel-engine.py")
            checkpoint = model_cache.find_cached_model(f"{owner}/TestModel")
            self.assertEqual(Path(engine["DEFAULT_CHECKPOINT"]).resolve(), checkpoint)

    def test_exported_tokenizer_supports_both_runtime_apis(self):
        folder = self.cache()
        self.cli("owner/TestModel", "--backend", "torch")
        engine = runpy.run_path("owner--TestModel-engine.py")
        load = engine["load_tokenizer"]
        runtime = load(folder, None, 16)
        self.assertEqual(runtime.encode("hello").ids, [0])
        self.assertEqual(runtime.decode([0]), "hello")
        # Exercise both interfaces even if the host has only one version.
        for spec in (runtime, SimpleNamespace(compile=lambda: runtime)):
            with self.subTest(api=type(spec).__name__), patch("tokenizers.Tokenizer") as factory:
                factory.from_file.return_value = spec
                self.assertIs(load(folder, None, 16), runtime)
                with self.assertRaisesRegex(ValueError, "Tokenizer IDs exceed"):
                    load(folder, None, 0)

    def test_full_weights_id_names_recipe_export(self):
        self.cache()
        Path("architecture.txt").write_text("tokenizer rmsnorm")
        self.cli("architecture.txt", "--weights", "owner/TestModel")
        self.assertTrue(Path("owner--TestModel-engine.py").is_file())
        self.assertFalse(Path("model.py").exists())

    def test_direct_repo_with_shards_and_qwen_bias(self):
        del self.files["model.safetensors"]
        self.config.update(model_type="qwen2", tie_word_embeddings=False)
        self.files["config.json"] = json.dumps(self.config).encode()
        extra = {"lm_head.weight": torch.rand(16, 8)}
        for key, dim in zip("qkv", (8, 4, 4)):
            extra[f"model.layers.0.self_attn.{key}_proj.bias"] = torch.rand(dim)
        index = {}
        for part, tensors in enumerate((self.state, extra)):
            filename = f"part-{part}.safetensors"
            self.files[filename] = save(tensors)
            index.update(dict.fromkeys(tensors, filename))
        self.files["model.safetensors.index.json"] = json.dumps({"weight_map": index}).encode()
        folder = self.cache()
        self.cli("testmodel", "--backend", "torch")
        engine = runpy.run_path("testmodel-engine.py")
        model = engine["Model"]()
        engine["load_checkpoint"](model, folder, engine["DEFAULT_WEIGHT_MAP"])
        self.assertEqual(model[2].qkv.bias.shape, (16,))
        torch.testing.assert_close(model[-1].weight, extra["lm_head.weight"])

    def test_native_checkpoint_preserves_dtype_and_tied_weights(self):
        self.files["model.safetensors"] = save({k: v.bfloat16() for k, v in self.state.items()})
        folder = self.cache("owner/tiny")
        self.cli("tiny", "--native-weights")
        self.assertIn("tiny-engine.py --native-weights", self.output.getvalue())
        engine = runpy.run_path("tiny-engine.py")
        with torch.device("meta"):
            model = engine["Model"]()
        engine["load_checkpoint"](model, folder, engine["DEFAULT_WEIGHT_MAP"])
        self.assertEqual(model[0].weight.data_ptr(), model[-1].weight.data_ptr())
        self.assertEqual(model[0].weight.device.type, "cpu")
        self.assertTrue(all(p.dtype == torch.bfloat16 for p in model.parameters()))
        self.assertEqual(model(torch.tensor([[0]])).shape, (1, 1, 16))
        with self.assertRaises(SystemExit):
            self.cli("tiny", "--native-weights", "--backend", "atomic")

    def test_ambiguous_name_requires_owner(self):
        folder = self.cache()
        self.cache("other/TestModel")
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            model_cache.find_cached_model("TestModel")
        self.assertEqual(model_cache.find_cached_model("owner/TestModel"), folder)

    def test_missing_main_and_incomplete_snapshots(self):
        folder = self.cache(main=False)
        self.assertEqual(model_cache.find_cached_model("TestModel"), folder)
        (folder / "model.safetensors").unlink()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            model_cache.find_cached_model("TestModel")
        self.cache(revision="def456", main=False)
        with self.assertRaisesRegex(ValueError, "unique default revision"):
            model_cache.find_cached_model("TestModel")

    def test_gguf_snapshot_identifies_unsupported_weight_format(self):
        self.files = {"model-Q4_K_M.gguf": b""}
        self.cache()
        with self.assertRaisesRegex(ValueError, "GGUF"):
            model_cache.find_cached_model("TestModel")

    def test_invalid_shard_and_unsupported_architecture(self):
        del self.files["model.safetensors"]
        self.files["model.safetensors.index.json"] = b'{"weight_map":{"a":"../outside.safetensors"}}'
        self.cache()
        with self.assertRaisesRegex(ValueError, "Invalid shard"):
            model_cache.find_cached_model("TestModel")
        with self.assertRaisesRegex(ValueError, "decoder"):
            model_cache.decoder_recipe({"model_type": "unsupported"})
