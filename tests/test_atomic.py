import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from layers import atomic
from layers.sampling import sample_token
from model_config import ModelConfig
from model_export import write_model
from radium import compile_model, layer_constructors


def config_for(*blocks):
    return ModelConfig.from_mapping({
        "width": 32, "vocab": 64, "heads": 4,
        "rope_parameters": {"rope_theta": 10000, "partial_rotary_factor": 0.5},
        "layers": ["embedding", *blocks, "lm_head"],
    })


def export(config):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "model.py"
        write_model(path, config, "atomic", layer_constructors(config, "atomic"))
        return runpy.run_path(str(path))


class AtomicTests(unittest.TestCase):
    def setUp(self):
        self.config = config_for("rmsnorm", {"type": "attention", "kv_heads": 2},
                                 "swiglu", "layernorm", "moe", "geglu_tanh")

    def test_compile_and_export_without_gpu(self):
        baseline, _ = compile_model(self.config)
        with patch.object(torch.mps, "compile_shader", create=True) as compile_shader:
            graph, _ = compile_model(self.config, backend="atomic")
            module = export(self.config)
            model = module["Model"]()
            compile_shader.assert_not_called()
        targets = {node.target for node in graph.graph.nodes if node.op == "call_function"}
        self.assertTrue({atomic.atomic_norm, atomic.atomic_attention, atomic.atomic_gate,
                         atomic.atomic_route, atomic.atomic_moe_sum}.issubset(targets))
        for engine in (model, graph):
            engine.load_state_dict(baseline.state_dict())
        self.assertEqual(module["atomic_source"](), atomic.atomic_source())
        self.assertEqual(module["BACKEND"], "atomic")
        with patch.object(torch.backends.mps, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "Metal"):
                module["atomic_library"]()

    def test_exported_dispatch_without_metal(self):
        # Check the generated Python/Metal argument boundary independently of GPU availability.
        import re

        module = export(self.config)
        signatures = dict(re.findall(r"kernel void (\w+)\((.*?)\) \{", module["atomic_source"](), re.S))
        library = Mock(spec=list(signatures))
        engine = module["Model"]()
        scope = module["atomic_buffer"].__globals__
        with patch.dict(scope, atomic_library=lambda: library, atomic_buffer=torch.Tensor.contiguous):
            with torch.inference_mode():
                module["generate"](engine, [1, 2, 3])
        self.assertEqual({name for name, _, _ in library.method_calls}, set(signatures))
        for name, args, kwargs in library.method_calls:
            arguments = signatures[name].split(",")
            self.assertEqual(len(args), sum("[[" not in arg for arg in arguments), name)
            self.assertEqual(kwargs["threads"] % kwargs.get("group_size", 1), 0)

    def test_kernel_limits(self):
        for layer in ({"type": "attention", "head_dim": 260},
                      {"type": "moe", "experts": 513},
                      {"type": "moe", "experts": 40, "top_k": 33}):
            with self.subTest(layer=layer), self.assertRaisesRegex(ValueError, "Atomic"):
                list(layer_constructors(config_for(layer), "atomic"))

    def test_no_cpu_reinterpretation(self):
        with self.assertRaisesRegex(ValueError, "float32 MPS"):
            atomic.atomic_argmax(torch.randn(1, 16))

    @unittest.skipUnless(torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"),
                         "MPS shader support required")
    @torch.inference_mode()
    def test_metal_matches_torch(self):
        torch.manual_seed(27)
        reference, _ = compile_model(self.config)
        graph, _ = compile_model(self.config, backend="atomic")
        standalone = export(self.config)["Model"]()
        for model in (graph, standalone):
            model.load_state_dict(reference.state_dict())
            model.to("mps")
            for length in (1, 7, 33):
                ids = torch.randint(64, (2, length))
                expected = reference(ids)
                actual = model(ids.to("mps"))
                torch.testing.assert_close(actual.cpu(), expected, rtol=1e-3, atol=1e-4)
                greedy = sample_token(actual[:, -1], None, "atomic")
                torch.testing.assert_close(greedy.cpu(), actual[:, -1].cpu().argmax(-1))


if __name__ == "__main__":
    unittest.main()
