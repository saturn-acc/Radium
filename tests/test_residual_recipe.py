import runpy
import tempfile
import unittest
from pathlib import Path

import torch

from model_config import ModelConfig
from model_export import write_model
from radium import compile_model, layer_constructors


class ResidualRecipeTests(unittest.TestCase):
    def models(self, recipe):
        config = ModelConfig.from_spec("model vocab=16 width=8 heads=2\n" + recipe, recipe=True)
        graph, _ = compile_model(config)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.py"
            write_model(path, config, "torch", layer_constructors(config, "torch"))
            model = runpy.run_path(str(path))["Model"]()
        graph.load_state_dict(model.state_dict())
        return model, graph

    def test_repeated_pre_norm_stages(self):
        for ff in ("moe", "swiglu"):
            with self.subTest(ff=ff):
                model, graph = self.models(f"tokenizer\nsave input\nrmsnorm\nattention\nadd input\nsave input\nrmsnorm\n{ff}\nadd input")
                ids = torch.tensor([[1, 2, 3]])
                x = model[0](ids)
                y = x + model[2].residual_update(model[1](x))
                expected = model[5](y + model[4].residual_update(model[3](y)))
                for engine in (model, graph):
                    torch.testing.assert_close(engine(ids), expected)

    def test_nested_scopes_and_parallel_pair_outside(self):
        model, graph = self.models("save rmsnorm save attention mlp add add attention mlp")
        ids = torch.tensor([[1, 2]])
        x = model[0](ids)
        norm = model[1](x)
        branch = model[3].residual_update(model[2].residual_update(norm))
        y = x + (norm + branch)
        expected = model[6](y + (model[4].residual_update(y) + model[5].residual_update(y)))
        for engine in (model, graph):
            torch.testing.assert_close(engine(ids), expected)

    def test_unmatched_markers(self):
        for recipe in ("add", "save rmsnorm", "save rmsnorm add add", "add input", "save input rmsnorm"):
            with self.subTest(recipe=recipe), self.assertRaisesRegex(ValueError, "matching"):
                ModelConfig.from_spec(recipe, recipe=True)
