import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from model_config import ModelConfig
from model_export import write_model
from radium import compile_model, layer_constructors


class MPSTests(unittest.TestCase):
    def setUp(self):
        self.config = ModelConfig.from_spec("tokenizer rmsnorm attention swiglu", recipe=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.py"
            write_model(path, self.config, "mps", layer_constructors(self.config, "mps"))
            self.engine = runpy.run_path(str(path))

    def test_export_rejects_missing_mps(self):
        self.assertEqual(self.engine["BACKEND"], "mps")
        self.assertNotIn("atomic_library", self.engine)
        with patch.object(torch.backends.mps, "is_available", return_value=False), \
             patch.object(sys, "argv", ["model.py", "--chat", "1"]), \
             patch("sys.stderr") as stderr, self.assertRaises(SystemExit) as error:
            self.engine["run_model"]()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("MPS requested", str(stderr.write.call_args_list))

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS required")
    @torch.inference_mode()
    def test_mps_logits(self):
        reference, _ = compile_model(self.config)
        graph, _ = compile_model(self.config, backend="mps")
        ids = torch.tensor([[1, 2, 3]])
        for model in (graph, self.engine["Model"]()):
            model.load_state_dict(reference.state_dict())
            logits = model.to("mps")(ids.to("mps"))
            self.assertEqual(logits.device.type, "mps")
            torch.testing.assert_close(logits.cpu(), reference(ids), atol=1e-4, rtol=1e-3)
