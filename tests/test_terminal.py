import io
import os
import re
import unittest
from unittest.mock import patch

from model_config import ModelConfig
from radium_ui import CompilerTerminal, graph_rows, welcome


class Screen(io.StringIO):
    def isatty(self):
        return True


class TerminalTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"TERM": "xterm-256color", "COLORTERM": "truecolor"})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("NO_COLOR", None)
        self.source = "tokenizer embedding " + (
            "save input rmsnorm attention add input save input rmsnorm swiglu add input " * 16
        ) + "rmsnorm lm_head"
        self.config = ModelConfig.from_spec(self.source, recipe=True)

    def test_layout_and_residuals(self):
        for width in (28, 48, 73, 74, 80, 112):
            with self.subTest(width=width):
                stream = Screen()
                ui = CompilerTerminal(stream, width)
                ui.diagram(graph_rows(self.config, self.source))
                data = re.sub(r"\x1b\[[0-9;]*m", "", stream.getvalue())
                lines = data.splitlines()
                self.assertTrue(all(ui.cells(line) == width for line in lines))
                self.assertEqual("Inference graph" in lines[0], width >= 74)
                self.assertEqual(data.count("Repeat ×16"), 2)
                self.assertEqual(data.count("└─→⊕"), 2)
                self.assertIn("lm_head", data)

    def test_parallel_and_nested_paths(self):
        source = "save rmsnorm save attention mlp add add attention mlp"
        cfg = ModelConfig.from_spec(source, recipe=True)
        graph = [row[1] for row in graph_rows(cfg, source)]
        self.assertIn(("│  ┌──┤  ", "input", ""), graph)
        self.assertEqual(graph.count(("└────→ ", "add", "3 inputs")), 1)

    def test_motto_and_colors(self):
        stream = Screen()
        ui = CompilerTerminal(stream, 88)
        welcome(ui)
        self.assertIn("Don’t write an inference engine. Compile it.", stream.getvalue())
        self.assertIn("38;2;224;250;137", stream.getvalue())
        self.assertIn("48;2;13;14;15", stream.getvalue())
        ui.diagram(graph_rows(self.config, self.source))
        self.assertIn("48;2;21;23;24", stream.getvalue())

    def test_plain_output_and_no_color(self):
        stream = io.StringIO()
        ui = CompilerTerminal(stream, 80)
        self.assertFalse(ui.active)
        welcome(ui)
        self.assertNotIn("\x1b", stream.getvalue())
        os.environ["NO_COLOR"] = "1"
        screen = Screen()
        ui = CompilerTerminal(screen, 48)
        ui.diagram(graph_rows(self.config, self.source))
        ui.stage("Loading")
        ui.stage()
        self.assertIn("Inference graph", screen.getvalue())
        self.assertNotIn("\x1b", screen.getvalue())

    def test_chat_preserves_wide_text(self):
        os.environ["NO_COLOR"] = "1"
        screen = Screen()
        ui = CompilerTerminal(screen, 40)
        ui.response("界" * 60, 16, 2)
        self.assertEqual(screen.getvalue().count("界"), 60)
        self.assertIn("8.0 tok/s", screen.getvalue())
        self.assertTrue(all(ui.cells(line) == 40 for line in screen.getvalue().splitlines()))
