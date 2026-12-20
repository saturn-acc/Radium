import json
import os
import shlex
import subprocess
import sys
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import radium


class ModelLookupTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.work = self.root / "outside"
        self.work.mkdir()
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.work)
        self.recipe = self.root / "tiny" / "architecture.txt"
        self.recipe.parent.mkdir()
        self.recipe.write_text("tokenizer rmsnorm")
        self.folder = self.root / "models" / "tiny"
        self.folder.mkdir(parents=True)
        self.folder.joinpath("config.json").write_text(json.dumps(
            dict(vocab_size=256, hidden_size=16, num_attention_heads=2)))
        project = patch.object(radium, "PROJECT", self.root)
        project.start()
        self.addCleanup(project.stop)

    def test_run_from_outside_project(self):
        self.folder.joinpath("model.safetensors").touch()
        with patch.object(sys, "argv", ["radium", "tiny", "--backend", "atomic"]), \
             patch.object(radium.subprocess, "run") as launch:
            radium.main()
            launch.assert_not_called()
        path = self.work / "tiny-engine.py"
        engine = runpy.run_path(str(path))
        self.assertEqual(engine["BACKEND"], "atomic")
        self.assertEqual((path.parent / engine["DEFAULT_CHECKPOINT"]).resolve(), self.folder)
        self.assertFalse(self.recipe.with_name("model.py").exists())

    def test_run_chat(self):
        self.folder.joinpath("model.safetensors").touch()
        with patch.object(sys, "argv", ["radium", "tiny", "--backend", "atomic", "--chat"]), \
             patch.object(radium.subprocess, "run") as launch:
            radium.main()
        launch.assert_called_once_with([sys.executable, str(self.work / "tiny-engine.py")])

    def test_saved_command_restarts_chat(self):
        folder = self.root / "user's models"
        folder.mkdir()
        cli = [sys.executable, radium.__file__, self.recipe, "--max-new-tokens", "3"]
        env = dict(os.environ, PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
        compiled = subprocess.run(cli, cwd=folder, capture_output=True, text=True, check=True)
        command = shlex.split(compiled.stdout.splitlines()[-1])
        self.assertEqual(command, ["python3", "model.py", "--max-new-tokens", "3"])
        for prompt in ("/exit\n", ""):
            chat = subprocess.run(command, cwd=folder, env=env, input=prompt, capture_output=True, text=True, check=True)
            self.assertEqual(shlex.split(chat.stdout.splitlines()[-1]), command)
            self.assertEqual(chat.stdout.count("Run the saved engine with"), 1)

    def test_short_command_for_named_build(self):
        self.recipe.with_name("config.json").write_bytes((self.folder / "config.json").read_bytes())
        cli = [sys.executable, radium.__file__, self.recipe.parent]
        compiled = subprocess.run(cli, capture_output=True, text=True, check=True)
        self.assertEqual(compiled.stdout.splitlines()[-1], "python3 tiny-engine.py")
        for flags in ([], ["--chat"]):
            result = subprocess.run([sys.executable, "tiny-engine.py", *flags], input="/exit\n",
                                    capture_output=True, text=True, check=True)
            self.assertIn("Enter a prompt", result.stdout)
            self.assertEqual(result.stdout.splitlines()[-1], "python3 tiny-engine.py")

    def test_engine_uses_installed_runtime_when_python_lacks_torch(self):
        tools = self.root / "my tools"
        binary = tools / "radium-compiler" / "bin"
        binary.mkdir(parents=True)
        # Model a separate uv tool install using the interpreter running the suite.
        (binary / "python3").write_text(
            "#!/bin/sh\nexec " + shlex.quote(sys.executable) + ' "$@"\n'
        )
        (binary / "python3").chmod(0o755)
        with patch.object(sys, "argv", ["radium", str(self.recipe)]):
            radium.main()
        env = dict(os.environ, UV_TOOL_DIR=str(tools))
        # -S starts with no site packages. The engine must retry with the
        # installed interpreter, preserving the filename and generation flags.
        engine = self.work / "a saved engine.py"
        (self.work / "model.py").rename(engine)
        command = [sys.executable, "-I", "-S", str(engine), "1", "2", "--max-new-tokens", "3"]
        result = subprocess.run(command, env=env, capture_output=True, text=True, check=True, timeout=30)
        self.assertEqual(len(json.loads(result.stdout)), 3)
        env["UV_TOOL_DIR"] = str(self.root / "absent")
        failed = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("Missing torch", failed.stderr)

    def test_named_sharded_weights(self):
        self.folder.joinpath("model.safetensors.index.json").touch()
        for chat in (False, True):
            flags = ["--chat"] if chat else []
            with patch.object(sys, "argv", ["radium", str(self.recipe), "--weights", "tiny", *flags]), \
                 patch.object(radium, "export_engine") as export:
                radium.main()
            self.assertEqual(export.call_args.args[0], self.work / "tiny-engine.py")
            self.assertEqual(export.call_args.args[3], self.folder)
            self.assertEqual(export.call_args.kwargs["chat"], chat)

    def test_reject_implicit_inference(self):
        for args in (["--text", "test"], ["1", "2"], ["--compile-only", "--chat"]):
            with self.subTest(args=args), patch.object(sys, "argv", ["radium", str(self.recipe), *args]), \
                 patch("sys.stderr"), patch.object(radium, "compile_model") as build, self.assertRaises(SystemExit):
                radium.main()
            build.assert_not_called()

    def test_files_and_explicit_folders(self):
        weights = self.folder / "model.safetensors"
        weights.touch()
        for path in (weights, self.folder):
            self.assertEqual(radium.resolve_weights(str(path), self.recipe), path)

    def test_missing_model(self):
        with self.assertRaisesRegex(ValueError, "models/tiny/"):
            radium.resolve_weights("tiny", self.recipe)
