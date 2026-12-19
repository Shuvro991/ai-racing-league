"""Exercise the public entry point from outside the checkout."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .racing.checkpoints import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]


class LauncherTests(unittest.TestCase):
    def setUp(self):
        sandbox = tempfile.TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.cwd = Path(sandbox.name)

    def invoke(self, *args):
        return subprocess.run(
            [sys.executable, ROOT / "main.py", *args],
            cwd=self.cwd, text=True, capture_output=True, timeout=45,
        )

    def test_default_demo_uses_bundled_models_despite_local_files(self):
        local = self.cwd / "drivers"
        local.mkdir()
        (local / "unrelated.npz").write_bytes(b"not a driver")
        run = self.invoke()
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("Blaze", run.stdout)
        self.assertIn("Steady", run.stdout)
        self.assertNotIn("DNF", run.stdout)

    def test_training_a_bundled_model_creates_a_local_copy(self):
        model = ROOT / "data" / "Blaze.npz"
        original = model.read_bytes()
        run = self.invoke("train", "--name", "Blaze", "--resume", "--episodes", "1", "--seed", "440")
        self.assertEqual(run.returncode, 0, run.stderr)
        local = load_checkpoint(self.cwd / "drivers" / model.name)
        self.assertEqual(local.episodes_trained, load_checkpoint(model).episodes_trained + 1)
        self.assertEqual(model.read_bytes(), original)

    def test_browser_command_targets_game_page(self):
        import main
        game = ROOT / "support" / "index.html"
        with patch("webbrowser.open", return_value=True) as launch:
            main.main(["web"])
            launch.assert_called_once_with(game.as_uri())

    def test_unknown_command_fails_without_starting_a_game(self):
        run = self.invoke("unknown")
        self.assertEqual(run.returncode, 2)
        self.assertIn("invalid choice", run.stderr)
        self.assertFalse(list(self.cwd.iterdir()))

    def test_help_reaches_each_subcommand(self):
        for command, option in (("race", "--bundled"), ("train", "--resume")):
            with self.subTest(command=command):
                run = self.invoke(command, "--help")
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertIn(option, run.stdout)
