"""Regression tests for the command-line trainer. Run with python -m unittest."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import train
from racing.driver import Driver, DriverConfig


class TrainingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.drivers = self.root / "drivers"

    def run_trainer(self, *args):
        return subprocess.run(
            [sys.executable, train.__file__, "--name", "TestCar", "--seed", "440", *args],
            cwd=self.root, capture_output=True, text=True, timeout=30,
        )

    def test_training_continues_from_local_checkpoint(self):
        first = self.run_trainer("--episodes", "2", "--epsilon-decay", "0.5")
        self.assertEqual(first.returncode, 0, first.stderr)
        second = self.run_trainer("--resume", "--episodes", "1", "--track", "twister")
        self.assertEqual(second.returncode, 0, second.stderr)
        driver = Driver.load(self.drivers / "TestCar.npz")
        self.assertEqual(driver.episodes_trained, 3)
        self.assertEqual(driver.config.epsilon_decay, 0.5)
        self.assertTrue(driver.q.any())

    def test_local_progress_overrides_bundled_driver(self):
        driver = Driver(DriverConfig(name="TestCar", epsilon_decay=0.5))
        driver.end_episode()
        driver.save(self.root)
        with patch.object(train, "__file__", str(self.root / "train.py")), \
                patch.object(train, "DRIVERS_DIR", self.drivers):
            self.assertEqual(train.resume_driver("TestCar").epsilon, 0.5)
            for _ in range(8):
                driver.end_episode()
            driver.save(self.drivers)
            resumed = train.resume_driver("TestCar")
            self.assertEqual(resumed.episodes_trained, 9)
            self.assertEqual(resumed.epsilon, driver.config.epsilon_min)

    def test_missing_checkpoint_does_not_start_over(self):
        result = self.run_trainer("--resume", "--episodes", "1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No checkpoint", result.stderr)
        self.assertFalse(self.drivers.exists())

    def test_nonpositive_episodes_cannot_overwrite_progress(self):
        saved = Path(Driver(DriverConfig(name="TestCar")).save(self.drivers))
        original = saved.read_bytes()
        for count in ("0", "-1"):
            with self.subTest(count=count):
                result = self.run_trainer("--episodes", count)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("--episodes", result.stderr)
                self.assertEqual(saved.read_bytes(), original)
