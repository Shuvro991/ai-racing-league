"""Regression tests for the command-line trainer. Run with python -m unittest."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import train
from .racing.driver import Driver, DriverConfig

ENTRY = Path(__file__).resolve().parents[1] / "main.py"


class TrainingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.drivers = self.root / "drivers"

    def run_trainer(self, *args):
        return subprocess.run(
            [sys.executable, ENTRY, "train", "--name", "TestCar", "--seed", "440", *args],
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
        with patch.object(train, "BUNDLED_DIR", self.root), \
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

    def test_existing_save_requires_an_explicit_choice(self):
        driver = Driver(DriverConfig(name="TestCar"))
        driver.end_episode()
        saved = Path(driver.save(self.drivers))
        original = saved.read_bytes()
        result = self.run_trainer("--episodes", "2")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--overwrite", result.stderr)
        self.assertEqual(saved.read_bytes(), original)
        fresh = self.run_trainer("--overwrite", "--episodes", "2")
        self.assertEqual(fresh.returncode, 0, fresh.stderr)
        self.assertEqual(Driver.load(saved).episodes_trained, 2)

    def test_bad_inputs_fail_before_training(self):
        for option, value in [("--seed", "-1"), ("--top-speed", "0"),
                              ("--speed-bonus", "inf"), ("--discount", "1.1"),
                              ("--learning-rate", "nan"), ("--epsilon-decay", "-0.1")]:
            with self.subTest(option=option):
                result = self.run_trainer("--episodes", "1", option, value)
                self.assertEqual(result.returncode, 2)
                self.assertIn(option, result.stderr)
                self.assertNotIn("Traceback", result.stderr)
        self.assertFalse(self.drivers.exists())

    def test_damaged_checkpoint_stays_intact(self):
        self.drivers.mkdir()
        saved = self.drivers / "TestCar.npz"
        saved.write_bytes(b"incomplete")
        result = self.run_trainer("--resume", "--episodes", "1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Cannot load checkpoint", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(saved.read_bytes(), b"incomplete")

    def test_reject_invalid_q_tables(self):
        driver = Driver(DriverConfig(name="TestCar"))
        for table in (driver.q[:1], driver.q.astype(int), driver.q + float("nan")):
            driver.q = table
            saved = driver.save(self.drivers)
            with self.assertRaisesRegex(SystemExit, "invalid Q-table"):
                train.load_checkpoint(saved)

    def test_interrupted_save_keeps_the_last_complete_file(self):
        driver = Driver(DriverConfig(name="TestCar"))
        saved = train.save_checkpoint(driver, self.drivers)
        original = saved.read_bytes()

        def interrupt(folder):
            (Path(folder) / saved.name).write_bytes(b"partial")
            raise OSError("disk full")

        with patch.object(driver, "save", side_effect=interrupt):
            with self.assertRaisesRegex(SystemExit, "disk full"):
                train.save_checkpoint(driver, self.drivers)
        self.assertEqual(saved.read_bytes(), original)
        self.assertEqual(list(self.drivers.iterdir()), [saved])
