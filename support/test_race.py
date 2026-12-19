"""Race integration checks that do not require a display."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import race
from .racing.driver import Driver, DriverConfig
from .racing.track import Track

ENTRY = Path(__file__).resolve().parents[1] / "main.py"


class RaceTests(unittest.TestCase):
    def setUp(self):
        self.track = Track()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = temp.name

    def test_roster_falls_back_to_bundled_drivers_only_when_empty(self):
        with patch.object(race, "DRIVERS_DIR", self.folder):
            def roster():
                return [r.driver.config.name for r in race.load_racers(self.track)]

            self.assertEqual(roster(), ["Blaze", "Steady"])
            Driver(DriverConfig(name="Rookie")).save(self.folder)
            self.assertEqual(roster(), ["Rookie"])

    def test_nonpositive_lap_count_is_rejected(self):
        result = subprocess.run(
            [sys.executable, ENTRY, "race", "--headless", "--laps", "0"],
            cwd=self.folder, text=True, capture_output=True, timeout=10,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("--laps must be positive", result.stderr)

    def test_wrong_way_termination_stops_the_car(self):
        racer = race.Racer(Driver(), self.track)
        racer.env.total_progress = -self.track.size
        racer.tick(1)
        self.assertEqual(racer.dnf, "unfinished")
        racer.tick(1)
        self.assertEqual(racer.env.steps, 1)

    def test_finish_time_beats_distance_past_the_line(self):
        first, second, active = [race.Racer(Driver(), self.track) for _ in range(3)]
        first.finished_at, second.finished_at = 6.0, 6.2
        first.env.total_progress = self.track.size
        second.env.total_progress = self.track.size + 1
        self.assertEqual(race.standings([active, second, first]), [first, second, active])
