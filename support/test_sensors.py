"""Compare the sensor shortcut with a scan of the whole centreline."""
import unittest

import numpy as np

from .racing.track import Track, TRACKS


class SensorTests(unittest.TestCase):
    def test_both_tracks_match_full_scan(self):
        rng = np.random.default_rng(440)
        for name in TRACKS:
            track = Track(name)
            for centre in track.center[::20]:
                points = centre + rng.uniform(-160, 160, (100, 2))
                distances = np.linalg.norm(points[:, None, :] - track.center, axis=2)
                expected = distances.min(axis=1) <= track.half_width
                np.testing.assert_array_equal(track.on_track(points), expected)

    def test_bounds_empty_and_off_track(self):
        track = Track()
        self.assertEqual(track.on_track(np.empty((0, 2))).size, 0)
        self.assertFalse(track.on_track(np.array([[-1000, -1000]])).any())
        leftmost = track.center[track.center[:, 0].argmin()]
        edge = leftmost - [track.half_width, 0]
        points = np.array([edge, edge - [0.01, 0], leftmost])
        np.testing.assert_array_equal(track.on_track(points), [True, False, True])
