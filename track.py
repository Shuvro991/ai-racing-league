"""Tracks are closed loops. We describe a rough shape with a few control
points and smooth it into a dense centerline the cars can measure against."""
import numpy as np

TRACKS = {
    "speedway": {
        "width": 90,
        "points": [(500, 110), (800, 160), (900, 360), (760, 560),
                   (500, 620), (250, 560), (120, 380), (210, 190)],
    },
    "twister": {
        "width": 84,
        "points": [(150, 140), (450, 100), (620, 220), (800, 130), (920, 300),
                   (780, 430), (880, 590), (560, 640), (400, 500), (240, 620),
                   (100, 450), (230, 320)],
    },
}


def _catmull_rom(points, samples_per_segment=40):
    """Turn control points into a smooth closed curve."""
    pts = np.array(points, dtype=float)
    n = len(pts)
    curve = []
    for i in range(n):
        p0, p1, p2, p3 = pts[(i - 1) % n], pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
        for t in np.linspace(0, 1, samples_per_segment, endpoint=False):
            point = 0.5 * ((2 * p1) + (-p0 + p2) * t +
                           (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 +
                           (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)
            curve.append(point)
    return np.array(curve)


class Track:
    def __init__(self, name="speedway"):
        if name not in TRACKS:
            raise ValueError(f"Unknown track '{name}'. Options: {list(TRACKS)}")
        spec = TRACKS[name]
        self.name = name
        self.half_width = spec["width"] / 2
        self.center = _catmull_rom(spec["points"])
        self.size = len(self.center)

        # direction of travel at each centerline point
        ahead = np.roll(self.center, -1, axis=0)
        tangent = ahead - self.center
        self.tangent = tangent / np.linalg.norm(tangent, axis=1, keepdims=True)
        normal = np.stack([-self.tangent[:, 1], self.tangent[:, 0]], axis=1)
        self.left_edge = self.center + normal * self.half_width
        self.right_edge = self.center - normal * self.half_width

        self.length = float(np.linalg.norm(tangent, axis=1).sum())

    def nearest(self, point):
        """Index of the closest centerline point and the distance to it."""
        d = np.linalg.norm(self.center - point, axis=1)
        i = int(np.argmin(d))
        return i, float(d[i])

    def start_pose(self):
        """Position and heading (radians) for the starting line."""
        t = self.tangent[0]
        return self.center[0].copy(), float(np.arctan2(t[1], t[0]))

    def on_track(self, points):
        """Vectorised check: which of the given points are on the asphalt?"""
        if not len(points):
            return np.empty(0, dtype=bool)
        # Sensor rays cover a small part of the circuit. A centre outside the
        # expanded sensor bounds cannot be within road width of any sample.
        low = points.min(axis=0) - self.half_width
        high = points.max(axis=0) + self.half_width
        nearby = self.center[((self.center >= low) & (self.center <= high)).all(axis=1)]
        dx = points[:, 0, None] - nearby[:, 0]
        dy = points[:, 1, None] - nearby[:, 1]
        return (np.sqrt(dx * dx + dy * dy) <= self.half_width).any(axis=1)
