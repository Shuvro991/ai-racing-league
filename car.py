"""The car: simple physics plus a set of distance sensors (like lidar)."""
import numpy as np

SENSOR_ANGLES = np.radians([-70, -35, 0, 35, 70])
SENSOR_RANGE = 160.0
SENSOR_STEP = 8.0


class Car:
    def __init__(self, track, top_speed=6.0):
        self.track = track
        self.top_speed = top_speed
        self.min_speed = 1.5
        self.turn_rate = 0.07
        self.reset()

    def reset(self):
        self.pos, self.heading = self.track.start_pose()
        self.speed = 2.5

    def apply(self, steer, throttle):
        """steer: -1 left, 0 straight, 1 right. throttle: +1 gas, -1 brake, 0 coast."""
        self.heading += steer * self.turn_rate
        self.speed = float(np.clip(self.speed + 0.12 * throttle,
                                   self.min_speed, self.top_speed))
        self.pos = self.pos + self.speed * np.array(
            [np.cos(self.heading), np.sin(self.heading)])

    def read_sensors(self):
        """How far can each sensor see before hitting the track edge? (0..1)"""
        steps = np.arange(SENSOR_STEP, SENSOR_RANGE + 1, SENSOR_STEP)
        angles = self.heading + SENSOR_ANGLES
        dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        # shape (sensors, steps, 2): every point along every ray
        pts = self.pos + dirs[:, None, :] * steps[None, :, None]
        flat_ok = self.track.on_track(pts.reshape(-1, 2))
        ok = flat_ok.reshape(len(SENSOR_ANGLES), len(steps))
        readings = []
        for row in ok:
            blocked = np.where(~row)[0]
            hit = steps[blocked[0]] if len(blocked) else SENSOR_RANGE
            readings.append(hit / SENSOR_RANGE)
        return np.array(readings)
