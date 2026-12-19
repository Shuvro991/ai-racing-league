"""The racing environment. It follows the usual reset() / step() pattern
from reinforcement learning libraries, so it's easy to swap in other agents."""
import numpy as np
from .car import Car

# Each action is (steer, throttle)
ACTIONS = [(-1, 1), (0, 1), (1, 1), (0, -1), (-1, 0), (1, 0)]
FPS = 60  # one step = 1/60 of a second, used to show lap times in seconds


class RaceEnv:
    def __init__(self, track, top_speed=6.0, speed_bonus=0.3, max_steps=4000):
        self.track = track
        self.car = Car(track, top_speed)
        self.speed_bonus = speed_bonus
        self.max_steps = max_steps
        self.reset()

    def reset(self):
        self.car.reset()
        self.steps = 0
        self.prev_index = 0
        self.total_progress = 0   # in centerline points, grows as we lap
        self.laps = 0
        self.lap_start_step = 0
        self.lap_times = []
        return self._observe()

    def _observe(self):
        return self.car.read_sensors(), self.car.speed / self.car.top_speed

    def step(self, action):
        steer, throttle = ACTIONS[action]
        self.car.apply(steer, throttle)
        self.steps += 1

        index, off_center = self.track.nearest(self.car.pos)
        moved = index - self.prev_index
        n = self.track.size
        if moved > n / 2:
            moved -= n
        elif moved < -n / 2:
            moved += n
        self.prev_index = index
        self.total_progress += moved

        # reward: go forward, a bit extra for being fast, stay near the middle
        reward = moved * 0.1
        reward += self.speed_bonus * 0.02 * (self.car.speed / self.car.top_speed) * (moved > 0)
        reward -= 0.02 * (off_center / self.track.half_width) ** 2

        done = False
        crashed = off_center > self.track.half_width
        if crashed:
            reward -= 5.0
            done = True
        if self.total_progress >= (self.laps + 1) * n:
            self.laps += 1
            self.lap_times.append((self.steps - self.lap_start_step) / FPS)
            self.lap_start_step = self.steps
        if self.total_progress < -n * 0.05 or self.steps >= self.max_steps:
            done = True

        info = {"crashed": crashed, "laps": self.laps, "lap_times": self.lap_times}
        return self._observe(), reward, done, info
