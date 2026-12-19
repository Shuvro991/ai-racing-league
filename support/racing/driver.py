"""An AI driver: a Q-learning agent plus the customisation options a player
can tweak (colour, how fast it learns, how greedy for speed it is...)."""
import json
import os
from dataclasses import dataclass, asdict
import numpy as np
from .env import ACTIONS

DRIVERS_DIR = "drivers"
DIST_BINS = np.array([0.18, 0.4, 0.7])      # sensor reading -> 4 buckets
SPEED_BINS = np.array([0.45, 0.75])         # speed -> 3 buckets
N_SENSORS = 5
N_STATES = (len(DIST_BINS) + 1) ** N_SENSORS * (len(SPEED_BINS) + 1)


@dataclass
class DriverConfig:
    name: str = "Rookie"
    color: str = "red"
    learning_rate: float = 0.15
    discount: float = 0.95
    epsilon_start: float = 1.0       # how often it tries random moves early on
    epsilon_min: float = 0.02
    epsilon_decay: float = 0.992
    top_speed: float = 6.0
    speed_bonus: float = 0.3         # higher = a more aggressive, speed-hungry driver


class Driver:
    def __init__(self, config=None, q_table=None):
        self.config = config or DriverConfig()
        self.q = q_table if q_table is not None else np.zeros((N_STATES, len(ACTIONS)))
        self.epsilon = self.config.epsilon_start
        self.episodes_trained = 0
        self.best_lap = None

    @staticmethod
    def encode(observation):
        """Squash the sensor readings into a single state number."""
        sensors, speed = observation
        state = 0
        for reading in sensors:
            state = state * (len(DIST_BINS) + 1) + int(np.searchsorted(DIST_BINS, reading))
        return state * (len(SPEED_BINS) + 1) + int(np.searchsorted(SPEED_BINS, speed))

    def choose(self, observation, explore=True):
        s = self.encode(observation)
        if explore and np.random.rand() < self.epsilon:
            return np.random.randint(len(ACTIONS))
        row = self.q[s]
        best = np.flatnonzero(row == row.max())      # break ties randomly
        return int(np.random.choice(best))

    def learn(self, obs, action, reward, next_obs, done):
        s, s2 = self.encode(obs), self.encode(next_obs)
        target = reward if done else reward + self.config.discount * self.q[s2].max()
        self.q[s, action] += self.config.learning_rate * (target - self.q[s, action])

    def end_episode(self):
        self.episodes_trained += 1
        self.epsilon = max(self.config.epsilon_min, self.epsilon * self.config.epsilon_decay)

    # ---- saving / loading ----
    def save(self, folder=DRIVERS_DIR):
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{self.config.name}.npz")
        meta = dict(asdict(self.config), episodes=self.episodes_trained,
                    best_lap=self.best_lap)
        np.savez_compressed(path, q=self.q, meta=json.dumps(meta))
        return path

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["meta"]))
        episodes, best_lap = meta.pop("episodes", 0), meta.pop("best_lap", None)
        driver = cls(DriverConfig(**meta), data["q"])
        driver.epsilon = driver.config.epsilon_min
        driver.episodes_trained, driver.best_lap = episodes, best_lap
        return driver
