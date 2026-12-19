"""Trace one fresh Speedway run without touching the player's saved drivers.

Run python main.py curve > curve.csv from the repository root.
Each evaluation repeats the same policy from the start for ten tie-break seeds.
"""
import csv
import sys

import numpy as np

from .race import Racer
from .racing.driver import Driver
from .racing.env import RaceEnv
from .racing.track import Track


def test_policy(driver, track):
    """Evaluate without consuming random draws from the training run."""
    rng = np.random.get_state()
    times = []
    try:
        for seed in range(10):
            np.random.seed(seed)
            racer = Racer(driver, track)
            while not racer.dnf and racer.finished_at is None:
                racer.tick(1)
            if racer.finished_at is not None:
                times.append(racer.finished_at)
    finally:
        np.random.set_state(rng)
    return len(times), f"{np.median(times):.6f}" if times else ""


def main():
    np.random.seed(440)
    track = Track("speedway")
    driver = Driver()
    env = RaceEnv(track, driver.config.top_speed, driver.config.speed_bonus, max_steps=1500)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["episode", "mean_return_last_25", "epsilon", "finishes_of_10", "median_lap_seconds"])
    writer.writerow([0, "", f"{driver.epsilon:.6f}", *test_policy(driver, track)])
    returns = []
    for episode in range(1, 301):
        obs = env.reset()
        score, done = 0.0, False
        while not done:
            action = driver.choose(obs)
            new_obs, reward, done, _ = env.step(action)
            driver.learn(obs, action, reward, new_obs, done)
            score += reward
            obs = new_obs
        driver.end_episode()
        returns.append(score)
        if episode % 25 == 0:
            writer.writerow([episode, f"{np.mean(returns[-25:]):.6f}", f"{driver.epsilon:.6f}",
                             *test_policy(driver, track)])


if __name__ == "__main__":
    main()
