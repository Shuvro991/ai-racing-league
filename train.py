"""Train an AI driver.

Examples:
    python train.py --name Blaze --color orange --episodes 800 --speed-bonus 0.6
    python train.py --name Blaze --resume --episodes 50
"""
import argparse
import time
from pathlib import Path

import numpy as np
from racing.track import Track, TRACKS
from racing.env import RaceEnv
from racing.driver import Driver, DriverConfig, DRIVERS_DIR


def parse_args():
    p = argparse.ArgumentParser(description="Train a self-driving race car")
    p.add_argument("--name", default="Rookie")
    p.add_argument("--color", default="red")
    p.add_argument("--track", default="speedway", choices=list(TRACKS))
    p.add_argument("--episodes", type=int, default=600)
    p.add_argument("--learning-rate", type=float, default=0.15)
    p.add_argument("--discount", type=float, default=0.95)
    p.add_argument("--epsilon-decay", type=float, default=0.992)
    p.add_argument("--top-speed", type=float, default=6.0)
    p.add_argument("--speed-bonus", type=float, default=0.3)
    p.add_argument("--resume", action="store_true",
                   help="continue a driver from drivers/ or a bundled checkpoint")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()
    if args.episodes < 1:
        p.error("--episodes must be positive")
    if not args.name.strip() or any(c in args.name for c in "/\\:"):
        p.error("--name must be a non-empty driver name without path separators")
    if not 0 <= args.epsilon_decay <= 1:
        p.error("--epsilon-decay must be between 0 and 1")
    return args


def resume_driver(name):
    # Prefer local progress. Driver.save() writes to drivers/, keeping the
    # bundled checkpoints beside this script unchanged.
    saved = Path(DRIVERS_DIR) / f"{name}.npz"
    if not saved.is_file():
        saved = Path(__file__).resolve().with_name(saved.name)
    if not saved.is_file():
        raise SystemExit(f"No checkpoint for {name}. Omit --resume to train a new driver.")

    driver = Driver.load(saved)
    cfg = driver.config
    if cfg.name != name:
        raise SystemExit(f"Driver name in {saved} does not match {name}.")

    # Driver.load sets epsilon for racing. Recover the training schedule
    # from the saved episode count without changing the checkpoint format.
    decayed = cfg.epsilon_start * cfg.epsilon_decay ** driver.episodes_trained
    driver.epsilon = max(cfg.epsilon_min, decayed)
    return driver


def main():
    args = parse_args()
    if args.seed is not None:
        np.random.seed(args.seed)

    if args.resume:
        driver = resume_driver(args.name)
        print(f"Resuming {driver.config.name} ({driver.episodes_trained} episodes so far)")
    else:
        driver = Driver(DriverConfig(
            name=args.name, color=args.color, learning_rate=args.learning_rate,
            discount=args.discount, epsilon_decay=args.epsilon_decay,
            top_speed=args.top_speed, speed_bonus=args.speed_bonus))

    cfg = driver.config
    env = RaceEnv(Track(args.track), cfg.top_speed, cfg.speed_bonus, max_steps=1500)
    started = time.time()

    for ep in range(1, args.episodes + 1):
        obs = env.reset()
        total, done = 0.0, False
        while not done:
            action = driver.choose(obs)
            next_obs, reward, done, info = env.step(action)
            driver.learn(obs, action, reward, next_obs, done)
            obs, total = next_obs, total + reward

        driver.end_episode()
        for t in info["lap_times"]:
            if driver.best_lap is None or t < driver.best_lap:
                driver.best_lap = round(t, 2)

        if ep % 25 == 0 or ep in (1, args.episodes):
            best = f"{driver.best_lap}s" if driver.best_lap else "--"
            print(f"episode {driver.episodes_trained:4d} | reward {total:7.1f} | laps {info['laps']} | "
                  f"best lap {best} | epsilon {driver.epsilon:.2f} | "
                  f"{time.time() - started:.0f}s")

    path = driver.save()
    print(f"Saved {cfg.name} to {path}")


if __name__ == "__main__":
    main()
