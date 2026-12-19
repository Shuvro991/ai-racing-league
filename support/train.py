"""Train an AI driver.

Examples:
    python main.py train --name Rookie --color orange --episodes 25 --seed 440
    python main.py train --name Rookie --resume --episodes 50
"""
import argparse
import time
from pathlib import Path

import numpy as np

from .racing.checkpoints import BUNDLED_DIR, load_checkpoint, save_checkpoint, validate_config
from .racing.driver import Driver, DriverConfig, DRIVERS_DIR
from .racing.env import RaceEnv
from .racing.track import Track, TRACKS


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train a self-driving race car")
    p.add_argument("--name", default="Rookie")
    p.add_argument("--track", default="speedway", choices=list(TRACKS))
    p.add_argument("--episodes", type=int, default=600)
    p.add_argument("--seed", type=int)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true",
                      help="continue a local or bundled driver with its saved settings")
    mode.add_argument("--overwrite", action="store_true",
                      help="start fresh and replace an existing local driver")
    settings = p.add_argument_group("new driver settings")
    settings.add_argument("--color")
    settings.add_argument("--learning-rate", type=float)
    settings.add_argument("--discount", type=float)
    settings.add_argument("--epsilon-decay", type=float)
    settings.add_argument("--top-speed", type=float)
    settings.add_argument("--speed-bonus", type=float)
    args = p.parse_args(argv)
    if args.episodes < 1:
        p.error("--episodes must be positive")
    if args.seed is not None and not 0 <= args.seed < 2 ** 32:
        p.error("--seed must be between 0 and 4294967295")

    options = ("color", "learning_rate", "discount", "epsilon_decay", "top_speed", "speed_bonus")
    overrides = {k: vars(args)[k] for k in options if vars(args)[k] is not None}
    if args.resume and overrides:
        p.error("--resume uses saved settings. Omit the new driver settings.")
    args.config = DriverConfig(name=args.name, **overrides)
    try:
        validate_config(args.config)
    except ValueError as error:
        p.error(str(error))
    local = Path(DRIVERS_DIR) / f"{args.name}.npz"
    if local.exists() and not (args.resume or args.overwrite):
        p.error(f"{local} already exists. Use --resume to continue or --overwrite to replace it.")
    return args


def resume_driver(name):
    # Prefer local progress. Bundled checkpoints in data/ stay unchanged.
    saved = Path(DRIVERS_DIR) / f"{name}.npz"
    if not saved.is_file():
        saved = BUNDLED_DIR / saved.name
    if not saved.is_file():
        raise SystemExit(f"No checkpoint for {name}. Omit --resume to train a new driver.")

    driver = load_checkpoint(saved)
    cfg = driver.config
    if cfg.name != name:
        raise SystemExit(f"Driver name in {saved} does not match {name}.")

    # Driver.load sets epsilon for racing. Recover the training schedule
    # from the saved episode count without changing the checkpoint format.
    decayed = cfg.epsilon_start * cfg.epsilon_decay ** driver.episodes_trained
    driver.epsilon = max(cfg.epsilon_min, decayed)
    return driver


def main(argv=None):
    args = parse_args(argv)
    if args.seed is not None:
        np.random.seed(args.seed)

    if args.resume:
        driver = resume_driver(args.name)
        print(f"Resuming {driver.config.name} ({driver.episodes_trained} episodes so far)")
    else:
        driver = Driver(args.config)

    cfg = driver.config
    env = RaceEnv(Track(args.track), cfg.top_speed, cfg.speed_bonus, max_steps=1500)
    started = time.monotonic()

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
                  f"{time.monotonic() - started:.0f}s")
        if ep % 25 == 0 or ep == args.episodes:
            path = save_checkpoint(driver, DRIVERS_DIR)
            print(f"Saved {cfg.name} to {path}")


if __name__ == "__main__":
    main()
