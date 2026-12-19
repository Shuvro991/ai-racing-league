"""Checkpoint handling shared by the trainer and the race viewer."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np

from .driver import Driver, N_STATES
from .env import ACTIONS

BUNDLED_DIR = Path(__file__).resolve().parents[2] / "data"


def validate_config(cfg):
    if not isinstance(cfg.name, str) or not cfg.name.strip() or any(c in cfg.name for c in "/\\:"):
        raise ValueError("--name must be a non-empty driver name without path separators")
    if not isinstance(cfg.color, str):
        raise ValueError("invalid driver colour")
    if not 0 < cfg.learning_rate <= 1:
        raise ValueError("--learning-rate must be in (0, 1]")
    if not 0 <= cfg.discount <= 1:
        raise ValueError("--discount must be between 0 and 1")
    if not 0 <= cfg.epsilon_decay <= 1:
        raise ValueError("--epsilon-decay must be between 0 and 1")
    if not 0 <= cfg.epsilon_min <= cfg.epsilon_start <= 1:
        raise ValueError("invalid exploration limits")
    if not math.isfinite(cfg.top_speed) or cfg.top_speed <= 0:
        raise ValueError("--top-speed must be finite and positive")
    if not math.isfinite(cfg.speed_bonus):
        raise ValueError("--speed-bonus must be finite")


def validate_table(q):
    if q.shape != (N_STATES, len(ACTIONS)) or q.dtype.kind != "f" or not np.isfinite(q).all():
        raise ValueError("invalid Q-table dimensions, type or values")


def load_checkpoint(path):
    """Reject damaged saves before they affect the simulation or a later save."""
    try:
        driver = Driver.load(path)
        validate_config(driver.config)
        validate_table(driver.q)
        if type(driver.episodes_trained) is not int or driver.episodes_trained < 0:
            raise ValueError("invalid episode count")
        if driver.best_lap is not None and (not math.isfinite(driver.best_lap) or driver.best_lap <= 0):
            raise ValueError("invalid lap time")
    except (OSError, BadZipFile, EOFError, KeyError, TypeError, AttributeError,
            ValueError, OverflowError) as error:
        raise SystemExit(f"Cannot load checkpoint {path}: {error}") from error
    return driver


def save_checkpoint(driver, folder):
    """Only replace the previous checkpoint once the new file is complete."""
    folder = Path(folder)
    destination = folder / f"{driver.config.name}.npz"
    try:
        validate_table(driver.q)
        folder.mkdir(parents=True, exist_ok=True)
        # Keep the temporary file on the same filesystem and out of the race roster.
        with TemporaryDirectory(dir=folder) as tmp:
            Path(driver.save(tmp)).replace(destination)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Cannot save checkpoint {destination}: {error}") from error
    return destination
