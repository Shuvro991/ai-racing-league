"""Print one row per one-lap trial for the bundled models and zero-table baselines."""
import csv
import sys

import numpy as np

from .race import Racer
from .racing.checkpoints import load_checkpoint, BUNDLED_DIR
from .racing.driver import Driver
from .racing.track import Track


def main():
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["track", "driver", "model", "seed", "outcome", "steps",
                  "seconds", "progress_points", "track_points"])
    for circuit in ("speedway", "twister"):
        track = Track(circuit)
        for name in ("Blaze", "Steady"):
            trained = load_checkpoint(BUNDLED_DIR / f"{name}.npz")
            for label, driver in (("zero", Driver(trained.config)), ("trained", trained)):
                for seed in range(440, 460):
                    # Use the same starting seed for each independent trial. No exploration.
                    np.random.seed(seed)
                    racer = Racer(driver, track)
                    while not racer.dnf and racer.finished_at is None:
                        racer.tick(1)
                    seconds = "" if racer.dnf else f"{racer.finished_at:.6f}"
                    out.writerow([circuit, name, label, seed, racer.dnf or "finished",
                                  racer.env.steps, seconds, racer.env.total_progress, track.size])


if __name__ == "__main__":
    main()
