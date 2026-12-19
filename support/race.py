"""Race your trained drivers against each other.

    python main.py race                      # use local drivers, or the two bundled drivers
    python main.py race --track twister --laps 3
    python main.py race --headless           # no window, just print results

Keys: SPACE restart the race, ESC quit.
"""
import argparse
from pathlib import Path

import numpy as np
from .racing.checkpoints import BUNDLED_DIR, load_checkpoint
from .racing.track import Track, TRACKS
from .racing.env import RaceEnv, FPS
from .racing.driver import DRIVERS_DIR

COLORS = {"red": (230, 60, 60), "blue": (70, 120, 240), "green": (70, 200, 100),
          "orange": (250, 150, 40), "purple": (170, 90, 220), "yellow": (240, 220, 60),
          "pink": (240, 120, 190), "white": (240, 240, 240)}


class Racer:
    def __init__(self, driver, track):
        self.driver = driver
        self.env = RaceEnv(track, driver.config.top_speed, driver.config.speed_bonus,
                           max_steps=10 ** 9)
        self.obs = self.env.reset()
        self.dnf = None
        self.finished_at = None

    def tick(self, laps_needed):
        if self.dnf or self.finished_at is not None:
            return
        action = self.driver.choose(self.obs, explore=False)
        self.obs, _, done, info = self.env.step(action)
        if info["crashed"]:
            self.dnf = "crashed"
        elif self.env.laps >= laps_needed:
            self.finished_at = self.env.steps / FPS
        elif done or self.env.steps >= laps_needed * 4000:
            self.dnf = "unfinished"

    @property
    def best_lap(self):
        times = self.env.lap_times
        return min(times) if times else None


def load_racers(track, bundled=False):
    paths = [] if bundled else sorted(Path(DRIVERS_DIR).glob("*.npz"))
    if not paths:
        root = BUNDLED_DIR
        paths = [root / name for name in ("Blaze.npz", "Steady.npz") if (root / name).is_file()]
    if not paths:
        raise SystemExit("No drivers found. Train one first: python main.py train --name Blaze")
    return [Racer(load_checkpoint(p), track) for p in paths]


def standings(racers):
    # Laps are sampled at discrete time steps. A later finisher can overshoot
    # the line by more distance, so rank finishers by time in both displays.
    return sorted(racers, key=lambda r: (0, r.finished_at) if r.finished_at is not None
                  else (1, -r.env.total_progress))


def print_results(racers, laps):
    print(f"\n--- Results ({laps} laps) ---")
    for place, r in enumerate(standings(racers), 1):
        name = r.driver.config.name
        if r.finished_at is not None:
            print(f"{place}. {name:<12} {r.finished_at:6.2f}s  best lap {r.best_lap:.2f}s")
        else:
            print(f"{place}. {name:<12} DNF ({r.dnf or 'unfinished'})")


def run_headless(track, laps, bundled=False):
    racers = load_racers(track, bundled)
    while any(not r.dnf and r.finished_at is None for r in racers):
        for r in racers:
            r.tick(laps)
    print_results(racers, laps)


def run_window(track, laps, bundled=False):
    import pygame
    pygame.init()
    screen = pygame.display.set_mode((1020, 720))
    pygame.display.set_caption("AI Racing League")
    font = pygame.font.SysFont("arial", 18)
    big = pygame.font.SysFont("arial", 30, bold=True)
    clock = pygame.time.Clock()

    racers = load_racers(track, bundled)
    road = pygame.Surface(screen.get_size())
    road.fill((40, 120, 50))
    ring = np.vstack([track.left_edge, track.right_edge[::-1]])
    pygame.draw.polygon(road, (70, 70, 75), ring.tolist())
    # draw edges as lines so the infield stays grass
    pygame.draw.lines(road, (230, 230, 230), True, track.left_edge.tolist(), 3)
    pygame.draw.lines(road, (230, 230, 230), True, track.right_edge.tolist(), 3)
    a, b = track.left_edge[0], track.right_edge[0]
    pygame.draw.line(road, (255, 255, 255), a.tolist(), b.tolist(), 6)

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                racers = load_racers(track, bundled)

        for r in racers:
            r.tick(laps)

        screen.blit(road, (0, 0))
        for r in racers:
            col = COLORS.get(r.driver.config.color, (200, 200, 200))
            if r.dnf:
                col = (110, 110, 110)
            x, y = r.env.car.pos
            h = r.env.car.heading
            nose = (x + 11 * np.cos(h), y + 11 * np.sin(h))
            pygame.draw.circle(screen, col, (int(x), int(y)), 7)
            pygame.draw.line(screen, (20, 20, 20), (x, y), nose, 3)

        # leaderboard
        for i, r in enumerate(standings(racers)):
            c = COLORS.get(r.driver.config.color, (200, 200, 200))
            bl = f"{r.best_lap:.2f}s" if r.best_lap else "--"
            if r.dnf:
                status = r.dnf.upper()
            elif r.finished_at is not None:
                status = f"FINISHED {r.finished_at:.1f}s"
            else:
                status = f"lap {r.env.laps + 1}/{laps}"
            text = f"{i + 1}. {r.driver.config.name}  {status}  best {bl}"
            screen.blit(font.render(text, True, c), (360, 250 + i * 24))
        screen.blit(big.render(f"Track: {track.name}", True, (255, 255, 255)), (360, 205))
        pygame.display.flip()
        clock.tick(FPS)
    pygame.quit()
    print_results(racers, laps)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--track", default="speedway", choices=list(TRACKS))
    p.add_argument("--laps", type=int, default=3)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--seed", type=int, help="repeat random tie breaks for a demo")
    p.add_argument("--bundled", action="store_true",
                   help="race the supplied drivers even when local saves exist")
    args = p.parse_args(argv)
    if args.laps < 1:
        p.error("--laps must be positive")
    if args.seed is not None:
        if not 0 <= args.seed < 2 ** 32:
            p.error("--seed must be between 0 and 4294967295")
        np.random.seed(args.seed)
    t = Track(args.track)
    run = run_headless if args.headless else run_window
    run(t, args.laps, args.bundled)


if __name__ == "__main__":
    main()
