"""Race your trained drivers against each other.

    python race.py                      # race every driver in ./drivers
    python race.py --track twister --laps 3
    python race.py --headless           # no window, just print results

Keys: SPACE restart the race, ESC quit.
"""
import argparse
import glob
import os
import numpy as np
from racing.track import Track, TRACKS
from racing.env import RaceEnv, FPS
from racing.driver import Driver, DRIVERS_DIR

COLORS = {"red": (230, 60, 60), "blue": (70, 120, 240), "green": (70, 200, 100),
          "orange": (250, 150, 40), "purple": (170, 90, 220), "yellow": (240, 220, 60),
          "pink": (240, 120, 190), "white": (240, 240, 240)}


class Racer:
    def __init__(self, driver, track):
        self.driver = driver
        self.env = RaceEnv(track, driver.config.top_speed, driver.config.speed_bonus,
                           max_steps=10 ** 9)
        self.obs = self.env.reset()
        self.crashed = False
        self.finished_at = None

    def tick(self, laps_needed):
        if self.crashed or self.finished_at is not None:
            return
        action = self.driver.choose(self.obs, explore=False)
        self.obs, _, done, info = self.env.step(action)
        if info["crashed"]:
            self.crashed = True
        elif self.env.laps >= laps_needed:
            self.finished_at = self.env.steps / FPS

    @property
    def best_lap(self):
        times = self.env.lap_times
        return min(times) if times else None


def load_racers(track):
    paths = sorted(glob.glob(os.path.join(DRIVERS_DIR, "*.npz")))
    if not paths:
        raise SystemExit("No drivers found. Train one first: python train.py --name Blaze")
    return [Racer(Driver.load(p), track) for p in paths]


def print_results(racers, laps):
    print(f"\n--- Results ({laps} laps) ---")
    ranked = sorted(racers, key=lambda r: (r.finished_at is None,
                                           r.finished_at or -r.env.total_progress))
    for place, r in enumerate(ranked, 1):
        name = r.driver.config.name
        if r.finished_at is not None:
            print(f"{place}. {name:<12} {r.finished_at:6.2f}s  best lap {r.best_lap:.2f}s")
        else:
            print(f"{place}. {name:<12} DNF ({'crashed' if r.crashed else 'unfinished'})")


def run_headless(track, laps):
    racers = load_racers(track)
    for _ in range(laps * 4000):
        for r in racers:
            r.tick(laps)
        if all(r.crashed or r.finished_at is not None for r in racers):
            break
    print_results(racers, laps)


def run_window(track, laps):
    import pygame
    pygame.init()
    screen = pygame.display.set_mode((1020, 720))
    pygame.display.set_caption("AI Racing League")
    font = pygame.font.SysFont("arial", 18)
    big = pygame.font.SysFont("arial", 30, bold=True)
    clock = pygame.time.Clock()

    racers = load_racers(track)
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
                racers = load_racers(track)

        for r in racers:
            r.tick(laps)

        screen.blit(road, (0, 0))
        for r in racers:
            col = COLORS.get(r.driver.config.color, (200, 200, 200))
            if r.crashed:
                col = (110, 110, 110)
            x, y = r.env.car.pos
            h = r.env.car.heading
            nose = (x + 11 * np.cos(h), y + 11 * np.sin(h))
            pygame.draw.circle(screen, col, (int(x), int(y)), 7)
            pygame.draw.line(screen, (20, 20, 20), (x, y), nose, 3)

        # leaderboard
        order = sorted(racers, key=lambda r: -r.env.total_progress)
        for i, r in enumerate(order):
            c = COLORS.get(r.driver.config.color, (200, 200, 200))
            bl = f"{r.best_lap:.2f}s" if r.best_lap else "--"
            status = "CRASHED" if r.crashed else (f"FINISHED {r.finished_at:.1f}s" if r.finished_at else f"lap {r.env.laps + 1}/{laps}")
            text = f"{i + 1}. {r.driver.config.name}  {status}  best {bl}"
            screen.blit(font.render(text, True, c), (360, 250 + i * 24))
        screen.blit(big.render(f"Track: {track.name}", True, (255, 255, 255)), (360, 205))
        pygame.display.flip()
        clock.tick(FPS)
    pygame.quit()
    print_results(racers, laps)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--track", default="speedway", choices=list(TRACKS))
    p.add_argument("--laps", type=int, default=3)
    p.add_argument("--headless", action="store_true")
    args = p.parse_args()
    t = Track(args.track)
    run_headless(t, args.laps) if args.headless else run_window(t, args.laps)
