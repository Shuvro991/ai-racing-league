# AI Racing League

**CSE440.1 · Group 10 · North South University**

Train a self-driving car with tabular Q-learning, then race it against another
driver. The included drivers both finish Speedway. On Twister they crash, even
with exploration switched off. The experiments below show where that happens.

## Project materials

| Stage | Report | Slides | Screen capture |
| --- | --- | --- | --- |
| Final | [Eight-page report](others/Final_Report.pdf) | [Final presentation](others/Final_Presentation.pptx) | [One-minute demo](others/Demo.mp4) |
| Update | [Two-page report](others/Update_Report.pdf) | [Update presentation](others/Update_Presentation.pptx) | — |

The update is a retrospective dated 19 December 2026. It reconstructs the
[first unpacked code snapshot](https://github.com/Shuvro991/ai-racing-league/tree/27e1d2a3648c903fee17c3c7ead81e44be219f68).
The final report covers the current implementation and experiments.

## Quick start

Run the following from the repository root. The project was tested with
Python 3.12, NumPy 2.3.5 and Pygame 2.6.1.

```bash
python -m pip install -r requirements.txt
python main.py
```

The default run prints a one-lap Speedway result with the bundled drivers and
seed 440. Expect Blaze at 6.00 s and Steady at 6.72 s in simulation time.
The result is independent of any drivers you have trained locally.

| What to do | Command |
| --- | --- |
| Watch a three-lap race | `python main.py race --bundled --laps 3 --seed 440` |
| Change the circuit | `python main.py race --bundled --track twister --laps 1 --seed 440` |
| Skip the window | `python main.py race --headless --laps 1 --seed 440` |
| Train and race in a browser | `python main.py web` |
| List driver settings | `python main.py train --help` |

In Pygame, press **Space** to restart and **Esc** to quit. Without `--bundled`,
the race uses all drivers in `./drivers/` if any exist, otherwise it uses the
two models in [data](data/).

The browser version also opens directly from a local copy of
[support/index.html](support/index.html). Set a name, colour and learning
rate, press **Train**, then **Race**. Use the arrows, WASD or touch controls.
The 3D view requires WebGL and Three.js from a CDN. A 2D fallback is included.
Browser drivers are kept only in the page session, separate from Python saves.

## Train and resume

```bash
python main.py train --name Rookie --color yellow --episodes 25 --seed 440
python main.py race --track speedway --laps 1 --seed 440
python main.py train --name Rookie --resume --track twister --episodes 25 --seed 440
```

The last command continues the same driver to episode 50 on a different
circuit. The trainer saves every 25 completed episodes and at the end of
the run. A checkpoint contains the Q-table, settings, episode count and
best lap. Python keeps one best lap across tracks. A seed controls the new
run's random choices. The saved file does not store the RNG state.

Use a new name for another experiment. Use `--overwrite` only for an
intentional fresh start. To continue a bundled driver, use
`python main.py train --name Blaze --resume --episodes 1`. Training writes
to the current working directory's `drivers/` folder and leaves `data/` intact.

## How the driver learns

Five distance sensors each have four possible bins. Three speed bins bring
the state count to 4⁵ × 3 = 3,072. The driver chooses one of six steering
and throttle combinations. Forward progress and speed earn rewards, while
leaving the centreline costs reward and a crash ends the attempt. During
training, random exploration decays as the episode count grows. At race time
the driver chooses the highest-valued action, breaking ties at random.

## Reproduce the results

```bash
python main.py evaluate > trials.csv
python main.py curve > curve.csv
python -m unittest -v
node support/test_web.cjs
```

The optional Node.js check exercises the browser logic with simulated controls
and drawing surfaces. It does not test WebGL rendering.

### One-lap trials

[Evaluation data](data/evaluation.csv) covers two circuits, two drivers,
two policies and 20 seeds (440–459) per combination. Each driver races alone.
The baseline uses the same configuration and an all-zero Q-table. No learning
occurs during evaluation. Progress counts centreline indices, which are not
uniformly spaced in metres.

| Circuit | Driver | Zero-table finishes | Trained finishes | Median trained finish |
| --- | --- | ---: | ---: | ---: |
| Speedway | Blaze | 0/20 | 20/20 | 6.00 s |
| Speedway | Steady | 0/20 | 20/20 | 6.72 s |
| Twister | Blaze | 0/20 | 0/20 | No finish |
| Twister | Steady | 0/20 | 0/20 | No finish |

On Twister the trained drivers reached median progress of 18.1% and 42.5%
respectively. Both baselines reached 3.3%. These trials vary the tie-breaking
seed for fixed models. They do not measure variation across 20 training runs.

### Learning from scratch

The [learning curve](data/learning_curve.csv) follows a separate default
driver trained for 300 Speedway episodes with seed 440. Every 25 episodes,
ten evaluation runs use seeds 0–9 without changing the training random
stream. The driver finished 0/10 trials at episode 25 and 10/10 at episode
300. It also failed all ten at episode 150, so improvement was uneven.

## Project roles

The Group 10 roster lists Alamin Sheikh Naim, Shuvra Saha, Sabbir Ahmed
and Arafatul Hasan Sadoy. Shuvra (`Shuvro991`) uploaded the initial project.
The original file assignments included Shuvra for `__init__.py`, `car.py` and
`track.py`, and Alamin Sheikh Naim for `driver.py`, `env.py` and `index.html`.

Arafatul Hasan Sadoy (`ArafatulHasanSadoy`) took on `train.py` and follow-up
fixes. The changes to `track.py` cover sensor performance and the changes
to `index.html` cover controls and game state. The original assignments
remain with Shuvra and Naim. OpenAI ChatGPT and Codex assisted with code
changes, tests, experiments and preparation of the project materials.

## Fixes and remarks

| Area | Change | How to check |
| --- | --- | --- |
| Imports | The game modules live together in `support/racing/`. | Run `python main.py` on a clean checkout. |
| Training | The trainer checks settings and Q-tables and reports missing or damaged saves. | Try `--episodes 0` or `--top-speed 0`. No save should change. |
| Checkpoints | A completed temporary file replaces the previous save. | Resume a driver and check the cumulative episode count. |
| Racing | Both displays respect terminal states and rank finishers by time. | Compare the desktop and headless races with the same settings. |
| Sensors | A bounding box skips distant centreline points. | The tests compare it with a full scan on both tracks. |
| Browser | Pausing keeps the attempt. Changing circuit resets positions and keeps learned values. | Pause, resume and switch tracks. |

## Repository guide

- [main.py](main.py) dispatches training, racing, the browser game and experiments.
- [support](support/) contains the Python runners, browser game, experiments
  and tests. [support/racing](support/racing/) implements physics, tracks,
  the learning environment, the driver and checkpoint handling.
- [data](data/) contains the original Blaze and Steady models and both
  experiment tables. The environment generates observations during play.
- [others](others/) contains the reports, slides and a captioned screen capture.
- [support/archive](support/archive/) preserves the original ZIP uploads
  unchanged for reference. Use the checked-out source to run the current game.

The old `python train.py` and `python race.py` commands are now
`python main.py train` and `python main.py race`. Their flags still work.
