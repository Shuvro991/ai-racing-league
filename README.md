# AI Racing League

Train a self-driving car with reinforcement learning, then race it against
other drivers you've trained. The car starts out clueless, crashes a lot, and
slowly learns to read the road and cut its lap times through trial and error.

## How it works

- **Sensors** – each car has 5 distance sensors (like lidar) plus a speedometer.
- **Actions** – steer left / straight / right, accelerate, or brake.
- **Learning** – tabular Q-learning. The car gets rewarded for moving forward
  along the track, a little extra for speed, and a big penalty for crashing.
  Early on it explores randomly (epsilon-greedy); over time it relies more on
  what it has learned.
- **Customise your driver** – name, colour, learning rate, discount, exploration
  decay, top speed, and a `speed-bonus` dial (higher = more aggressive driver).

## Quick start

Run the commands from the repository root. The two ZIP files are older
snapshots. Use the checked-out source for the latest fixes.

```bash
python -m pip install -r requirements.txt
python race.py --headless --track speedway --laps 1 --seed 440
```

With no local saves, the race uses the bundled Blaze and Steady drivers.
Once you train locally, the race uses only the models in `./drivers/`.
For the Pygame viewer, omit `--headless`. Press Space to restart or Esc to quit.

## Train and resume

```bash
python train.py --name Rookie --episodes 25 --seed 440
python train.py --name Rookie --resume --episodes 5 --seed 440
```

The second command continues from episode 25 and saves after episode 30.
Use a new name for a separate experiment. Use `--overwrite` only when you
want to replace an existing local model with a fresh run. To continue a
bundled driver, try `python train.py --name Blaze --resume --episodes 1`.

A checkpoint includes the learned Q-table, driver settings, episode count
and best lap. Resuming restores the exploration rate from the episode count.
Choose the track with `--track speedway` or `--track twister` on each run.
A seed controls the current run's random choices. The checkpoint does not
store the random generator state or a separate Python best lap per track.

## Play in the browser

Open [index.html](index.html) in a modern browser. Set the driver options,
press **Train**, then **Race**. Use the arrow keys, WASD or the touch buttons.
The 3D view loads Three.js from a CDN. The 2D view works without it.
Browser drivers live in the current page and are separate from Python saves.

## Project roles

Shuvro (`Shuvro991`) uploaded the initial project. The original file
assignments included Shuvro for `__init__.py`, `car.py` and `track.py`,
and Alamin Sheikh Naim for `driver.py`, `env.py` and `index.html`.

Arafatul Hasan Sadoy (`ArafatulHasanSadoy`) took on `train.py` and the
follow-up fixes below. His changes to `track.py` cover sensor performance,
and his changes to `index.html` cover controls and game state. The original
track and browser assignments remain with Shuvro and Naim respectively.

## Fixes and remarks

| Area | Change | How to check |
| --- | --- | --- |
| Imports | The `racing` package finds the Python modules in the repository root. | Run `python train.py --help` in a fresh checkout. |
| Training | The trainer checks settings and saved Q-tables, and reports missing or damaged saves. | Try `--episodes 0` or `--top-speed 0`. No save should change. |
| Checkpoints | The trainer writes a temporary file before replacing the last good save every 25 completed episodes and at the end. | Run the two training commands above and check the episode count. |
| Racing | The race can start with the bundled drivers, respects terminal states and ranks finishers by time. | Run the one-lap command before creating local drivers. |
| Sensors | Each batch ignores distant centreline points that cannot affect any of its readings. | The tests compare the shortcut with a full scan on both tracks. |
| Browser | Pausing keeps the current attempt. Changing circuits resets positions and preserves learned values. | Pause and resume, switch tracks, then type a name containing WASD. |

Run `python -m unittest -v` from the root for the Python tests.
For the first demonstration, use Speedway. With seed 440 and the bundled
models, both drivers finished one Speedway lap and both crashed on Twister.
A driver can need more training to handle a different circuit.

## Ideas to extend

Swap the Q-table for a neural network (DQN), add tyre wear or obstacles,
or let players tune their driver in a menu before the race.
