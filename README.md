# AI Racing League

**CSE440.1 · Group 10 · North South University**

Can you beat a car you trained? Set its top speed, let it practise with
Q-learning and take the wheel against it in the browser.

In our three-lap Speedway race, Blaze finished in 17.73 seconds and Steady
in 19.97. On Twister both cars crashed, but Steady made it more than twice
as far as Blaze. To see what training added, we also tested each driver
with all its learned scores set to zero.

[Watch the one-minute race demo](others/Demo.mp4) · [Read the final report](https://github.com/Shuvro991/ai-racing-league/blob/main/others/AI-Racing-League-IEEE-Report.docx) · [View the final slides](others/Final_Presentation.pptx)

## Play in the browser

The game shown in the slides comes from [the version tested for the report](https://github.com/Shuvro991/ai-racing-league/tree/b9c4b611ff1c69bc91197cca2189a48a24f076da).
In that checkout, open [support/index.html](https://github.com/Shuvro991/ai-racing-league/blob/b9c4b611ff1c69bc91197cca2189a48a24f076da/support/index.html)
locally, or run `python main.py web`. Give your driver a name, set its top
speed and press **Train**. When you're ready, choose **Race (you vs AI)**.
You drive the white car with the arrow keys, WASD or the on-screen buttons.
Press **Space** to restart the three-lap race.

Switch tracks to see how the same driver takes a different bend. Reloading
clears the garage, so use Python to keep a driver between sessions. The
browser uses Three.js from a CDN for 3D and can run in 2D offline.

## Reproduce the races in Python

Run these commands from the project folder. We tested with Python 3.12,
NumPy 2.3.5 and Pygame 2.6.1.

```bash
python -m pip install -r requirements.txt
python main.py
```

The default run prints the result of **one lap** of Speedway. With seed 440,
Blaze takes 6.00 s and Steady takes 6.72 s. The video shows **three laps**
of Speedway followed by an attempt on Twister. To watch those races, run
the commands below, closing the first window before starting the second.

```bash
python main.py race --bundled --track speedway --laps 3 --seed 440
python main.py race --bundled --track twister --laps 1 --seed 440
```

In Pygame, **Space** restarts the race and **Esc** closes the window. Add
`--headless` to print the results without opening a window. All lap times use
the simulation clock, which counts 60 steps per second.

The `--bundled` flag selects Blaze and Steady from [data](data/). Without
it, the race uses the drivers in your local `drivers/` folder if you have
any. Otherwise it loads the same two cars.

## Train a driver, then pick up where you left off

In a fresh checkout, give Rookie 25 practice runs on Speedway. Test it for
one lap, then switch to Twister for another 25 practice runs.

```bash
python main.py train --name Rookie --color yellow --episodes 25 --seed 440
python main.py race --track speedway --laps 1 --seed 440
python main.py train --name Rookie --resume --track twister --episodes 25 --seed 440
```

Rookie crashed in our first test. The last command should print
`Resuming Rookie (25 episodes so far)` and finish at episode 50.

### Why the episode count matters

During training the driver sometimes tries a random move. We call that
probability *epsilon*. After 25 episodes Rookie had an 82% chance of
trying a random move. In the original trainer, simply stopping and
resuming at that point would have cut the chance to 20%.

[The trainer](support/train.py) now recovers epsilon from the saved settings
and episode count. Rookie resumes at 82% (0.992 raised to the power of 25)
and reaches 67% at episode 50. Each restart begins a new random sequence,
so a resumed run can take a different path from an uninterrupted one.

Every 25 episodes and at the end of training, the trainer saves the Q-table,
settings, episode count and one best lap across tracks. Use `--resume` to
continue or `--overwrite` to replace a local driver. Resuming a bundled
driver writes a local copy. See `python main.py train --help` for settings.

## What the car learns

Five sensors measure how much road is left in different directions.
The driver groups each reading into four ranges and its speed into three.
This gives it 4⁵ × 3 = 3,072 possible situations. For each one, the Q-table
stores a score for each of six actions.

Moving forward earns points. Drifting away from the centre costs points,
and a crash costs another five and ends the attempt. After each move, the
driver updates the score for the action it took. In a race, it picks the
highest score and breaks ties at random.

## Could the cars finish a lap?

For each driver, we compared its saved Q-table with a copy in which every
score was zero. Both copies kept the same speed and reward settings. We ran
each car alone with 20 seeds (440–459) on each circuit. These
[160 trials](data/evaluation.csv) varied the tie breaks while keeping the
models fixed.

| Track | Driver | Finishes with zero scores | Finishes after training | Median trained lap time |
| --- | --- | ---: | ---: | ---: |
| Speedway | Blaze | 0/20 | 20/20 | 6.00 s |
| Speedway | Steady | 0/20 | 20/20 | 6.72 s |
| Twister | Blaze | 0/20 | 0/20 | No finish |
| Twister | Steady | 0/20 | 0/20 | No finish |

On Twister, lap times couldn't tell us which driver got farther. We counted
how many of the 480 points along the centreline each car passed before it
crashed. The median was **204 points for Steady (42.5%)** and **87 for
Blaze (18.1%)**. Both untrained copies reached 16 points (3.3%). The spacing
between points varies, so these percentages only estimate distance.

## Does a higher training reward mean a better lap?

We trained one more driver from scratch on Speedway for 300 episodes with
seed 440. Every 25 episodes, we tested that same driver ten times with
exploration off, using seeds 0–9. The [learning curve](data/learning_curve.csv)
shows why we checked finishes as well as rewards.

| Training episodes completed | Mean reward over the last 25 episodes | Test laps finished |
| ---: | ---: | ---: |
| 125 | 4.09 | 10/10 |
| 150 | 6.71 | 0/10 |
| 175 | 19.28 | 10/10 |

At episode 150 the average reward went up, yet the driver failed all ten
tests. A car can earn points for moving forward and still crash before the
finish line. We'd need more training runs to tell how often that dip occurs.

### Repeat the experiments and checks

```bash
python main.py evaluate > trials.csv
python main.py curve > curve.csv
python -m unittest -v
node support/test_web.cjs
```

The first two commands recreate the tables in [data](data/). To repeat
the full test suite, use the [tested checkout](https://github.com/Shuvro991/ai-racing-league/tree/b9c4b611ff1c69bc91197cca2189a48a24f076da).
Both the browser launch test and the Node.js checks need `support/index.html`.
The Node.js checks simulate controls. WebGL rendering needs a separate browser check.

## Code and fixes

[main.py](main.py) starts each mode. For the old `train.py` and `race.py`
commands, use `python main.py train` and `python main.py race` with the same flags.

| Where to look | What changed and how to check it |
| --- | --- |
| [Training](support/train.py) and [saves](support/racing/checkpoints.py) | Invalid settings stop training before a save changes. If writing a new file fails, the last complete save survives. [Training tests](support/test_train.py) cover both cases. |
| [Race results](support/race.py) | A car that crossed the line second could end up farther past it. We rank finishers by time in both views. [Race tests](support/test_race.py) reproduce this case. |
| [Track](support/racing/track.py) and [car](support/racing/car.py) | The sensors skip distant sections of road. [Sensor tests](support/test_sensors.py) compare the shortcut with a full scan of each circuit. |
| [Browser game](https://github.com/Shuvro991/ai-racing-league/blob/b9c4b611ff1c69bc91197cca2189a48a24f076da/support/index.html) | Pausing preserves the current attempt. Changing tracks resets positions. [Browser tests](support/test_web.cjs) also check that steering keys don't interrupt typing a name. |

The [environment](support/racing/env.py) calculates the reward for each move.
The [driver](support/racing/driver.py) chooses an action and updates the Q-table.
[Evaluation](support/evaluate.py) and [training history](support/learning_curve.py)
produce the two experiment tables. The [original ZIP uploads](support/archive/)
are kept for reference.

## Group 10

Alamin Sheikh Naim, Shuvra Saha, Sabbir Ahmed and Arafatul Hasan Sadoy.

Shuvra (`Shuvro991`) uploaded the original project. His assigned files were
`__init__.py`, `car.py` and `track.py`. Naim's were `driver.py`, `env.py` and
`index.html`. Arafatul (`ArafatulHasanSadoy`) took on `train.py` and the
follow-up fixes, including the sensor optimisation and browser controls.

The [update report](others/Update_Report.pdf) and
[update slides](others/Update_Presentation.pptx) reconstruct the
[first unpacked version](https://github.com/Shuvro991/ai-racing-league/tree/27e1d2a3648c903fee17c3c7ead81e44be219f68)
from the repository. We prepared this retrospective on 19 December 2026.
The [final materials](others/) include the later fixes and experiments.

OpenAI ChatGPT and Codex assisted with code changes, tests, experiments,
writing and editing the reports, preparing the slides and producing the demo.
