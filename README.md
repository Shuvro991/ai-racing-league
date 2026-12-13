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

```bash
pip install -r requirements.txt

# train two drivers with different personalities
python train.py --name Blaze  --color orange --speed-bonus 0.6 --episodes 700
python train.py --name Steady --color blue   --speed-bonus 0.1 --top-speed 5

# watch them race (SPACE restarts, ESC quits)
python race.py --track speedway --laps 3

# or just print results without a window
python race.py --headless
```

Keep training an existing driver with `--resume`. Two tracks are included
(`speedway`, `twister`); add more by listing control points in `racing/track.py`.

## Play in the browser

Open `web/index.html` in any browser (no install, 3D view with chase camera). Train a driver live, then race it with your own car.

## Project layout

```
racing/track.py   track shapes, smooth centerline, edges
racing/car.py     car physics and sensors
racing/env.py     reset()/step() environment and reward function
racing/driver.py  Q-learning agent, customisation, save/load
train.py          command-line trainer
race.py           pygame race viewer + leaderboard
```

## Ideas to extend

Swap the Q-table for a neural network (DQN), add tyre wear or obstacles,
or let players tune their driver in a menu before the race.
