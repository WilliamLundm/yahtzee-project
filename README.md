# Yahtzee-project

Propagating future reward in Yahtzee: learning to pursue the upper bonus. A custom
Gymnasium environment for finding out which techniques make an RL agent go for the
upper bonus more often without lowering its score.

## Setup

**Python 3.11 or newer.**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Verify the install:

```bash
python -m pytest
python run.py -s random -e 100 --no-plots
```

## Running

```bash
python run.py -s <solver> [options]
```

`Solvers/Linear_Q.py` (`-s lq`) is a simple working example, useful for testing the
pipeline and the plots. It reaches a mean score of about 160 in 10,000 games:

```bash
python run.py -s lq -e 10000 -a 0.01
```

Run `python run.py -h` for the full option list. After training, `run.py` plays
`--eval_games` greedy games and reports the metrics below. Per-episode results are
written to `Results/<outfile>.csv`.

| Metric | Baseline (Pape) | Optimal (Glenn) |
| --- | --- | --- |
| Score | 241.78 | 254.59 |
| Upper bonus rate | 24.9% | 68.1% |
| Yahtzee rate | 34.1% | |

## Layout

| Path | Contents |
| --- | --- |
| `lib/envs/yahtzee.py` | The environment and the scoring rules |
| `lib/plotting.py` | Training curves |
| `Solvers/` | One solver per file, all extending `AbstractSolver` |
| `Solvers/Available_solvers.py` | Solver registry, used by `run.py -s` |
| `tests/` | Tests for the environment |

## Environment

Use `YahtzeeEnv` directly or through `gym.make`:

```python
import gymnasium as gym
import lib.envs  # registers Yahtzee-v0

env = gym.make("Yahtzee-v0")
obs, info = env.reset(seed=0)
action = env.action_space.sample(mask=info["action_mask"])
obs, reward, terminated, truncated, info = env.step(action)
```

**Observation:** `MultiDiscrete` vector of 19 integers.

| Index | Meaning | Values |
| --- | --- | --- |
| 0-4 | Dice, sorted ascending | 1-6 |
| 5 | Roll count | 1-3 |
| 6-18 | Scorecard | -1 = blank, 0 = scratched, otherwise the points |

The scorecard order is Ones to Sixes, Three of a Kind, Four of a Kind, Full House,
Small Straight, Large Straight, Yahtzee, Chance.

**Actions:** `Discrete(45)`.

| Action | Meaning |
| --- | --- |
| 0-31 | Keep the dice whose bit is set, reroll the others. Bit `i` is position `i` of the sorted dice. |
| 32-44 | Enter the dice in scorecard slot `action - 32` |

Legal actions change every step and an illegal action raises a `ValueError`, so
solvers must respect the mask from `info["action_mask"]` or
`compute_action_mask(state)`. The latter needs only the observation.

**Reward:** the points a step adds to the game score, with bonuses paid on the step
that earns them. The undiscounted return of a game equals its final score. The
environment stays unshaped; put reward shaping in `AbstractSolver.calc_reward` or a
Gymnasium wrapper. `Rewards` in the results CSV is the reward the agent trained on,
`Score` is always the real game score.

**Rules:** official rules, the same ones behind the optimal score of 254.59: upper
bonus of 35 at 63 points, Yahtzee bonus of 100, and forced Joker rules. Bonuses and
Joker rules were not specified in the proposal. The threshold can be changed with
`run.py -u` or `YahtzeeEnv(upper_threshold=...)`.

**Seeding:** seed once with `env.reset(seed=...)`, then call `env.reset()`. Passing the
same seed every episode replays the same dice.

## TODO

- [ ] Implement Monte Carlo in `Solvers/Monte_Carlo.py`
- [ ] Implement TD(0) in `Solvers/TD_Zero.py`
- [ ] Implement n-step TD in `Solvers/N_Step_TD.py`
- [ ] Evaluate which methods show the most promising results
- [ ] Add techniques for learning the upper bonus (reward shaping in `calc_reward`,
      planning horizon)
- [ ] Fine tune the best algorithm
- [ ] Compare training time and results with previous studies and the optimal policy
