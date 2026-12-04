# Yahtzee-project

Propagating future reward in Yahtzee: learning to pursue the upper bonus. A DQN
agent in a custom Gymnasium environment, with techniques that make it go for the
upper bonus more often.

## Setup

Python 3.11 or newer.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running

```bash
python run.py [options]
```

Run `python run.py -h` for all options.

The final agent of the report (241.1 points, 68.9% upper bonus rate, about 1h15m
on a laptop CPU):

```bash
python run.py -s dqn -e 150000 -a 0.0001 -l "[256,256]" -p 1 -P 0.01 -c 0.9999 \
    --her 1 --her_goals 3 --her_play_goals 0.5 \
    --bonus_features --shaping 1 --bonus_value 50 \
    --lr_decay --eval_every 10000 --no-plots -o best_150k
```

For plain DQN, leave out the options from `--her` to `--lr_decay`.

| Option | What it does |
| --- | --- |
| `--curriculum` | Reverse Curriculum Generation: half of the games start close to the bonus |
| `--her P` | Hindsight Experience Replay: replay a missed game with the upper total it reached as the goal, with probability `P` |
| `--her_goals K` | Store each replayed game with up to `K` goals |
| `--her_play_goals P` | Play a game towards a random lower threshold (42-63) with probability `P` |
| `--rudder` | RUDDER: an LSTM moves reward to the steps that caused it |
| `--bonus_features` | Extra inputs on how far the upper section is from par |
| `--shaping W` | Potential-based reward shaping towards the bonus, weight `W` |
| `--bonus_value V` | Train as if the bonus were worth `V` points |
| `--lr_decay` | Lower the learning rate to 5% over the second half of training |
| `-n N`, `--layer_norm`, `--double` | N-step returns, LayerNorm, Double DQN |
| `-r SEED` | Seed the run |

## Output

After training, `run.py` prints the mean score, upper bonus rate and Yahtzee rate
over 5,000 greedy games. It saves per-game results to `Results/<outfile>.csv` and
training curves to `Results/<outfile>.png`. `--eval_every N` adds a greedy
evaluation of 500 games every `N` games to the figure.

## Layout

| Path | Contents |
| --- | --- |
| `run.py` | Trains and evaluates a solver |
| `Solvers/DQN.py` | DQN with all the techniques above |
| `lib/envs/yahtzee.py` | The environment, official rules with Joker and bonuses |
| `lib/plotting.py` | Figures |
| `Results/` | CSV and figure of each run in the report |
