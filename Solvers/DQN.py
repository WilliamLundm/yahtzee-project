# Licensing Information:  You are free to use or extend this codebase for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) inform Guni Sharon at
# guni@tamu.edu regarding your usage (relevant statistics is reported to NSF).
# The development of this assignment was supported by NSF (IIS-2238979).
# Contributors:
# The core code base was developed by Guni Sharon (guni@tamu.edu).
# The PyTorch code was developed by Sheelabhadra Dey (sheelabhadra@tamu.edu).

from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from torch.optim import AdamW
from Solvers.Abstract_Solver import AbstractSolver
from lib.envs.yahtzee import (
    BLANK,
    NUM_ACTIONS,
    NUM_CATEGORIES,
    NUM_FEATURES,
    SCORECARD_SLICE,
    SIXES,
    YAHTZEE,
    YAHTZEE_SCORE,
    compute_action_mask,
    encode_state,
)

OBS_DIM = NUM_FEATURES + 1  # encode_state() plus the upper bonus threshold (goal)
NUM_BONUS_FEATURES = 10  # Length of bonus_features()
FACES = np.arange(1, 7)
MIN_LR_RATIO = 0.05  # With --lr_decay, the share of -a that is left at the end
LR_DECAY_START = 0.5  # and the fraction of training after which it starts to fall
REWARD_SCALE = 50  # Keeps the Q-values around 1-5 rather than 50-250
MAX_STEPS = 39

# Reverse curriculum (Florensa et al. 2017)
CURRICULUM_FRACTION = 0.5  # Share of training games that start mid-game
NUM_STARTS = 100  # Start states per curriculum iteration
OLD_STARTS = 0.33  # Share of them replayed from earlier good starts
ROLLOUTS_PER_START = 5
GOOD_START = (0.1, 0.9)  # Bonus rate a start needs to be neither too hard nor easy

# Hindsight Experience Replay (Andrychowicz et al. 2017)
HER_MIN_GOAL = 42  # Lowest threshold a game is played towards, two of each face

# RUDDER (Arjona-Medina et al. 2019)
RUDDER_HIDDEN = 64
RUDDER_BUFFER = 2000  # Games kept for training the return predictor
RUDDER_WARMUP = 500  # Predictor updates before its rewards replace the real ones


class QFunction(nn.Module):
    """
    Q-network definition.
    """

    def __init__(
        self,
        obs_dim,
        act_dim,
        hidden_sizes,
        layer_norm=False,
    ):
        super().__init__()
        sizes = [obs_dim] + hidden_sizes + [act_dim]
        self.layers = nn.ModuleList()
        for i in range(len(sizes) - 1):
            self.layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        # Normalizing the hidden layers makes training more stable (Pape 2025)
        self.norms = nn.ModuleList(
            nn.LayerNorm(size) if layer_norm else nn.Identity() for size in hidden_sizes
        )

    def forward(self, obs):
        x = torch.cat([obs], dim=-1)
        for i in range(len(self.layers) - 1):
            x = self.norms[i](F.relu(self.layers[i](x)))
        return self.layers[-1](x).squeeze(dim=-1)


class ReplayMemory:
    """Ring buffer of transitions, stored as arrays so that sampling is fast."""

    def __init__(self, size, obs_dim):
        self.states = np.zeros((size, obs_dim), dtype=np.float32)
        self.next_states = np.zeros((size, obs_dim), dtype=np.float32)
        self.next_masks = np.zeros((size, NUM_ACTIONS), dtype=bool)
        self.actions = np.zeros(size, dtype=np.int64)
        self.rewards = np.zeros(size, dtype=np.float32)
        self.dones = np.zeros(size, dtype=np.float32)
        self.discounts = np.zeros(size, dtype=np.float32)
        self.size = size
        self.count = 0

    def __len__(self):
        return min(self.count, self.size)

    def append(self, state, action, reward, next_state, next_mask, done, discount):
        i = self.count % self.size
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.next_masks[i] = next_mask
        self.dones[i] = done
        self.discounts[i] = discount
        self.count += 1

    def sample(self, batch_size):
        i = np.random.randint(len(self), size=batch_size)
        return (
            torch.as_tensor(self.states[i]),
            torch.as_tensor(self.actions[i]),
            torch.as_tensor(self.rewards[i]),
            torch.as_tensor(self.next_states[i]),
            torch.as_tensor(self.next_masks[i]),
            torch.as_tensor(self.dones[i]),
            torch.as_tensor(self.discounts[i]),
        )


class ReturnPredictor(nn.Module):
    """LSTM that predicts the return of a game after each of its steps."""

    def __init__(self, obs_dim):
        super().__init__()
        self.lstm = nn.LSTM(obs_dim + NUM_ACTIONS, RUDDER_HIDDEN, batch_first=True)
        self.out = nn.Linear(RUDDER_HIDDEN, 1)

    def forward(self, sequences):
        return self.out(self.lstm(sequences)[0]).squeeze(-1)


class ReturnDecomposition:
    """
    RUDDER: moves delayed reward to the steps that caused it. The predictor sees
    a game as a sequence of (state, action) and estimates the final return after
    every step. A step is then rewarded with how much it changed that estimate,
    so the upper bonus is paid out as soon as the game gets closer to it.
    """

    def __init__(self, alpha, obs_dim):
        self.model = ReturnPredictor(obs_dim)
        self.optimizer = AdamW(self.model.parameters(), lr=alpha)
        self.sequences = np.zeros(
            (RUDDER_BUFFER, MAX_STEPS, obs_dim + NUM_ACTIONS), dtype=np.float32
        )
        self.lengths = np.zeros(RUDDER_BUFFER, dtype=np.int64)
        self.returns = np.zeros(RUDDER_BUFFER, dtype=np.float32)
        self.count = 0
        self.updates = 0

    @staticmethod
    def sequence(states, actions):
        return np.concatenate((states, np.eye(NUM_ACTIONS, dtype=np.float32)[actions]), 1)

    def memorize(self, states, actions, rewards):
        i = self.count % RUDDER_BUFFER
        self.sequences[i] = 0
        self.sequences[i, : len(actions)] = self.sequence(states, actions)
        self.lengths[i] = len(actions)
        self.returns[i] = rewards.sum()
        self.count += 1

    def train(self, batch_size):
        if self.count < batch_size:
            return
        i = np.random.randint(min(self.count, RUDDER_BUFFER), size=batch_size)
        predictions = self.model(torch.as_tensor(self.sequences[i]))
        played = torch.arange(MAX_STEPS) < torch.as_tensor(self.lengths[i]).unsqueeze(1)
        errors = (predictions - torch.as_tensor(self.returns[i]).unsqueeze(1)) ** 2
        loss = (errors * played).sum() / played.sum()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        self.updates += 1

    def redistribute(self, states, actions, rewards):
        """
        Return:
            The rewards of a game, redistributed. They still add up to the same
            return: what the predictor got wrong is spread evenly over the steps.
        """
        if self.updates < RUDDER_WARMUP:
            return rewards
        with torch.no_grad():
            predictions = self.model(
                torch.as_tensor(self.sequence(states, actions)).unsqueeze(0)
            )[0].numpy()
        redistributed = np.diff(predictions, prepend=0)
        return redistributed + (rewards.sum() - predictions[-1]) / len(rewards)


class ReverseCurriculum:
    """
    Reverse curriculum generation, with reaching the upper bonus as the goal.
    Training games start from scorecards that are nearly full and close to the
    bonus. Starts from which the agent reaches the bonus sometimes, but not
    always, are "good": blanking one more of their slots gives the next starts,
    one turn further from the end, until the starts are empty scorecards. Good
    starts are also kept and replayed, so earlier levels are not forgotten.
    """

    def __init__(self):
        self.starts = [self.initial_start() for _ in range(NUM_STARTS)]
        self.results = np.zeros((NUM_STARTS, 2))  # Bonuses, games
        self.good_starts = []
        self.current = 0

    @staticmethod
    def initial_start():
        # A full scorecard around par (three of each face), with one upper slot left
        scorecard = np.zeros(NUM_CATEGORIES, dtype=np.int64)
        counts = np.random.choice([2, 3, 4], size=SIXES + 1, p=[0.25, 0.5, 0.25])
        scorecard[: SIXES + 1] = counts * np.arange(1, 7)
        scorecard[YAHTZEE] = YAHTZEE_SCORE * (np.random.random() < 0.25)
        scorecard[np.random.randint(SIXES + 1)] = BLANK
        return scorecard

    @staticmethod
    def expand(scorecard):
        scorecard = scorecard.copy()
        filled = np.flatnonzero(scorecard != BLANK)
        if len(filled):
            scorecard[np.random.choice(filled)] = BLANK
        return scorecard

    def next_start(self):
        self.current = int(np.argmin(self.results[:, 1]))
        return self.starts[self.current]

    def report(self, reached_bonus):
        self.results[self.current] += (reached_bonus, 1)
        if self.results[:, 1].min() >= ROLLOUTS_PER_START:
            self.new_iteration()

    def new_iteration(self):
        rates = self.results[:, 0] / self.results[:, 1]
        good = [
            s
            for s, rate in zip(self.starts, rates)
            if GOOD_START[0] <= rate <= GOOD_START[1]
        ]
        if good:
            seeds = good
        elif rates.mean() > GOOD_START[1]:  # All too easy, move on
            seeds = self.starts
        else:  # All too hard, fall back
            seeds = self.good_starts or [self.initial_start() for _ in range(NUM_STARTS)]
        self.good_starts = (self.good_starts + good)[-10 * NUM_STARTS :]

        num_old = int(OLD_STARTS * NUM_STARTS) if self.good_starts else 0
        picks = np.random.randint(len(seeds), size=NUM_STARTS - num_old)
        olds = np.random.randint(max(len(self.good_starts), 1), size=num_old)
        self.starts = [self.expand(seeds[i]) for i in picks] + [
            self.good_starts[i] for i in olds
        ]
        self.results[:] = 0

    def blank_slots(self):
        return float(np.mean([(s == BLANK).sum() for s in self.starts]))


class DQN(AbstractSolver):
    """Deep Q-learning on the features of encode_state(), with masked actions.

    The baseline is plain DQN. Three techniques for learning the delayed upper
    bonus can be switched on, alone or together:
        --curriculum   Reverse Curriculum Generation
        --her P        Hindsight Experience Replay, relabeling with probability P
        --rudder       Return Decomposition for Delayed Rewards
    --double switches the targets to Double DQN. Further options for the bonus:
        --bonus_features   Extra inputs on how far the upper section is from par
        --shaping W        Potential-based reward shaping towards the bonus
        --bonus_value V    Train as if the bonus were worth V points
    To keep learning late in training: --lr_decay lowers the learning rate over
    the second half of --episodes, -n sets n-step returns, --layer_norm
    normalizes the hidden layers, and -P sets the final epsilon.

    The upper bonus threshold is part of the network input, as the goal that
    hindsight replay changes. Try -a 0.0001 -l "[256,256]" -N 2000 -P 0.05 -p 1
    with -c so that epsilon reaches 0.05 about halfway through training.
    """

    def __init__(self, env, eval_env, options):
        super().__init__(env, eval_env, options)
        torch.set_num_threads(1)  # Small batches are slower on several threads
        obs_dim = OBS_DIM + NUM_BONUS_FEATURES * self.options.bonus_features
        # What the upper bonus is worth in training. Evaluation uses the real one.
        self.bonus = self.options.bonus_value or env.upper_bonus
        # Create Q-network
        self.model = QFunction(
            obs_dim, env.action_space.n, self.options.layers, self.options.layer_norm
        )
        # Create target Q-network
        self.target_model = deepcopy(self.model)
        # Set up the optimizer
        self.optimizer = AdamW(
            self.model.parameters(), lr=self.options.alpha, amsgrad=True
        )
        # Define the loss function
        self.loss_fn = nn.SmoothL1Loss()

        # Freeze target network parameters
        for p in self.target_model.parameters():
            p.requires_grad = False

        # Replay buffer
        self.replay_memory = ReplayMemory(options.replay_memory_size, obs_dim)

        self.curriculum = ReverseCurriculum() if options.curriculum else None
        self.rudder = ReturnDecomposition(options.alpha, obs_dim) if options.rudder else None

        # Number of training steps and games so far
        self.n_steps = 0
        self.games = 0

    def update_target_model(self):
        # Copy weights from model to target_model
        self.target_model.load_state_dict(self.model.state_dict())

    def features(self, state, goal):
        x = np.append(encode_state(state, goal), np.float32(goal / 63))
        if self.options.bonus_features:
            x = np.append(x, bonus_features(state, goal))
        return x

    def q_values(self, state, goal, mask):
        with torch.no_grad():
            q = self.model(torch.as_tensor(self.features(state, goal)))
        return q.masked_fill(~torch.as_tensor(mask, dtype=torch.bool), -torch.inf)

    def epsilon_greedy(self, state, goal, mask):
        """
        Apply an epsilon-greedy policy over the legal actions, playing towards
        the upper bonus threshold 'goal'.

        Returns:
            The probabilities (as a Numpy array) associated with each action for 'state'.
        """
        probability = mask * self.options.epsilon / mask.sum()
        best_action = torch.argmax(self.q_values(state, goal, mask))
        probability[best_action] += 1 - self.options.epsilon
        return probability

    def compute_target_values(self, next_states, next_masks, rewards, dones, discounts):
        """
        Computes the target q values.

        Returns:
            The target q value (as a tensor) of shape [len(next_states)]
        """
        next_q = self.target_model(next_states).masked_fill(~next_masks, -torch.inf)
        if self.options.double:
            # Double DQN: the online network picks the action, the target network
            # values it, which reduces the overestimation of the max
            online_q = self.model(next_states).masked_fill(~next_masks, -torch.inf)
            next_q = next_q.gather(1, online_q.argmax(dim=1, keepdim=True)).squeeze(1)
        else:
            next_q = next_q.max(dim=1).values
        # A terminal state has no legal action, so its value is -inf
        next_q = torch.where(dones.bool(), 0.0, next_q)
        return rewards + discounts * next_q

    def replay(self):
        """
        TD learning for q values on past transitions.
        """
        if len(self.replay_memory) > self.options.batch_size:
            states, actions, rewards, next_states, next_masks, dones, discounts = (
                self.replay_memory.sample(self.options.batch_size)
            )

            # Current Q-values
            current_q = self.model(states)
            # Q-values for actions in the replay memory
            current_q = torch.gather(current_q, dim=1, index=actions.unsqueeze(1)).squeeze(-1)

            with torch.no_grad():
                target_q = self.compute_target_values(
                    next_states, next_masks, rewards, dones, discounts
                )

            # Calculate loss
            loss_q = self.loss_fn(current_q, target_q)

            # Optimize the Q-network
            self.optimizer.zero_grad()
            loss_q.backward()
            torch.nn.utils.clip_grad_value_(self.model.parameters(), 100)
            self.optimizer.step()

    def memorize(self, episode, goal):
        """
        Store a finished game in the replay buffer, as if its upper bonus
        threshold had been 'goal'. Only the bonus depends on the threshold: it
        is paid on the step where the upper total crosses it.

        Param:
            episode: a list of (state, action, reward, next_state, next_mask, done)
        """
        threshold = self.env.upper_threshold
        shaping = self.options.shaping
        states, next_states, actions, rewards = [], [], [], []
        for state, action, reward, next_state, _, _ in episode:
            before = upper_total(state)
            after = upper_total(next_state)
            reward -= self.env.upper_bonus * (before < threshold <= after)
            reward += self.bonus * (before < goal <= after)
            if shaping:
                # Potential-based shaping: reward a step for raising the chance
                # of the bonus. It does not change which policy is optimal.
                reward += shaping * self.bonus * (
                    bonus_potential(next_state, goal) - bonus_potential(state, goal)
                )
            states.append(self.features(state, goal))
            next_states.append(self.features(next_state, goal))
            actions.append(action)
            rewards.append(reward / REWARD_SCALE)
        states, actions, rewards = np.array(states), np.array(actions), np.array(rewards)

        if self.rudder:
            self.rudder.memorize(states, actions, rewards)
            rewards = self.rudder.redistribute(states, actions, rewards)

        # n-step returns: add up the next n rewards and bootstrap from the state
        # n steps ahead, so that reward travels back n steps per update
        gamma, n = self.options.gamma, self.options.n_steps
        for i in range(len(episode)):
            last = min(i + n, len(episode)) - 1
            _, _, _, _, next_mask, done = episode[last]
            reward = sum(gamma ** (k - i) * rewards[k] for k in range(i, last + 1))
            self.replay_memory.append(
                states[i],
                actions[i],
                reward,
                next_states[last],
                next_mask,
                done,
                gamma ** (last - i + 1),
            )

    def train_episode(self):
        """
        Perform a single episode of the Q-Learning algorithm for off-policy TD
        control using a DNN Function Approximation. Finds the optimal greedy policy
        while following an epsilon-greedy policy. The game is stored in the
        replay buffer once it is over, since hindsight relabeling and return
        decomposition need the whole game.
        """
        from_start = (
            self.curriculum is not None and np.random.random() < CURRICULUM_FRACTION
        )
        reset_options = {"scorecard": self.curriculum.next_start()} if from_start else None

        # Reset the environment
        state, info = self.env.reset(options=reset_options)
        first_upper = info["upper_total"]
        episode = []

        # Hindsight replay learns faster when games are played towards several
        # goals, so some games aim for a lower threshold than the real one. The
        # environment still pays the real bonus: memorize() works out the rewards.
        threshold = goal = self.env.upper_threshold
        if not from_start and np.random.random() < self.options.her_play_goals:
            goal = np.random.randint(min(HER_MIN_GOAL, threshold), threshold + 1)

        for _ in range(self.options.steps):
            probability = self.epsilon_greedy(state, goal, info["action_mask"])
            action = self.sample(probability)

            next_state, reward, done, info = self.step(action)
            episode.append((state, action, reward, next_state, info["action_mask"], done))
            self.replay()
            self.n_steps += 1
            if self.n_steps % self.options.update_target_estimator_every == 0:
                self.update_target_model()
            if done:
                break
            state = next_state

        for g in {goal, threshold}:
            self.memorize(episode, g)
        # Hindsight: had the threshold been the upper total this game reached,
        # the game would have earned the bonus
        if (
            info["upper_total"] < goal
            and info["upper_total"] > first_upper
            and np.random.random() < self.options.her
        ):
            # The other goals are upper totals the game reached on the way
            reached = {upper_total(t[3]) for t in episode} - {first_upper, info["upper_total"]}
            extra = min(self.options.her_goals - 1, len(reached))
            goals = np.random.choice(sorted(reached), size=extra, replace=False)
            for goal in [info["upper_total"], *goals]:
                self.memorize(episode, int(goal))
        if self.rudder:
            self.rudder.train(self.options.batch_size)
        if from_start:
            self.curriculum.report(info["upper_bonus"])

        self.games += 1
        if self.options.lr_decay:
            # Smaller steps late in training let the policy settle
            progress = self.games / self.options.episodes
            decayed = np.clip((progress - LR_DECAY_START) / (1 - LR_DECAY_START), 0, 1)
            for group in self.optimizer.param_groups:
                group["lr"] = self.options.alpha * (1 - (1 - MIN_LR_RATIO) * decayed)

    def __str__(self):
        name = "DQN"
        if self.options.curriculum:
            name += "+RCG"
        if self.options.double:
            name = "Double " + name
        if self.options.her > 0:
            name += "+HER"
        if self.options.rudder:
            name += "+RUDDER"
        if self.options.shaping:
            name += "+shaping"
        return name

    def create_greedy_policy(self):
        """
        Creates a greedy policy based on Q values.


        Returns:
            A function that takes an observation as input and returns a greedy
            action
        """

        def policy_fn(state):
            q_values = self.q_values(
                state, self.eval_env.upper_threshold, compute_action_mask(state)
            )
            return int(torch.argmax(q_values))

        return policy_fn


def upper_total(state):
    upper = state[SCORECARD_SLICE][: SIXES + 1]
    return int(upper[upper != BLANK].sum())


def upper_outlook(state, goal):
    """
    Return:
        need: points the upper section still needs to reach 'goal'
        open_slots: boolean array of the blank upper slots
        par: what the blank upper slots add at par, three of each face
    """
    upper = state[SCORECARD_SLICE][: SIXES + 1]
    open_slots = upper == BLANK
    need = max(goal - int(upper[~open_slots].sum()), 0)
    return need, open_slots, 3 * int(FACES[open_slots].sum())


def bonus_features(state, goal):
    """
    How the upper section stands against the threshold 'goal':
         1  points still needed / 63
         1  points needed / par of the blank upper slots, at most 2, halved
         1  the bonus can still be reached
         1  the bonus is reached
         6  dice of the face a blank upper slot needs if the other blank slots
            score par, / 5, at most 6 dice
    """
    need, open_slots, par = upper_outlook(state, goal)
    pace = min(need / par, 2) / 2 if par else float(need > 0)
    dice_needed = np.ceil((need - (par - 3 * FACES)) / FACES).clip(0, 6) / 5
    return np.concatenate(
        ([need / 63, pace, need <= par * 5 / 3, need == 0], dice_needed * open_slots),
        dtype=np.float32,
    )


def bonus_potential(state, goal):
    """
    A fixed estimate of the chance of still earning the upper bonus, from the
    upper total projected at par. On par is 0.5, and it reaches 0 or 1 when the
    projection is two points per blank upper slot below or above 'goal'. Zero
    once the bonus is paid or out of reach, so a finished game has none left.
    """
    need, open_slots, par = upper_outlook(state, goal)
    if need == 0 or need > par * 5 / 3:
        return 0.0
    return float(np.clip(0.5 + (par - need) / (4 * open_slots.sum()), 0, 1))
