# Licensing Information:  You are free to use or extend this codebase for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) inform Guni Sharon at
# guni@tamu.edu regarding your usage (relevant statistics is reported to NSF).
# The development of this assignment was supported by NSF (IIS-2238979).
# Contributors:
# The core code base was developed by Guni Sharon (guni@tamu.edu).

import numpy as np
from Solvers.Abstract_Solver import AbstractSolver
from lib.envs import yahtzee as y


def features(state):
    """Hand-made features of a state, all roughly in [0, 1]."""
    dice = state[y.DICE_SLICE]
    scorecard = state[y.SCORECARD_SLICE]
    joker = y.is_joker(dice, scorecard)
    upper = scorecard[: y.SIXES + 1]
    return np.concatenate(
        (
            [1.0],
            np.bincount(dice, minlength=7)[1:] / y.NUM_DICE,
            np.eye(y.MAX_ROLLS)[state[y.ROLL_INDEX] - 1],
            scorecard == y.BLANK,
            [y.score_category(dice, c, joker) / 50 for c in range(y.NUM_CATEGORIES)],
            [upper[upper != y.BLANK].sum() / 63],
        )
    )


class LinearQ(AbstractSolver):
    """Q-learning with one linear value function per action.

    A simple example solver, mainly for testing the pipeline. Try -a 0.01.
    """

    def __init__(self, env, eval_env, options):
        super().__init__(env, eval_env, options)
        num_features = len(features(env.reset()[0]))
        self.W = np.zeros((env.action_space.n, num_features))

    def q_values(self, phi, mask):
        q = self.W @ phi
        q[mask == 0] = -np.inf
        return q

    def train_episode(self):
        state, info = self.env.reset()
        for _ in range(self.options.steps):
            phi = features(state)
            legal = np.flatnonzero(info["action_mask"])
            if np.random.random() < self.options.epsilon:
                action = int(np.random.choice(legal))
            else:
                action = int(np.argmax(self.q_values(phi, info["action_mask"])))

            next_state, reward, done, info = self.step(action)

            target = reward
            if not done:
                next_q = self.q_values(features(next_state), info["action_mask"])
                target += self.options.gamma * next_q.max()
            error = target - self.W[action] @ phi
            self.W[action] += self.options.alpha * error * phi

            state = next_state
            if done:
                break

    def __str__(self):
        return "Linear Q"

    def create_greedy_policy(self):
        def policy_fn(state):
            mask = y.compute_action_mask(state)
            return int(np.argmax(self.q_values(features(state), mask)))

        return policy_fn
