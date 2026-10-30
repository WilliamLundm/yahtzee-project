# Licensing Information:  You are free to use or extend this codebase for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) inform Guni Sharon at
# guni@tamu.edu regarding your usage (relevant statistics is reported to NSF).
# The development of this assignment was supported by NSF (IIS-2238979).
# Contributors:
# The core code base was developed by Guni Sharon (guni@tamu.edu).

import numpy as np
from Solvers.Abstract_Solver import AbstractSolver
from lib.envs.yahtzee import compute_action_mask


class RandomWalk(AbstractSolver):
    """Plays uniformly random legal actions. Sanity check for the pipeline."""

    def train_episode(self):
        state, _ = self.env.reset()
        policy = self.create_greedy_policy()
        for _ in range(self.options.steps):
            state, _, done, _ = self.step(policy(state))
            if done:
                break

    def __str__(self):
        return "Random Walk"

    def create_greedy_policy(self):
        def policy_fn(state):
            return int(np.random.choice(np.flatnonzero(compute_action_mask(state))))

        return policy_fn
