# Licensing Information:  You are free to use or extend this codebase for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) inform Guni Sharon at
# guni@tamu.edu regarding your usage (relevant statistics is reported to NSF).
# The development of this assignment was supported by NSF (IIS-2238979).
# Contributors:
# The core code base was developed by Guni Sharon (guni@tamu.edu).

from Solvers.Abstract_Solver import AbstractSolver


class NStepTD(AbstractSolver):
    def __init__(self, env, eval_env, options):
        super().__init__(env, eval_env, options)
        # TODO: Create the value function / policy.

    def train_episode(self):
        """
        Run a single episode, updating from n-step returns.

        Use:
            state, info = self.env.reset(): start a game
            next_state, reward, done, info = self.step(action): advance one step
            info["action_mask"] or compute_action_mask(state): the legal actions
            self.options.gamma: Gamma discount factor
            self.options.alpha: Learning rate
            self.options.n_steps: The n in n-step returns
        """
        # TODO: Implement n-step TD control.
        raise NotImplementedError("TODO: n-step TD")

    def __str__(self):
        return "n-step TD"

    def create_greedy_policy(self):
        """
        Return:
            A function that takes a state and returns the greedy legal action.
        """
        # TODO: Implement the greedy policy.
        raise NotImplementedError("TODO: n-step TD")
