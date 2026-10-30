# Licensing Information:  You are free to use or extend this codebase for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) inform Guni Sharon at
# guni@tamu.edu regarding your usage (relevant statistics is reported to NSF).
# The development of this assignment was supported by NSF (IIS-2238979).
# Contributors:
# The core code base was developed by Guni Sharon (guni@tamu.edu).

from abc import ABC, abstractmethod
from enum import Enum
import numpy as np


class AbstractSolver(ABC):
    def __init__(self, env, eval_env, options):
        self.statistics = [0] * len(Statistics)
        self.env = env
        self.eval_env = eval_env
        self.options = options
        self.total_steps = 0

    def init_stats(self):
        self.statistics[1:] = [0] * (len(Statistics) - 1)

    def sample(self, action_probs):
        """
        Sample a single action from a vector of action probabilities.

        Param:
            action_probs: a numpy array of length nA summing to 1
        Return:
            action: an int index sampled according to 'action_probs'
        """
        return int(np.random.choice(len(action_probs), p=action_probs))

    def step(self, action):
        """
        Take one step in the environment while keeping track of statistical information
        Param:
            action:
        Return:
            next_state: The next state
            reward: Immediate reward
            done: Is next_state terminal
            info: Gym transition information
        """
        next_state, reward, terminated, truncated, info = self.env.step(action)

        reward += self.calc_reward(next_state)

        # Update statistics. Rewards is what the agent trained on, Score is the
        # real game score, the two differ as soon as calc_reward shapes the reward.
        self.statistics[Statistics.Rewards.value] += reward
        self.statistics[Statistics.Steps.value] += 1
        self.statistics[Statistics.Score.value] = info["score"]
        self.statistics[Statistics.UpperBonus.value] = int(info["upper_bonus"])
        self.statistics[Statistics.Yahtzees.value] = info["yahtzees"]
        self.total_steps += 1

        return next_state, reward, terminated or truncated, info

    def calc_reward(self, state):
        # TODO: Reward shaping to encourage the upper bonus goes here.
        return 0

    def evaluate(self, num_games):
        """
        Play games with the greedy policy on the evaluation environment.

        Return:
            A dict with the metrics of the project baseline: mean and median
            score, upper bonus rate, and Yahtzee rate (games with at least one).
        """
        policy = self.create_greedy_policy()
        scores, upper_bonuses, yahtzees = [], 0, 0
        for _ in range(num_games):
            state, info = self.eval_env.reset()
            done = False
            while not done:
                state, _, terminated, truncated, info = self.eval_env.step(policy(state))
                done = terminated or truncated
            scores.append(info["score"])
            upper_bonuses += info["upper_bonus"]
            yahtzees += info["yahtzees"] > 0
        return {
            "mean_score": float(np.mean(scores)),
            "median_score": float(np.median(scores)),
            "upper_bonus_rate": upper_bonuses / num_games,
            "yahtzee_rate": yahtzees / num_games,
        }

    def close(self):
        pass

    @abstractmethod
    def train_episode(self):
        pass

    @abstractmethod
    def __str__(self):
        pass

    @abstractmethod
    def create_greedy_policy(self):
        pass

    @staticmethod
    def get_out_header():
        ans = "Domain,Solver"
        for s in Statistics:
            ans += "," + s.name
        return ans

    def get_stat(self):
        ans = "{},{}".format(self.env.name, str(self))
        for s in Statistics:
            ans += "," + str(self.statistics[s.value])
        return ans


class Statistics(Enum):
    Episode = 0
    Rewards = 1
    Steps = 2
    Score = 3
    UpperBonus = 4
    Yahtzees = 5
