# Plotting code by by Denny Britz
# repository: https://github.com/dennybritz/reinforcement-learning

import pandas as pd
from collections import namedtuple
import matplotlib
from matplotlib import pyplot as plt

matplotlib.style.use("ggplot")

EpisodeStats = namedtuple("Stats", ["episode_lengths", "episode_rewards"])


def plot_episode_stats(stats, smoothing_window=20, final=False):
    assert stats.episode_lengths[0] >= 0, "Can't print DP statistics"

    # Plot the episode reward over time
    fig = plt.figure(1)
    rewards = pd.Series(stats.episode_rewards)
    rewards_smoothed = rewards.rolling(
        smoothing_window, min_periods=smoothing_window
    ).mean()
    plt.clf()
    if final:
        plt.title("Result")
    else:
        plt.title("Training...")
    plt.xlabel("Episode")
    plt.ylabel("Episodic Return")
    plt.plot(rewards, label="Raw", c="b", alpha=0.3)
    if len(rewards_smoothed) >= smoothing_window:
        plt.plot(
            rewards_smoothed,
            label=f"Smooth (win={smoothing_window})",
            c="k",
            alpha=0.7,
        )
    plt.legend()
    if final:
        plt.show(block=True)
    else:
        plt.pause(0.001)
