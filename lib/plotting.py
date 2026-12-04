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


def save_run_figure(path, title, scores, bonuses, yahtzees, evaluations):
    """
    Save the figure of a training run: score, upper bonus rate and Yahtzee rate
    of the training games as running means, with the greedy evaluations as dots.

    Param:
        scores, bonuses, yahtzees: one entry per training game
        evaluations: a list of (games trained, results of AbstractSolver.evaluate)
    """
    window = max(1, len(scores) // 50)
    panels = [
        ("Score", pd.Series(scores, dtype=float), "mean_score", 1),
        ("Upper bonus rate (%)", pd.Series(bonuses, dtype=float), "upper_bonus_rate", 100),
        ("Yahtzee rate (%)", pd.Series(yahtzees, dtype=float), "yahtzee_rate", 100),
    ]
    games = [g for g, _ in evaluations]
    fig, axes = plt.subplots(len(panels), 1, figsize=(8, 9), sharex=True)
    for ax, (label, series, key, scale) in zip(axes, panels):
        ax.plot(
            scale * series.rolling(window, min_periods=window).mean(),
            c="tab:blue",
            label=f"Training games (mean of last {window})",
        )
        ax.plot(
            games,
            [scale * r[key] for _, r in evaluations],
            "o-" if len(games) > 1 else "o",
            c="tab:red",
            label="Greedy evaluation",
        )
        ax.set_ylabel(label)
    final = evaluations[-1][1]
    axes[0].set_title(
        f"{title}\nFinal greedy evaluation: score {final['mean_score']:.1f}, "
        f"upper bonus {final['upper_bonus_rate']:.1%}, Yahtzee {final['yahtzee_rate']:.1%}"
    )
    axes[0].legend(loc="lower right")
    axes[-1].set_xlabel("Training games")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
