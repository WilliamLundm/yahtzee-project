# Licensing Information:  You are free to use or extend this codebase for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) inform Guni Sharon at
# guni@tamu.edu regarding your usage (relevant statistics is reported to NSF).
# The development of this assignment was supported by NSF (IIS-2238979).
# Contributors:
# The core code base was developed by Guni Sharon (guni@tamu.edu).

import optparse
import sys
import os
import random
import numpy as np

from lib import plotting
from Solvers.Abstract_Solver import AbstractSolver, Statistics
import Solvers.Available_solvers as avs
from lib.envs.yahtzee import YahtzeeEnv


def build_parser():
    parser = optparse.OptionParser(
        description="Run a specified RL algorithm on a specified domain."
    )
    parser.add_option(
        "-s",
        "--solver",
        dest="solver",
        type="string",
        default="random",
        help="Solver from " + str(avs.solvers),
    )
    parser.add_option(
        "-d",
        "--domain",
        dest="domain",
        type="string",
        default="Yahtzee",
        help="Domain, only Yahtzee is available",
    )
    parser.add_option(
        "-o",
        "--outfile",
        dest="outfile",
        default="out",
        help="Write results to FILE",
        metavar="FILE",
    )
    parser.add_option(
        "-e",
        "--episodes",
        type="int",
        dest="episodes",
        default=500,
        help="Number of episodes for training",
    )
    parser.add_option(
        "-t",
        "--steps",
        type="int",
        dest="steps",
        default=39,
        help="Maximal number of steps per episode (a game has at most 39)",
    )
    parser.add_option(
        "-l",
        "--layers",
        dest="layers",
        type="string",
        default="[24,24]",
        help='size of hidden layers in a Deep neural net. e.g., "[10,15]" creates a net where the'
        "Input layer is connected to a layer of size 10 that is connected to a layer of size 15"
        " that is connected to the output",
    )
    parser.add_option(
        "-a",
        "--alpha",
        dest="alpha",
        type="float",
        default=0.5,
        help="The learning rate (alpha) for updating state/action values",
    )
    parser.add_option(
        "-r",
        "--seed",
        type="int",
        dest="seed",
        default=None,
        help="Seed integer for the random stream. Omit for an unseeded run.",
    )
    parser.add_option(
        "-g",
        "--gamma",
        dest="gamma",
        type="float",
        default=1.00,
        help="The discount factor (gamma)",
    )
    parser.add_option(
        "-n",
        "--n_steps",
        type="int",
        dest="n_steps",
        default=5,
        help="The n in n-step returns",
    )
    parser.add_option(
        "-p",
        "--epsilon",
        dest="epsilon",
        type="float",
        default=0.1,
        help="Initial epsilon for epsilon greedy policies (might decay over time)",
    )
    parser.add_option(
        "-P",
        "--final_epsilon",
        dest="epsilon_end",
        type="float",
        default=0.1,
        help="The final minimum value of epsilon after decaying is done",
    )
    parser.add_option(
        "-c",
        "--decay",
        dest="epsilon_decay",
        type="float",
        default=0.99,
        help="Epsilon decay factor",
    )
    parser.add_option(
        "-b",
        "--batch_size",
        type="int",
        dest="batch_size",
        default=32,
        help="Size of batches to sample from the replay memory",
    )
    parser.add_option(
        "-u",
        "--upper_threshold",
        type="int",
        dest="upper_threshold",
        default=63,
        help="Upper section total needed for the upper bonus",
    )
    parser.add_option(
        "-E",
        "--eval_games",
        type="int",
        dest="eval_games",
        default=1000,
        help="Number of greedy games to evaluate after training",
    )
    parser.add_option(
        "--no-plots",
        help="Option to disable plots if the solver results any",
        dest="disable_plots",
        default=False,
        action="store_true",
    )
    return parser


def readCommand(argv):
    parser = build_parser()
    (options, args) = parser.parse_args(argv)
    return options


def getEnv(domain, upper_threshold=63):
    if domain == "Yahtzee":
        return YahtzeeEnv(upper_threshold=upper_threshold)
    raise RuntimeError(f"Could not create domain '{domain}'")


def parse_list(string):
    string.strip()
    string = string[1:-1].split(",")  # Change "[0,1,2,3]" to '0', '1', '2', '3'
    l = []
    for n in string:
        l.append(int(n))
    return l


def main(options):
    resultdir = os.path.abspath("./Results/")
    os.makedirs(resultdir, exist_ok=True)

    # Create result file if one doesn't exist
    print(os.path.join(resultdir, options.outfile + ".csv"))
    if not os.path.exists(os.path.join(resultdir, options.outfile + ".csv")):
        with open(
            os.path.join(resultdir, options.outfile + ".csv"), "w+"
        ) as result_file:
            result_file.write(AbstractSolver.get_out_header())

    # numpy's legacy global RNG only accepts a seed in [0, 2**32), so fold the
    # value into range first.
    seed = None if options.seed is None else int(options.seed) % (2**32)
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    env = getEnv(options.domain, options.upper_threshold)
    eval_env = getEnv(options.domain, options.upper_threshold)
    # Seed the dice once. Unlike the reference run.py, never pass a seed to
    # reset() per episode: this env honors it, so every game would be identical.
    if seed is not None:
        env.reset(seed=seed)
        eval_env.reset(seed=seed + 1)
    print(f"\n---------- {options.domain} ----------")
    print(f"Domain state space is {env.observation_space}")
    print(f"Domain action space is {env.action_space}")
    print("-" * (len(options.domain) + 22) + "\n")
    try:
        options.layers = parse_list(options.layers)
    except ValueError:
        raise Exception(
            "layers argument doesnt follow int array conventions i.e., [<int>,<int>,<int>,...]"
        )
    solver = avs.get_solver_class(options.solver)(env, eval_env, options)

    # Keeps track of useful statistics
    stats = plotting.EpisodeStats(episode_lengths=[], episode_rewards=[])

    log_every = max(1, options.episodes // 20)
    scores = []
    with open(os.path.join(resultdir, options.outfile + ".csv"), "a+") as result_file:
        result_file.write("\n")
        for i_episode in range(options.episodes):
            solver.init_stats()
            solver.statistics[Statistics.Episode.value] += 1
            solver.train_episode()
            result_file.write(solver.get_stat() + "\n")
            # Decay epsilon
            if options.epsilon > options.epsilon_end:
                options.epsilon *= options.epsilon_decay
            # Update statistics
            stats.episode_rewards.append(solver.statistics[Statistics.Rewards.value])
            stats.episode_lengths.append(solver.statistics[Statistics.Steps.value])
            scores.append(solver.statistics[Statistics.Score.value])
            if (i_episode + 1) % log_every == 0:
                print(
                    f"Episode {i_episode+1}: "
                    f"Avg reward {np.mean(stats.episode_rewards[-log_every:]):.1f}, "
                    f"Avg score {np.mean(scores[-log_every:]):.1f}, "
                    f"Avg steps {np.mean(stats.episode_lengths[-log_every:]):.1f} "
                    f"(last {log_every} games)"
                )

    results = solver.evaluate(options.eval_games)
    print(f"\nGreedy policy over {options.eval_games} games:")
    print(f"  Mean score:       {results['mean_score']:.2f}")
    print(f"  Median score:     {results['median_score']:.2f}")
    print(f"  Upper bonus rate: {results['upper_bonus_rate']:.1%}")
    print(f"  Yahtzee rate:     {results['yahtzee_rate']:.1%}")

    if not options.disable_plots:
        plotting.plot_episode_stats(stats, max(1, int(0.1 * options.episodes)), True)
    solver.close()

    return {"stats": stats, "solver": solver, "results": results}


if __name__ == "__main__":
    options = readCommand(sys.argv)
    main(options)
