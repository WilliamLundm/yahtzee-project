# Licensing Information:  You are free to use or extend this codebase for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) inform Guni Sharon at
# guni@tamu.edu regarding your usage (relevant statistics is reported to NSF).
# The development of this assignment was supported by NSF (IIS-2238979).
# Contributors:
# The core code base was developed by Guni Sharon (guni@tamu.edu).

solvers = [
    "random",
    "mc",
    "td0",
    "nstep",
    "lq",
]


def get_solver_class(name):
    if name == solvers[0]:
        from Solvers.Random_Walk import RandomWalk

        return RandomWalk
    elif name == solvers[1]:
        from Solvers.Monte_Carlo import MonteCarlo

        return MonteCarlo
    elif name == solvers[2]:
        from Solvers.TD_Zero import TDZero

        return TDZero
    elif name == solvers[3]:
        from Solvers.N_Step_TD import NStepTD

        return NStepTD
    elif name == solvers[4]:
        from Solvers.Linear_Q import LinearQ

        return LinearQ
    else:
        assert False, "unknown solver name {}. solver must be from {}".format(
            name, str(solvers)
        )
