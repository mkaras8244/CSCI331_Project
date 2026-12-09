"""AI agents that play Wordle, and tools to compare them.

Every agent has the same interface:

    solver = make_solver("entropy")
    guess = solver.next_guess()
    solver.update(guess, feedback)
"""

from .base import NoCandidatesError, Solver
from .entropy import EntropySolver
from .frequency import FrequencySolver
from .learned import BoostSolver, LearnedSolver, LinearSolver, MLPSolver
from .minimax import MinimaxSolver
from .patterns import PatternTable, get_table
from .random_agent import RandomSolver

# Search / heuristic agents (no training) followed by the learned agents.
BASELINES = (RandomSolver, FrequencySolver, EntropySolver, MinimaxSolver)
LEARNED = (LinearSolver, BoostSolver, MLPSolver)
SOLVERS: dict[str, type[Solver]] = {cls.name: cls for cls in BASELINES + LEARNED}


def make_solver(name: str, **kwargs) -> Solver:
    try:
        cls = SOLVERS[name]
    except KeyError:
        raise ValueError(f"unknown solver {name!r}; choose from {', '.join(SOLVERS)}") from None
    return cls(**kwargs)


__all__ = [
    "Solver", "NoCandidatesError", "PatternTable", "get_table", "SOLVERS", "BASELINES", "LEARNED",
    "make_solver", "RandomSolver", "FrequencySolver", "EntropySolver", "MinimaxSolver",
    "LearnedSolver", "LinearSolver", "BoostSolver", "MLPSolver",
]
