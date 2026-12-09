"""Minimax agent: plan for the worst case.

Think of Wordle as a game against an adversary who, after seeing our guess,
picks whichever feedback is worst for us (the one that leaves the most
candidates). The minimax agent picks the guess whose *largest* bucket is as
small as possible:

    best guess = argmin over guesses of ( max over feedback of |bucket| )

Ties are broken by preferring a word that could be the answer, then by the
smallest expected number of remaining candidates, sum(n_i^2) / k.

By default this agent plays in hard mode, as described in the proposal: the
tile information from each guess is a hard constraint, so every later guess has
to be consistent with all the feedback seen so far. Pass hard_mode=False to let
it use any valid word as a probe.
"""

import numpy as np

from .base import Solver
from .patterns import bucket_counts


class MinimaxSolver(Solver):
    name = "minimax"
    description = "guess that leaves the fewest candidates in the worst case"

    def __init__(self, *args, hard_mode: bool = True, **kwargs):
        super().__init__(*args, hard_mode=hard_mode, **kwargs)

    def choose(self) -> str:
        guesses = self.allowed_guesses()
        counts = bucket_counts(self.table.matrix[guesses], self.candidates)
        worst = counts.max(axis=1)
        expected = (counts.astype(np.int64) ** 2).sum(axis=1)
        is_cand = self.candidate_mask(guesses)

        order = np.lexsort((expected, ~is_cand, worst))
        return self.table.guesses[guesses[order[0]]]
