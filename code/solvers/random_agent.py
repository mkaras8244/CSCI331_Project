"""Random agent: the floor every real strategy should beat.

It still uses the feedback (it only guesses words that could be the answer),
but makes no attempt to pick a *good* one.
"""

import random

from .base import Solver


class RandomSolver(Solver):
    name = "random"
    description = "random word that is still a possible answer"

    def __init__(self, *args, seed: int | None = None, **kwargs):
        self.rng = random.Random(seed)
        super().__init__(*args, **kwargs)

    def next_guess(self) -> str:
        if len(self.candidates) > 2:
            return self.choose()
        return super().next_guess()

    def choose(self) -> str:
        return self.table.answers[self.rng.choice(self.candidates)]
