"""Letter-frequency heuristic (the baseline from the proposal).

Look at the words that could still be the answer and count
  * how many of them contain each letter, and
  * how many of them have each letter in each of the five positions.
Then guess the remaining word whose letters are the most common. Each letter is
only counted once per word, so a word like "eerie" does not get extra credit
for repeating an E.

This is fast and intuitive but greedy: it never guesses a word it knows is
wrong, even when such a word would split the candidates up better.
"""

import numpy as np

from .base import Solver


class FrequencySolver(Solver):
    name = "frequency"
    description = "possible answer with the most common letters among the remaining words"

    def __init__(self, *args, position_weight: float = 1.0, **kwargs):
        self.position_weight = position_weight
        super().__init__(*args, **kwargs)

    def _settings(self) -> tuple:
        return (self.position_weight,)

    def choose(self) -> str:
        codes = self.table.answer_codes[self.candidates]
        k = len(codes)

        contains = np.zeros((k, 26), dtype=bool)
        contains[np.arange(k)[:, None], codes] = True
        letter_freq = contains.sum(axis=0)

        position_freq = np.zeros((5, 26), dtype=np.int64)
        for p in range(5):
            position_freq[p] = np.bincount(codes[:, p], minlength=26)

        scores = (contains * letter_freq).sum(axis=1)
        scores = scores + self.position_weight * position_freq[np.arange(5), codes].sum(axis=1)

        best = int(np.argmax(scores))
        return self.table.answers[self.candidates[best]]
