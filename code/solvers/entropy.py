"""Information-gain (entropy) agent.

Every guess splits the remaining candidates into groups ("buckets") by the
feedback pattern they would produce. If a guess splits k candidates into
buckets of size n_1, n_2, ..., the expected information it gives is the
Shannon entropy

    H = -sum_i (n_i / k) * log2(n_i / k)     (measured in bits)

Higher entropy means the feedback is, on average, more surprising, so it
eliminates more candidates. This agent considers every valid guess (not just
possible answers), because a word that cannot be the answer is sometimes the
most informative probe. Ties go to words that could still be the answer, since
those give a chance of winning on the spot.
"""

import numpy as np

from .base import Solver
from .patterns import bucket_counts


def entropy_scores(counts: np.ndarray) -> np.ndarray:
    """Entropy in bits of each row of bucket counts."""
    total = counts.sum(axis=1, keepdims=True)
    p = counts / total
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0, p * np.log2(p), 0.0)
    return -terms.sum(axis=1)


class EntropySolver(Solver):
    name = "entropy"
    description = "guess with the highest expected information (bits) about the answer"

    def choose(self) -> str:
        guesses = self.allowed_guesses()
        counts = bucket_counts(self.table.matrix[guesses], self.candidates)
        scores = entropy_scores(counts)
        is_cand = self.candidate_mask(guesses)

        order = np.lexsort((~is_cand, -np.round(scores, 9)))
        return self.table.guesses[guesses[order[0]]]
