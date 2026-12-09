"""Feature engineering: describing a Wordle position with a handful of numbers.

The learned agents need to estimate "how many more guesses will it take to
finish from here?". The only thing that matters about a position is the set of
answers that are still possible, so every feature describes that set:

  log2_size, size         how many answers are left
  distinct_pos1..5        how many different letters appear in each position
  resolved_positions      positions where every remaining answer has the same letter
  letters_present         how many different letters appear anywhere
  pos_entropy_sum / _max  entropy (bits) of the letter distribution in each position,
                          summed and maxed; a cheap proxy for "how easy is this
                          set to split apart with a good guess"

All features are computed for many sets at once (one per feedback bucket),
because the learned agents need them for hundreds of buckets per decision.
"""

import numpy as np

FEATURE_NAMES = [
    "log2_size", "size",
    "distinct_pos1", "distinct_pos2", "distinct_pos3", "distinct_pos4", "distinct_pos5",
    "resolved_positions", "letters_present", "pos_entropy_sum", "pos_entropy_max",
]


def group_features(codes: np.ndarray, group: np.ndarray, num_groups: int) -> np.ndarray:
    """Features for several sets of words at once.

    codes:  (n, 5) letter codes of the words
    group:  (n,) which set (0 .. num_groups-1) each word belongs to
    returns (num_groups, len(FEATURE_NAMES))
    """
    sizes = np.bincount(group, minlength=num_groups).astype(np.float64)

    # letter_counts[g, p, l] = words in set g with letter l at position p
    flat = group[:, None] * 130 + np.arange(5) * 26 + codes
    letter_counts = np.bincount(flat.ravel(), minlength=num_groups * 130).reshape(num_groups, 5, 26)

    distinct = (letter_counts > 0).sum(axis=2)
    p = letter_counts / np.maximum(sizes, 1)[:, None, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        pos_entropy = -np.where(p > 0, p * np.log2(p), 0.0).sum(axis=2)
    letters_present = (letter_counts.sum(axis=1) > 0).sum(axis=1)

    return np.column_stack([
        np.log2(np.maximum(sizes, 1)), sizes,
        distinct,
        (distinct == 1).sum(axis=1), letters_present,
        pos_entropy.sum(axis=1), pos_entropy.max(axis=1),
    ])


def set_features(codes: np.ndarray) -> np.ndarray:
    """Features of a single set of words, shape (len(FEATURE_NAMES),)."""
    return group_features(codes, np.zeros(len(codes), dtype=np.int64), 1)[0]
