"""Precomputed feedback patterns: the core data structure every solver uses.

Scoring a guess against an answer in pure Python takes a few microseconds, but
the solvers need to do it millions of times (every allowed guess against every
possible answer). So we compute it once, with numpy, as a matrix:

    matrix[g, a] = feedback_to_int(score_guess(guesses[g], answers[a]))

Each entry is a number in [0, 243) (five tiles, three colors each). The matrix
is about 14,855 x 2,315 bytes (~34 MB) and is cached on disk after the first
build, so later runs load it in well under a second.
"""

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np

from wordle import WORD_LENGTH, load_answers, load_valid_guesses

NUM_PATTERNS = 3 ** WORD_LENGTH  # 243
ALL_GREEN_CODE = NUM_PATTERNS - 1  # 22222 in base 3

CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache"

_POWERS = 3 ** np.arange(WORD_LENGTH - 1, -1, -1)
_EARLIER = np.tril(np.ones((WORD_LENGTH, WORD_LENGTH), dtype=bool), k=-1)


def encode(words) -> np.ndarray:
    """Turn words into an (n, 5) array of letter numbers (a=0 ... z=25)."""
    return np.array([[ord(c) - 97 for c in w] for w in words], dtype=np.int8).reshape(-1, WORD_LENGTH)


def compute_patterns(guess_codes: np.ndarray, answer_codes: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Vectorized score_guess for every (guess, answer) pair.

    Follows the official repeated-letter rule, same as wordle.feedback.score_guess:
      * a tile is GREEN if the letters match at that position;
      * otherwise it is YELLOW if the answer still has an "unused" copy of the
        letter, where copies are used up by greens first and then by yellows
        from left to right.

    The left-to-right rule becomes: position p is yellow when the number of
    non-green copies of that letter in the answer is greater than the number of
    earlier non-green positions in the guess that have the same letter.
    """
    n_g, n_a = len(guess_codes), len(answer_codes)
    out = np.empty((n_g, n_a), dtype=np.uint8)
    A = answer_codes[None, :, :]

    for start in range(0, n_g, chunk):
        g = guess_codes[start:start + chunk]
        green = g[:, None, :] == A
        not_green = ~green

        same_letter = g[:, None, :, None] == A[:, :, None, :]
        unmatched = (same_letter & not_green[:, :, None, :]).sum(axis=-1)

        repeats = (g[:, :, None] == g[:, None, :]) & _EARLIER
        earlier = (repeats[:, None, :, :] & not_green[:, :, None, :]).sum(axis=-1)

        yellow = not_green & (earlier < unmatched)
        tiles = 2 * green.astype(np.int64) + yellow
        out[start:start + chunk] = tiles @ _POWERS

    return out


def bucket_counts(matrix_rows: np.ndarray, candidates: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """For each guess row, count how many candidates fall into each of the 243 patterns.

    Returns an array of shape (len(matrix_rows), 243). Row i says: if we guessed
    word i, how the remaining candidates would be split up by the feedback.
    """
    n = len(matrix_rows)
    counts = np.empty((n, NUM_PATTERNS), dtype=np.int32)
    for start in range(0, n, chunk):
        sub = matrix_rows[start:start + chunk][:, candidates].astype(np.int32)
        offsets = np.arange(len(sub), dtype=np.int32)[:, None] * NUM_PATTERNS
        flat = np.bincount((sub + offsets).ravel(), minlength=len(sub) * NUM_PATTERNS)
        counts[start:start + len(sub)] = flat.reshape(len(sub), NUM_PATTERNS)
    return counts


class PatternTable:
    """Word lists plus the guess-by-answer feedback matrix."""

    def __init__(self, guesses: tuple[str, ...], answers: tuple[str, ...]):
        self.guesses = guesses
        self.answers = answers
        self.guess_index = {w: i for i, w in enumerate(guesses)}
        self.guess_codes = encode(guesses)
        self.answer_codes = encode(answers)
        self.answer_to_guess = np.array([self.guess_index[w] for w in answers])
        self.matrix = self._load_or_build()

    def _load_or_build(self) -> np.ndarray:
        digest = hashlib.sha1("\n".join(self.guesses + ("|",) + self.answers).encode()).hexdigest()[:12]
        path = CACHE_DIR / f"patterns_{digest}.npy"
        if path.exists():
            return np.load(path)
        print("Building feedback pattern matrix (one-time, cached afterwards)...", flush=True)
        matrix = compute_patterns(self.guess_codes, self.answer_codes)
        CACHE_DIR.mkdir(exist_ok=True)
        np.save(path, matrix)
        return matrix


@lru_cache(maxsize=None)
def get_table() -> PatternTable:
    """The shared table for the default word lists (built once per process)."""
    return PatternTable(tuple(sorted(load_valid_guesses())), load_answers())
