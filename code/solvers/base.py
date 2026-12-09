"""The interface every solver agent implements, plus the shared bookkeeping.

An agent only ever sees what a human player sees: the guesses it has made and
the colored tiles that came back. From that it keeps track of

  * candidates  - answers that are still consistent with every piece of feedback;
  * guess pool  - in hard mode, the guesses it is still allowed to make.

Each concrete agent only has to implement `choose()`, which picks the next
guess from that state.
"""

from abc import ABC, abstractmethod

import numpy as np

from wordle import Feedback, feedback_to_int

from .patterns import PatternTable, compute_patterns, get_table


class NoCandidatesError(RuntimeError):
    """The feedback so far rules out every word in the answer list."""


class Solver(ABC):
    name = "base"
    description = ""

    _opening_cache: dict[tuple, str] = {}

    def __init__(self, table: PatternTable | None = None, *, hard_mode: bool = False):
        self.table = table or get_table()
        self.hard_mode = hard_mode
        self.reset()

    # game state

    def reset(self) -> None:
        """Forget everything and get ready for a new game."""
        self.history: list[tuple[str, Feedback]] = []
        self.candidates = np.arange(len(self.table.answers))
        self.guess_pool: np.ndarray | None = None

    def update(self, guess: str, feedback: Feedback) -> None:
        """Record the feedback for a guess and narrow down the candidates."""
        guess = guess.lower()
        code = feedback_to_int(feedback)
        t = self.table
        g = t.guess_index[guess]
        self.candidates = self.candidates[t.matrix[g, self.candidates] == code]
        self.history.append((guess, tuple(feedback)))

        if self.hard_mode:
            # Hard constraint: every later guess must itself be a word that could
            # be the answer given everything we have seen so far.
            pool = self.guess_pool if self.guess_pool is not None else np.arange(len(t.guesses))
            patterns = compute_patterns(t.guess_codes[g:g + 1], t.guess_codes[pool])[0]
            self.guess_pool = pool[patterns == code]

    # choosing a guess

    def next_guess(self) -> str:
        """Return the word this agent wants to guess next."""
        n = len(self.candidates)
        if n == 0:
            raise NoCandidatesError("no answer in the word list fits the feedback given")
        if n <= 2:
            return self.table.answers[self.candidates[0]]
        if len(self.history) <= 1:
            key = (type(self), self.hard_mode, self._settings(), tuple(self.history))
            if key not in Solver._opening_cache:
                Solver._opening_cache[key] = self.choose()
            return Solver._opening_cache[key]
        return self.choose()

    @abstractmethod
    def choose(self) -> str:
        """Pick a guess given self.candidates (and self.guess_pool in hard mode)."""

    def _settings(self) -> tuple:
        """Extra settings that change this agent's choices (used for caching)."""
        return ()

    # helpers for subclasses

    def allowed_guesses(self) -> np.ndarray:
        """Indices (into table.guesses) of words this agent may guess right now."""
        if self.guess_pool is not None:
            return self.guess_pool
        return np.arange(len(self.table.guesses))

    def candidate_mask(self, guess_indices: np.ndarray) -> np.ndarray:
        """Boolean array: is each of these guesses still a possible answer?"""
        is_cand = np.zeros(len(self.table.guesses), dtype=bool)
        is_cand[self.table.answer_to_guess[self.candidates]] = True
        return is_cand[guess_indices]

    def remaining_words(self) -> list[str]:
        return [self.table.answers[i] for i in self.candidates]
