"""Learned agents: one-step lookahead with a trained value model.

A trained regression model V(position) predicts how many more guesses are
needed to finish from a position (see solvers/training.py for how it is
trained). The agent uses it to score a guess g by its expected total cost:

    cost(g) = 1 + sum over feedback buckets b of  P(b) * V(b)

where P(b) = |b| / (number of candidates) is the chance of seeing that
feedback, and V(b) is the model's prediction for the position that feedback
would leave us in. If g is itself a possible answer, the all-green bucket
costs 0 (we just won). Positions with 1 or 2 answers left have exact values
(1 and 1.5 guesses), so the model is only asked about bigger sets.

Scoring all 14,855 guesses this way would be slow, so the agent only looks
ahead on a shortlist: the top guesses by entropy, plus the top possible
answers by entropy.

Three model types are used, giving three agents:
  ml-linear  ridge regression (traditional)
  ml-boost   gradient-boosted decision trees (traditional, ensemble)
  ml-mlp     multi-layer perceptron (neural network)
"""

from pathlib import Path

import numpy as np

from .base import Solver
from .entropy import entropy_scores
from .features import group_features
from .patterns import ALL_GREEN_CODE, bucket_counts

MODEL_DIR = Path(__file__).resolve().parents[2] / "data" / "models"


def load_model(model_name: str):
    import joblib

    path = MODEL_DIR / f"{model_name}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"no trained model at {path}; run `python code/train.py` first")
    return joblib.load(path)


class LearnedSolver(Solver):
    name = "ml"
    model_name = ""
    description = "one-step lookahead using a learned estimate of guesses remaining"

    def __init__(self, *args, model=None, shortlist: int = 25, **kwargs):
        self.model = model if model is not None else load_model(self.model_name)
        self.shortlist = shortlist
        super().__init__(*args, **kwargs)

    def _settings(self) -> tuple:
        return (self.model_name, self.shortlist, id(self.model))

    def predict_values(self, features: np.ndarray) -> np.ndarray:
        """Predicted guesses remaining for positions described by `features`."""
        sizes = features[:, 1]
        values = np.ones(len(features))
        values[sizes == 2] = 1.5
        big = sizes > 2
        if big.any():
            values[big] = np.maximum(self.model.predict(features[big]), 1.0)
        return values

    def choose(self) -> str:
        t = self.table
        cand = self.candidates
        n = len(cand)
        guesses = self.allowed_guesses()

        entropy = entropy_scores(bucket_counts(t.matrix[guesses], cand))
        is_cand = self.candidate_mask(guesses)
        by_entropy = np.argsort(-entropy, kind="stable")
        cand_pos = by_entropy[is_cand[by_entropy]]
        short = np.unique(np.concatenate([by_entropy[:self.shortlist], cand_pos[:self.shortlist]]))

        codes = t.answer_codes[cand]
        blocks, spans, green = [], [], []
        start = 0
        for j in short:
            patterns, bucket = np.unique(t.matrix[guesses[j], cand], return_inverse=True)
            blocks.append(group_features(codes, bucket.ravel(), len(patterns)))
            green.append(patterns == ALL_GREEN_CODE)
            spans.append((start, start + len(patterns)))
            start += len(patterns)

        features = np.vstack(blocks)
        values = self.predict_values(features)
        values[np.concatenate(green)] = 0.0 
        weights = features[:, 1] / n

        costs = np.array([1.0 + weights[a:b] @ values[a:b] for a, b in spans])
        order = np.lexsort((~is_cand[short], np.round(costs, 9)))
        return t.guesses[guesses[short[order[0]]]]


class LinearSolver(LearnedSolver):
    name = "ml-linear"
    model_name = "linear"
    description = "lookahead with a ridge-regression value model"


class BoostSolver(LearnedSolver):
    name = "ml-boost"
    model_name = "boost"
    description = "lookahead with a gradient-boosted trees value model"


class MLPSolver(LearnedSolver):
    name = "ml-mlp"
    model_name = "mlp"
    description = "lookahead with a neural-network (MLP) value model"
