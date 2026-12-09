"""Training the value models used by the learned agents.

Pipeline (run with `python code/train.py`):

1. Split the 2,315 answers into a training set (80%) and a test set (20%).
   The split is saved to data/splits/ so every run uses the same one. Test
   answers are never used as secret words while generating training data.

2. Generate labeled positions by simulating games. For every secret word,
   the entropy agent plays the game from its usual opening and from a few
   random openings (for variety). Every position it reaches with 3+ answers
   left becomes one example:
       X = features of the set of remaining answers (solvers/features.py)
       y = how many more guesses the entropy agent then needed to win
   So the models learn the value function V(position) of a strong policy,
   which the learned agents then improve on with one step of lookahead.

3. Fit three model families with hyperparameter tuning by 5-fold
   cross-validation (GroupKFold: all positions from the same secret word stay
   in the same fold, so nothing leaks between folds):
       linear  StandardScaler + (optional degree-2 features) + Ridge
       boost   HistGradientBoostingRegressor (an ensemble of trees)
       mlp     StandardScaler + MLPRegressor (a small neural network)
   Each tuned model is refit on all training data and saved to data/models/.

4. Report MAE / RMSE / R^2 on the training and test positions, plus learning
   curves, to check for under- and overfitting. A "predict the mean" dummy
   model is included as a floor. Everything goes in data/models/metrics.json.
"""

import json
import random
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from wordle import WordleGame

from .entropy import EntropySolver
from .features import FEATURE_NAMES, set_features
from .patterns import get_table

ROOT = Path(__file__).resolve().parents[2]
SPLIT_DIR = ROOT / "data" / "splits"
DATASET_DIR = ROOT / "data" / "training"
MODEL_DIR = ROOT / "data" / "models"

SEED = 331


# train / test split

def load_split(test_fraction: float = 0.2, seed: int = SEED) -> tuple[list[str], list[str]]:
    """(train_answers, test_answers); created once and then read from data/splits/."""
    train_path, test_path = SPLIT_DIR / "train_answers.txt", SPLIT_DIR / "test_answers.txt"
    if train_path.exists() and test_path.exists():
        return train_path.read_text().split(), test_path.read_text().split()

    answers = list(get_table().answers)
    random.Random(seed).shuffle(answers)
    n_test = round(len(answers) * test_fraction)
    test, train = sorted(answers[:n_test]), sorted(answers[n_test:])
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    train_path.write_text("\n".join(train) + "\n")
    test_path.write_text("\n".join(test) + "\n")
    return train, test


# generating labeled positions

_worker_solver: EntropySolver | None = None


def _init_worker() -> None:
    global _worker_solver
    _worker_solver = EntropySolver()


def _positions_for_answer(job: tuple[str, list[str | None]]) -> list[tuple[np.ndarray, int, str]]:
    """Play one game per opener against `answer`; return (features, label, answer) rows."""
    answer, openers = job
    solver = _worker_solver
    table = solver.table
    rows = []
    for opener in openers:
        solver.reset()
        game = WordleGame(answer, max_guesses=20, answers=table.answers,
                          valid_guesses=frozenset(table.guess_index))
        reached = []
        while not game.is_over:
            guess = opener if (opener and game.guesses_made == 0) else solver.next_guess()
            result = game.guess(guess)
            if result.is_correct:
                break
            solver.update(guess, result.feedback)
            reached.append((game.guesses_made, solver.candidates.copy()))
        total = game.guesses_made
        for made, cands in reached:
            if len(cands) > 2:
                rows.append((set_features(table.answer_codes[cands]), total - made, answer))
    return rows


def generate_positions(answers: list[str], random_openers: int = 2, seed: int = SEED,
                       jobs: int | None = None) -> dict[str, np.ndarray]:
    """Simulate games for these answers and return the labeled positions."""
    table = get_table()
    rng = random.Random(seed)
    work = [(a, [None] + rng.sample(table.answers, random_openers)) for a in answers]

    rows = []
    with Pool(jobs, initializer=_init_worker) as pool:
        for i, result in enumerate(pool.imap(_positions_for_answer, work, chunksize=8), 1):
            rows.extend(result)
            if i % 50 == 0 or i == len(work):
                print(f"\r  simulated games for {i}/{len(work)} answers", end="", flush=True)
    print()
    return {
        "X": np.array([r[0] for r in rows]),
        "y": np.array([r[1] for r in rows], dtype=np.float64),
        "answer": np.array([r[2] for r in rows]),
    }


def load_or_generate(name: str, answers: list[str], regenerate: bool = False, **kwargs) -> dict[str, np.ndarray]:
    path = DATASET_DIR / f"positions_{name}.npz"
    if path.exists() and not regenerate:
        with np.load(path) as data:
            return {k: data[k] for k in data.files}
    print(f"Generating {name} positions from {len(answers)} answers...")
    data = generate_positions(answers, **kwargs)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    return data


# models and hyperparameter search

def model_specs() -> dict:
    """Each model family: an sklearn pipeline and the hyperparameter grid to search."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    return {
        "linear": (
            Pipeline([("poly", PolynomialFeatures(include_bias=False)),
                      ("scale", StandardScaler()),
                      ("model", Ridge())]),
            {"poly__degree": [1, 2], "model__alpha": [0.01, 0.1, 1, 10, 100]},
        ),
        "boost": (
            HistGradientBoostingRegressor(random_state=SEED),
            {"learning_rate": [0.03, 0.1], "max_depth": [3, 6, None],
             "min_samples_leaf": [20, 80], "max_iter": [300]},
        ),
        "mlp": (
            Pipeline([("scale", StandardScaler()),
                      ("model", MLPRegressor(max_iter=1000, early_stopping=True,
                                             n_iter_no_change=20, random_state=SEED))]),
            {"model__hidden_layer_sizes": [(16,), (64, 32), (128, 64, 32)],
             "model__alpha": [1e-4, 1e-2, 1.0],
             "model__learning_rate_init": [1e-3, 1e-2]},
        ),
    }


def regression_metrics(model, X, y) -> dict:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    pred = model.predict(X)
    return {"mae": float(mean_absolute_error(y, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "r2": float(r2_score(y, pred))}


def train_all(train: dict, test: dict, folds: int = 5, jobs: int | None = None) -> dict:
    import joblib
    from sklearn.dummy import DummyRegressor
    from sklearn.model_selection import GridSearchCV, GroupKFold, learning_curve

    X, y, groups = train["X"], train["y"], train["answer"]
    cv = GroupKFold(n_splits=folds)
    jobs = jobs or -1
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    dummy = DummyRegressor().fit(X, y)
    report = {
        "features": FEATURE_NAMES,
        "n_train_positions": int(len(y)), "n_test_positions": int(len(test["y"])),
        "n_train_answers": int(len(set(groups))), "n_test_answers": int(len(set(test["answer"]))),
        "models": {"dummy-mean": {"train": regression_metrics(dummy, X, y),
                                  "test": regression_metrics(dummy, test["X"], test["y"])}},
    }

    for name, (estimator, grid) in model_specs().items():
        start = time.perf_counter()
        n_combos = int(np.prod([len(v) for v in grid.values()]))
        print(f"Tuning {name}: {n_combos} settings x {folds} folds...", flush=True)
        search = GridSearchCV(estimator, grid, cv=cv, scoring="neg_mean_squared_error", n_jobs=jobs)
        search.fit(X, y, groups=groups)
        best = search.best_estimator_
        joblib.dump(best, MODEL_DIR / f"{name}.joblib")

        sizes, lc_train, lc_val = learning_curve(
            best, X, y, groups=groups, cv=cv, train_sizes=np.linspace(0.1, 1.0, 6),
            scoring="neg_mean_squared_error", n_jobs=jobs)

        entry = {
            "best_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in search.best_params_.items()},
            "cv_rmse": float(np.sqrt(-search.best_score_)),
            "train": regression_metrics(best, X, y),
            "test": regression_metrics(best, test["X"], test["y"]),
            "learning_curve": {"train_sizes": sizes.tolist(),
                               "train_rmse": np.sqrt(-lc_train.mean(axis=1)).tolist(),
                               "val_rmse": np.sqrt(-lc_val.mean(axis=1)).tolist()},
            "seconds": round(time.perf_counter() - start, 1),
        }
        report["models"][name] = entry
        print(f"  best {entry['best_params']}  cv RMSE {entry['cv_rmse']:.3f}  "
              f"train RMSE {entry['train']['rmse']:.3f}  test RMSE {entry['test']['rmse']:.3f}")

    (MODEL_DIR / "metrics.json").write_text(json.dumps(report, indent=2))
    return report


def print_report(report: dict) -> None:
    print(f"\nPositions: {report['n_train_positions']} train "
          f"({report['n_train_answers']} answers), {report['n_test_positions']} test "
          f"({report['n_test_answers']} answers)\n")
    header = f"{'model':<12}{'train MAE':>10}{'test MAE':>10}{'train RMSE':>12}{'test RMSE':>11}{'train R2':>10}{'test R2':>9}"
    print(header)
    print("-" * len(header))
    for name, m in report["models"].items():
        tr, te = m["train"], m["test"]
        print(f"{name:<12}{tr['mae']:>10.3f}{te['mae']:>10.3f}{tr['rmse']:>12.3f}{te['rmse']:>11.3f}"
              f"{tr['r2']:>10.3f}{te['r2']:>9.3f}")
