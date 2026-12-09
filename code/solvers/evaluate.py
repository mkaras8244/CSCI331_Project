"""Run solvers against many secret words and compare how they do.

    python code/evaluate.py                          # every agent, all 2,315 answers
    python code/evaluate.py --split test             # only the held-out test answers
    python code/evaluate.py --split train --limit 463  # sample of training answers
    python code/evaluate.py --agents entropy ml-mlp  # just some agents
    python code/evaluate.py --hard                   # force hard mode for every agent
    python code/evaluate.py --csv out.csv --json out.json

Every game is played through wordle.WordleGame, so the agents get exactly the
feedback a player would, and the game enforces the usual rules.
"""

import argparse
import csv
import json
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from multiprocessing import Pool

from wordle import WordleGame

from . import SOLVERS, Solver, get_table, make_solver
from .base import NoCandidatesError
from .random_agent import RandomSolver


@dataclass
class GameRecord:
    answer: str
    guesses: list[str]
    won: bool
    seconds: float


@dataclass
class Report:
    agent: str
    hard_mode: bool
    games: list[GameRecord] = field(default_factory=list)

    @property
    def label(self) -> str:
        return self.agent + (" (hard)" if self.hard_mode else "")

    @property
    def wins(self) -> list[GameRecord]:
        return [g for g in self.games if g.won]

    @property
    def win_rate(self) -> float:
        return len(self.wins) / len(self.games)

    @property
    def mean_guesses(self) -> float:
        """Average guesses over games that were won."""
        wins = self.wins
        return sum(len(g.guesses) for g in wins) / len(wins) if wins else float("nan")

    @property
    def worst(self) -> int | None:
        """Most guesses needed, or None if any game was lost."""
        return max(len(g.guesses) for g in self.games) if all(g.won for g in self.games) else None

    @property
    def ms_per_game(self) -> float:
        return 1000 * sum(g.seconds for g in self.games) / len(self.games)

    def distribution(self, max_guesses: int) -> Counter:
        """How many games were won in 1, 2, ... guesses; key 'X' counts losses."""
        dist = Counter({n: 0 for n in range(1, max_guesses + 1)})
        for g in self.games:
            dist[len(g.guesses) if g.won else "X"] += 1
        return dist

    def summary(self, max_guesses: int) -> dict:
        return {"agent": self.agent, "hard_mode": self.hard_mode, "games": len(self.games),
                "win_rate": self.win_rate, "mean_guesses": self.mean_guesses, "worst": self.worst,
                "ms_per_game": self.ms_per_game,
                "distribution": {str(k): v for k, v in self.distribution(max_guesses).items()}}


def play_game(solver: Solver, answer: str, max_guesses: int = 6) -> GameRecord:
    """Let `solver` play one full game with the given secret answer."""
    table = solver.table
    game = WordleGame(answer, max_guesses=max_guesses,
                      answers=table.answers, valid_guesses=frozenset(table.guess_index))
    solver.reset()
    start = time.perf_counter()
    try:
        while not game.is_over:
            guess = solver.next_guess()
            result = game.guess(guess)
            solver.update(guess, result.feedback)
    except NoCandidatesError:
        pass
    return GameRecord(answer, [r.word for r in game.history], game.is_won, time.perf_counter() - start)


_worker: dict = {}


def _init_worker(name: str, kwargs: dict, max_guesses: int, seed: int) -> None:
    _worker.update(solver=make_solver(name, **kwargs), max_guesses=max_guesses, seed=seed)


def _play_one(answer: str) -> GameRecord:
    solver = _worker["solver"]
    if isinstance(solver, RandomSolver):
        solver.rng.seed(f"{_worker['seed']}-{answer}")
    return play_game(solver, answer, _worker["max_guesses"])


def evaluate(name: str, answers: list[str], *, max_guesses: int = 6, seed: int = 0,
             hard_mode: bool | None = None, jobs: int | None = None, progress: bool = True) -> Report:
    kwargs = {} if hard_mode is None else {"hard_mode": hard_mode}
    with Pool(jobs, initializer=_init_worker, initargs=(name, kwargs, max_guesses, seed)) as pool:
        games = []
        for i, record in enumerate(pool.imap(_play_one, answers, chunksize=16), 1):
            games.append(record)
            if progress and (i % 50 == 0 or i == len(answers)):
                print(f"\r  {name:<10} {i:>5}/{len(answers)}", end="", flush=True)
    if progress:
        print()
    hard = SOLVERS[name]().hard_mode if hard_mode is None else hard_mode
    return Report(name, hard, games)


def print_summary(reports: list[Report], max_guesses: int) -> None:
    buckets = [*range(1, max_guesses + 1), "X"]
    header = (f"{'agent':<16}{'win %':>7}{'avg':>7}{'worst':>7}{'ms/game':>9}  "
              + " ".join(f"{b:>5}" for b in buckets))
    print()
    print(header)
    print("-" * len(header))
    for r in sorted(reports, key=lambda r: (-r.win_rate, r.mean_guesses)):
        dist = r.distribution(max_guesses)
        worst = str(r.worst) if r.worst is not None else "X"
        print(f"{r.label:<16}{100 * r.win_rate:>6.1f}%{r.mean_guesses:>7.3f}{worst:>7}{r.ms_per_game:>9.1f}  "
              + " ".join(f"{dist[b]:>5}" for b in buckets))
    print("\navg = mean guesses in won games; columns 1..X = games solved in that many guesses (X = lost)")


def write_csv(path: str, reports: list[Report]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["agent", "hard_mode", "answer", "won", "num_guesses", "guesses", "seconds"])
        for r in reports:
            for g in r.games:
                w.writerow([r.agent, r.hard_mode, g.answer, g.won, len(g.guesses), " ".join(g.guesses), f"{g.seconds:.5f}"])


def select_answers(split: str, limit: int | None, seed: int) -> list[str]:
    if split == "all":
        answers = list(get_table().answers)
    else:
        from .training import load_split

        train, test = load_split()
        answers = train if split == "train" else test
    if limit:
        answers = random.Random(seed).sample(answers, min(limit, len(answers)))
    return answers


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare Wordle solver agents over many games.")
    parser.add_argument("--agents", nargs="+", choices=list(SOLVERS), default=list(SOLVERS))
    parser.add_argument("--split", choices=["all", "train", "test"], default="all",
                        help="which secret words to play (train/test = the split used for the ml-* agents)")
    parser.add_argument("--limit", type=int, help="only play this many randomly chosen answers")
    parser.add_argument("--seed", type=int, default=0, help="seed for --limit sampling and the random agent")
    parser.add_argument("--max-guesses", type=int, default=6)
    parser.add_argument("--jobs", type=int, default=None, help="worker processes (default: all cores)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--hard", dest="hard", action="store_const", const=True,
                      help="play every agent in hard mode")
    mode.add_argument("--easy", dest="hard", action="store_const", const=False,
                      help="play every agent in normal mode (minimax defaults to hard)")
    parser.add_argument("--csv", help="write per-game results to this CSV file")
    parser.add_argument("--json", help="write the summary table to this JSON file")
    args = parser.parse_args(argv)

    get_table()
    answers = select_answers(args.split, args.limit, args.seed)
    print(f"Playing {len(answers)} games per agent ({args.split} answers)...")

    reports = [evaluate(name, answers, max_guesses=args.max_guesses, seed=args.seed,
                        hard_mode=args.hard, jobs=args.jobs) for name in args.agents]

    print_summary(reports, args.max_guesses)
    if args.csv:
        write_csv(args.csv, reports)
        print(f"Per-game results written to {args.csv}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"split": args.split, "games": len(answers),
                       "agents": [r.summary(args.max_guesses) for r in reports]}, f, indent=2)
        print(f"Summary written to {args.json}")


if __name__ == "__main__":
    main()
