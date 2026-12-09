"""Text interface for watching the agents play, or getting help with a real puzzle.

    python code/solve.py watch --agent entropy --answer crane   # watch an agent solve a word
    python code/solve.py watch --agent minimax                   # random secret word
    python code/solve.py assist --agent entropy                  # help with today's Wordle

In assist mode the agent suggests a guess. Type the word you actually played
(or press Enter to use the suggestion), then the colors Wordle showed you,
e.g. "GY--G" (G = green, Y = yellow, - = gray).
"""

import argparse
import random

from wordle import WordleGame, feedback_from_string, feedback_to_string
from wordle.cli import render_board, render_row

from . import SOLVERS, get_table, make_solver
from .base import NoCandidatesError


def _show_candidates(solver, limit: int = 12) -> str:
    words = solver.remaining_words()
    shown = ", ".join(words[:limit]) + (", ..." if len(words) > limit else "")
    return f"{len(words)} possible answer{'s' if len(words) != 1 else ''}: {shown}"


def watch(agent: str, answer: str | None, hard: bool | None, max_guesses: int, seed: int | None) -> None:
    table = get_table()
    kwargs = {"table": table} if hard is None else {"table": table, "hard_mode": hard}
    solver = make_solver(agent, **kwargs)
    game = WordleGame(answer, max_guesses=max_guesses, answers=table.answers,
                      valid_guesses=frozenset(table.guesses), rng=random.Random(seed))

    print(f"Agent: {solver.name}{' (hard mode)' if solver.hard_mode else ''} - {solver.description}")
    print(f"Secret word: {game.answer.upper()}\n")
    print(_show_candidates(solver))
    while not game.is_over:
        guess = solver.next_guess()
        result = game.guess(guess)
        solver.update(guess, result.feedback)
        print(f"\n{render_row(guess, result.feedback)}")
        if not result.is_correct:
            print(_show_candidates(solver))

    print()
    print(render_board(game))
    print(f"\n{'Solved' if game.is_won else 'Failed'} in {game.guesses_made}/{game.max_guesses}.")


def assist(agent: str, hard: bool | None) -> None:
    table = get_table()
    kwargs = {"table": table} if hard is None else {"table": table, "hard_mode": hard}
    solver = make_solver(agent, **kwargs)
    print(f"Agent: {solver.name} - {solver.description}")
    print("Enter the feedback as 5 characters: G = green, Y = yellow, - = gray. Ctrl+C to quit.\n")

    try:
        while True:
            try:
                suggestion = solver.next_guess()
            except NoCandidatesError:
                print("No word in the answer list fits that feedback - double-check what you entered.")
                return
            print(f"Suggested guess: {suggestion.upper()}   ({_show_candidates(solver, 6)})")

            word = input("  Word you played [Enter = suggestion]: ").strip().lower() or suggestion
            if word not in table.guess_index:
                print("  ! not in the word list")
                continue
            try:
                feedback = feedback_from_string(input("  Feedback: "))
                if len(feedback) != 5:
                    raise ValueError("feedback must be 5 characters")
            except ValueError as e:
                print(f"  ! {e}")
                continue

            print(f"  {render_row(word, feedback)}\n")
            if feedback_to_string(feedback) == "GGGGG":
                print(f"Solved in {len(solver.history) + 1}!")
                return
            solver.update(word, feedback)
    except (EOFError, KeyboardInterrupt):
        print()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Watch an AI agent play Wordle, or get hints.")
    sub = parser.add_subparsers(dest="mode", required=True)

    for name, help_text in (("watch", "watch an agent solve a word"),
                            ("assist", "get suggestions for a puzzle you are playing")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--agent", choices=list(SOLVERS), default="entropy")
        mode = p.add_mutually_exclusive_group()
        mode.add_argument("--hard", dest="hard", action="store_const", const=True,
                          help="force hard mode (guesses must fit all feedback)")
        mode.add_argument("--easy", dest="hard", action="store_const", const=False,
                          help="force normal mode")
        if name == "watch":
            p.add_argument("--answer", help="secret word (random if omitted)")
            p.add_argument("--max-guesses", type=int, default=6)
            p.add_argument("--seed", type=int)

    args = parser.parse_args(argv)
    if args.mode == "watch":
        watch(args.agent, args.answer, args.hard, args.max_guesses, args.seed)
    else:
        assist(args.agent, args.hard)


if __name__ == "__main__":
    main()
