"""Train the value models for the learned agents.

    python code/train.py               # split data, simulate games, tune + train 3 models
    python code/train.py --regenerate  # re-simulate the training positions from scratch

See code/solvers/training.py for what each step does.
"""

import argparse

from solvers.training import load_or_generate, load_split, print_report, train_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the value models used by the ml-* agents.")
    parser.add_argument("--regenerate", action="store_true", help="re-simulate games even if cached")
    parser.add_argument("--random-openers", type=int, default=2,
                        help="extra games per answer starting from a random first guess")
    parser.add_argument("--jobs", type=int, default=None, help="worker processes (default: all cores)")
    args = parser.parse_args()

    train_answers, test_answers = load_split()
    print(f"Split: {len(train_answers)} training answers, {len(test_answers)} test answers")

    opts = {"regenerate": args.regenerate, "random_openers": args.random_openers, "jobs": args.jobs}
    train = load_or_generate("train", train_answers, **opts)
    test = load_or_generate("test", test_answers, **opts)

    report = train_all(train, test, jobs=args.jobs)
    print_report(report)
    print("\nModels saved to data/models/. Next: python code/evaluate.py --split test")


if __name__ == "__main__":
    main()
