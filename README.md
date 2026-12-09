# AI Wordle Solver

**Developer:** Maddy Karas (CSCI 331, Section 6)

## Abstract

This project builds a faithful Python version of Wordle and uses it to compare AI agents that solve
the puzzle in as few guesses as possible. Four search and heuristic agents serve as baselines: random,
letter frequency, information gain (entropy) and minimax. Three machine-learning agents are trained
on simulated games. Each learns a value function (the expected number of guesses still needed from
a position) using ridge regression, gradient-boosted trees or a neural network (MLP). It then picks
guesses by one-step lookahead with that learned estimate. The 2,315 possible answers are split 80/20
into training and test words. Models are tuned with 5-fold grouped cross-validation, and all agents
are compared on the held-out test words by win rate, average guesses, worst case and speed.

## Results

**Gameplay on the 463 held-out test words**:

| Agent | Win % | Avg guesses | Worst |
|---|---|---|---|
| ML: ridge | 100.0 | **3.419** | 5 |
| ML: neural net | 100.0 | 3.434 | 6 |
| ML: boosted trees | 100.0 | 3.449 | 6 |
| Entropy | 100.0 | 3.464 | 6 |
| Letter frequency | 98.9 | 3.631 | lost 5 |
| Minimax (hard mode) | 99.6 | 3.651 | lost 2 |
| Random | 98.7 | 3.996 | lost 6 |

**Value models**:

| Model | Best hyperparameters (5-fold grouped CV) | Train RMSE | Test RMSE | Test R^2 |
|---|---|---|---|---|
| Predict mean (floor) | – | 0.601 | 0.615 | 0.00 |
| Ridge | degree-2 features, alpha = 10 | 0.448 | 0.464 | 0.43 |
| Boosted trees | lr 0.03, depth 3, min leaf 80 | 0.443 | 0.465 | 0.43 |
| MLP (64, 32) | alpha = 1.0, lr 0.001 | 0.451 | 0.466 | 0.43 |

**Takeaways**

- All three learned agents matched or slightly beat the entropy agent on held-out words.
- Minimax is best in the worst case: in normal mode it solved all 2,315 answers within 5 guesses.
  Hard mode costs it a few losses.
- Limitations: the value models learn from the entropy agent's own games, so lookahead can only
  improve on entropy by a little.
- Future work: multi-step lookahead, training on the learned agent's own games (iterating), and
  reinforcement learning.

## Repository layout

```
code/
  wordle/          the game: rules, feedback scoring, terminal interface
  solvers/         AI agents, features, training and evaluation
  play.py          play Wordle yourself
  solve.py         watch an agent play, or get hints for a real puzzle
  train.py         generate training data, tune and train the ML models
  evaluate.py      run agents over many games and report metrics
data/
  answers.txt, valid_words.txt   word lists (see References)
  splits/          the fixed train/test split of answer words
  training/        generated training/test positions (.npz)
  models/          trained models (.joblib) and metrics.json
```

## Agents

| Agent | Type | Idea |
|---|---|---|
| `random` | baseline | Random word that is still a possible answer. |
| `frequency` | heuristic | Possible answer whose letters are most common (overall and per position) among the remaining words. |
| `entropy` | search | Word (from all valid guesses) with the highest expected information, in bits, about the answer. |
| `minimax` | search | Word whose worst-case feedback leaves the fewest answers. Hard mode by default (every guess must fit all feedback so far). |
| `ml-linear` | learned | One-step lookahead using a ridge-regression value model. |
| `ml-boost` | learned | One-step lookahead using a gradient-boosted trees value model. |
| `ml-mlp` | learned | One-step lookahead using a neural-network (MLP) value model. |

All agents share one interface (`next_guess()` / `update(guess, feedback)`, in `code/solvers/base.py`)
and only see the feedback a human player would.

## References

- Answer list: https://gist.github.com/cfreshman/a03ef2cba789d8cf00c08f767e0fad7b
- Valid guesses: https://gist.github.com/dracos/dd0668f281e685bad51479e5acaadb93
- Libraries: NumPy, scikit-learn
