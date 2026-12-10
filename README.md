# shoplearn — Lab 08

A command-line Q-learning inventory agent for the Lab 08 assignment. It trains a policy, stores the complete learning state in a checkpoint, resumes training in a later session, evaluates a saved policy, and compares the three Lab 07 routes.

**Python version:** 3.12  
**Discount factor:** `gamma = 0.95`

## 1. Requirements

- Python 3.12
- Git (to clone the repository)

## 2. Get the project

```bash
git clone https://github.com/s23067657-cell/shoplearn-lab08.git
cd shoplearn-lab08
```

## 3. Create an environment and install dependencies

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run the commands below instead (activation is optional):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

All commands below are run from the repository root.

## 4. Train a new model

```bash
python -m shoplearn train --fee 200 --days 300 --seed 42 --out model.json
```

Arguments:

| Argument | Meaning | Allowed values |
|---|---|---|
| `--fee` | Delivery fee (`order_fixed_cost`) | Integer greater than or equal to 0 |
| `--days` | Number of additional training days in this run | Integer greater than or equal to 1 |
| `--seed` | Random seed | Integer greater than or equal to 0 |
| `--out` | Output checkpoint path | File path |
| `--resume` | Existing checkpoint to continue | Optional file path |
| `--alpha` | Initial learning rate | `(0, 1]`; default `0.5` |
| `--half-life` | Visit count controlling learning-rate decay | Greater than `0`; default `50`; `inf` is allowed |
| `--epsilon` | Probability of random exploration | `[0, 1]`; default `0.2` |

## 5. Resume training

The checkpoint contains the Q-table, visit counts, current state, environment random-generator state, agent random-generator state, settings, and total days trained. Resuming does not replay earlier days.

For example, train for 100 days:

```bash
python -m shoplearn train --fee 200 --days 100 --seed 42 --out model.json
```

Then continue for 200 more days using the same checkpoint:

```bash
python -m shoplearn train --fee 200 --days 200 --seed 42 --out model.json --resume model.json
```

This must produce the same Q-table, bit for bit, as one uninterrupted 300-day run with the same settings.

When `--resume` is used, `--fee` and `--seed` are still required and must match the checkpoint. Optional settings (`--alpha`, `--half-life`, `--epsilon`) are taken from the checkpoint; if supplied, they must match the saved values.

## 6. Evaluate a checkpoint

```bash
python -m shoplearn evaluate model.json
```

The command prints one JSON object to standard output. It includes `days_trained`, `fee`, `seed`, `score`, `optimum`, `regret`, `policy`, and `q_sha256`.

- `score` is the score of the greedy policy learned by Q-learning.
- `optimum` is the value-iteration score.
- `regret` is `optimum - score`.
- `policy` contains 11 order decisions, one for each stock level from 0 to 10.
- `q_sha256` is the SHA-256 digest of the Q-table represented as contiguous little-endian float64 values, with illegal actions represented by negative infinity.

## 7. Compare the three Lab 07 routes

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

This runs the order-up-to sweep, value iteration, and Q-learning. `--n-seeds` must be at least 2. The result is printed as one JSON object.

## 8. Run tests

Install dependencies first, then run:

```bash
python -m pytest -q
```

The tests check the learner functions against the supplied reference checks, compare Q-learning with the Lab 07 implementation, verify bit-exact resume behaviour for multiple split points, test checkpoint damage and missing files, validate command-line arguments, and check JSON outputs.

The GitHub Actions workflow runs the tests and Ruff lint check on every push using Python 3.12.

## 9. Error handling

Invalid arguments, missing checkpoints, damaged checkpoints, unsupported checkpoint versions, and resume-setting mismatches produce a short `error:` message on standard error and a non-zero exit code. The program does not print a Python traceback for these expected user errors.

## 10. Project structure

```text
shoplearn-lab08/
├── .github/
│   └── workflows/
│       └── tests.yml
├── shoplearn/
│   ├── __init__.py
│   ├── __main__.py
│   ├── checkpoint.py
│   ├── learners.py
│   └── trainer.py
├── tests/
│   └── test_shoplearn.py
├── .gitignore
├── DESIGN.md
├── README.md
├── lab08_core.py
└── requirements.txt
```

Do not commit virtual environments, caches, or generated checkpoint files.
