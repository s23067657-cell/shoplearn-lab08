# Design notes — shoplearn

## 1. What the program remembers and what it recomputes

| Information | Saved or recomputed | Reason |
|---|---|---|
| Q-table | Saved | It contains the values learned so far. |
| Visit counts | Saved | The learning-rate schedule depends on how often each state-action pair was visited. |
| Agent random-generator state | Saved | Future exploration choices must continue the same random stream. |
| Environment state | Saved | The next stock, day in the episode, and demand random-generator state determine the next transition. |
| Settings and total trained days | Saved | They are needed to validate resume arguments and report the training progress. |
| Legal-action mask and shop parameters | Recomputed | They are determined by the saved delivery fee and the supplied shop model. |
| Score, optimum, policy, and hash | Recomputed | They can be calculated from the saved Q-table and shop definition. |

The checkpoint stores the state needed for the next training step. It does not replay previous days. This is necessary for a resumed run to match an uninterrupted run bit for bit.

## 2. Tools and storage choices

| Item | Choice | Alternative | Reason |
|---|---|---|---|
| Programming language | Python 3.12 | Other Python versions | Python 3.12 is the version specified by the assignment. |
| Numerical arrays | NumPy | Plain Python lists | NumPy supports the Q-table and transition calculations efficiently. |
| Checkpoint format | Versioned JSON with SHA-256 checksum | Pickle | JSON is readable and does not execute code when loaded; the checksum detects accidental changes. |
| Atomic checkpoint write | Temporary file followed by `os.replace` | Writing directly to the destination | Replacing the destination only after the temporary file is complete reduces the chance of leaving a partial checkpoint. |
| Command-line interface | `argparse` | Click | `argparse` is included in the Python standard library and is sufficient for the three required commands. |
| Tests | `pytest` | `unittest` | Pytest makes parameterized resume and failure tests concise. |
| Linting | Ruff | Flake8 | Ruff provides a fast, single-tool style check in CI. |
| Dependency pinning | `requirements.txt` with exact versions | Unpinned requirements | Exact versions make the environment more reproducible. |
| Continuous integration | GitHub Actions | Manual local testing only | The workflow automatically runs checks on each push. |

## 3. Training design

`shoplearn/learners.py` contains the three learner functions required by the assignment:

- `bellman_backup` computes the one-step value-iteration backup and marks illegal actions as negative infinity.
- `epsilon_greedy` chooses a legal random action with probability epsilon and otherwise chooses the best legal action.
- `q_update` applies the one-step Q-learning update using the best legal value in the next state.

`shoplearn/trainer.py` owns the training loop. It uses separate random streams for the shop demand and agent exploration, matching the supplied Lab 07 reference implementation. It also preserves the environment's demand stream when a 100-day episode ends.

## 4. Checkpoint and error handling

`shoplearn/checkpoint.py` writes a version number, the saved training state, and a SHA-256 checksum. It writes to a temporary file in the destination directory and then atomically replaces the destination. Loading verifies the version and checksum before restoring the trainer.

The command-line interface reports expected user errors with a concise `error:` message and a non-zero exit status. It does not expose a traceback for missing or invalid checkpoint files, invalid arguments, or incompatible resume settings.

| Failure | Expected behaviour | Test coverage |
|---|---|---|
| Missing checkpoint | Short error message and non-zero exit | `test_missing_and_mismatch_write_nothing` |
| Truncated, altered, or unsupported checkpoint | Short error message and non-zero exit | `test_bad_checkpoint` |
| Resume settings do not match | Short error message; output is not written | `test_missing_and_mismatch_write_nothing` |
| Argument outside its allowed range | Argument error and non-zero exit | `test_bad_argument` |
| Training split into multiple sessions | Same Q-table as one uninterrupted run | `test_resume_is_bit_exact` |

A limitation is that simultaneous processes writing to the same checkpoint are not coordinated by a lock. The last successful replacement wins.

## 5. Testing and automation

The test suite calls the supplied `check_bellman_backup` and `check_q_learning` checks. It also compares the learner's policy with the Lab 07 reference, checks bit-exact resume behaviour at several split points, tests invalid and damaged checkpoints, and validates the JSON output of `evaluate` and `compare`.

`.github/workflows/tests.yml` runs on every push. It installs the pinned dependencies using Python 3.12, runs Ruff, and runs pytest.

## 6. AI-use declaration

AI assistance must be disclosed accurately. The initial project documentation records Claude as a tool used to draft the package, tests, workflow, requirements, README, and design notes; `lab08_core.py` was supplied by the instructor. ChatGPT (OpenAI) was also used to review the repository against the assignment requirements and to prepare this revised README and DESIGN document. The student is responsible for reviewing the final code, understanding every submitted line, and correcting this declaration if the list of tools or their contributions is incomplete or inaccurate.
