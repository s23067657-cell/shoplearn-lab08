# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved or recomputed | Why |
|---|---|---|
| Q table, visit counts | saved | the learned values and the step-size schedule depend on them |
| Agent and demand RNG states | saved | the next random draws must be the same |
| Stock, day of episode | saved | training may stop in the middle of an episode |
| Settings, total days | saved | needed to check a resume and to report |
| Mask, shop parameters | recomputed | follow from the fee |
| Score, optimum, policy | recomputed | follow from Q and the shop |

Replaying from fee, seed and days would cost time proportional to all earlier days, and any change
in the learner code or NumPy's random stream would silently give a different table.

## 2. Tools and storage

| Item | Choice | Alternative | Why |
|---|---|---|---|
| Checkpoint | JSON with version and SHA-256 | pickle | readable, loading runs no code, damage is detected |
| Command line | argparse | click | standard library, enough for three commands |
| Tests | pytest | unittest | parametrised cases are short |
| Pinning | requirements.txt with `==` | uv | works with plain pip |
| CI | GitHub Actions | GitLab CI | built into the repository host |

## 3. Failure behaviour

| Failure | What happens | Test |
|---|---|---|
| Missing checkpoint | message, non-zero exit | test_missing_and_mismatch_write_nothing |
| Truncated, altered or unknown version | message, non-zero exit | test_bad_checkpoint |
| Settings mismatch | message, nothing written | test_missing_and_mismatch_write_nothing |
| Argument out of range | message, exit 2 | test_bad_argument |

Not handled: two runs writing the same file at once; the last one wins. A lock file would fix it.

## 4. AI-use declaration

I used Claude (Anthropic). It produced drafts of all files in this repository except the supplied
`lab08_core.py`: the package (including the three learner functions), tests, CI workflow,
requirements, README and this document.
