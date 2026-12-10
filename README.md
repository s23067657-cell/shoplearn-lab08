# shoplearn

A Q-learning inventory agent that saves its progress and resumes exactly. Python 3.12.

## Setup
```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
## Use
```
python -m shoplearn train --fee 200 --days 2000 --seed 0 --out checkpoint.json
python -m shoplearn train --fee 200 --days 1000 --seed 0 --resume checkpoint.json --out checkpoint.json
python -m shoplearn evaluate checkpoint.json
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```
Optional for `train`: `--alpha` (0.5), `--half-life` (50, `inf` allowed), `--epsilon` (0.2).

## Tests
```
python -m pytest -q
```
