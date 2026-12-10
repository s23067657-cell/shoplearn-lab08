import json

import numpy as np
import pytest

from lab08_core import (ShopParams, check_bellman_backup, check_q_learning,
                        greedy_policy, run_q_learning)
from shoplearn import checkpoint
from shoplearn.__main__ import main
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.trainer import Settings, Trainer


def train(out, days, *extra):
    return main(["train", "--fee", "200", "--seed", "3", "--days", str(days),
                 "--out", str(out), *extra])


def test_learners():
    check_bellman_backup(bellman_backup)
    check_q_learning(epsilon_greedy, q_update)


def test_matches_reference_policy():
    trainer = Trainer(Settings(fee=200, seed=3))
    trainer.train(1000)
    reference = run_q_learning(ShopParams(order_fixed_cost=200), 0.95, 1000, 3,
                               epsilon_greedy, q_update)
    ours = greedy_policy(trainer.q, trainer.mask)
    assert np.array_equal(ours.probs, reference.policy.probs)


@pytest.mark.parametrize("first", [1, 99, 100, 101, 250])
def test_resume_is_bit_exact(tmp_path, first):
    whole, part = tmp_path / "whole.json", tmp_path / "part.json"
    assert train(whole, 400) == 0
    assert train(part, first) == 0
    assert train(part, 400 - first, "--resume", str(part)) == 0
    a, b = checkpoint.load(whole), checkpoint.load(part)
    assert a.q.tobytes() == b.q.tobytes()
    assert a.days == b.days == 400


@pytest.mark.parametrize("damage", [
    lambda text: text[: len(text) // 2],
    lambda text: text.replace('"version": 1', '"version": 9'),
    lambda text: text.replace('"days": 10', '"days": 11'),
    lambda text: "[]",
])
def test_bad_checkpoint(tmp_path, capsys, damage):
    path = tmp_path / "c.json"
    train(path, 10)
    path.write_text(damage(path.read_text()))
    assert main(["evaluate", str(path)]) != 0
    assert capsys.readouterr().err.startswith("error:")


def test_missing_and_mismatch_write_nothing(tmp_path):
    saved, out = tmp_path / "c.json", tmp_path / "out.json"
    assert train(out, 5, "--resume", str(saved)) != 0
    train(saved, 5)
    assert train(out, 5, "--resume", str(saved), "--epsilon", "0.5") != 0
    assert not out.exists()


@pytest.mark.parametrize("extra", [["--alpha", "0"], ["--epsilon", "2"],
                                   ["--half-life", "nan"], ["--days", "0"]])
def test_bad_argument(tmp_path, extra):
    with pytest.raises(SystemExit) as stop:
        train(tmp_path / "c.json", 5, *extra)
    assert stop.value.code != 0


def test_json_outputs(tmp_path, capsys):
    path = tmp_path / "c.json"
    train(path, 50, "--half-life", "inf")
    assert main(["evaluate", str(path)]) == 0
    assert len(json.loads(capsys.readouterr().out)["policy"]) == 11
    assert main(["compare", "--fee", "0", "--days", "50", "--n-seeds", "2"]) == 0
    assert len(json.loads(capsys.readouterr().out)["routes"]) == 3
