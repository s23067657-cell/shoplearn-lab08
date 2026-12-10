"""Command line: train, evaluate, compare."""

import argparse
import hashlib
import json
import sys

import numpy as np

from lab08_core import (ShopParams, compare_strategies, greedy_policy,
                        run_value_iteration, score_policy)
from shoplearn import checkpoint
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.trainer import GAMMA, Settings, Trainer


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, f"error: {message}\n")


def bounded(kind, check, rule):
    """Build an argparse type that converts and range-checks a value."""
    def convert(text):
        try:
            value = kind(text)
        except ValueError:
            value = None
        if value is None or not check(value):
            raise argparse.ArgumentTypeError(f"must be {rule}, got {text!r}")
        return value
    return convert


natural = bounded(int, lambda x: x >= 0, "an integer >= 0")
positive = bounded(int, lambda x: x >= 1, "an integer >= 1")


def build_parser() -> Parser:
    parser = Parser(prog="shoplearn", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", allow_abbrev=False)
    train.add_argument("--fee", type=natural, required=True)
    train.add_argument("--days", type=positive, required=True)
    train.add_argument("--seed", type=natural, required=True)
    train.add_argument("--out", required=True)
    train.add_argument("--resume")
    train.add_argument("--alpha", type=bounded(float, lambda x: 0 < x <= 1, "in (0, 1]"))
    train.add_argument("--half-life", type=bounded(float, lambda x: x > 0, "> 0"))
    train.add_argument("--epsilon", type=bounded(float, lambda x: 0 <= x <= 1, "in [0, 1]"))

    commands.add_parser("evaluate", allow_abbrev=False).add_argument("file")

    compare = commands.add_parser("compare", allow_abbrev=False)
    compare.add_argument("--fee", type=natural, required=True)
    compare.add_argument("--days", type=positive, required=True)
    compare.add_argument("--n-seeds", required=True,
                         type=bounded(int, lambda x: x >= 2, "an integer >= 2"))
    return parser


def train(args) -> None:
    names = ("fee", "seed", "alpha", "half_life", "epsilon")
    given = {n: getattr(args, n) for n in names if getattr(args, n) is not None}
    if args.resume is None:
        trainer = Trainer(Settings(**given))
    else:
        trainer = checkpoint.load(args.resume)
        for name, value in given.items():
            saved = getattr(trainer.settings, name)
            if value != saved:
                flag = name.replace("_", "-")
                raise ValueError(f"--{flag} {value} does not match the checkpoint ({saved})")
    trainer.train(args.days)
    checkpoint.save(trainer, args.out)


def evaluate(args) -> None:
    t = checkpoint.load(args.file)
    policy = greedy_policy(t.q, t.mask)
    score = score_policy(t.params, policy, GAMMA)
    optimum = run_value_iteration(t.params, GAMMA, bellman_backup).score
    table = np.ascontiguousarray(t.q, dtype="<f8")
    print(json.dumps({
        "days_trained": t.days, "fee": t.settings.fee, "seed": t.settings.seed,
        "score": score, "optimum": optimum, "regret": optimum - score,
        "policy": np.where(t.mask, t.q, -np.inf).argmax(axis=1).tolist(),
        "q_sha256": hashlib.sha256(table.tobytes()).hexdigest(),
    }))


def compare(args) -> None:
    result = compare_strategies(
        ShopParams(order_fixed_cost=args.fee), GAMMA, backup=bellman_backup,
        choose_action=epsilon_greedy, update=q_update, q_steps=args.days,
        seeds=tuple(range(args.n_seeds)))
    print(json.dumps({"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
                      "optimum": result.optimum, "routes": result.rows()}))


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        {"train": train, "evaluate": evaluate, "compare": compare}[args.command](args)
    except (checkpoint.CheckpointError, ValueError, ArithmeticError,
            OSError, RuntimeError, MemoryError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
