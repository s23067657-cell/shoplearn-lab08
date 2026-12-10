"""Save and load a Trainer as versioned, checksummed JSON."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from shoplearn.trainer import Settings, Trainer

VERSION = 1


class CheckpointError(Exception):
    """The checkpoint cannot be used."""


def _digest(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def save(trainer: Trainer, path: str) -> None:
    """Write atomically: a crash never leaves a half-written file at ``path``."""
    s = trainer.settings
    data = {
        "settings": {"fee": s.fee, "seed": s.seed, "alpha": s.alpha,
                     "half_life": str(s.half_life), "epsilon": s.epsilon},
        "days": trainer.days,
        "state": trainer.state,
        "q": np.where(trainer.mask, trainer.q, 0.0).tolist(),
        "visits": trainer.visits.tolist(),
        "agent_rng": trainer.rng.bit_generator.state,
        "env": trainer.env.get_state(),
    }
    text = json.dumps({"version": VERSION, "sha256": _digest(data), "data": data})
    handle, tmp = tempfile.mkstemp(dir=Path(path).parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            file.write(text)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def load(path: str) -> Trainer:
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        if document["version"] != VERSION:
            raise CheckpointError(f"unsupported checkpoint version: {document['version']}")
        data = document["data"]
        if document["sha256"] != _digest(data):
            raise CheckpointError(f"damaged checkpoint (checksum mismatch): {path}")
        saved = data["settings"]
        trainer = Trainer(Settings(**{**saved, "half_life": float(saved["half_life"])}))
        q = np.array(data["q"], dtype=float)
        visits = np.array(data["visits"], dtype=float)
        if q.shape != trainer.mask.shape or visits.shape != trainer.mask.shape:
            raise ValueError("wrong table shape")
        trainer.q = np.where(trainer.mask, q, -np.inf)
        trainer.visits = visits
        trainer.days = int(data["days"])
        trainer.state = int(data["state"])
        trainer.rng.bit_generator.state = data["agent_rng"]
        trainer.env.set_state(data["env"])
    except OSError as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc.strerror}") from exc
    except (ValueError, KeyError, TypeError, OverflowError, RecursionError) as exc:
        raise CheckpointError(f"damaged checkpoint: {path}") from exc
    return trainer
