"""Fit relflow on a task's records, and predict from them."""

from __future__ import annotations

import logging
import math
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .engine import rf, settle
from .heads import Head
from .prepare import POSITION

logger = logging.getLogger(__name__)

SHARE = 0.1
MOST = 4096
TOGETHER = 512


@dataclass(frozen=True)
class Stop:
    """When a fit ends."""

    patience: int = 6
    least: float = 0.03
    sure: float = 0.85


def watched_rows(path: Path) -> pa.Table:
    """Read the first of the training rows, numbered anew."""
    file = pq.ParquetFile(path)
    count = min(MOST, math.ceil(SHARE * file.metadata.num_rows))
    parts: list[pa.RecordBatch] = []
    for batch in file.iter_batches(batch_size=count):
        parts.append(batch.slice(0, count))
        count -= len(parts[-1])
        if not count:
            break
    table = pa.Table.from_batches(parts).combine_chunks()
    places = pa.array(np.arange(len(table), dtype=np.int64))
    return table.set_column(table.schema.get_field_index(POSITION), POSITION, places)


def entropy(chances: np.ndarray) -> float:
    """Average the entropy of distributions, one a row."""
    logs = np.log(np.clip(chances, 1e-12, 1.0))
    return float(-(chances * logs).sum(axis=1).mean())


@dataclass
class Fitted:
    """The averaged weights of every half pass of a fit."""

    head: Head
    folder: tempfile.TemporaryDirectory
    models: list[Path] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)
    entropies: list[float] = field(default_factory=list)
    stopped: str = "every pass"

    def read(self, data: str | pa.Table, models: list[Path] | None = None) -> Any:
        """Average what the head reads of each row, in the order of its position."""
        models = models or self.models
        total: Any = 0.0
        for path in models:
            model = rf.load(path)
            frame = model.predict(data, retain=[POSITION], batch_size=TOGETHER)
            frame = frame.to_arrow()
            order = np.argsort(frame[POSITION].to_numpy())
            total = total + self.head.read(frame["target"].combine_chunks())[order]
        return total / len(models)

    def predict(self, path: Path) -> np.ndarray:
        """Answer every row, in the order of the table it was made from."""
        return self.head.answer(self.read(str(path)))


class Rule(rf.Callback):
    """Keep a fit's averaged weights, and end it."""

    def __init__(
        self,
        fitted: Fitted,
        stop: Stop,
        rows: pa.Table,
        half: int,
        deadline: float | None,
    ) -> None:
        """Watch a fit whose half pass takes ``half`` steps."""
        self.fitted, self.stop, self.rows = fitted, stop, rows
        self.half, self.deadline = half, deadline
        self.step = self.kept = 0
        self.ended = False

    def end(self, why: str) -> None:
        """End the fit after this step."""
        if not self.ended:
            self.ended, self.fitted.stopped = True, why

    def on_checkpoint(self, path: Path) -> None:
        """Keep the averaged weights."""
        fitted = self.fitted
        if fitted.models and self.step - self.kept < self.half / 2:
            return
        self.kept = self.step
        kept = Path(fitted.folder.name) / f"{len(fitted.models) + 1}.rf"
        rf.load(path).save(kept)
        fitted.models.append(kept)
        if fitted.head.spread is not None:
            read = fitted.read(self.rows, [kept])
            fitted.entropies.append(entropy(fitted.head.spread(read)))
            if fitted.entropies[-1] <= self.stop.sure * fitted.entropies[0]:
                self.end("sure answers")

    def on_step(self, update: dict[str, Any]) -> bool | None:
        """End the fit, or go on."""
        self.step = update["step"]
        if self.deadline is not None and time.monotonic() > self.deadline:
            self.end("out of time")
        return False if self.ended else None

    def on_epoch(self, report: dict[str, Any]) -> bool | None:
        """End the fit, or go on."""
        losses, patience = self.fitted.losses, self.stop.patience
        losses.append(report["loss"])
        last = losses[-patience - 1 :]
        if len(last) > patience and max(last) - min(last) < self.stop.least * max(last):
            self.end("flat")
        return False if self.ended else None


def fit(
    model: rf.Model,
    head: Head,
    path: Path,
    recipe: Mapping[str, Any],
    *,
    batch_size: int,
    seed: int,
    deadline: float | None = None,
) -> Fitted:
    """Fit a model on the records at ``path``, for at most the recipe's passes."""
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("relflow exhausted its fit budget before training began.")
    device = settle("auto")
    if device == "cpu":
        logger.warning("Found no GPU. The larger tasks take days on a CPU.")
    fitted = Fitted(head, tempfile.TemporaryDirectory(prefix="relarena-relflow-"))
    steps = math.ceil(pq.ParquetFile(path).metadata.num_rows / batch_size)
    half = max(1, steps // 2)
    rule = Rule(fitted, Stop(), watched_rows(path), half, deadline)
    with tempfile.TemporaryDirectory(prefix="relarena-relflow-") as folder:
        model.fit(
            rf.Data(str(path)),
            epochs=recipe["passes"],
            batch_size=batch_size,
            learning_rate=recipe["learning_rate"],
            weight_decay=recipe["weight_decay"],
            clip=recipe["gradient_clip_val"],
            average=recipe["ema_decay"],
            seed=seed,
            device=device,
            callbacks=[rule],
            checkpoint=rf.Checkpoint(path=folder, every=half),
        )
    halves, losses = len(fitted.models), fitted.losses
    logger.info("%s: %d half passes, ended by: %s", device, halves, fitted.stopped)
    logger.info("Training loss by pass: %s", losses)
    return fitted
