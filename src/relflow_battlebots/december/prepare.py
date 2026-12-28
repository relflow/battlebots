"""A task's records, derived from the supplied database and written to Parquet."""

from __future__ import annotations

import math
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from relbench.base import Database, EntityTask, Table, TaskType

from ..records import raw
from ..records.context import Context, infer, materialize
from ..records.history import History

POSITION = "__row_position"


@dataclass
class Records:
    """A task's structure and histories, and a folder with its training rows."""

    scratch: tempfile.TemporaryDirectory
    settings: Mapping[str, Any]
    structure: raw.Task
    history: History

    @property
    def folder(self) -> Path:
        """Where records are written."""
        return Path(self.scratch.name)

    @property
    def train(self) -> Path:
        """The training rows."""
        return self.folder / "train.parquet"

    @classmethod
    def fit(
        cls,
        task: EntityTask,
        db: Database,
        table: Table,
        config: Mapping[str, Any],
        *,
        seed: int,
        phase: str | None,
        deadline: float | None = None,
    ) -> Records:
        """Derive a phase's records, and write its training rows by ``deadline``."""
        settings, recipe = config["execution"], config["recipe"]
        scratch = tempfile.TemporaryDirectory(prefix="relarena-relflow-")
        folder, cutoff = Path(scratch.name), task.dataset.val_timestamp
        context = connect(db, cutoff, folder, settings)
        try:
            structure = infer(context, task, config, anchors=table.df)
            binary = task.task_type == TaskType.BINARY_CLASSIFICATION
            structure = replace(
                structure, target_kind="boolean" if binary else "number"
            )
            if recipe["overflow"] == "tail":
                structure = latest(structure, config["caps"])
            context.freeze()
            history = History.fit(
                context,
                task,
                table,
                structure,
                phase,
                ordinal_hurdle=False,
                number_hurdle=False,
                schema=8,
                links=recipe["links"],
            )
            history.prepare(context)
            records = cls(scratch, settings, structure, history)
            materialize(
                context,
                structure,
                task,
                shuffled(table, seed),
                records.train,
                labelled=True,
                deadline=deadline,
                history=history,
            )
        finally:
            context.close()
        return records

    def rows(self, task: EntityTask, db: Database, table: Table) -> Path:
        """Write rows to predict, in the order of ``table``."""
        path = self.folder / "predict.parquet"
        context = connect(db, self.history.boundary, self.folder, self.settings)
        try:
            context.freeze()
            self.history.prepare(context)
            return materialize(
                context,
                self.structure,
                task,
                table,
                path,
                labelled=False,
                history=self.history,
            )
        finally:
            context.close()


def connect(
    db: Database, cutoff: Any, folder: Path, settings: Mapping[str, Any]
) -> Context:
    """Open the supplied database, censored at ``cutoff`` where it is measured."""
    return Context.open(
        db,
        cutoff,
        folder,
        threads=settings["duckdb_threads"],
        memory_limit=settings["duckdb_memory_limit"],
        max_temp_directory_size=settings["duckdb_spill_limit"],
    )


def shuffled(table: Table, seed: int) -> Table:
    """Give the training rows a random order."""
    return Table(
        table.df.sample(frac=1, random_state=seed),
        table.fkey_col_to_pkey_table,
        pkey_col=table.pkey_col,
        time_col=table.time_col,
    )


def latest(structure: raw.Task, caps: Mapping[str, int]) -> raw.Task:
    """Keep as many of a list's latest records as the model reads."""

    def cut(
        branches: tuple[raw.Branch, ...], cap: int, inner: int
    ) -> tuple[raw.Branch, ...]:
        length = math.ceil(cap / 4)
        return tuple(
            replace(b, length=length, nested=cut(b.nested, inner, inner))
            for b in branches
        )

    branches = cut(structure.branches, caps["outer"], caps["inner"])
    return replace(structure, branches=branches)
