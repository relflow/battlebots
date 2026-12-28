"""The three models, as RelArena sees them."""

from __future__ import annotations

import json
import time
from functools import partial
from importlib.resources import files
from typing import Any

import numpy as np
from relarena_core.model import RelArenaModel
from relarena_core.registry import register_model, registry
from relarena_core.search_space import SearchSpace, TaskStats
from relbench.base import Database, EntityTask, Table

HOURS = 10.0


def tier(rows: int) -> str:
    """Name a task's size by its training rows alone."""
    if rows <= 0:
        raise ValueError(f"relflow needs a positive training size, got {rows!r}")
    return "small" if rows < 20_000 else "medium" if rows < 500_000 else "large"


def recipe(stats: TaskStats, *, entry: str, schema_version: int | None) -> SearchSpace:
    """Give a model's settings for a task's size."""
    rows = stats.num_train_nodes
    recipes = json.loads((files(__package__) / f"recipes/{entry}.json").read_text())
    config = recipes[tier(rows)] | {"training_rows": rows}
    if schema_version is not None:
        config["schema_version"] = schema_version
    return SearchSpace(default_overrides=config)


class RelFlow20261104(RelArenaModel):
    """relflow-2026-11-04, on relflow 0.6."""

    name = "relflow-2026-11-04"
    refit_on_full_data = True

    def fit(
        self,
        task: EntityTask,
        db: Database,
        train_table: Table,
        val_table: Table | None,
        *,
        seed: int,
        time_limit: float | None = None,
    ) -> None:
        """Derive the task's records and train on them."""
        try:
            from .november.training import fit
        except ImportError as error:
            raise ImportError(
                f"{self.name} trains on relflow 0.6, with PyTorch: "
                "pip install 'relflow-battlebots[november]'."
            ) from error

        identity = self.run_identity
        self.fitted = fit(
            task,
            db,
            train_table,
            self.config,
            seed=seed,
            time_limit=time_limit,
            phase=None if identity is None else identity.phase,
            namespace="database" if identity is None else identity.dataset,
        )

    def predict(self, task: EntityTask, db: Database, table: Table) -> np.ndarray:
        """Return one finite number or chance of yes per row."""
        from .november.training import predict

        if not hasattr(self, "fitted"):
            raise RuntimeError("Fit the relflow model before predicting.")
        return predict(self.fitted, task, db, table)


class RelFlow20261130(RelFlow20261104):
    """relflow-2026-11-30, on relflow 0.6."""

    name = "relflow-2026-11-30"

    def __init__(self, config: dict[str, Any], **kwargs: Any) -> None:
        """Set the schema's version."""
        super().__init__({**config, "schema_version": 7}, **kwargs)

    def fit(self, *args: Any, **kwargs: Any) -> None:
        """Set PyTorch's threads and kernels, then fit."""
        from .november.device import configure

        configure()
        super().fit(*args, **kwargs)


class RelFlow20261231(RelArenaModel):
    """relflow-2026-12-31, on relflow 0.8."""

    name = "relflow-2026-12-31"
    refit_on_full_data = True

    def fit(
        self,
        task: EntityTask,
        db: Database,
        train_table: Table,
        val_table: Table | None,
        *,
        seed: int,
        time_limit: float | None = None,
    ) -> None:
        """Derive the task's records and train on them."""
        import pyarrow.parquet as pq

        from .december import heads, prepare, schema, train

        seconds = 3600 * HOURS if time_limit is None else min(3600 * HOURS, time_limit)
        deadline = time.monotonic() + seconds
        identity, config = self.run_identity, self.config
        self.records = prepare.Records.fit(
            task,
            db,
            train_table,
            config,
            seed=seed,
            phase=None if identity is None else identity.phase,
            deadline=deadline,
        )
        records, chosen = self.records, config["recipe"]
        labels = pq.read_table(records.train, columns=["target"]).column(0)
        head = heads.choose(labels, chosen)
        self.fitted = train.fit(
            schema.model(records.structure, records.history, head, config),
            head,
            records.train,
            chosen,
            batch_size=config["execution"]["batch_size"],
            seed=seed,
            deadline=deadline,
        )

    def predict(self, task: EntityTask, db: Database, table: Table) -> np.ndarray:
        """Return one finite number or chance of yes per row."""
        if not hasattr(self, "fitted"):
            raise RuntimeError("Fit the relflow model before predicting.")
        if len(table) == 0:
            return np.empty(0)
        return self.fitted.predict(self.records.rows(task, db, table))


ENTRIES = (
    (RelFlow20261104, partial(recipe, entry="2026-11-04", schema_version=None)),
    (RelFlow20261130, partial(recipe, entry="2026-11-30", schema_version=7)),
    (RelFlow20261231, partial(recipe, entry="2026-12-31", schema_version=8)),
)
LATEST = "relflow-latest"

for model, space in ENTRIES:
    if model.name not in registry.names():
        register_model(search_space=space)(model)
if registry.resolve(LATEST) == LATEST:
    registry.register_alias(LATEST, RelFlow20261231.name)
