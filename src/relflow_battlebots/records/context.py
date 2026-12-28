"""Derive and materialize nested Arrow observations from harness-supplied data."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from relbench.base import Database, EntityTask, Table, TaskType

from . import derive, raw
from .targets import encode, version

if TYPE_CHECKING:
    from .history import History


@dataclass
class Context:
    """Owned DuckDB connection with stable ordinals and both cutoff views."""

    connection: duckdb.DuckDBPyConnection
    schema: dict[str, dict[str, Any]]
    sources: dict[str, str]
    cutoff: Any
    registered: dict[str, str]
    decimals: dict[str, frozenset[str]]

    @classmethod
    def open(
        cls,
        db: Database,
        cutoff: Any,
        directory: Path,
        *,
        threads: int = 8,
        memory_limit: str = "16GB",
        max_temp_directory_size: str = "64GB",
    ) -> Context:
        """Register only provided frames; never consult RelBench's raw cache."""
        if type(threads) is not int or threads < 1:
            raise ValueError("relflow DuckDB threads must be a positive integer.")
        connection = duckdb.connect(
            config={
                "threads": threads,
                "memory_limit": memory_limit,
                "temp_directory": str(directory / "spill"),
                "preserve_insertion_order": True,
            }
        )
        connection.execute("SET max_temp_directory_size = ?", [max_temp_directory_size])
        schema, sources, registered, decimals = {}, {}, {}, {}
        for index, (name, table) in enumerate(sorted(db.table_dict.items())):
            if "__source_row_id" in table.df.columns:
                connection.close()
                raise ValueError("Input column '__source_row_id' is reserved.")
            relation = f"__relflow_source_{index}"
            categorical = [
                name
                for name, dtype in table.df.dtypes.items()
                if isinstance(dtype, pd.CategoricalDtype)
            ]
            frame = table.df.copy(deep=False)
            for column in categorical:
                frame[column] = frame[column].astype(object)
            frame["__source_row_id"] = np.arange(len(frame), dtype=np.int64)
            connection.register(relation, frame)
            registered[name] = relation
            decimals[name] = frozenset(
                column
                for column, dtype, *_ in connection.execute(
                    f"DESCRIBE {relation}"
                ).fetchall()
                if dtype.startswith("DECIMAL(")
            )
            q = derive.quote
            connection.execute(f"CREATE VIEW {q(name)} AS SELECT * FROM {relation}")
            schema[name] = {
                "pkey": table.pkey_col,
                "time_col": table.time_col,
                "fkeys": {
                    column: target
                    for column, target in table.fkey_col_to_pkey_table.items()
                    if column in frame.columns
                },
            }
            if table.time_col:
                value = str(cutoff).replace("'", "''")
                sources[name] = (
                    f"(SELECT * FROM {q(name)} WHERE {q(table.time_col)} "
                    f"<= TIMESTAMP '{value}')"
                )
            else:
                sources[name] = q(name)
        return cls(connection, schema, sources, cutoff, registered, decimals)

    def freeze(self) -> None:
        """Replace timed views with their validation-censored equivalents."""
        value = str(self.cutoff).replace("'", "''")
        for name, spec in self.schema.items():
            if spec["time_col"]:
                self.connection.execute(
                    f"CREATE OR REPLACE VIEW {derive.quote(name)} AS "
                    f"SELECT * FROM {self.registered[name]} "
                    f"WHERE {derive.quote(spec['time_col'])} <= TIMESTAMP '{value}'"
                )

    def close(self) -> None:
        """Release registered frame references and temporary DuckDB storage."""
        self.connection.close()


def infer(
    context: Context,
    task: EntityTask,
    config: dict[str, Any],
    *,
    namespace: str = "database",
    anchors: pd.DataFrame | None = None,
) -> raw.Task:
    """Freeze structure from keys and validation-time column measurements."""
    schema = version(config)
    task_type = (
        "binary_classification"
        if task.task_type == TaskType.BINARY_CLASSIFICATION
        else "regression"
    )
    meta = derive.Meta(
        dataset=namespace,
        task="task",
        task_type=task_type,
        entity_table=task.entity_table,
        entity_col=task.entity_col,
        time_col=task.time_col,
        target_col=task.target_col,
        training_rows=config["training_rows"],
    )
    tables = derive.profile(context.connection, context.sources, context.schema)
    structure = derive.derive(context.connection, tables, meta, whole=schema >= 8)
    if schema < 8:
        return structure
    if anchors is None:
        raise ValueError("Schema V8 measures its fields on the training anchors.")
    structure = derive.branch_counts(derive.link_hygiene(structure, tables))
    structure = derive.drop_key_aliases(context.connection, structure, tables)
    shares = anchored_shares(context, structure, task, anchors)
    structure = derive.prune_empty(structure, shares)
    return derive.within(structure, derive.BUDGETS[derive.tier(meta.training_rows)])


def anchored_shares(
    context: Context,
    structure: raw.Task,
    task: EntityTask,
    frame: pd.DataFrame,
    *,
    sample: int = 2000,
) -> dict[tuple[str, ...], derive.Shares]:
    """Measure how full each field is on a fixed sample of the training anchors."""
    rows = frame.loc[
        frame[task.time_col] < context.cutoff, [task.entity_col, task.time_col]
    ]
    if len(rows) > sample:
        rows = rows.sample(n=sample, random_state=0)
    if not len(rows):
        return {}
    anchors = pa.table(
        {
            "__row_position": np.arange(len(rows), dtype=np.int64),
            "__entity_key": pa.Array.from_pandas(rows[task.entity_col]),
            "__as_of": pa.Array.from_pandas(rows[task.time_col]),
        }
    )
    query = raw.query(structure, history_overscan=4, decimals=context.decimals).replace(
        "read_parquet($anchors)", "__relflow_shares"
    )
    context.connection.register("__relflow_shares", anchors)
    try:
        table = context.connection.execute(
            query, {"start": 0, "stop": len(rows)}
        ).fetch_arrow_table()
    finally:
        context.connection.unregister("__relflow_shares")
    shares: dict[tuple[str, ...], derive.Shares] = {}

    def measure(
        part: raw.Task | raw.Branch,
        columns: dict[str, pa.Array],
        path: tuple[str, ...],
    ) -> None:
        names = {column.name for column in part.columns}
        names.update(c.name for lookup in part.lookups for c in lookup.columns)
        for name in names:
            values, distinct = columns[name], None
            if not len(values):
                return
            if not pa.types.is_nested(values.type):
                try:
                    distinct = pc.count_distinct(values, mode="only_valid").as_py()
                except pa.ArrowNotImplementedError:
                    pass
            filled = 1 - values.null_count / len(values)
            shares[(*path, name)] = derive.Shares(len(values), filled, distinct)
        inner = part.branches if isinstance(part, raw.Task) else part.nested
        for branch in inner:
            values = columns[branch.name]
            if not len(values):
                return
            held = pc.greater(pc.fill_null(pc.list_value_length(values), 0), 0)
            filled = pc.mean(held.cast(pa.float64())).as_py()
            shares[(*path, branch.name)] = derive.Shares(len(values), filled)
            events = pc.list_flatten(values)
            fields = {
                field.name: events.field(field.name) for field in events.type.fields
            }
            measure(branch, fields, (*path, branch.name))

    measure(
        structure,
        {name: table[name].combine_chunks() for name in table.column_names},
        (),
    )
    return shares


def materialize(
    context: Context,
    structure: raw.Task,
    task: EntityTask,
    table: Table,
    output: Path,
    *,
    labelled: bool,
    deadline: float | None = None,
    history: History | None = None,
) -> Path:
    """Write bounded chunks in the supplied task-table order, preserving nulls."""
    frame = table.df
    required = [task.entity_col, task.time_col]
    if labelled:
        required.append(task.target_col)
    if any(name not in frame for name in required):
        raise ValueError(f"Task table requires columns {required!r}.")
    if frame[required].isna().any().any():
        raise ValueError("Anchor entity, timestamp and training labels cannot be null.")
    targets = pa.Array.from_pandas(frame[task.target_col]) if labelled else None
    if targets is not None:
        if structure.target_kind is not None:
            targets = encode(targets, structure.target_kind)
        elif task.task_type == TaskType.BINARY_CLASSIFICATION:
            if not pa.types.is_boolean(targets.type):
                invalid = pc.and_(pc.not_equal(targets, 0), pc.not_equal(targets, 1))
                if pc.any(invalid).as_py():
                    raise ValueError("Binary training labels must be 0 or 1.")
            targets = pc.cast(targets, pa.bool_())
        else:
            targets = pc.cast(targets, pa.float64())
    times = frame[task.time_col]
    if history is not None:
        boundary = history.validation if labelled else history.boundary
        if history.schema >= 8:
            times = times.clip(upper=boundary)
    anchors = pa.table(
        {
            "__row_position": np.arange(len(frame), dtype=np.int64),
            "__entity_key": pa.Array.from_pandas(frame[task.entity_col]),
            "__as_of": pa.Array.from_pandas(times),
        }
    )
    context.connection.register("__relflow_anchors", anchors)
    query = raw.query(structure, history_overscan=4, decimals=context.decimals).replace(
        "read_parquet($anchors)", "__relflow_anchors"
    )
    if history is not None:
        query = history.query(query)
        history.measure(context.connection, boundary)
    writer = None
    try:
        for start in range(0, max(len(frame), 1), 8192):
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("relflow exhausted its fit budget in preparation.")
            result = context.connection.execute(
                query, {"start": start, "stop": min(start + 8192, len(frame))}
            ).fetch_arrow_table()
            if targets is not None:
                result = result.append_column(
                    "target", pc.take(targets, result["__row_position"])
                )
            if writer is None:
                writer = pq.ParquetWriter(output, result.schema)
            writer.write_table(result)
    finally:
        if writer is not None:
            writer.close()
        context.connection.unregister("__relflow_anchors")
    return output
