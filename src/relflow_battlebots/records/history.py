"""Outcome histories, aggregates and indexes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pandas as pd
import pyarrow as pa
from relbench.base import EntityTask, Table, TaskType

from . import derive, raw, targets
from .derive import quote

if TYPE_CHECKING:
    from ..november.hurdle import Bins, Hurdle
    from .context import Context


SPANS = {"horizon": 1, "four_horizons": 4}


@dataclass(frozen=True)
class Events:
    """One dated relation, and the names of what is measured of its rows."""

    table: str
    entity: str
    through: tuple[str, str] | None
    counts: tuple[str, ...]
    days: tuple[str, ...]
    links: tuple[tuple[str, tuple[str, ...]], ...]
    means: tuple[tuple[str, tuple[str, ...]], ...]
    yes: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Cohort:
    """One declared foreign-key path connecting entities through a shared key."""

    table: str
    entity: str
    group: str
    group_table: str
    support: str
    mean: str


@dataclass
class History:
    """Frozen fitting labels, feature names and phase-specific visibility clocks."""

    labels: pa.Table
    root: str
    horizon: pd.Timedelta
    origin: pd.Timestamp
    validation: pd.Timestamp
    boundary: pd.Timestamp
    history: str
    elapsed: str
    events: list[Events]
    cohorts: list[Cohort]
    hurdle: Hurdle | Bins | None
    outcome_mean: str
    schema: int = 7

    @classmethod
    def fit(
        cls,
        ctx: Context,
        task: EntityTask,
        train: Table,
        structure: raw.Task,
        phase: str | None,
        *,
        ordinal_hurdle: bool = True,
        number_hurdle: bool = True,
        bins: int | None = None,
        schema: int = 7,
        links: int = 1,
    ) -> History:
        """Derive paths from declared keys and store only harness-supplied labels."""
        if type(ordinal_hurdle) is not bool or type(number_hurdle) is not bool:
            raise ValueError("ordinal_hurdle and number_hurdle must be booleans.")
        root = task.entity_table
        validation = pd.Timestamp(task.dataset.val_timestamp)
        frame = train.df[[task.entity_col, task.time_col, task.target_col]].copy(
            deep=False
        )
        frame.columns = ["entity", "anchor", "value"]
        if frame.isna().any().any() or frame.duplicated(["entity", "anchor"]).any():
            raise ValueError(
                "Outcome history needs one non-null label per entity and anchor."
            )
        horizon = pd.Timedelta(task.timedelta)
        if pd.isna(horizon) or horizon <= pd.Timedelta(0):
            raise ValueError("Outcome availability requires a positive task horizon.")
        if phase is None:
            phase = "outer" if (frame.anchor >= validation).any() else "inner"
        if phase not in {"inner", "outer"}:
            raise ValueError(f"Unknown outcome history split phase {phase!r}.")
        boundary = (
            validation
            if phase == "inner"
            else pd.Timestamp(task.dataset.test_timestamp)
        )
        frame["known_at"] = frame.anchor + horizon
        if (frame.known_at > boundary).any():
            raise ValueError(
                "A supplied fitting outcome matures after this split's boundary."
            )
        if structure.target_kind is None:
            raise ValueError("Outcome history requires an inferred scalar target kind.")
        value = targets.encode(pa.Array.from_pandas(frame.value), structure.target_kind)
        labels = pa.Table.from_pandas(
            frame.drop(columns="value"), preserve_index=False
        ).append_column("value", value)
        fitting = value.to_numpy(zero_copy_only=False)
        regression = task.task_type == TaskType.REGRESSION
        if regression and bins is not None:
            from ..november.hurdle import Bins

            hurdle = Bins.fit(fitting, bins)
        elif regression and (
            ordinal_hurdle if structure.target_kind == "ordinal" else number_hurdle
        ):
            from ..november.hurdle import Hurdle

            hurdle = Hurdle.fit(fitting, target_kind=structure.target_kind)
        else:
            hurdle = None

        names = derive.Names()
        names.used.update(raw.model(structure)["fields"])
        history, elapsed = names.take("prior_outcomes"), names.take("anchor_elapsed")
        events = [
            measure(ctx, structure, names, schema, links, *relation)
            for relation in relations(ctx, root, links)
        ]
        cohorts = []
        for table, spec in sorted(ctx.schema.items()):
            keys = spec["fkeys"]
            incoming = sorted(
                column for column, related in keys.items() if related == root
            )
            entity_keys = [spec["pkey"]] if table == root else incoming
            for entity in entity_keys:
                for group, related in sorted(keys.items()):
                    if group == entity or not ctx.schema.get(related, {}).get("pkey"):
                        continue
                    prefix = f"peers_{table}_{derive.stem(entity)}_{derive.stem(group)}"
                    cohorts.append(
                        Cohort(
                            table,
                            entity,
                            group,
                            related,
                            names.take(prefix + "_count"),
                            names.take(prefix + "_mean"),
                        )
                    )
        return cls(
            labels,
            root,
            horizon,
            frame.anchor.min(),
            validation,
            boundary,
            history,
            elapsed,
            events,
            cohorts,
            hurdle,
            names.take("prior_outcomes_mean"),
            schema,
        )

    def inputs(self) -> list[str]:
        """Root field names derived from fitting labels and related-event aggregates."""
        names = [self.history, self.elapsed, self.outcome_mean]
        for events in self.events:
            names.extend((*events.counts, *events.days))
            for _, measured in (*events.links, *events.means):
                names.extend(measured)
        for cohort in self.cohorts:
            names.extend((cohort.support, cohort.mean))
        return names

    def fields(self, structure: raw.Task) -> dict:
        """Bind the SQL projections to scalar and repeated model fields."""
        fields = {
            self.elapsed: {
                "type": "duration",
                "query": "as_of",
                "start": self.origin.isoformat(),
                "granularity": "days",
            },
            self.history: {
                "type": "branch",
                "length": None,
                "overflow": None,
                "fields": {
                    "value": {"type": structure.target_kind},
                    "age": {
                        "type": "duration",
                        "query": ["known_at", "../as_of"],
                        "granularity": "days",
                    },
                },
            },
            self.outcome_mean: {"type": "number"},
        }
        for events in self.events:
            measured = [(*events.counts, *events.days)]
            measured += [names for _, names in (*events.links, *events.means)]
            fields.update({name: {"type": "number"} for name in sum(measured, ())})
        for cohort in self.cohorts:
            fields.update(
                {cohort.mean: {"type": "number"}, cohort.support: {"type": "number"}}
            )
        if self.hurdle:
            fields["target"] = self.hurdle.field()
        return fields

    def prepare(self, ctx: Context) -> None:
        """Build the event and outcome timelines once per database connection."""
        con = ctx.connection
        con.execute("CREATE SCHEMA relflow_history")
        con.from_arrow(self.labels).to_table("relflow_history.labels")
        con.execute("""CREATE TABLE relflow_history.history AS
            SELECT entity, list(struct_pack(value := value, known_at := known_at)
                                ORDER BY known_at) AS outcomes
            FROM relflow_history.labels GROUP BY entity""")
        con.execute("""CREATE TABLE relflow_history.told AS
            SELECT DISTINCT entity, known_at AS t FROM relflow_history.labels""")
        for i, events in enumerate(self.events):
            self.prepare_events(ctx, i, events)
        for i, cohort in enumerate(self.cohorts):
            self.prepare_cohort(ctx, i, cohort)

    def prepare_events(self, ctx: Context, i: int, events: Events) -> None:
        """Measure an entity's related rows up to each time."""
        spec, root = ctx.schema[events.table], ctx.schema[self.root]
        source, holder = f"{quote(events.table)} edge", "edge"
        clocks = [f"edge.{quote(spec['time_col'])}"]
        if events.through is not None:
            table, key = events.through
            between, holder = ctx.schema[table], "between"
            source += f" JOIN {quote(table)} between"
            source += f" ON edge.{quote(key)} = between.{quote(between['pkey'])}"
            if between["time_col"]:
                clocks.append(f"between.{quote(between['time_col'])}")
        entity = f"{holder}.{quote(events.entity)}"
        source += f" JOIN {quote(self.root)} r ON {entity} = r.{quote(root['pkey'])}"
        if root["time_col"]:
            clocks.append(f"r.{quote(root['time_col'])}")
        there = f"greatest({', '.join(clocks)})"

        each, moment = [f"{entity} AS entity", f"{there} AS t"], ["count(*) AS n"]
        upto = [f"CAST(sum({x}) OVER w AS BIGINT) AS {x}" for x in ("n", "day")]
        for j, (key, _) in enumerate(events.links):
            link = f"edge.{quote(key)}"
            each.append(
                f"CAST({link} IS NOT NULL AND row_number() OVER ("
                f"PARTITION BY {entity}, {link} ORDER BY {there}) = 1 AS INTEGER)"
                f" AS k{j}"
            )
            moment.append(f"sum(k{j}) AS k{j}")
            upto.append(f"CAST(sum(k{j}) OVER w AS BIGINT) AS k{j}")
        yes = dict(events.yes)
        for j, (column, _) in enumerate(events.means):
            value = f"edge.{quote(column)}"
            value += f" = {yes[column]}" if column in yes else ""
            value = f"CAST({value} AS DOUBLE)"
            each.append(f"CASE WHEN isfinite({value}) THEN {value} END AS v{j}")
            moment.extend([f"sum(v{j}) AS s{j}", f"count(v{j}) AS n{j}"])
            upto.extend([f"sum(s{j}) OVER w AS s{j}", f"sum(n{j}) OVER w AS n{j}"])
        valid = " AND ".join(f"{clock} IS NOT NULL" for clock in clocks)
        ctx.connection.execute(f"""CREATE TABLE relflow_history.events_{i} AS
            WITH rows AS (SELECT {", ".join(each)} FROM {source} WHERE {valid}),
            ticks AS (SELECT entity, t, {", ".join(moment)} FROM rows GROUP BY 1, 2),
            days AS (
                SELECT *, CAST(date_trunc('day', t) IS DISTINCT FROM
                               lag(date_trunc('day', t)) OVER w AS INTEGER) AS day
                FROM ticks WINDOW w AS (PARTITION BY entity ORDER BY t))
            SELECT entity, t, {", ".join(upto)} FROM days
            WINDOW w AS (PARTITION BY entity ORDER BY t)""")

    def prepare_cohort(self, ctx: Context, i: int, path: Cohort) -> None:
        """Add up each group's latest known labels, up to each time."""
        con = ctx.connection
        root_spec, other = ctx.schema[self.root], ctx.schema[path.group_table]
        source = f"{quote(path.table)} edge"
        entity, group = f"edge.{quote(path.entity)}", f"edge.{quote(path.group)}"
        endpoints = [("edge", ctx.schema[path.table]), ("peer", other)]
        if path.table != self.root:
            root_pk = quote(root_spec["pkey"])
            source += f" JOIN {quote(self.root)} r ON r.{root_pk} = {entity}"
            endpoints.append(("r", root_spec))
        peer_pk = quote(other["pkey"])
        source += f" JOIN {quote(path.group_table)} peer ON peer.{peer_pk} = {group}"
        clocks = [
            f"{alias}.{quote(spec['time_col'])}"
            for alias, spec in endpoints
            if spec["time_col"]
        ]
        available = (
            "greatest(" + ", ".join(clocks) + ")" if clocks else "TIMESTAMP '-infinity'"
        )
        valid = " AND ".join(f"{c} IS NOT NULL" for c in clocks) or "TRUE"
        columns = "1, 2, 3"
        if self.schema < 8:
            group, columns = f"min({group})", "1, 2"
        con.execute(f"""CREATE TABLE relflow_history.members_{i} AS
            SELECT {entity} AS entity, {available} AS t, {group} AS cohort
            FROM {source} WHERE {valid} GROUP BY {columns}""")
        con.execute(f"""CREATE TABLE relflow_history.links_{i} AS
            SELECT DISTINCT entity, t FROM relflow_history.members_{i}""")
        con.execute(
            f"""CREATE TABLE relflow_history.donors_{i} AS
                WITH labels AS (
                    SELECT entity, known_at AS t, least(anchor, ?) AS visible,
                           CAST(value AS DOUBLE) AS amount,
                           lead(known_at) OVER (
                               PARTITION BY entity ORDER BY known_at) AS until
                    FROM relflow_history.labels)
                SELECT l.entity, l.t, l.until, l.amount, m.cohort
                FROM labels l ASOF JOIN relflow_history.links_{i} k
                    ON l.entity = k.entity AND l.visible >= k.t
                JOIN relflow_history.members_{i} m
                    ON m.entity = k.entity AND m.t = k.t""",
            [self.validation],
        )
        con.execute(f"""CREATE TABLE relflow_history.totals_{i} AS
            WITH deltas AS (
                SELECT cohort, t, amount AS delta, 1 AS n
                FROM relflow_history.donors_{i} UNION ALL
                SELECT cohort, until, -amount, -1
                FROM relflow_history.donors_{i} WHERE until IS NOT NULL),
            ticks AS (
                SELECT cohort, t, sum(delta) AS delta, sum(n) AS n
                FROM deltas GROUP BY 1, 2)
            SELECT cohort, t, sum(delta) OVER w AS total,
                   CAST(sum(n) OVER w AS BIGINT) AS n
            FROM ticks WINDOW w AS (PARTITION BY cohort ORDER BY t)""")

    def measure(self, con: Any, boundary: pd.Timestamp) -> None:
        """Count and average the related rows and the peers' labels of every anchor."""
        micros = round(self.horizon.total_seconds() * 1_000_000)
        starts = ", ".join(
            f"least(__as_of - to_microseconds({many * micros}), visible) AS {span}"
            for span, many in SPANS.items()
        )
        con.execute(
            f"""CREATE OR REPLACE TABLE relflow_history.asked AS
                SELECT __row_position, __entity_key AS entity,
                       least(__as_of, $boundary) AS visible, {starts}
                FROM __relflow_anchors""",
            {"boundary": boundary},
        )
        tables = []
        for i, events in enumerate(self.events):
            tables.append(f"relflow_history.related_{i}")
            joins = " ".join(
                f"ASOF LEFT JOIN relflow_history.events_{i} e{k} "
                f"ON a.entity = e{k}.entity AND a.{start} >= e{k}.t"
                for k, start in enumerate(("visible", *SPANS))
            )
            con.execute(f"""CREATE OR REPLACE TABLE {tables[-1]} AS
                SELECT a.__row_position, {", ".join(measured(events))}
                FROM relflow_history.asked a {joins}""")
        for i, path in enumerate(self.cohorts):
            con.execute(f"""CREATE OR REPLACE TABLE relflow_history.linked_{i} AS
                SELECT a.*, k.t AS link, o.t AS own FROM relflow_history.asked a
                ASOF JOIN relflow_history.links_{i} k
                    ON a.entity = k.entity AND a.visible >= k.t
                ASOF LEFT JOIN relflow_history.told o
                    ON a.entity = o.entity AND a.visible >= o.t""")
            con.execute(f"""CREATE OR REPLACE TABLE relflow_history.grouped_{i} AS
                SELECT a.*, m.cohort FROM relflow_history.linked_{i} a
                JOIN relflow_history.members_{i} m
                    ON m.entity = a.entity AND m.t = a.link""")
            tables.append(f"relflow_history.peers_{i}")
            con.execute(f"""CREATE OR REPLACE TABLE {tables[-1]} AS
                WITH sums AS (
                    SELECT a.__row_position,
                           sum(g.total - coalesce(d.amount, 0)) AS total,
                           sum(g.n - CASE WHEN d.entity IS NULL THEN 0 ELSE 1 END) AS n
                    FROM relflow_history.grouped_{i} a
                    ASOF JOIN relflow_history.totals_{i} g
                        ON a.cohort = g.cohort AND a.visible >= g.t
                    LEFT JOIN relflow_history.donors_{i} d
                        ON d.entity = a.entity AND d.t = a.own AND d.cohort = a.cohort
                    GROUP BY 1)
                SELECT __row_position, CAST(n AS BIGINT) AS {quote(path.support)},
                       total / nullif(n, 0) AS {quote(path.mean)} FROM sums""")
        counts = [quote(path.support) for path in self.cohorts]
        zeros = ", ".join(f"coalesce({name}, 0) AS {name}" for name in counts)
        joins = " ".join(
            f"LEFT JOIN {table} USING (__row_position)" for table in tables
        )
        con.execute(f"""CREATE OR REPLACE TABLE relflow_history.measures AS
            SELECT * {f"REPLACE ({zeros})" if zeros else ""}
            FROM (SELECT __row_position FROM relflow_history.asked) {joins}
            ORDER BY __row_position""")

    def query(self, base: str) -> str:
        """Add to each anchor its own earlier outcomes and what was measured of it."""
        return f"""WITH observations AS ({base})
            SELECT o.*,
                coalesce(list_filter(h.outcomes, x -> x.known_at <= a.visible), [])
                    AS {quote(self.history)},
                list_avg(list_transform({quote(self.history)},
                    x -> CAST(x.value AS DOUBLE))) AS {quote(self.outcome_mean)},
                m.* EXCLUDE (__row_position)
            FROM observations o
            JOIN (SELECT * FROM relflow_history.asked
                  WHERE __row_position >= $start AND __row_position < $stop) a
                USING (__row_position)
            JOIN (SELECT * FROM relflow_history.measures
                  WHERE __row_position >= $start AND __row_position < $stop) m
                USING (__row_position)
            LEFT JOIN relflow_history.history h ON h.entity = a.entity
            ORDER BY o.__row_position"""


def relations(ctx: Context, root: str, links: int) -> list[tuple]:
    """List the dated tables that lead to an entity, by one link or by two."""
    dated = [(table, s) for table, s in sorted(ctx.schema.items()) if s["time_col"]]

    def to_root(table: str) -> list[str]:
        keys = ctx.schema.get(table, {}).get("fkeys", {})
        return sorted(key for key, related in keys.items() if related == root)

    found = [(table, entity, None) for table, _ in dated for entity in to_root(table)]
    for table, spec in dated if links > 1 else ():
        for key, between in sorted(spec["fkeys"].items()):
            held = ctx.schema.get(between, {}).get("pkey")
            for entity in to_root(between) if held else ():
                elsewhere = "".join(
                    f" AND edge.{quote(own)} IS DISTINCT FROM between.{quote(entity)}"
                    for own in to_root(table)
                )
                if ctx.connection.execute(
                    f"SELECT 1 FROM {quote(table)} edge JOIN {quote(between)} between"
                    f" ON edge.{quote(key)} = between.{quote(held)}"
                    f" WHERE between.{quote(entity)} IS NOT NULL{elsewhere} LIMIT 1"
                ).fetchone():
                    found.append((table, entity, (between, key)))
    return found


def measure(
    ctx: Context,
    structure: raw.Task,
    names: derive.Names,
    schema: int,
    links: int,
    table: str,
    entity: str,
    through: tuple[str, str] | None,
) -> Events:
    """Name what is measured of a relation's rows, in all and in each span."""
    key, prefix = entity, f"{table}_{derive.stem(entity)}"
    if through is not None:
        between, key = through
        prefix = f"{between}_{derive.stem(entity)}_{table}_{derive.stem(key)}"
    newer, wide = schema >= 8, links > 1
    numbers, yes = averaged(ctx, structure, table, wide)
    others = sorted(other for other in ctx.schema[table]["fkeys"] if other != key)

    def spans(what: str, whole: str = "_all") -> tuple[str, ...]:
        parts = (whole, *(f"_{span}" for span in SPANS))
        return tuple(names.take(f"{prefix}{part}_{what}") for part in parts)

    return Events(
        table,
        entity,
        through,
        counts=spans("count"),
        days=spans("days") if newer else (),
        links=tuple(
            (other, spans(f"{derive.stem(other)}_different"))
            for other in (others if wide else ())
        ),
        means=tuple(
            (
                column,
                spans(f"{column}_mean", "")
                if newer
                else (names.take(f"{prefix}_{column}_mean"),),
            )
            for column in numbers
        ),
        yes=yes,
    )


def averaged(
    ctx: Context, structure: raw.Task, table: str, wide: bool
) -> tuple[list[str], tuple[tuple[str, str], ...]]:
    """Name the columns of a table that have a mean, and which value counts as one."""
    if wide:
        columns = held(structure.branches, table)
    else:
        lists = [branch for branch in structure.branches if branch.table == table]
        columns = [column for branch in lists for column in branch.columns]
    columns = [c for c in columns if len(c.source) == 1 and c.recency is None]
    numbers = {c.source[0] for c in columns if c.kind == "number"}
    labels = {c.source[0] for c in columns if c.kind in ("category", "boolean")}
    yes = {}
    for name in sorted(labels) if wide else ():
        values = ctx.connection.execute(
            f"SELECT DISTINCT {quote(name)} FROM {quote(table)} "
            f"WHERE {quote(name)} IS NOT NULL LIMIT 3"
        ).fetchall()
        if len(values) == 2:
            greater = str(max(value for (value,) in values)).replace("'", "''")
            yes[name] = f"'{greater}'"
    return sorted({*numbers, *yes}), tuple(yes.items())


def held(branches: tuple[raw.Branch, ...], table: str) -> list[raw.Col]:
    """List a table's columns wherever they are read, by a list or beside its rows."""
    found = []
    for branch in branches:
        for part in (branch, *branch.lookups):
            found.extend(part.columns if part.table == table else ())
        found.extend(held(branch.nested, table))
    return found


def measured(events: Events) -> list[str]:
    """Count one relation's rows and average its numbers, in all and in each span."""
    columns = [
        f"coalesce(e0.{x}, 0)"
        + f" - coalesce(e{k}.{x}, 0)" * bool(k)
        + f" AS {quote(name)}"
        for x, names in (
            ("n", events.counts),
            ("day", events.days),
            *((f"k{j}", names) for j, (_, names) in enumerate(events.links)),
        )
        for k, name in enumerate(names)
    ]
    for j, (_, names) in enumerate(events.means):
        for k, name in enumerate(names):
            total, count = f"e0.s{j}", f"e0.n{j}"
            if k:
                total = f"({total} - coalesce(e{k}.s{j}, 0))"
                count = f"({count} - coalesce(e{k}.n{j}, 0))"
            columns.append(f"{total} / nullif({count}, 0) AS {quote(name)}")
    return columns


def add_index(fields: dict[str, Any], clock: str, unit: str) -> None:
    """Add an Index that places each record of a collection on its own clock."""
    names = derive.Names()
    names.used.update(fields)
    fields[names.take("record_index")] = {
        "type": "index",
        "query": clock,
        "granularity": unit,
    }


def position_events(fields: dict[str, Any], branches: tuple[raw.Branch, ...]) -> None:
    """Index dated related rows by the row clock of their point-in-time join."""
    for branch in branches:
        children = fields[branch.name]["fields"]
        if branch.time is not None:
            add_index(children, "occurred_at", "hours" if branch.intraday else "days")
        position_events(children, branch.nested)
