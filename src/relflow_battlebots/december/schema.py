"""The relflow model of a task's derived structure."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from ..records import derive, raw
from ..records.history import History
from .engine import presets, rf
from .heads import Head


def leaf(column: raw.Col, hide: float) -> rf.Leaf:
    """Declare one column."""
    match column.kind:
        case "number":
            return rf.Number(hide=hide)
        case "category":
            return rf.Category(hide=hide)
        case "boolean":
            return rf.Boolean(hide=hide)
        case "hash":
            return rf.Hash(hide=hide)
        case "set":
            return rf.Set(hide=hide)
        case "text":
            return rf.Text(hide=hide)
        case "vector":
            return rf.Vector(size=column.options["n_dim"], hide=hide)
        case "dateparts":
            hour = ["hour_of_day"] if column.options.get("intraday") else []
            return rf.Period(parts=(*raw.DATEPARTS, *hour), hide=hide)
    raise ValueError(f"No relflow type for a {column.kind!r} column.")


def model(
    structure: raw.Task, history: History, head: Head, config: Mapping[str, Any]
) -> rf.Model:
    """Declare the fields of a task's records, with a recipe's network."""
    recipe, caps = config["recipe"], config["caps"]
    hide = recipe["mask"]
    shape = {
        "layers": recipe["branch_layers"],
        "outputs": recipe["branch_outputs"],
        "heads": recipe["branch_heads"],
        "expand": recipe["branch_ffnx"],
        "dropout": recipe["branch_dropout"],
    }

    def leaves(
        columns: Iterable[raw.Col], lookups: Iterable[raw.Lookup]
    ) -> dict[str, Any]:
        joined = (column for lookup in lookups for column in lookup.columns)
        return {column.name: leaf(column, hide) for column in (*columns, *joined)}

    def branch(item: raw.Branch, length: int, inner: int) -> rf.Branch:
        fields = leaves((*item.own(), *item.columns), item.lookups)
        fields |= {child.name: branch(child, inner, inner) for child in item.nested}
        if item.time is not None:
            clock = "hours" if item.intraday else "days"
            fields[index(fields)] = rf.Index(source="occurred_at", granularity=clock)
        return rf.Branch(
            fields=fields,
            length=length,
            overflow=recipe["overflow"],
            hide=recipe["branch_mask"],
            **shape,
        )

    fields = leaves(structure.columns, structure.lookups)
    fields |= {
        item.name: branch(item, caps["outer"], caps["inner"])
        for item in structure.branches
    }
    fields |= {count.name: rf.Number(hide=hide) for count in structure.counts}
    fields["target"] = head.field()

    rate = recipe["history_mask"]
    known, listed = (hide, recipe["branch_mask"]) if rate is None else (rate, rate)
    outcome = {"boolean": rf.Boolean, "number": rf.Number}
    past = {
        "value": outcome[structure.target_kind](hide=known),
        "age": rf.Duration(source=("known_at", "../as_of"), hide=known),
    }
    past[index(past)] = rf.Index(source="known_at", granularity="days")
    for name in history.fields(structure):
        if name == history.elapsed:
            start = history.origin.isoformat()
            fields[name] = rf.Duration(source="as_of", start=start, hide=known)
        elif name == history.history:
            fields[name] = rf.Branch(fields=past, hide=listed, **shape)
        else:
            fields[name] = rf.Number(hide=known)
    return rf.Model(
        preset=presets.Preset(
            decoder=presets.Decoder(
                heads=recipe["decoder_heads"], expand=recipe["decoder_ffnx"]
            )
        ),
        width=recipe["d_model"],
        layers=recipe["n_layers"],
        heads=recipe["n_heads"],
        expand=recipe["ffnx"],
        dropout=recipe["dropout"],
        preprocess=head.steps,
        fields=fields,
    )


def index(fields: Mapping[str, Any]) -> str:
    """Name the place of a list's records on their own clock."""
    names = derive.Names()
    names.used.update(fields)
    return names.take("record_index")
