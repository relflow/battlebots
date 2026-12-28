"""How a task's labels are learned and its answers read."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .engine import rf

COMMON = 0.2


def values(target: pa.StructArray, name: str) -> np.ndarray:
    """One member of every row's prediction."""
    return pc.struct_field(target, name).to_numpy(zero_copy_only=False).astype(float)


@rf.preprocess
def binned(table: pa.Table, *, cuts: tuple[float, ...]) -> pa.Table:
    """Learn the bin of a label."""
    at = table.schema.get_field_index("target")
    if at < 0:
        return table
    bins = np.searchsorted(cuts, table.column(at).to_numpy())
    return table.set_column(at, "target", pa.array(bins, pa.int64()))


@dataclass(frozen=True)
class Chance:
    """A yes or no."""

    steps = ()

    def field(self) -> rf.Leaf:
        """Declare the target."""
        return rf.Boolean(predict=True)

    def read(self, target: pa.StructArray) -> np.ndarray:
        """Read the chance of yes."""
        return values(target, "probability")

    def spread(self, read: np.ndarray) -> np.ndarray:
        """Give the distribution an answer is read off."""
        return np.column_stack([1.0 - read, read])

    def answer(self, read: np.ndarray) -> np.ndarray:
        """Answer with the chance of yes."""
        return read


@dataclass(frozen=True)
class Amount:
    """A number."""

    common: tuple[float, ...] = ()
    steps = ()
    spread = None

    def field(self) -> rf.Leaf:
        """Declare the target."""
        more = {"hurdle": self.common} if self.common else {}
        return rf.Number(predict=True, objective="mae", **more)

    def read(self, target: pa.StructArray) -> np.ndarray:
        """Read the amount, after whether it is each of the common values."""
        amount = values(target, "value")
        return np.column_stack([*(amount == value for value in self.common), amount])

    def answer(self, read: np.ndarray) -> np.ndarray:
        """Answer with a common value that half of the reads are, or their mean."""
        *votes, answer = read.T
        for value, share in zip(self.common, votes, strict=True):
            answer = np.where(share >= 0.5, value, answer)
        return answer


@dataclass(frozen=True)
class Bins:
    """A number, as a distribution over bins of about as many labels each."""

    cuts: tuple[float, ...]
    amounts: tuple[float, ...]

    @property
    def steps(self) -> tuple[rf.Processor, ...]:
        """Turn labels into bins."""
        return (binned.partial(cuts=self.cuts),)

    @classmethod
    def fit(cls, labels: np.ndarray, count: int) -> Bins:
        """Make at most ``count`` bins, and never two for one label."""
        labels = np.sort(labels)
        cuts = np.unique(labels)[:-1]
        if len(cuts) >= count:
            cuts = np.unique(labels[(np.arange(1, count) * len(labels) - 1) // count])
            cuts = cuts[cuts < labels[-1]]
        ends = np.r_[0, np.searchsorted(labels, cuts, side="right"), len(labels)]
        amounts = labels[(ends[:-1] + ends[1:] - 1) // 2]
        return cls(tuple(cuts.tolist()), tuple(amounts.tolist()))

    def field(self) -> rf.Leaf:
        """Declare the target."""
        count = len(self.amounts)
        return rf.Enum(values=tuple(range(count)), top=count, predict=True)

    def read(self, target: pa.StructArray) -> np.ndarray:
        """Read each row's distribution over the bins."""
        shape = (len(target), len(self.amounts))
        pairs = pc.list_flatten(pc.struct_field(target, "top"))
        bins = pc.cast(pc.struct_field(pairs, "value"), pa.int64()).to_numpy()
        spread = np.zeros(shape)
        chances = values(pairs, "probability").reshape(shape)
        np.put_along_axis(spread, bins.reshape(shape), chances, axis=1)
        return spread / spread.sum(axis=1, keepdims=True)

    def spread(self, read: np.ndarray) -> np.ndarray:
        """Give the distribution an answer is read off."""
        return read

    def answer(self, read: np.ndarray) -> np.ndarray:
        """Answer with the median of the distribution."""
        middle = (np.cumsum(read, axis=1) < 0.5).sum(axis=1)
        return np.asarray(self.amounts)[np.minimum(middle, len(self.amounts) - 1)]


Head = Chance | Amount | Bins


def choose(labels: pa.ChunkedArray, recipe: Mapping[str, Any]) -> Head:
    """Choose how the labels of a task are learned, from the fitting labels alone."""
    if pa.types.is_boolean(labels.type):
        return Chance()
    amounts = labels.to_numpy().astype(float)
    if recipe.get("bins") is not None:
        return Bins.fit(amounts, recipe["bins"])
    distinct, counts = np.unique(amounts, return_counts=True)
    common = distinct[counts >= COMMON * len(amounts)]
    return Amount(tuple(common.tolist()) if len(common) < len(distinct) else ())
