"""relflow 0.8, or a word on how to get it."""

from importlib.metadata import PackageNotFoundError, version

from . import check

try:
    found: str | None = version("relflow")
except PackageNotFoundError:
    found = None
check(found)

import relflow as rf  # noqa: E402
from relflow import presets  # noqa: E402
from relflow.training import settle  # noqa: E402

__all__ = ["presets", "rf", "settle"]
