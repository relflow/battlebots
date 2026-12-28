"""relflow-2026-12-31, on relflow 0.8."""


def check(found: str | None) -> None:
    """Say what to install where relflow is older than 0.8."""
    if found is None or tuple(map(int, found.split(".")[:2])) < (0, 8):
        raise ImportError(
            "relflow-2026-12-31 trains on relflow 0.8, and this environment has "
            f"{found or 'none'}: pip install 'relflow-battlebots[december]'."
        )
