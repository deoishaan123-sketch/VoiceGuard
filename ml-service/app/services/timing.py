from contextlib import contextmanager
from time import perf_counter


class StageTimer:
    """Collect monotonic wall-clock timings without exposing server internals."""

    def __init__(self) -> None:
        self._started = perf_counter()
        self.values: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str):
        started = perf_counter()
        try:
            yield
        finally:
            self.values[name] = round((perf_counter() - started) * 1000, 3)

    def finish(self) -> dict[str, float]:
        self.values["end_to_end"] = round((perf_counter() - self._started) * 1000, 3)
        return self.values
