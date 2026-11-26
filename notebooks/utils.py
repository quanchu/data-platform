"""Shared setup, pandas conversion, and JSON exports for the notebooks."""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel


def setup_notebook() -> Path:
    """Load this checkout's environment and configure readable DataFrame previews."""
    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(project_root / ".env", override=False)
    pd.set_option("display.max_colwidth", 120)
    return project_root


def to_dataframe(
    records: Iterable[Any],
    *,
    columns: Sequence[str],
    source: str | None = None,
) -> pd.DataFrame:
    """Convert models, dataclasses, or dictionaries; retain columns for empty input.

    Pass the original Markdown to add a source slice from each record's start/end
    offsets. Nested Pydantic values are converted to JSON-compatible dictionaries.
    """
    rows = []
    for record in records:
        if isinstance(record, BaseModel):
            row = record.model_dump(mode="json")
        elif is_dataclass(record) and not isinstance(record, type):
            row = asdict(record)
        else:
            row = dict(record)
        if source is not None:
            row["source"] = source[row["start"] : row["end"]]
        rows.append(row)
    return pd.DataFrame(rows, columns=list(columns))


def sentence_rows(document) -> list[dict]:
    """Flatten source sentences while keeping their section labels."""
    return [
        {"section": section.subtitle, **sentence.model_dump(mode="json")}
        for section in document.sections
        for sentence in section.sentences
    ]


def write_json(path: str | Path, data: BaseModel | Mapping[str, Any]) -> Path:
    """Write a UTF-8 JSON export, creating its output directory when needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = data.model_dump(mode="json") if isinstance(data, BaseModel) else data
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


class live_timer:
    """Show elapsed time and optionally structured stage counters.

    Use show_stages=False for pipelines without call-ID events, such as Claimify.
    The timer cleans up on completion, failure, and interruption.
    """

    def __init__(self, label, *, interval=1.0, show_stages=True):
        if interval <= 0:
            raise ValueError("interval must be positive")
        self.label = label
        self.show_stages = show_stages
        self.interval = interval
        self.elapsed_seconds = 0.0
        self.status = "not started"
        self.stages = {}
        self.validation_retries = 0

    async def __aenter__(self):
        import asyncio
        import time

        from IPython.display import Markdown, display

        from data_platform.digest._events import observe

        self._clock = time.perf_counter
        self._started = self._clock()
        self._loop = asyncio.get_running_loop()
        self.status = "running"
        self._handle = display(Markdown(self._message()), display_id=True)
        self._observer = observe(self._event)
        self._observer.__enter__()
        self._ticker = asyncio.create_task(self._tick())
        return self

    def _event(self, event):
        # Output validators may emit from a worker thread; update on the UI loop.
        if "call_id" in event["data"]:
            self._loop.call_soon_threadsafe(self._record, event)

    def _record(self, event):
        data = event["data"]
        if event["status"] == "retrying":
            self.validation_retries += 1
        elif event["status"] == "running":
            self.stages[data["call_id"]] = {
                "stage": event["stage"],
                "status": "running",
                "started": self._clock(),
            }
        else:
            self.stages[data["call_id"]] = {
                "stage": event["stage"],
                "status": event["status"],
                "seconds": data.get("latency_seconds"),
            }

    def _message(self):
        self.elapsed_seconds = self._clock() - self._started
        if not self.show_stages:
            return (
                f"**{self.label}: {self.status} — {self.elapsed_seconds:.1f}s elapsed**"
            )
        active = [
            f"{v['stage']} ({self._clock() - v['started']:.0f}s)"
            for v in self.stages.values()
            if v["status"] == "running"
        ]
        finished = sum(v["status"] == "completed" for v in self.stages.values())
        return (
            f"**{self.label}: {self.status} — {self.elapsed_seconds:.1f}s elapsed**"
            f" · completed model stages: {finished} · validation retries: {self.validation_retries}"
            + (" · active: " + ", ".join(active) if active else "")
        )

    def _render(self):
        from IPython.display import Markdown

        message = self._message()
        if self._handle is not None:
            self._handle.update(Markdown(message))
        return message

    async def _tick(self):
        import asyncio

        while True:
            await asyncio.sleep(self.interval)
            self._render()

    async def __aexit__(self, exc_type, exc, tb):
        import asyncio

        self._observer.__exit__(exc_type, exc, tb)
        self._ticker.cancel()
        try:
            await self._ticker
        except asyncio.CancelledError:
            pass
        # Drain stage notifications queued from model validator threads.
        await asyncio.sleep(0)
        self.status = (
            "completed"
            if exc_type is None
            else (
                "cancelled"
                if issubclass(exc_type, (asyncio.CancelledError, KeyboardInterrupt))
                else "failed"
            )
        )
        message = self._render()
        if self._handle is None:
            print(message)
        return False
