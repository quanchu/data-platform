"""Environment setup and progress display shared by task notebooks."""

from pathlib import Path

import pandas as pd
from dotenv import load_dotenv


def setup_notebook() -> Path:
    """Load this checkout's environment and configure readable DataFrame previews."""
    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(project_root / ".env", override=False)
    pd.set_option("display.max_colwidth", 120)
    return project_root


class live_timer:
    """Display elapsed wall time and clean up on completion, failure, or cancellation."""

    def __init__(self, label, *, interval=1.0):
        if interval <= 0:
            raise ValueError("interval must be positive")
        self.label = label
        self.interval = interval
        self.elapsed_seconds = 0.0
        self.status = "not started"

    async def __aenter__(self):
        import asyncio
        import time

        from IPython.display import Markdown, display

        self._clock = time.perf_counter
        self._started = self._clock()
        self.status = "running"
        self._handle = display(Markdown(self._message()), display_id=True)
        self._ticker = asyncio.create_task(self._tick())
        return self

    def _message(self):
        self.elapsed_seconds = self._clock() - self._started
        return f"**{self.label}: {self.status} — {self.elapsed_seconds:.1f}s elapsed**"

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

        self._ticker.cancel()
        try:
            await self._ticker
        except asyncio.CancelledError:
            pass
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
