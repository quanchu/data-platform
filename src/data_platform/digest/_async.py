"""Bounded, ordered async work with complete failure and cancellation cleanup."""

import asyncio
from collections.abc import Awaitable, Callable, Iterable
from typing import cast


def positive_int(value: int, name: str) -> None:
    """Reject booleans, non-integers, and nonpositive values with a named ValueError."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


async def ordered_map[T, R](
    function: Callable[[T], Awaitable[R]],
    items: Iterable[T],
    *,
    max_concurrency: int,
) -> list[R]:
    """Return input-ordered results; never leave workers running after exit."""
    positive_int(max_concurrency, "max_concurrency")
    values = list(items)
    results: list[R | None] = [None] * len(values)
    pending = iter(enumerate(values))

    async def worker():
        """Consume pending indexed inputs and store results in their original positions."""
        for index, value in pending:
            results[index] = await function(value)

    tasks = [
        asyncio.create_task(worker()) for _ in range(min(max_concurrency, len(values)))
    ]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    return cast(list[R], results)


async def run_blocking[**P, R](
    function: Callable[P, R], *args: P.args, **kwargs: P.kwargs
) -> R:
    """Wait for an already-running thread before propagating cancellation."""
    worker = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        await asyncio.gather(worker, return_exceptions=True)
        raise
