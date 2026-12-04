"""Run coroutines on a selector event loop, as psycopg's async mode requires.

Windows' default event loop is the Proactor loop, which psycopg's async mode
rejects. Each test that talks to a real database passes this module's factory
to the one loop it creates, instead of setting a process-wide event loop
policy: `asyncio.set_event_loop_policy` is deprecated as of Python 3.14. On
other platforms `SelectorEventLoop` is already the default, so this changes
nothing there.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Coroutine

SELECTOR_LOOP = asyncio.SelectorEventLoop


def run_on_selector_loop[T](coro: Coroutine[object, object, T]) -> T:
    """Run a coroutine to completion on a new selector event loop.

    Args:
        coro: The coroutine to run.

    Returns:
        Whatever the coroutine returns.

    Raises:
        Exception: Whatever the coroutine raises.

    """
    return asyncio.run(coro, loop_factory=SELECTOR_LOOP)
