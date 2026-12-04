"""Entry point for ``python -m eval.stress``."""

import asyncio

from eval.stress.runner import run_stress

if __name__ == "__main__":
    # psycopg's async mode rejects the Proactor loop Windows uses by default.
    asyncio.run(run_stress(), loop_factory=asyncio.SelectorEventLoop)
