"""Entry point for ``python -m eval.experiment``."""

import asyncio

from eval.experiment.runner import main

if __name__ == "__main__":
    # psycopg's async mode rejects the Proactor loop Windows uses by default.
    asyncio.run(main(), loop_factory=asyncio.SelectorEventLoop)
