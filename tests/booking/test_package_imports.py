"""Guard the read-only import surface the MCP server depends on."""

# ruff: noqa: S101

import subprocess
import sys


def test_booking_package_does_not_load_write_ops() -> None:
    """Importing the booking package must not load the booking write path.

    The MCP server imports `blue_horizon.agents.booking`; a stray re-export of
    `factory` or `resources` would pull `write_ops` into that process. Runs in
    a subprocess because this test session has already imported `write_ops`.
    """
    code = (
        "import sys, blue_horizon.agents.booking; "
        "print('blue_horizon.agents.booking.write_ops' in sys.modules)"
    )
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "False"
