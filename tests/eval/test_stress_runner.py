"""Tests for failure handling and cleanup in eval/stress/runner.py."""

# ruff: noqa: S101

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, create_autospec

import pytest

from eval.stress import runner

if TYPE_CHECKING:
    from pathlib import Path


def _make_stress_eval_cfg(
    tmp_path: Path,
    *,
    rw_url: str | None = "postgres://demo",
    ro_url: str | None = "postgres://demo-ro",
) -> SimpleNamespace:
    """Build a minimal ``StressEvalConfig`` stand-in for runner tests.

    Args:
        tmp_path: Temporary directory used for artifact paths.
        rw_url: Value for ``pgsql_rw_eval_db_url``.
        ro_url: Value for ``pgsql_ro_eval_db_url``.

    Returns:
        Minimal config namespace with the fields used by ``run_stress()``.

    """
    return SimpleNamespace(
        stress=SimpleNamespace(
            output=SimpleNamespace(output_dir=tmp_path, log_dir=tmp_path),
            db=SimpleNamespace(pool_max=2),
        ),
        pgsql_rw_eval_db_url=rw_url,
        pgsql_ro_eval_db_url=ro_url,
        orchestration=SimpleNamespace(ready_timeout_s=1.0),
        neon=SimpleNamespace(branch_name="demo", project_id="proj"),
        neon_api_key="secret",
    )


@pytest.mark.parametrize(
    ("rw_url", "ro_url", "missing"),
    [
        (None, "postgres://demo-ro", "PGSQL_RW_EVAL_DB_URL"),
        ("postgres://demo", None, "PGSQL_RO_EVAL_DB_URL"),
    ],
)
def test_run_stress_refuses_to_run_without_eval_urls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    rw_url: str | None,
    ro_url: str | None,
    missing: str,
) -> None:
    """A missing eval URL raises instead of falling back to Production URLs.

    Args:
        monkeypatch: Pytest fixture for replacing runner collaborators.
        tmp_path: Temporary directory used for artifact paths.
        rw_url: Read-write eval URL to configure.
        ro_url: Read-only eval URL to configure.
        missing: Variable name the error must name.

    """
    stress_eval_cfg = _make_stress_eval_cfg(tmp_path, rw_url=rw_url, ro_url=ro_url)
    monkeypatch.setattr(runner, "load_stress_config", lambda: stress_eval_cfg)

    with pytest.raises(RuntimeError, match=missing):
        asyncio.run(runner.run_stress())


def test_run_stress_writes_failure_artifacts_and_closes_resources(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Failures still write artifacts and close orchestration and pool resources.

    Args:
        monkeypatch: Pytest fixture for replacing runner collaborators.
        tmp_path: Temporary directory used for artifact paths.

    """
    stress_eval_cfg = _make_stress_eval_cfg(tmp_path)
    orchestration = AsyncMock()
    pool = AsyncMock()
    events: list[str] = []
    targets = [{"room_number": 101, "check_in": "2025-01-01", "check_out": "x"}]
    write_artifacts = create_autospec(runner.write_artifacts)
    fakes: dict[str, Any] = {
        "load_stress_config": lambda: stress_eval_cfg,
        "configure_run_logging": create_autospec(runner.configure_run_logging),
        "use_eval_database": lambda s: (s.pgsql_rw_eval_db_url, s.pgsql_ro_eval_db_url),
        "start_orchestration": create_autospec(
            runner.start_orchestration,
            side_effect=lambda **_: events.append("start_orchestration")
            or orchestration,
        ),
        "open_pool": create_autospec(
            runner.open_pool,
            side_effect=lambda *_, **__: events.append("open_pool") or pool,
        ),
        "find_targets": create_autospec(
            runner.find_targets, return_value=(targets, []),
        ),
        "reset_branch": create_autospec(
            runner.reset_branch, side_effect=lambda *_, **__: events.append("reset"),
        ),
        "run_workload": create_autospec(
            runner.run_workload, side_effect=RuntimeError("boom"),
        ),
        "build_summary": create_autospec(
            runner.build_summary, return_value={"status": "PASS"},
        ),
        "write_artifacts": write_artifacts,
    }
    for name, fake in fakes.items():
        monkeypatch.setattr(runner, name, fake)

    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(runner.run_stress())

    assert events == ["reset", "start_orchestration", "open_pool"]
    orchestration.stop.assert_awaited_once()
    pool.close.assert_awaited_once()
    kwargs = write_artifacts.call_args.kwargs
    assert kwargs["summary"]["status"] == "FAIL"
    assert kwargs["summary"]["error"] == "RuntimeError: boom"
    assert kwargs["run_id"].startswith("stress_")
