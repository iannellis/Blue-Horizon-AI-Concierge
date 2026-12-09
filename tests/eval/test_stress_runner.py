"""Tests for failure handling and cleanup in eval/stress/runner.py."""

# ruff: noqa: S101

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from eval.stress import runner

if TYPE_CHECKING:
    from pathlib import Path


class _FakeOrchestration:
    """Test double for ``OrchestrationManager`` cleanup behavior."""

    def __init__(self) -> None:
        """Initialize cleanup tracking."""
        self.stop_called = False

    async def stop(self) -> None:
        """Record that cleanup was requested."""
        self.stop_called = True


class _FakePool:
    """Test double for the stress runner's async DB pool."""

    def __init__(self) -> None:
        """Initialize cleanup tracking."""
        self.close_called = False

    async def close(self) -> None:
        """Record that pool cleanup was requested."""
        self.close_called = True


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


def test_run_stress_writes_failure_artifacts_and_closes_resources(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Failures still write artifacts and close orchestration and pool resources.

    Args:
        monkeypatch: Pytest fixture for replacing runner collaborators.
        tmp_path: Temporary directory used for artifact paths.

    """
    stress_eval_cfg = _make_stress_eval_cfg(tmp_path)
    fake_orchestration = _FakeOrchestration()
    fake_pool = _FakePool()
    captured: dict[str, Any] = {}
    events: list[str] = []

    def _fake_configure_logging(*_args: object, **_kwargs: object) -> None:
        """Replace runner logging setup during the test."""

    def _fake_use_eval_database(settings: SimpleNamespace) -> tuple[str, str]:
        """Replace environment mutation during the test.

        Args:
            settings: Stress config namespace carrying the eval URLs.

        Returns:
            The configured ``(read_write_url, read_only_url)`` pair.

        """
        return settings.pgsql_rw_eval_db_url, settings.pgsql_ro_eval_db_url

    monkeypatch.setattr(runner, "configure_run_logging", _fake_configure_logging)
    monkeypatch.setattr(runner, "use_eval_database", _fake_use_eval_database)
    monkeypatch.setattr(runner, "load_stress_config", lambda: stress_eval_cfg)

    async def _fake_start_orchestration(
        *,
        rw_db_url: str,
        ro_db_url: str,
        ready_timeout_s: float,
        poll_interval_s: float,
    ) -> _FakeOrchestration:
        """Return a fake orchestration manager.

        Args:
            rw_db_url: Read-write database URL forwarded by the runner.
            ro_db_url: Read-only database URL forwarded by the runner.
            ready_timeout_s: Ready timeout forwarded by the runner.
            poll_interval_s: Readiness poll interval forwarded by the runner.

        Returns:
            Fake orchestration manager.

        """
        _ = rw_db_url, ro_db_url, ready_timeout_s, poll_interval_s
        events.append("start_orchestration")
        return fake_orchestration

    async def _fake_open_pool(
        db_url: str,
        *,
        max_size: int,
    ) -> _FakePool:
        """Return a fake pool instance.

        Args:
            db_url: Database URL forwarded by the runner.
            max_size: Requested pool size.

        Returns:
            Fake pool instance.

        """
        _ = db_url, max_size
        events.append("open_pool")
        return fake_pool

    async def _fake_find_targets(
        pool: _FakePool,
        cfg_obj: SimpleNamespace,
    ) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        """Return deterministic targets for the failure-path test.

        Args:
            pool: Fake pool instance.
            cfg_obj: Stress config namespace.

        Returns:
            Single target and no hot targets.

        """
        _ = pool, cfg_obj
        targets = [
            {
                "room_number": 101,
                "check_in": "2025-01-01",
                "check_out": "2025-01-03",
            },
        ]
        return targets, []

    async def _fake_reset_branch(*_args: object, **_kwargs: object) -> None:
        """Record the reset so the test can check it precedes any connection."""
        events.append("reset")

    async def _fake_run_workload(
        orchestration: _FakeOrchestration,
        cfg_obj: SimpleNamespace,
        targets: list[dict[str, object]],
        hot_targets: list[dict[str, object]],
        *,
        run_id: str,
    ) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        """Raise a failure after setup succeeds.

        Args:
            orchestration: Fake orchestration manager.
            cfg_obj: Stress config namespace.
            targets: Target list.
            hot_targets: Hot target list.
            run_id: Stress run identifier.

        Raises:
            RuntimeError: Always raised for the test.

        """
        _ = orchestration, cfg_obj, targets, hot_targets, run_id
        msg = "boom"
        raise RuntimeError(msg)

    def _fake_build_summary(*_args: object, **_kwargs: object) -> dict[str, object]:
        """Return a base summary that the runner should mutate on failure.

        Returns:
            Base summary payload.

        """
        return {"status": "PASS"}

    def _fake_write_artifacts(
        cfg_obj: SimpleNamespace,
        *,
        run_id: str,
        op_logs: list[dict[str, object]],
        user_logs: list[dict[str, object]],
        summary: dict[str, object],
    ) -> None:
        """Capture artifact arguments for assertions.

        Args:
            cfg_obj: Stress config namespace.
            run_id: Stress run identifier.
            op_logs: Operation logs collected so far.
            user_logs: User logs collected so far.
            summary: Final summary payload.

        """
        captured["cfg"] = cfg_obj
        captured["run_id"] = run_id
        captured["op_logs"] = op_logs
        captured["user_logs"] = user_logs
        captured["summary"] = summary

    monkeypatch.setattr(runner, "start_orchestration", _fake_start_orchestration)
    monkeypatch.setattr(runner, "open_pool", _fake_open_pool)
    monkeypatch.setattr(runner, "find_targets", _fake_find_targets)
    monkeypatch.setattr(runner, "reset_branch", _fake_reset_branch)
    monkeypatch.setattr(runner, "run_workload", _fake_run_workload)
    monkeypatch.setattr(runner, "build_summary", _fake_build_summary)
    monkeypatch.setattr(runner, "write_artifacts", _fake_write_artifacts)

    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(runner.run_stress())

    assert events == ["reset", "start_orchestration", "open_pool"]
    assert fake_orchestration.stop_called is True
    assert fake_pool.close_called is True
    assert captured["summary"]["status"] == "FAIL"
    assert captured["summary"]["error"] == "RuntimeError: boom"
    assert captured["run_id"].startswith("stress_")
