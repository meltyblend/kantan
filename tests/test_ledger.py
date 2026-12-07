"""Tests for SQLite TaskLedger durability, shift summaries, and ref-only storage."""

import sqlite3
from pathlib import Path

from kantan.ledger.store import TaskLedger
from kantan.types import ScreenshotRef


def test_ledger_crud_and_sync_pragma(tmp_path: Path) -> None:
    db_path = tmp_path / "ledger.db"
    ledger = TaskLedger(db_path)

    with sqlite3.connect(db_path) as conn:
        sync_mode = conn.execute("PRAGMA synchronous;").fetchone()[0]
        # SQLite FULL synchronous mode == 2
        assert sync_mode == 2

    task = ledger.create_task(goal="Organize notes", workspace=str(tmp_path), mode="auto")
    mid = ledger.add_milestone(task.task_id, "Read directory")
    ledger.update_milestone(mid, "completed")

    ref = ScreenshotRef(
        shot_id="step_0001_abcd1234",
        sha256="a" * 64,
        path=str(tmp_path / "tmp" / "step_0001.jpg"),
        width=840,
        height=473,
        dhash="0123456789abcdef",
        captured_at="2026-12-06T00:00:00+00:00",
    )
    ledger.record_step(
        task_id=task.task_id,
        shift_index=1,
        step_index=1,
        action_type="LIST_DIR",
        action_args={"path": "."},
        tier="TIER_1_AUTO",
        status="ok",
        observation_summary="workspace root",
        result_summary="FILE notes.txt",
        shot_ref=ref,
        latency_ms=42.5,
    )

    new_shift = ledger.increment_shift(task.task_id)
    assert new_shift == 2

    summary = ledger.build_shift_summary(task.task_id)
    assert "Organize notes" in summary
    assert "LIST_DIR" in summary
    assert "[completed] Read directory" in summary

    steps = ledger.get_steps(task.task_id)
    assert len(steps) == 1
    assert steps[0].shot_ref_json is not None
    assert "step_0001_abcd1234" in steps[0].shot_ref_json
    # Ensure no raw JPEG binary header or base64 payload is stored in SQLite
    assert "JFIF" not in steps[0].shot_ref_json
    assert "/9j/" not in steps[0].shot_ref_json
