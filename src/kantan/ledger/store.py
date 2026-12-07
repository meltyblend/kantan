"""SQLite Task Ledger with synchronous durability and zero image-blob storage."""

import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kantan.types import ScreenshotRef


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class TaskRecord:
    """Represents a row in the `tasks` table."""

    task_id: str
    goal: str
    workspace: str
    mode: str
    status: str
    summary: str | None
    shift_count: int
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class MilestoneRecord:
    """Represents a row in the `milestones` table."""

    id: int
    task_id: str
    title: str
    status: str
    updated_at: str


@dataclass(frozen=True)
class StepRecord:
    """Represents a row in the `steps` table."""

    id: int
    task_id: str
    shift_index: int
    step_index: int
    action_type: str
    action_args_json: str
    tier: str
    status: str
    observation_summary: str | None
    result_summary: str | None
    shot_ref_json: str | None
    latency_ms: float | None
    created_at: str


class TaskLedger:
    """Durable SQLite ledger storing tasks, milestones, and step metadata only."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = FULL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    goal TEXT NOT NULL,
                    workspace TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    summary TEXT,
                    shift_count INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS milestones (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(task_id) REFERENCES tasks(task_id)
                );

                CREATE TABLE IF NOT EXISTS steps (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    shift_index INTEGER NOT NULL,
                    step_index INTEGER NOT NULL,
                    action_type TEXT NOT NULL,
                    action_args_json TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    status TEXT NOT NULL,
                    observation_summary TEXT,
                    result_summary TEXT,
                    shot_ref_json TEXT,
                    latency_ms REAL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(task_id) REFERENCES tasks(task_id)
                );
                """
            )

    def create_task(
        self,
        goal: str,
        workspace: str,
        mode: str,
        task_id: str | None = None,
    ) -> TaskRecord:
        """Create and persist a new task entry."""
        tid = task_id or uuid.uuid4().hex[:12]
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tasks (
                    task_id, goal, workspace, mode, status, summary,
                    shift_count, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (tid, goal, workspace, mode, "running", None, 1, now, now),
            )
        task = self.get_task(tid)
        assert task is not None
        return task

    def update_task_status(
        self,
        task_id: str,
        status: str,
        summary: str | None = None,
    ) -> None:
        """Update task status and optional completion summary."""
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE tasks
                SET status = ?, summary = COALESCE(?, summary), updated_at = ?
                WHERE task_id = ?
                """,
                (status, summary, now, task_id),
            )

    def increment_shift(self, task_id: str) -> int:
        """Increment and return the task's work-shift counter."""
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE tasks
                SET shift_count = shift_count + 1, updated_at = ?
                WHERE task_id = ?
                """,
                (now, task_id),
            )
            row = conn.execute(
                "SELECT shift_count FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
        return int(row["shift_count"]) if row else 1

    def add_milestone(self, task_id: str, title: str, status: str = "pending") -> int:
        """Add a milestone for the task and return its row id."""
        now = _utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO milestones (task_id, title, status, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (task_id, title, status, now),
            )
            return int(cur.lastrowid)

    def update_milestone(self, milestone_id: int, status: str) -> None:
        """Update a milestone status."""
        now = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                "UPDATE milestones SET status = ?, updated_at = ? WHERE id = ?",
                (status, now, milestone_id),
            )

    def record_step(
        self,
        task_id: str,
        shift_index: int,
        step_index: int,
        action_type: str,
        action_args: dict[str, Any],
        tier: str,
        status: str,
        observation_summary: str | None = None,
        result_summary: str | None = None,
        shot_ref: ScreenshotRef | None = None,
        latency_ms: float | None = None,
    ) -> int:
        """Record an executed or blocked step. Stores ScreenshotRef JSON only (never bytes)."""
        now = _utc_now_iso()
        args_json = json.dumps(action_args, ensure_ascii=False, sort_keys=True)
        shot_json = shot_ref.model_dump_json() if shot_ref is not None else None
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO steps (
                    task_id, shift_index, step_index, action_type, action_args_json,
                    tier, status, observation_summary, result_summary, shot_ref_json,
                    latency_ms, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    shift_index,
                    step_index,
                    action_type,
                    args_json,
                    tier,
                    status,
                    observation_summary,
                    result_summary,
                    shot_json,
                    latency_ms,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def get_task(self, task_id: str) -> TaskRecord | None:
        """Fetch a single task by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
        if row is None:
            return None
        return TaskRecord(**dict(row))

    def list_tasks(self, limit: int = 20) -> list[TaskRecord]:
        """List recent tasks ordered by creation time descending."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [TaskRecord(**dict(r)) for r in rows]

    def get_milestones(self, task_id: str) -> list[MilestoneRecord]:
        """Fetch milestones for a task."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM milestones WHERE task_id = ? ORDER BY id ASC", (task_id,)
            ).fetchall()
        return [MilestoneRecord(**dict(r)) for r in rows]

    def get_steps(self, task_id: str) -> list[StepRecord]:
        """Fetch all recorded steps for a task in execution order."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM steps WHERE task_id = ? ORDER BY id ASC", (task_id,)
            ).fetchall()
        return [StepRecord(**dict(r)) for r in rows]

    def build_shift_summary(self, task_id: str, recent_steps: int = 5) -> str:
        """Build a compact text summary for reloading into a fresh work-shift context."""
        task = self.get_task(task_id)
        if task is None:
            return ""
        milestones = self.get_milestones(task_id)
        steps = self.get_steps(task_id)
        tail = steps[-recent_steps:] if recent_steps > 0 else []

        lines = [
            f"Task ID: {task.task_id}",
            f"Goal: {task.goal}",
            f"Workspace: {task.workspace}",
            f"Current Shift: {task.shift_count} | Total Steps Recorded: {len(steps)}",
        ]
        if milestones:
            lines.append("Milestones:")
            for m in milestones:
                lines.append(f"  - [{m.status}] {m.title}")
        if tail:
            lines.append(f"Recent {len(tail)} Steps:")
            for s in tail:
                res = (s.result_summary or "")[:160]
                lines.append(
                    f"  - step {s.step_index} (shift {s.shift_index}): "
                    f"{s.action_type} [{s.tier}/{s.status}] -> {res}"
                )
        return "\n".join(lines)
