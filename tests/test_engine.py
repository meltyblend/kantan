"""End-to-end AgentEngine test with mocked OSAdapter, VLMClient, and ApprovalHandler."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw

from kantan.agent.engine import AgentEngine
from kantan.config import KantanConfig
from kantan.os_adapter.base import MonitorInfo, WindowInfo
from kantan.security.policy_gate import PolicyDecision
from kantan.types import (
    ActionType,
    ApprovalChoice,
    ExecutionMode,
    ProposedAction,
    StepTelemetry,
)


class _FakeOSAdapter:
    platform_name = "fake-windows"

    def __init__(self) -> None:
        self.awake_entered = 0
        self.awake_exited = 0
        self.clicks: list[tuple[int, int]] = []

    def _frame(self) -> Image.Image:
        img = Image.new("RGB", (1920, 1080), color=(240, 240, 240))
        draw = ImageDraw.Draw(img)
        draw.rectangle([80, 80, 600, 400], fill=(20, 90, 180))
        return img

    def list_monitors(self) -> list[MonitorInfo]:
        return [MonitorInfo(index=0, left=0, top=0, width=1920, height=1080, is_primary=True)]

    def primary_monitor(self) -> MonitorInfo:
        return self.list_monitors()[0]

    def capture_monitor(self, monitor_index: int = 0) -> tuple[Image.Image, MonitorInfo]:
        return self._frame(), self.primary_monitor()

    def active_window(self) -> WindowInfo | None:
        return WindowInfo(title="Fake Workspace", left=0, top=0, width=1920, height=1080, pid=99)

    def move_mouse(self, x: int, y: int) -> None:
        pass

    def click(
        self,
        x: int,
        y: int,
        button: Literal["left", "right"] = "left",
        clicks: int = 1,
    ) -> None:
        self.clicks.append((x, y))

    def scroll(self, x: int, y: int, delta_y: int) -> None:
        pass

    def type_text(self, text: str) -> None:
        pass

    def press_hotkey(self, keys: list[str]) -> None:
        pass

    @contextmanager
    def keep_awake(self) -> Iterator[None]:
        self.awake_entered += 1
        try:
            yield
        finally:
            self.awake_exited += 1


class _FakeVLMClient:
    def __init__(self, plan: list[tuple[ProposedAction, StepTelemetry]]) -> None:
        self._plan = list(plan)
        self.calls: list[list[dict[str, Any]]] = []

    def propose_action(
        self, messages: list[dict[str, Any]]
    ) -> tuple[ProposedAction, StepTelemetry]:
        self.calls.append(messages)
        if not self._plan:
            return (
                ProposedAction(action=ActionType.TASK_COMPLETE, args={"summary": "Done"}),
                StepTelemetry(latency_ms=10.0, prompt_tokens=100, completion_tokens=20),
            )
        return self._plan.pop(0)

    def health_check(self) -> tuple[bool, str]:
        return True, "fake-vlm-ok"


class _FakeApprovalHandler:
    def __init__(self, choices: list[ApprovalChoice]) -> None:
        self._choices = list(choices)
        self.decisions: list[PolicyDecision] = []

    def request_approval(self, decision: PolicyDecision) -> ApprovalChoice:
        self.decisions.append(decision)
        return self._choices.pop(0) if self._choices else ApprovalChoice.STOP


def test_engine_tiers_shift_change_and_teardown(tmp_path: Path) -> None:
    (tmp_path / "hello.txt").write_text("hello kantan", encoding="utf-8")

    cfg = KantanConfig(
        data_dir=tmp_path / ".kantan",
        workspace_dir=tmp_path,
        max_steps=10,
        shift_token_limit=1000,
        shift_reset_ratio=0.70,
    )
    os_adapter = _FakeOSAdapter()
    approver = _FakeApprovalHandler([ApprovalChoice.APPROVE])

    plan = [
        # Step 1: Tier 1 read file (exceeds 70% of 1000 tokens -> triggers shift change!)
        (
            ProposedAction(action=ActionType.READ_FILE, args={"path": "hello.txt"}),
            StepTelemetry(latency_ms=15.0, prompt_tokens=750, completion_tokens=50),
        ),
        # Step 2: Tier 3 hard-blocked .env read (must NOT execute, feeds denial back)
        (
            ProposedAction(action=ActionType.READ_FILE, args={"path": ".env"}),
            StepTelemetry(latency_ms=12.0, prompt_tokens=200, completion_tokens=20),
        ),
        # Step 3: Tier 2 write file (approved interactively)
        (
            ProposedAction(
                action=ActionType.WRITE_FILE,
                args={"path": "output.txt", "content": "verified"},
            ),
            StepTelemetry(latency_ms=18.0, prompt_tokens=200, completion_tokens=20),
        ),
        # Step 4: Complete
        (
            ProposedAction(
                action=ActionType.TASK_COMPLETE,
                args={"summary": "Created output.txt safely."},
            ),
            StepTelemetry(latency_ms=11.0, prompt_tokens=200, completion_tokens=20),
        ),
    ]
    vlm = _FakeVLMClient(plan)

    engine = AgentEngine(
        config=cfg,
        os_adapter=os_adapter,
        vlm_client=vlm,
        approval_handler=approver,
    )
    summary = engine.run(goal="Read hello.txt and write output.txt", mode=ExecutionMode.AUTO)

    assert summary.status == "completed"
    assert summary.steps_executed == 4
    assert summary.shifts_used >= 2
    assert (tmp_path / "output.txt").read_text(encoding="utf-8") == "verified"
    assert len(approver.decisions) == 1
    assert os_adapter.awake_entered == 1
    assert os_adapter.awake_exited == 1

    # Verify step 2 was recorded as blocked in ledger
    steps = engine.ledger.get_steps(summary.task_id)
    assert [s.status for s in steps] == ["ok", "blocked", "ok", "ok"]

    # Verify all temporary screenshots were cleaned up
    leftover = list(cfg.temp_shots_root.glob("**/*.jpg"))
    assert leftover == []


def test_local_tools_run_command_handles_non_utf8_bytes(tmp_path: Path) -> None:
    import sys

    from kantan.execution.local_tools import LocalTools

    tools = LocalTools(tmp_path)
    cmd = f'"{sys.executable}" -c "import sys; sys.stdout.buffer.write(b\'ok-\\x82-done\')"'
    res = tools.run_command(cmd)
    assert res.ok is True
    assert "ok-" in res.output
    assert "-done" in res.output
