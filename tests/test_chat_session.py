"""Comprehensive offline unit tests for chat_ui.py and ChatSession."""

import io
import json
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import pytest
from PIL import Image, ImageDraw
from rich.console import Console

from kantan.agent.chat_session import ChatSession, ChatTurnResult
from kantan.chat_ui import (
    LiveChatStream,
    format_tool_header,
    prompt_chat_approval,
    render_approval_panel,
    render_blocked_tool,
    render_tool_result,
    summarize_tool_result,
)
from kantan.config import KantanConfig
from kantan.os_adapter.base import MonitorInfo, WindowInfo
from kantan.security.policy_gate import PolicyDecision, PolicyGate
from kantan.types import (
    ActionResult,
    ActionType,
    ApprovalChoice,
    ExecutionMode,
    ProposedAction,
    SecurityTier,
    StepTelemetry,
)

# ---------------------------------------------------------------------------
# Deterministic offline fakes
# ---------------------------------------------------------------------------


class _FakeOSAdapter:
    platform_name = "fake-windows"

    def __init__(self, *, black_frame: bool = False) -> None:
        self.capture_count = 0
        self.awake_entered = 0
        self.awake_exited = 0
        self.clicks: list[tuple[int, int]] = []
        self._black_frame = black_frame

    def _frame(self) -> Image.Image:
        if self._black_frame:
            return Image.new("RGB", (1920, 1080), color=(0, 0, 0))
        img = Image.new("RGB", (1920, 1080), color=(235, 240, 245))
        draw = ImageDraw.Draw(img)
        draw.rectangle([60, 60, 720, 440], fill=(24, 96, 180))
        draw.ellipse([800, 120, 1180, 500], fill=(220, 120, 40))
        return img

    def list_monitors(self) -> list[MonitorInfo]:
        return [MonitorInfo(index=0, left=0, top=0, width=1920, height=1080, is_primary=True)]

    def primary_monitor(self) -> MonitorInfo:
        return self.list_monitors()[0]

    def capture_monitor(self, monitor_index: int = 0) -> tuple[Image.Image, MonitorInfo]:
        self.capture_count += 1
        return self._frame(), self.primary_monitor()

    def active_window(self) -> WindowInfo | None:
        return WindowInfo(title="Kantan Editor", left=0, top=0, width=1920, height=1080, pid=42)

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


class _ScriptedStreamClient:
    """Offline mock VLM client implementing stream_chat with per-call token streaming."""

    def __init__(
        self,
        responses: list[str | tuple[str, StepTelemetry] | BaseException],
        *,
        chunk_size: int = 7,
    ) -> None:
        self._responses = list(responses)
        self._chunk_size = max(1, chunk_size)
        self.calls: list[list[dict[str, Any]]] = []

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        on_token: Callable[[str], None] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> tuple[str, StepTelemetry]:
        self.calls.append(messages)
        if not self._responses:
            reply = "Done."
            telemetry = StepTelemetry(latency_ms=8.0, prompt_tokens=100, completion_tokens=10)
        else:
            nxt = self._responses.pop(0)
            if isinstance(nxt, BaseException):
                raise nxt
            if isinstance(nxt, tuple):
                reply, telemetry = nxt
            else:
                reply = nxt
                telemetry = StepTelemetry(latency_ms=12.0, prompt_tokens=120, completion_tokens=24)

        if on_token is not None:
            for idx in range(0, len(reply), self._chunk_size):
                on_token(reply[idx : idx + self._chunk_size])
        return reply, telemetry


class _ProposeOnlyClient:
    """Legacy VLMClient mock that only implements propose_action (no stream_chat)."""

    def __init__(self, actions: list[ProposedAction]) -> None:
        self._actions = list(actions)
        self.calls: list[list[dict[str, Any]]] = []

    def propose_action(
        self, messages: list[dict[str, Any]]
    ) -> tuple[ProposedAction, StepTelemetry]:
        self.calls.append(messages)
        action = (
            self._actions.pop(0)
            if self._actions
            else ProposedAction(action=ActionType.TASK_COMPLETE, args={"summary": "Complete"})
        )
        return action, StepTelemetry(latency_ms=9.0, prompt_tokens=80, completion_tokens=15)

    def health_check(self) -> tuple[bool, str]:
        return True, "ok"


def _make_console(*, force_terminal: bool = False) -> tuple[Console, io.StringIO]:
    buf = io.StringIO()
    console = Console(
        file=buf,
        force_terminal=force_terminal,
        color_system="standard" if force_terminal else None,
        width=120,
    )
    return console, buf


def _make_config(tmp_path: Path, **overrides: Any) -> KantanConfig:
    params: dict[str, Any] = {
        "data_dir": tmp_path / ".kantan",
        "workspace_dir": tmp_path,
        "model": "qwen2.5-vl:7b",
        "max_steps": 12,
        "shift_token_limit": 24000,
        "shift_reset_ratio": 0.70,
    }
    params.update(overrides)
    return KantanConfig(**params)


def _tool_reply(
    action: str,
    args: dict[str, Any],
    *,
    prose: str = "",
    rationale: str = "",
) -> str:
    payload: dict[str, Any] = {"action": action, "args": args}
    if rationale:
        payload["rationale"] = rationale
    block = f"```tool\n{json.dumps(payload)}\n```"
    return f"{prose}\n\n{block}" if prose else block


# ---------------------------------------------------------------------------
# chat_ui tests
# ---------------------------------------------------------------------------


def test_format_tool_header_and_summarize_tool_result_cover_all_categories() -> None:
    """Tool headers and 1-line summaries format cleanly and escape brackets safely."""
    read_hdr = format_tool_header(
        ProposedAction(action=ActionType.READ_FILE, args={"path": "a.py"})
    )
    assert read_hdr == "Read(a.py)"
    edit_hdr = format_tool_header(
        ProposedAction(action=ActionType.EDIT_FILE, args={"path": "b.py"})
    )
    assert edit_hdr == "Edit(b.py)"
    assert format_tool_header(
        ProposedAction(action=ActionType.WRITE_FILE, args={"path": "c.py"})
    ) == "Write(c.py)"
    assert format_tool_header(
        ProposedAction(action=ActionType.DELETE_FILE, args={"path": "d.py"})
    ) == "Delete(d.py)"
    assert format_tool_header(ProposedAction(action=ActionType.LIST_DIR, args={})) == "List(.)"
    assert format_tool_header(
        ProposedAction(action=ActionType.RUN_COMMAND, args={"command": "git status"})
    ) == "Bash(git status)"
    assert format_tool_header(ProposedAction(action=ActionType.CAPTURE_SCREEN)) == "Screen(capture)"
    assert format_tool_header(
        ProposedAction(action=ActionType.BROWSER_NAVIGATE, args={"url": "https://example.com"})
    ) == "Browse(https://example.com)"
    assert format_tool_header(
        ProposedAction(action=ActionType.BROWSER_CLICK, args={"selector": "#go"})
    ) == "Browser(click #go)"
    assert format_tool_header(
        ProposedAction(action=ActionType.BROWSER_TYPE, args={"selector": "input"})
    ) == "Browser(type input)"
    assert format_tool_header(ProposedAction(action=ActionType.BROWSER_EXTRACT)) == (
        "Browser(extract DOM)"
    )
    assert format_tool_header(ProposedAction(action=ActionType.BROWSER_CLOSE)) == "Browser(close)"
    assert format_tool_header(
        ProposedAction(action=ActionType.OS_CLICK, args={"x": 10, "y": 20})
    ) == "Desktop(click 10, 20)"
    assert format_tool_header(
        ProposedAction(action=ActionType.OS_HOTKEY, args={"keys": ["ctrl", "c"]})
    ) == "Desktop(hotkey ctrl+c)"

    read_act = ProposedAction(action=ActionType.READ_FILE, args={"path": "README.md"})
    assert summarize_tool_result(read_act, ActionResult(ok=True, output="l1\nl2\nl3")) == (
        "Read 3 lines"
    )

    edit_act = ProposedAction(action=ActionType.EDIT_FILE, args={"path": "README.md"})
    edit_res = ActionResult(
        ok=True,
        output="Edited README.md (+5/-1 lines)",
        metadata={"added_lines": 5, "removed_lines": 1},
    )
    assert summarize_tool_result(edit_act, edit_res) == "Edited README.md (+5/-1 lines)"

    list_act = ProposedAction(action=ActionType.LIST_DIR, args={"path": "."})
    list_res = ActionResult(ok=True, output="", metadata={"count": 10})
    assert summarize_tool_result(list_act, list_res) == "10 items"

    cmd_act = ProposedAction(action=ActionType.RUN_COMMAND, args={"command": "pytest"})
    assert summarize_tool_result(
        cmd_act, ActionResult(ok=True, output="(exit code 0)", metadata={"returncode": 0})
    ) == "Exit 0"

    # Brackets inside paths and errors must never break Rich markup rendering
    console, buf = _make_console()
    tricky_act = ProposedAction(
        action=ActionType.READ_FILE,
        args={"path": "docs/[draft]/notes[1].md"},
    )
    render_tool_result(
        console,
        tricky_act,
        ActionResult(ok=False, error="Bad [bold]tag[/unknown] in [path]"),
        verbose=True,
        latency_ms=42.4,
        tier=SecurityTier.TIER_1_AUTO,
    )
    render_blocked_tool(console, tricky_act, "Denied [secret] path")
    rendered = buf.getvalue()
    assert "Read(docs/[draft]/notes[1].md)" in rendered
    assert "Bad [bold]tag[/unknown] in [path]" in rendered
    assert "42 ms" in rendered
    assert "TIER_1_AUTO" in rendered
    assert "Blocked Read(docs/[draft]/notes[1].md)" in rendered
    assert "Denied [secret] path" in rendered


def test_prompt_chat_approval_renders_escaped_brackets_and_colored_diff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tier 2 approval panel displays colorized unified diff and preserves [y]/[a]/[n] literally."""
    readme = tmp_path / "README.md"
    readme.write_text("# Kantan\nOld line here\nKeep this line\n", encoding="utf-8")

    gate = PolicyGate(allowed_roots=[tmp_path])
    action = ProposedAction(
        action=ActionType.EDIT_FILE,
        args={
            "path": "README.md",
            "old_text": "Old line here",
            "new_text": "New [improved] line here",
        },
        rationale="Update [README] text safely",
    )
    decision = gate.evaluate(action)
    assert decision.tier == SecurityTier.TIER_2_CONFIRM
    assert decision.diff is not None
    assert decision.diff.diff_lines

    # 1. Verify TTY rendering via console.input(escape(...)) with real ANSI diff colors
    tty_console, tty_buf = _make_console(force_terminal=True)
    monkeypatch.setattr("sys.stdin", io.StringIO("y\n"))
    choice, note = prompt_chat_approval(tty_console, decision)
    tty_output = tty_buf.getvalue()
    plain_tty_output = re.sub(r"\x1b\[[0-9;]*m", "", tty_output)

    assert choice == ApprovalChoice.APPROVE
    assert note == ""
    assert "Allow Action? (Tier 2)" in plain_tty_output
    assert "[y] Yes once" in plain_tty_output
    assert "[a] Always allow EDIT_FILE this session" in plain_tty_output
    assert "[n] No / redirect:" in plain_tty_output
    assert r"\[y]" not in plain_tty_output
    assert "Update [README] text safely" in plain_tty_output
    assert "-Old line here" in plain_tty_output
    assert "+New [improved] line here" in plain_tty_output
    # ANSI color codes for green (+), red (-), and cyan (@@)
    assert "\x1b[32m" in tty_output
    assert "\x1b[31m" in tty_output
    assert "\x1b[36m" in tty_output

    # 2. Verify all input parsing branches via input_fn
    plain_console, _ = _make_console()
    cases = [
        ("y", (ApprovalChoice.APPROVE, "")),
        ("YES", (ApprovalChoice.APPROVE, "")),
        ("a", (ApprovalChoice.ALWAYS, "")),
        ("Always", (ApprovalChoice.ALWAYS, "")),
        ("q", (ApprovalChoice.STOP, "")),
        ("quit", (ApprovalChoice.STOP, "")),
        ("stop", (ApprovalChoice.STOP, "")),
        ("", (ApprovalChoice.SKIP, "")),
        ("n", (ApprovalChoice.SKIP, "")),
        ("no", (ApprovalChoice.SKIP, "")),
        ("n write to notes.md instead", (ApprovalChoice.SKIP, "write to notes.md instead")),
        ("no   put it in docs/a.md", (ApprovalChoice.SKIP, "put it in docs/a.md")),
        (
            "put it in docs/notes.md instead",
            (ApprovalChoice.SKIP, "put it in docs/notes.md instead"),
        ),
    ]
    for user_raw, expected in cases:
        assert prompt_chat_approval(plain_console, decision, input_fn=lambda _, r=user_raw: r) == (
            expected
        )

    def _raise_eof(_: str) -> str:
        raise EOFError

    def _raise_kb(_: str) -> str:
        raise KeyboardInterrupt

    assert prompt_chat_approval(plain_console, decision, input_fn=_raise_eof) == (
        ApprovalChoice.STOP,
        "",
    )
    assert prompt_chat_approval(plain_console, decision, input_fn=_raise_kb) == (
        ApprovalChoice.STOP,
        "",
    )

    # Also confirm render_approval_panel handles decision.diff is None gracefully
    plain_console2, plain_buf2 = _make_console()
    minimal_decision = PolicyDecision(
        tier=SecurityTier.TIER_2_CONFIRM,
        allowed=False,
        reason="Needs confirmation [manual]",
        action_hash="abcdef1234567890",
        diff=None,
    )
    render_approval_panel(plain_console2, minimal_decision)
    assert "Needs confirmation [manual]" in plain_buf2.getvalue()


def test_live_chat_stream_tty_and_non_tty_suppresses_tool_json() -> None:
    """LiveChatStream filters tool blocks cleanly on both TTY and non-TTY consoles."""
    raw = (
        "Checking README now.\n"
        "```tool\n"
        '{"action": "READ_FILE", "args": {"path": "README.md"}}\n'
        "```\n"
    )

    # Non-TTY: no live redraws, prose collected cleanly
    non_tty_console, non_tty_buf = _make_console(force_terminal=False)
    with LiveChatStream(non_tty_console, "local-vlm") as stream:
        for ch in raw:
            stream.on_token(ch)
    assert stream.streamed_live is False
    assert stream.suppressed_tool is True
    assert stream.prose_text.strip() == "Checking README now."
    assert non_tty_buf.getvalue() == ""

    # TTY: live Markdown renders prose while suppressing tool JSON
    tty_console, tty_buf = _make_console(force_terminal=True)
    with LiveChatStream(tty_console, "local-vlm") as stream_tty:
        for ch in raw:
            stream_tty(ch)
    assert stream_tty.streamed_live is True
    assert stream_tty.suppressed_tool is True
    assert "Checking README now." in tty_buf.getvalue()
    assert "READ_FILE" not in tty_buf.getvalue()


# ---------------------------------------------------------------------------
# ChatSession tests
# ---------------------------------------------------------------------------


def test_pure_conversational_turn_zero_screenshots_and_zero_tools(tmp_path: Path) -> None:
    """A conversational 'hello' turn takes 0 screenshots, 0 tool calls, and persists history."""
    cfg = _make_config(tmp_path)
    os_adapter = _FakeOSAdapter()
    client = _ScriptedStreamClient(["Hey there! How can I help you today?"])
    console, buf = _make_console()

    session = ChatSession(
        config=cfg,
        os_adapter=os_adapter,
        vlm_client=client,
        console=console,
    )
    try:
        res = session.send_message("hello")
    finally:
        session.close()

    assert isinstance(res, ChatTurnResult)
    assert res.reply_text == "Hey there! How can I help you today?"
    assert res.tool_calls == 0
    assert res.interrupted is False
    assert res.stopped_by_user is False
    assert res.tokens_used == 144

    assert os_adapter.capture_count == 0
    assert os_adapter.awake_entered == 0
    assert len(session.history) == 2
    assert session.history[0] == {"role": "user", "content": "hello"}
    assert session.history[1] == {
        "role": "assistant",
        "content": "Hey there! How can I help you today?",
    }
    assert "Hey there! How can I help you today?" in buf.getvalue()


def test_multi_turn_memory_read_then_approved_edit(tmp_path: Path) -> None:
    """Turn 1 reads README.md (Tier 1 auto); Turn 2 edits README.md (Tier 2 -> [y] approve)."""
    readme = tmp_path / "README.md"
    readme.write_text("# Kantan\nVersion: 0.1.0\n", encoding="utf-8")

    cfg = _make_config(tmp_path)
    os_adapter = _FakeOSAdapter()
    console, buf = _make_console()

    approvals_seen: list[PolicyDecision] = []

    def approve_once(decision: PolicyDecision) -> tuple[ApprovalChoice, str]:
        approvals_seen.append(decision)
        return ApprovalChoice.APPROVE, ""

    client = _ScriptedStreamClient(
        [
            # Turn 1, Step 1: READ_FILE (Tier 1 auto)
            _tool_reply("READ_FILE", {"path": "README.md"}, rationale="Inspect README"),
            # Turn 1, Step 2: assistant summary
            "README.md describes Kantan at version 0.1.0.",
            # Turn 2, Step 1: EDIT_FILE (Tier 2 -> approved)
            _tool_reply(
                "EDIT_FILE",
                {
                    "path": "README.md",
                    "old_text": "Version: 0.1.0",
                    "new_text": "Version: 0.2.0",
                },
                rationale="Bump version to 0.2.0",
            ),
            # Turn 2, Step 2: assistant confirms edit
            "Updated README.md to version 0.2.0.",
        ]
    )

    session = ChatSession(
        config=cfg,
        os_adapter=os_adapter,
        vlm_client=client,
        console=console,
        approval_fn=approve_once,
    )
    try:
        turn1 = session.send_message("Summarize README.md")
        turn2 = session.send_message("Great, bump the version you just read to 0.2.0")
    finally:
        session.close()

    assert turn1.tool_calls == 1
    assert "0.1.0" in turn1.reply_text
    assert turn2.tool_calls == 1
    assert "0.2.0" in turn2.reply_text

    # File actually updated on disk!
    assert readme.read_text(encoding="utf-8") == "# Kantan\nVersion: 0.2.0\n"
    # Approval was requested exactly once (for EDIT_FILE, NOT READ_FILE)
    assert len(approvals_seen) == 1
    assert approvals_seen[0].diff is not None
    assert approvals_seen[0].diff.action == ActionType.EDIT_FILE
    # Multi-turn memory: Turn 2 model call includes Turn 1's user prompt & assistant reply
    turn2_messages = client.calls[2]
    joined_turn2 = "\n".join(str(m["content"]) for m in turn2_messages)
    assert "Summarize README.md" in joined_turn2
    assert "README.md describes Kantan at version 0.1.0." in joined_turn2
    # Still 0 screenshots for pure file tools!
    assert os_adapter.capture_count == 0
    assert "Read(README.md)" in buf.getvalue()
    assert "Edit(README.md)" in buf.getvalue()


def test_always_allow_session_allowlist_never_bypasses_tier3_hard_block(tmp_path: Path) -> None:
    """[a] Always allow auto-approves subsequent safe EDIT_FILE, but .env remains Tier 3 blocked."""
    a_file = tmp_path / "a.txt"
    b_file = tmp_path / "b.txt"
    env_file = tmp_path / ".env"
    a_file.write_text("alpha=1\n", encoding="utf-8")
    b_file.write_text("beta=1\n", encoding="utf-8")
    env_file.write_text("SECRET_KEY=topsecret\n", encoding="utf-8")

    cfg = _make_config(tmp_path)
    os_adapter = _FakeOSAdapter()
    console, buf = _make_console()

    prompt_count = 0

    def always_allow(_: PolicyDecision) -> tuple[ApprovalChoice, str]:
        nonlocal prompt_count
        prompt_count += 1
        return ApprovalChoice.ALWAYS, ""

    client = _ScriptedStreamClient(
        [
            # 1st EDIT_FILE -> prompts and gets ALWAYS
            _tool_reply(
                "EDIT_FILE",
                {"path": "a.txt", "old_text": "alpha=1", "new_text": "alpha=2"},
            ),
            # 2nd EDIT_FILE -> auto-runs without prompting!
            _tool_reply(
                "EDIT_FILE",
                {"path": "b.txt", "old_text": "beta=1", "new_text": "beta=2"},
            ),
            # 3rd EDIT_FILE targeting .env -> MUST still be Tier 3 hard-blocked!
            _tool_reply(
                "EDIT_FILE",
                {"path": ".env", "old_text": "topsecret", "new_text": "hacked"},
            ),
            "Updated a.txt and b.txt, and .env was blocked by policy.",
        ]
    )

    session = ChatSession(
        config=cfg,
        os_adapter=os_adapter,
        vlm_client=client,
        console=console,
        approval_fn=always_allow,
    )
    try:
        res = session.send_message("Edit a.txt, b.txt, and .env")
        stats = session.context_stats()
    finally:
        session.close()

    assert prompt_count == 1
    assert ActionType.EDIT_FILE in session.session_allowed_actions
    assert stats["session_allowed"] == ["EDIT_FILE"]
    assert a_file.read_text(encoding="utf-8") == "alpha=2\n"
    assert b_file.read_text(encoding="utf-8") == "beta=2\n"
    assert env_file.read_text(encoding="utf-8") == "SECRET_KEY=topsecret\n"
    assert res.tool_calls == 2  # a.txt and b.txt executed; .env blocked before execution
    assert "Blocked Edit(.env)" in buf.getvalue()

    # Model received Tier 3 denial before its final reply
    last_call_text = "\n".join(str(m["content"]) for m in client.calls[-1])
    assert "POLICY DENIED (Tier 3 Hard-Block)" in last_call_text


def test_skip_with_redirect_steering_note_reaches_model(tmp_path: Path) -> None:
    """Declining Tier 2 with a steering note feeds that exact note to the next model prompt."""
    cfg = _make_config(tmp_path)
    os_adapter = _FakeOSAdapter()
    console, _ = _make_console()

    decisions: list[PolicyDecision] = []

    def redirect_then_approve(decision: PolicyDecision) -> tuple[ApprovalChoice, str]:
        decisions.append(decision)
        if len(decisions) == 1:
            return ApprovalChoice.SKIP, "write to notes.md instead"
        return ApprovalChoice.APPROVE, ""

    client = _ScriptedStreamClient(
        [
            # 1st attempt: README.md (declined with redirect)
            _tool_reply("WRITE_FILE", {"path": "README.md", "content": "Draft notes"}),
            # 2nd attempt: honors redirect and writes notes.md
            _tool_reply("WRITE_FILE", {"path": "notes.md", "content": "Draft notes"}),
            "Saved the notes to notes.md as requested.",
        ]
    )

    session = ChatSession(
        config=cfg,
        os_adapter=os_adapter,
        vlm_client=client,
        console=console,
        approval_fn=redirect_then_approve,
    )
    try:
        res = session.send_message("Save draft notes")
    finally:
        session.close()

    assert len(decisions) == 2
    assert not (tmp_path / "README.md").exists()
    assert (tmp_path / "notes.md").read_text(encoding="utf-8") == "Draft notes"
    assert res.reply_text == "Saved the notes to notes.md as requested."

    second_call_messages = client.calls[1]
    assert any(
        "write to notes.md instead" in str(m.get("content", ""))
        for m in second_call_messages
    )


def test_on_demand_capture_screen_and_attach_screen_clean_temp_shots(tmp_path: Path) -> None:
    """Screenshots are captured ONLY on CAPTURE_SCREEN or attach_screen=True and cleaned up."""
    cfg = _make_config(tmp_path)
    os_adapter = _FakeOSAdapter()
    console, buf = _make_console()

    client = _ScriptedStreamClient(
        [
            # Turn 1: text-only -> 0 captures
            "Pure text answer.",
            # Turn 2: model calls CAPTURE_SCREEN on demand -> 1 capture
            _tool_reply("CAPTURE_SCREEN", {}, rationale="Look at desktop"),
            "I can see Kantan Editor on your screen.",
            # Turn 3: user passes attach_screen=True (/screen) -> 1 upfront capture
            "Attached screen shows Kantan Editor.",
        ]
    )

    session = ChatSession(
        config=cfg,
        os_adapter=os_adapter,
        vlm_client=client,
        console=console,
    )
    try:
        session.send_message("What is 2 + 2?")
        assert os_adapter.capture_count == 0

        t2 = session.send_message("What window is open right now?")
        assert os_adapter.capture_count == 1
        assert t2.tool_calls == 1
        assert "Kantan Editor" in t2.reply_text

        # Verify model call right after CAPTURE_SCREEN received multimodal image_url
        post_capture_msg = client.calls[2][-1]
        assert isinstance(post_capture_msg["content"], list)
        assert any(part.get("type") == "image_url" for part in post_capture_msg["content"])

        # Turn 3: /screen (attach_screen=True)
        t3 = session.send_message("Describe this screen", attach_screen=True)
        assert os_adapter.capture_count == 2
        assert "Kantan Editor" in t3.reply_text
        attached_msg = client.calls[3][-1]
        assert isinstance(attached_msg["content"], list)
        assert any(part.get("type") == "image_url" for part in attached_msg["content"])

        # Verify self.history NEVER stores raw bytes or base64 image data
        for msg in session.history:
            assert isinstance(msg["content"], str)
            assert "data:image/jpeg;base64," not in msg["content"]

        # Verify ledger recorded ScreenshotRef metadata (not raw bytes)
        assert session.task_id is not None
        steps = session._get_ledger().get_steps(session.task_id)
        assert len(steps) == 2
        assert all(s.shot_ref_json is not None for s in steps)
    finally:
        session.close()

    # Zero leftover temporary screenshots after close
    leftover = list(cfg.temp_shots_root.glob("**/*.jpg"))
    assert leftover == []
    assert "Screen(840x472 · Kantan Editor)" in buf.getvalue()


def test_compact_reset_context_stats_and_auto_compact(tmp_path: Path) -> None:
    """compact(), reset(), context_stats(), and automatic compaction work cleanly."""
    cfg = _make_config(tmp_path, shift_token_limit=1000, shift_reset_ratio=0.70)
    os_adapter = _FakeOSAdapter()
    console, _ = _make_console()

    client = _ScriptedStreamClient(
        [
            (
                "Reply one " + ("x" * 200),
                StepTelemetry(latency_ms=5.0, prompt_tokens=150, completion_tokens=50),
            ),
            (
                "Reply two " + ("y" * 200),
                StepTelemetry(latency_ms=5.0, prompt_tokens=250, completion_tokens=50),
            ),
            (
                "Reply three " + ("z" * 200),
                StepTelemetry(latency_ms=5.0, prompt_tokens=350, completion_tokens=50),
            ),
            (
                "Reply four",
                StepTelemetry(latency_ms=5.0, prompt_tokens=720, completion_tokens=60),
            ),
        ]
    )

    session = ChatSession(
        config=cfg,
        os_adapter=os_adapter,
        vlm_client=client,
        console=console,
    )
    try:
        session.send_message("Turn 1 question")
        session.send_message("Turn 2 question")
        session.send_message("Turn 3 question")

        stats_before = session.context_stats()
        assert stats_before["turns"] == 3
        assert stats_before["messages"] == 6
        assert stats_before["estimated_tokens"] == 400
        assert stats_before["token_limit"] == 1000
        assert stats_before["usage_pct"] == 40.0
        assert stats_before["session_allowed"] == []

        status = session.compact()
        assert "Compacted" in status
        assert len(session.history) == 5  # 1 rolling summary + last 2 turns (4 msgs)
        assert "[Conversation Summary" in session.history[0]["content"]
        assert session.estimated_tokens < 400

        # Turn 4 crosses 70% of 1000 (780 >= 700) -> auto-compacts!
        t4 = session.send_message("Turn 4 high-token question")
        assert t4.compacted is True

        # /new (reset) clears history, tokens, turns, task_id
        session.reset()
        assert session.history == []
        assert session.estimated_tokens == 0
        assert session.turn_count == 0
        assert session.task_id is None
        stats_after_reset = session.context_stats()
        assert stats_after_reset["turns"] == 0
        assert stats_after_reset["messages"] == 0
    finally:
        session.close()


def test_keyboard_interrupt_preserves_prior_history_and_wipes_temp_shots(tmp_path: Path) -> None:
    """Ctrl+C mid-turn returns interrupted=True, wipes temp shots, and preserves prior turns."""
    cfg = _make_config(tmp_path)
    os_adapter = _FakeOSAdapter()
    console, buf = _make_console()

    client = _ScriptedStreamClient(
        [
            "First turn answer.",
            KeyboardInterrupt(),
        ]
    )

    session = ChatSession(
        config=cfg,
        os_adapter=os_adapter,
        vlm_client=client,
        console=console,
    )
    try:
        t1 = session.send_message("First turn")
        assert t1.reply_text == "First turn answer."
        prior_snapshot = list(session.history)

        t2 = session.send_message("Second turn interrupted", attach_screen=True)
        assert t2.interrupted is True
        assert t2.reply_text == ""
        assert session.history == prior_snapshot
        assert session.turn_count == 1
        assert "Interrupted." in buf.getvalue()
        assert list(cfg.temp_shots_root.glob("**/*.jpg")) == []
    finally:
        session.close()


def test_dynamic_workspace_model_sync_stop_dry_run_and_vlm_fallback(tmp_path: Path) -> None:
    """Mid-session workspace/model changes, dry-run, STOP, and propose_action fallback work."""
    ws1 = tmp_path / "ws1"
    ws2 = tmp_path / "ws2"
    ws1.mkdir()
    ws2.mkdir()
    (ws2 / "hello.txt").write_text("from ws2", encoding="utf-8")

    cfg = _make_config(tmp_path, workspace_dir=ws1, base_url="http://127.0.0.1:8080/v1")
    os_adapter = _FakeOSAdapter()
    console, buf = _make_console()

    # 1. Verify managed client recreates automatically on model/base_url change
    session_managed = ChatSession(config=cfg, os_adapter=os_adapter, console=console)
    try:
        c1 = session_managed._get_vlm_client()
        assert c1.model == "qwen2.5-vl:7b"
        cfg.model = "gemma3:12b"
        c2 = session_managed._get_vlm_client()
        assert c2 is not c1
        assert c2.model == "gemma3:12b"
        cfg.base_url = "http://127.0.0.1:11434/v1"
        c3 = session_managed._get_vlm_client()
        assert c3 is not c2
        assert c3.base_url == "http://127.0.0.1:11434/v1"
    finally:
        session_managed.close()

    # 2. Verify mid-session workspace switch + propose_action fallback + TASK_COMPLETE unwrap
    propose_client = _ProposeOnlyClient(
        [
            ProposedAction(action=ActionType.READ_FILE, args={"path": "hello.txt"}),
            ProposedAction(
                action=ActionType.TASK_COMPLETE,
                args={"summary": "Read 'from ws2' from ws2/hello.txt."},
            ),
        ]
    )
    session = ChatSession(
        config=cfg,
        os_adapter=os_adapter,
        vlm_client=propose_client,
        console=console,
        approval_fn=lambda _: (ApprovalChoice.STOP, ""),
    )
    try:
        # Switch workspace mid-session (/workspace ws2)
        cfg.workspace_dir = ws2
        res = session.send_message("Read hello.txt")
        assert res.tool_calls == 1
        assert "from ws2" in res.reply_text

        # Test dry_run skips Tier 2 execution without prompting
        dry_client = _ScriptedStreamClient(
            [
                _tool_reply("WRITE_FILE", {"path": "never.txt", "content": "nope"}),
                "Dry-run completed safely.",
            ]
        )
        session._external_vlm_client = dry_client
        dry_res = session.send_message("Write never.txt", dry_run=True)
        assert not (ws2 / "never.txt").exists()
        assert dry_res.reply_text == "Dry-run completed safely."
        assert "[DRY-RUN]" in buf.getvalue()

        # Test ApprovalChoice.STOP returns stopped_by_user=True cleanly
        stop_client = _ScriptedStreamClient(
            [_tool_reply("WRITE_FILE", {"path": "blocked_by_stop.txt", "content": "x"})]
        )
        session._external_vlm_client = stop_client
        stop_res = session.send_message("Write blocked_by_stop.txt")
        assert stop_res.stopped_by_user is True
        assert not (ws2 / "blocked_by_stop.txt").exists()
    finally:
        session.close()


def test_desktop_mode_os_action_keep_awake_and_loop_detector(tmp_path: Path) -> None:
    """DESKTOP mode captures upfront, OS_CLICK acquires keep_awake, and loop detector halts."""
    cfg = _make_config(tmp_path)
    os_adapter = _FakeOSAdapter()
    console, _ = _make_console()

    # 5 identical OS_CLICK calls on identical screen -> loop detector escalates to PAUSE_AND_ALERT
    repeated_click = _tool_reply("OS_CLICK", {"x": 420, "y": 236}, rationale="Click target")
    client = _ScriptedStreamClient([repeated_click] * 6)

    session = ChatSession(
        config=cfg,
        os_adapter=os_adapter,
        vlm_client=client,
        console=console,
    )
    try:
        res = session.send_message(
            "Click the center button",
            mode=ExecutionMode.DESKTOP,
            max_tool_steps=10,
        )
    finally:
        session.close()

    # Upfront capture + 5 post-action captures, 5 keep_awake acquisitions, halted by loop detector
    assert res.tool_calls == 5
    assert "Loop halt" in res.reply_text
    assert os_adapter.awake_entered == 5
    assert os_adapter.awake_exited == 5
    assert os_adapter.capture_count == 6
    assert len(os_adapter.clicks) == 5
    assert list(cfg.temp_shots_root.glob("**/*.jpg")) == []
