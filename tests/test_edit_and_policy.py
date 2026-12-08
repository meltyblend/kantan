"""Unit tests for LocalTools.edit_file, ExecutionRouter, ActionDiff, and PolicyGate."""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from kantan.execution.local_tools import LocalTools
from kantan.execution.router import ExecutionRouter
from kantan.security.action_diff import ActionDiff, build_action_diff
from kantan.security.policy_gate import PolicyGate, TerminalApprovalHandler
from kantan.types import ActionType, ApprovalChoice, ProposedAction, SecurityTier


def _make_router(workspace: Path) -> ExecutionRouter:
    """Create an ExecutionRouter backed by real LocalTools and mocked browser/OS."""
    return ExecutionRouter(
        local_tools=LocalTools(workspace_dir=workspace),
        browser=MagicMock(),
        os_adapter=MagicMock(),
    )


# ---------------------------------------------------------------------------
# LocalTools.edit_file
# ---------------------------------------------------------------------------


def test_local_tools_edit_file_single_replacement(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("def greet():\n    return 'hello'\n", encoding="utf-8")

    tools = LocalTools(workspace_dir=tmp_path)
    res = tools.edit_file("app.py", "return 'hello'", "return 'world'")

    assert res.ok is True
    assert res.error is None
    assert target.read_text(encoding="utf-8") == "def greet():\n    return 'world'\n"
    assert f"Edited {target.resolve()} (+1/-1 lines)" == res.output
    assert res.metadata == {
        "path": str(target.resolve()),
        "replacements": 1,
        "added_lines": 1,
        "removed_lines": 1,
    }


def test_local_tools_edit_file_multiline_line_counts(tmp_path: Path) -> None:
    target = tmp_path / "notes.md"
    target.write_text("title\n---\nbody\n", encoding="utf-8")

    tools = LocalTools(workspace_dir=tmp_path)
    res = tools.edit_file("notes.md", "---", "line_a\nline_b\nline_c")

    assert res.ok is True
    assert target.read_text(encoding="utf-8") == "title\nline_a\nline_b\nline_c\nbody\n"
    assert res.metadata["added_lines"] == 3
    assert res.metadata["removed_lines"] == 1
    assert "(+3/-1 lines)" in res.output


def test_local_tools_edit_file_replace_all(tmp_path: Path) -> None:
    target = tmp_path / "config.txt"
    target.write_text("foo=1\nbar=foo\nbaz=foo\n", encoding="utf-8")

    tools = LocalTools(workspace_dir=tmp_path)
    res = tools.edit_file("config.txt", "foo", "qux", replace_all=True)

    assert res.ok is True
    assert target.read_text(encoding="utf-8") == "qux=1\nbar=qux\nbaz=qux\n"
    assert res.metadata["replacements"] == 3
    assert res.metadata["added_lines"] == 3
    assert res.metadata["removed_lines"] == 3


def test_local_tools_edit_file_missing_old_text(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    original = "x = 1\n"
    target.write_text(original, encoding="utf-8")

    tools = LocalTools(workspace_dir=tmp_path)
    res = tools.edit_file("app.py", "does_not_exist", "y = 2")

    assert res.ok is False
    assert res.error is not None
    assert "old_text not found" in res.error
    assert target.read_text(encoding="utf-8") == original


def test_local_tools_edit_file_empty_old_text(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("x = 1\n", encoding="utf-8")

    tools = LocalTools(workspace_dir=tmp_path)
    res = tools.edit_file("app.py", "", "y = 2")

    assert res.ok is False
    assert res.error is not None
    assert "non-empty" in res.error


def test_local_tools_edit_file_ambiguous_multiple_matches(tmp_path: Path) -> None:
    target = tmp_path / "dup.txt"
    original = "alpha\nbeta\nalpha\nalpha\n"
    target.write_text(original, encoding="utf-8")

    tools = LocalTools(workspace_dir=tmp_path)
    res = tools.edit_file("dup.txt", "alpha", "omega", replace_all=False)

    assert res.ok is False
    assert res.error is not None
    assert "matched 3 places" in res.error
    assert "replace_all=true" in res.error
    assert target.read_text(encoding="utf-8") == original


def test_local_tools_edit_file_nonexistent_file(tmp_path: Path) -> None:
    tools = LocalTools(workspace_dir=tmp_path)
    res = tools.edit_file("missing.txt", "a", "b")

    assert res.ok is False
    assert res.error is not None
    assert "File not found" in res.error


# ---------------------------------------------------------------------------
# ExecutionRouter
# ---------------------------------------------------------------------------


def test_router_dispatches_edit_file_and_capture_screen(tmp_path: Path) -> None:
    target = tmp_path / "hello.py"
    target.write_text("msg = 'old'\nmsg2 = 'old'\n", encoding="utf-8")
    router = _make_router(tmp_path)

    res_single = router.execute(
        ProposedAction(
            action=ActionType.EDIT_FILE,
            args={"path": "hello.py", "old_text": "msg = 'old'", "new_text": "msg = 'new'"},
        )
    )
    assert res_single.ok is True
    assert target.read_text(encoding="utf-8") == "msg = 'new'\nmsg2 = 'old'\n"

    res_all = router.execute(
        ProposedAction(
            action=ActionType.EDIT_FILE,
            args={
                "path": "hello.py",
                "old_text": "msg",
                "new_text": "greeting",
                "replace_all": True,
            },
        )
    )
    assert res_all.ok is True
    assert res_all.metadata["replacements"] == 2
    assert target.read_text(encoding="utf-8") == "greeting = 'new'\ngreeting2 = 'old'\n"

    res_capture = router.execute(ProposedAction(action=ActionType.CAPTURE_SCREEN))
    assert res_capture.ok is True
    assert res_capture.output == "Screen capture handled by perception loop."


# ---------------------------------------------------------------------------
# ActionDiff & build_action_diff
# ---------------------------------------------------------------------------


def test_action_diff_default_diff_lines_backward_compatible() -> None:
    diff = ActionDiff(
        action=ActionType.WRITE_FILE,
        summary="WRITE_FILE: demo.txt",
        target="demo.txt",
        details={},
        risk_reason="Test",
    )
    assert diff.diff_lines == []


def test_build_action_diff_edit_file_unified_diff(tmp_path: Path) -> None:
    target = tmp_path / "calc.py"
    target.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")

    action = ProposedAction(
        action=ActionType.EDIT_FILE,
        args={"path": "calc.py", "old_text": "return a - b", "new_text": "return a + b"},
    )
    diff = build_action_diff(action, workspace_dir=tmp_path)

    assert diff.summary == "Edit file: calc.py"
    assert diff.target == "calc.py"
    assert any(line.startswith("@@") for line in diff.diff_lines)
    assert any(line == "-    return a - b" for line in diff.diff_lines)
    assert any(line == "+    return a + b" for line in diff.diff_lines)


def test_build_action_diff_edit_file_caps_huge_diff(tmp_path: Path) -> None:
    target = tmp_path / "big.txt"
    old_block = "\n".join(f"old_line_{i}" for i in range(60))
    new_block = "\n".join(f"new_line_{i}" for i in range(60))
    target.write_text(old_block + "\n", encoding="utf-8")

    action = ProposedAction(
        action=ActionType.EDIT_FILE,
        args={"path": "big.txt", "old_text": old_block, "new_text": new_block},
    )
    diff = build_action_diff(action, workspace_dir=tmp_path)

    assert len(diff.diff_lines) <= 40
    assert "truncated" in diff.diff_lines[-1]


def test_build_action_diff_edit_file_without_workspace_dir() -> None:
    action = ProposedAction(
        action=ActionType.EDIT_FILE,
        args={"path": "virtual.py", "old_text": "x = 1", "new_text": "x = 2"},
    )
    diff = build_action_diff(action)

    assert diff.summary == "Edit file: virtual.py"
    assert any(line.startswith("@@") for line in diff.diff_lines)
    assert "-x = 1" in diff.diff_lines
    assert "+x = 2" in diff.diff_lines


def test_build_action_diff_write_file_existing_and_new(tmp_path: Path) -> None:
    existing = tmp_path / "existing.txt"
    existing.write_text("line1\nline2\nline3\n", encoding="utf-8")

    # Overwriting existing file produces unified diff
    overwrite_action = ProposedAction(
        action=ActionType.WRITE_FILE,
        args={"path": "existing.txt", "content": "line1\nline2_changed\nline3\n"},
    )
    diff_overwrite = build_action_diff(overwrite_action, workspace_dir=tmp_path)
    assert any(line.startswith("@@") for line in diff_overwrite.diff_lines)
    assert "-line2" in diff_overwrite.diff_lines
    assert "+line2_changed" in diff_overwrite.diff_lines

    # Brand-new file produces up to 20 +<line> lines
    new_content = "\n".join(f"row_{i}" for i in range(30))
    create_action = ProposedAction(
        action=ActionType.WRITE_FILE,
        args={"path": "brand_new.txt", "content": new_content},
    )
    diff_create = build_action_diff(create_action, workspace_dir=tmp_path)
    assert len(diff_create.diff_lines) == 20
    assert all(line.startswith("+") for line in diff_create.diff_lines)
    assert diff_create.diff_lines[0] == "+row_0"
    assert diff_create.diff_lines[-1] == "+row_19"
    assert "10 more lines" in diff_create.details.get("diff_truncated", "")


def test_build_action_diff_capture_screen() -> None:
    diff = build_action_diff(ProposedAction(action=ActionType.CAPTURE_SCREEN))
    assert diff.summary == "Capture desktop screenshot"


# ---------------------------------------------------------------------------
# PolicyGate
# ---------------------------------------------------------------------------


def test_policy_gate_capture_screen_is_tier1(tmp_path: Path) -> None:
    gate = PolicyGate(allowed_roots=[tmp_path])
    decision = gate.evaluate(ProposedAction(action=ActionType.CAPTURE_SCREEN))

    assert decision.tier == SecurityTier.TIER_1_AUTO
    assert decision.allowed is True
    assert decision.reason == "On-demand screen capture is read-only."


def test_policy_gate_edit_file_in_workspace_is_tier2_with_diff(tmp_path: Path) -> None:
    target = tmp_path / "module.py"
    target.write_text("VALUE = 1\n", encoding="utf-8")
    gate = PolicyGate(allowed_roots=[tmp_path])

    action = ProposedAction(
        action=ActionType.EDIT_FILE,
        args={"path": "module.py", "old_text": "VALUE = 1", "new_text": "VALUE = 2"},
    )
    decision = gate.evaluate(action)

    assert decision.tier == SecurityTier.TIER_2_CONFIRM
    assert decision.allowed is False
    assert decision.reason == "File edit inside workspace requires user confirmation."
    assert decision.diff is not None
    assert decision.diff.summary == "Edit file: module.py"
    assert any(line.startswith("@@") for line in decision.diff.diff_lines)
    assert "-VALUE = 1" in decision.diff.diff_lines
    assert "+VALUE = 2" in decision.diff.diff_lines


def test_policy_gate_session_allowlist_auto_approves_in_workspace_edit(tmp_path: Path) -> None:
    (tmp_path / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    gate = PolicyGate(allowed_roots=[tmp_path])

    action = ProposedAction(
        action=ActionType.EDIT_FILE,
        args={"path": "module.py", "old_text": "VALUE = 1", "new_text": "VALUE = 2"},
    )
    decision = gate.evaluate(action, session_allowed_actions={ActionType.EDIT_FILE})

    assert decision.tier == SecurityTier.TIER_1_AUTO
    assert decision.allowed is True
    assert decision.reason == "Auto-approved by session allowlist (EDIT_FILE)."


def test_policy_gate_session_allowlist_never_bypasses_tier3_edit_file(tmp_path: Path) -> None:
    gate = PolicyGate(allowed_roots=[tmp_path])
    allow_all_edits = {ActionType.EDIT_FILE}

    blocked_paths = [
        ".env",
        ".env.production",
        "../outside.txt",
        ".ssh/config",
        "~/.ssh/config",
    ]
    for path in blocked_paths:
        action = ProposedAction(
            action=ActionType.EDIT_FILE,
            args={"path": path, "old_text": "a", "new_text": "b"},
        )
        decision_default = gate.evaluate(action)
        assert decision_default.tier == SecurityTier.TIER_3_BLOCKED, path
        assert decision_default.allowed is False

        decision_with_allowlist = gate.evaluate(action, session_allowed_actions=allow_all_edits)
        assert decision_with_allowlist.tier == SecurityTier.TIER_3_BLOCKED, path
        assert decision_with_allowlist.allowed is False


def test_policy_gate_session_allowlist_never_bypasses_other_tier3_blocks(tmp_path: Path) -> None:
    gate = PolicyGate(allowed_roots=[tmp_path])
    everything_allowed = set(ActionType)

    tier3_cases: list[ProposedAction] = [
        ProposedAction(
            action=ActionType.WRITE_FILE,
            args={"path": "../escaped.txt", "content": "bad"},
        ),
        ProposedAction(
            action=ActionType.WRITE_FILE,
            args={"path": ".env", "content": "SECRET=1"},
        ),
        ProposedAction(
            action=ActionType.DELETE_FILE,
            args={"path": "../outside.txt"},
        ),
        ProposedAction(
            action=ActionType.DELETE_FILE,
            args={"path": ".ssh/config"},
        ),
        ProposedAction(
            action=ActionType.RUN_COMMAND,
            args={"command": "rm -rf /"},
        ),
        ProposedAction(
            action=ActionType.RUN_COMMAND,
            args={"command": "cat .env"},
        ),
        ProposedAction(
            action=ActionType.BROWSER_NAVIGATE,
            args={"url": "file:///etc/passwd"},
        ),
    ]

    for action in tier3_cases:
        decision = gate.evaluate(action, session_allowed_actions=everything_allowed)
        assert decision.tier == SecurityTier.TIER_3_BLOCKED, f"Tier 3 bypassed for {action}"
        assert decision.allowed is False


def test_policy_gate_session_allowlist_applies_to_safe_tier2_actions(tmp_path: Path) -> None:
    gate = PolicyGate(allowed_roots=[tmp_path])

    cases: list[tuple[ActionType, dict[str, Any], str]] = [
        (ActionType.WRITE_FILE, {"path": "out.txt", "content": "hello"}, ""),
        (ActionType.DELETE_FILE, {"path": "temp.txt"}, ""),
        (ActionType.RUN_COMMAND, {"command": "python build.py"}, ""),
        (
            ActionType.BROWSER_CLICK,
            {"selector": "button#submit"},
            "Submit the form",
        ),
        (
            ActionType.OS_CLICK,
            {"x": 100, "y": 200},
            "Click send button",
        ),
    ]

    for atype, args, rationale in cases:
        act = ProposedAction(action=atype, args=args, rationale=rationale)
        # Without allowlist -> Tier 2
        d_confirm = gate.evaluate(act)
        assert d_confirm.tier == SecurityTier.TIER_2_CONFIRM, atype

        # With allowlist for this action type -> Tier 1
        d_auto = gate.evaluate(act, session_allowed_actions={atype})
        assert d_auto.tier == SecurityTier.TIER_1_AUTO, atype
        assert d_auto.allowed is True
        assert d_auto.reason == f"Auto-approved by session allowlist ({atype.value})."


def test_policy_gate_outside_workspace_read_not_bypassed_by_allowlist(tmp_path: Path) -> None:
    gate = PolicyGate(allowed_roots=[tmp_path])
    outside_read = ProposedAction(
        action=ActionType.READ_FILE,
        args={"path": "../neighbor_notes.txt"},
    )
    decision = gate.evaluate(outside_read, session_allowed_actions={ActionType.READ_FILE})
    assert decision.tier == SecurityTier.TIER_2_CONFIRM
    assert decision.allowed is False


def test_build_action_diff_absolute_path_and_positional_compat(tmp_path: Path) -> None:
    target = tmp_path / "abs.txt"
    target.write_text("before\n", encoding="utf-8")

    write_abs = ProposedAction(
        action=ActionType.WRITE_FILE,
        args={"path": str(target), "content": "after\n"},
    )
    diff_abs = build_action_diff(write_abs)
    assert any(line.startswith("@@") for line in diff_abs.diff_lines)
    assert "-before" in diff_abs.diff_lines
    assert "+after" in diff_abs.diff_lines

    edit_rel = ProposedAction(
        action=ActionType.EDIT_FILE,
        args={"path": "abs.txt", "old_text": "before", "new_text": "after"},
    )
    diff_pos_path = build_action_diff(edit_rel, tmp_path)  # type: ignore[arg-type]
    assert "-before" in diff_pos_path.diff_lines
    assert "+after" in diff_pos_path.diff_lines

    diff_pos_reason = build_action_diff(edit_rel, "Custom risk reason")
    assert diff_pos_reason.risk_reason == "Custom risk reason"


def test_terminal_approval_handler_renders_diff_with_brackets(tmp_path: Path) -> None:
    from unittest.mock import patch

    from rich.console import Console

    target = tmp_path / "code.py"
    target.write_text("items = [1, 2]\n", encoding="utf-8")
    gate = PolicyGate(allowed_roots=[tmp_path])
    decision = gate.evaluate(
        ProposedAction(
            action=ActionType.EDIT_FILE,
            args={"path": "code.py", "old_text": "[1, 2]", "new_text": "[1, 2, 3]"},
        )
    )
    console = Console(record=True, width=100)
    handler = TerminalApprovalHandler(console=console)
    with patch("kantan.security.policy_gate.Prompt.ask", return_value="a"):
        choice = handler.request_approval(decision)
    rendered = console.export_text()
    assert choice == ApprovalChoice.APPROVE
    assert "Diff Preview:" in rendered
    assert "[1, 2, 3]" in rendered

