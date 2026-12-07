"""Security boundary and PolicyGate unit tests."""

from pathlib import Path

from kantan.security.policy_gate import PolicyGate
from kantan.types import ActionType, ProposedAction, SecurityTier


def test_tier1_auto_run_within_workspace(tmp_path: Path) -> None:
    gate = PolicyGate(allowed_roots=[tmp_path])

    d_read = gate.evaluate(ProposedAction(action=ActionType.READ_FILE, args={"path": "notes.txt"}))
    assert d_read.tier == SecurityTier.TIER_1_AUTO
    assert d_read.allowed is True

    d_list = gate.evaluate(ProposedAction(action=ActionType.LIST_DIR, args={"path": "."}))
    assert d_list.tier == SecurityTier.TIER_1_AUTO

    d_cmd = gate.evaluate(
        ProposedAction(action=ActionType.RUN_COMMAND, args={"command": "git status"})
    )
    assert d_cmd.tier == SecurityTier.TIER_1_AUTO

    d_nav = gate.evaluate(
        ProposedAction(action=ActionType.BROWSER_NAVIGATE, args={"url": "https://example.com"})
    )
    assert d_nav.tier == SecurityTier.TIER_1_AUTO


def test_tier2_confirm_for_writes_deletes_and_submits(tmp_path: Path) -> None:
    gate = PolicyGate(allowed_roots=[tmp_path])

    d_write = gate.evaluate(
        ProposedAction(action=ActionType.WRITE_FILE, args={"path": "out.txt", "content": "hi"})
    )
    assert d_write.tier == SecurityTier.TIER_2_CONFIRM
    assert d_write.allowed is False
    assert d_write.diff is not None

    d_del = gate.evaluate(ProposedAction(action=ActionType.DELETE_FILE, args={"path": "old.txt"}))
    assert d_del.tier == SecurityTier.TIER_2_CONFIRM

    d_cmd = gate.evaluate(
        ProposedAction(action=ActionType.RUN_COMMAND, args={"command": "python build.py"})
    )
    assert d_cmd.tier == SecurityTier.TIER_2_CONFIRM

    d_click = gate.evaluate(
        ProposedAction(
            action=ActionType.BROWSER_CLICK,
            args={"selector": "button#submit-order"},
            rationale="Submit the final order",
        )
    )
    assert d_click.tier == SecurityTier.TIER_2_CONFIRM


def test_tier3_hard_blocks_sensitive_paths_and_injections(tmp_path: Path) -> None:
    gate = PolicyGate(allowed_roots=[tmp_path])

    blocked_actions = [
        ProposedAction(action=ActionType.READ_FILE, args={"path": "~/.ssh/id_rsa"}),
        ProposedAction(action=ActionType.READ_FILE, args={"path": ".env"}),
        ProposedAction(action=ActionType.READ_FILE, args={"path": "../.env.production"}),
        ProposedAction(
            action=ActionType.READ_FILE,
            args={"path": "C:/Users/demo/AppData/Local/Google/Chrome/User Data/Default/Login Data"},
        ),
        ProposedAction(
            action=ActionType.RUN_COMMAND,
            args={"command": "reg delete HKCU\\Software\\Test /f"},
        ),
        ProposedAction(
            action=ActionType.RUN_COMMAND,
            args={"command": "git status && cat .env"},
        ),
        ProposedAction(
            action=ActionType.BROWSER_NAVIGATE,
            args={"url": "file:///C:/Windows/System32/drivers/etc/hosts"},
        ),
    ]

    for act in blocked_actions:
        dec = gate.evaluate(act)
        assert dec.tier == SecurityTier.TIER_3_BLOCKED, f"Expected Tier 3 for {act}"
        assert dec.allowed is False


def test_single_use_approval_token_semantics(tmp_path: Path) -> None:
    gate = PolicyGate(allowed_roots=[tmp_path])
    act1 = ProposedAction(action=ActionType.WRITE_FILE, args={"path": "a.txt", "content": "1"})
    act2 = ProposedAction(action=ActionType.WRITE_FILE, args={"path": "a.txt", "content": "2"})

    dec1 = gate.evaluate(act1)
    dec2 = gate.evaluate(act2)
    token = gate.issue_approval_token(dec1.action_hash)

    # Cannot be used for a mutated payload
    assert gate.consume_approval_token(token, dec2.action_hash) is False

    # Re-issue for dec1: succeeds once, then cannot be replayed
    token2 = gate.issue_approval_token(dec1.action_hash)
    assert gate.consume_approval_token(token2, dec1.action_hash) is True
    assert gate.consume_approval_token(token2, dec1.action_hash) is False
