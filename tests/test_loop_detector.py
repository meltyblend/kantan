"""Tests for TriSignalLoopDetector escalation and false-positive avoidance."""

from kantan.agent.loop_detector import EscalationLevel, TriSignalLoopDetector
from kantan.types import ActionType, ProposedAction


def test_stuck_loop_escalation_ladder() -> None:
    detector = TriSignalLoopDetector(dhash_threshold=4)
    action = ProposedAction(action=ActionType.OS_CLICK, args={"x": 100, "y": 200})
    dom = "Active Window: 'App'"
    dhash = "0f0f0f0f0f0f0f0f"

    assert detector.observe(action, dom, dhash) == EscalationLevel.OK
    assert detector.observe(action, dom, dhash) == EscalationLevel.RETRY_WITH_VARIATION
    assert detector.observe(action, dom, dhash) == EscalationLevel.TRY_ALTERNATIVE
    assert detector.observe(action, dom, dhash) == EscalationLevel.REPLAN
    assert detector.observe(action, dom, dhash) == EscalationLevel.PAUSE_AND_ALERT


def test_progress_or_visual_change_avoids_false_positive() -> None:
    detector = TriSignalLoopDetector(dhash_threshold=4)
    action = ProposedAction(action=ActionType.BROWSER_CLICK, args={"selector": "#next"})

    assert detector.observe(action, "page=1", "0000000000000000") == EscalationLevel.OK
    # Structural DOM changed -> real progress
    assert detector.observe(action, "page=2", "0000000000000000") == EscalationLevel.OK
    # Visual frame changed significantly (>4 bits) -> real progress
    assert detector.observe(action, "page=2", "ffffffffffffffff") == EscalationLevel.OK


def test_small_animation_jitter_still_catches_stuck_loop() -> None:
    detector = TriSignalLoopDetector(dhash_threshold=4)
    action = ProposedAction(action=ActionType.OS_CLICK, args={"x": 50, "y": 50})
    dom = "Active Window: 'Spinner'"

    assert detector.observe(action, dom, "0000000000000000") == EscalationLevel.OK
    # 1-bit dHash difference (e.g. blinking cursor) while action & DOM stay identical
    assert detector.observe(action, dom, "0000000000000001") == EscalationLevel.RETRY_WITH_VARIATION
