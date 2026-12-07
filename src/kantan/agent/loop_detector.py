"""Tri-signal loop detector combining action hash, structural hash, and visual dHash."""

import hashlib
import json
from dataclasses import dataclass
from enum import Enum

from kantan.perception.capture import dhash_distance
from kantan.types import ProposedAction


class EscalationLevel(str, Enum):
    """Graduated recovery ladder for stalled agent loops."""

    OK = "OK"
    RETRY_WITH_VARIATION = "RETRY_WITH_VARIATION"
    TRY_ALTERNATIVE = "TRY_ALTERNATIVE"
    REPLAN = "REPLAN"
    PAUSE_AND_ALERT = "PAUSE_AND_ALERT"


@dataclass(frozen=True)
class _SignalEntry:
    action_hash: str
    structural_hash: str
    image_dhash: str


def hash_action_tuple(action: ProposedAction) -> str:
    """Compute a deterministic hash for an action type and its normalized arguments."""
    payload = {"action": action.action.value, "args": action.args}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def hash_structural_state(structural_text: str) -> str:
    """Compute a deterministic hash for structural DOM / active window observations."""
    return hashlib.sha256(structural_text.encode("utf-8")).hexdigest()


class TriSignalLoopDetector:
    """Detects stuck loops using action tuple + structural diff + perceptual dHash."""

    def __init__(self, dhash_threshold: int = 4) -> None:
        self.dhash_threshold = dhash_threshold
        self._history: list[_SignalEntry] = []
        self._stall_count = 0

    @property
    def stall_count(self) -> int:
        """Current consecutive stall count."""
        return self._stall_count

    def observe(
        self,
        action: ProposedAction,
        structural_text: str,
        image_dhash: str,
    ) -> EscalationLevel:
        """Record current step signals and return the resulting EscalationLevel."""
        action_hash = hash_action_tuple(action)
        structural_hash = hash_structural_state(structural_text)
        current = _SignalEntry(
            action_hash=action_hash,
            structural_hash=structural_hash,
            image_dhash=image_dhash,
        )

        stalled = False
        # Check immediate repeat (len >= 1) or tight 2-step oscillation (len >= 2)
        for prev in self._history[-2:]:
            if (
                prev.action_hash == current.action_hash
                and prev.structural_hash == current.structural_hash
                and dhash_distance(prev.image_dhash, current.image_dhash) <= self.dhash_threshold
            ):
                stalled = True
                break

        self._history.append(current)
        if len(self._history) > 10:
            self._history = self._history[-10:]

        if not stalled:
            self._stall_count = 0
            return EscalationLevel.OK

        self._stall_count += 1
        if self._stall_count == 1:
            return EscalationLevel.RETRY_WITH_VARIATION
        if self._stall_count == 2:
            return EscalationLevel.TRY_ALTERNATIVE
        if self._stall_count == 3:
            return EscalationLevel.REPLAN
        return EscalationLevel.PAUSE_AND_ALERT

    def guidance_message(self, level: EscalationLevel) -> str:
        """Return concise steering guidance for non-OK escalation levels."""
        if level == EscalationLevel.RETRY_WITH_VARIATION:
            return (
                "Loop warning (level 1): Previous action produced no structural or visual change. "
                "Retry with slight variation (e.g., wait, focus target, or adjust selector/coords)."
            )
        if level == EscalationLevel.TRY_ALTERNATIVE:
            return (
                "Loop warning (level 2): Still stalled. Switch to an alternative element, "
                "hotkey, or structured CLI/DOM tool."
            )
        if level == EscalationLevel.REPLAN:
            return (
                "Loop warning (level 3): Repeated stall detected. Step back, re-observe the "
                "screen/DOM, and choose a completely different approach or ASK_USER."
            )
        if level == EscalationLevel.PAUSE_AND_ALERT:
            return "Loop halt (level 4): Unrecoverable stall detected; pausing task."
        return ""

    def reset(self) -> None:
        """Reset signal history and stall count (e.g., on shift change)."""
        self._history.clear()
        self._stall_count = 0
