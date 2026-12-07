"""Bounded work-shift state schema (text history and screenshot refs only)."""

from dataclasses import dataclass, field

from kantan.types import ScreenshotRef


@dataclass
class ShiftState:
    """Ephemeral state for a single bounded work shift."""

    task_id: str
    goal: str
    shift_index: int = 1
    step_index: int = 0
    estimated_tokens: int = 0
    recent_history: list[dict[str, str]] = field(default_factory=list)
    last_shot_ref: ScreenshotRef | None = None
    consecutive_black_frames: int = 0

    def should_shift_change(self, token_limit: int, reset_ratio: float) -> bool:
        """Return True when estimated token usage crosses the shift-change threshold."""
        if token_limit <= 0:
            return False
        return self.estimated_tokens >= int(token_limit * reset_ratio)

    def append_turn(self, role: str, content: str, max_turns: int = 12) -> None:
        """Append a compact text-only turn to shift history."""
        self.recent_history.append({"role": role, "content": content})
        if len(self.recent_history) > max_turns:
            self.recent_history = self.recent_history[-max_turns:]

    def reset_for_new_shift(self, new_shift_index: int) -> None:
        """Flush disposable shift context while retaining task identity."""
        self.shift_index = new_shift_index
        self.estimated_tokens = 0
        self.recent_history.clear()
        self.last_shot_ref = None
