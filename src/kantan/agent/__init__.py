"""Agent loop, bounded work-shift state, and tri-signal loop detector."""

from kantan.agent.engine import AgentEngine, AgentRunSummary
from kantan.agent.loop_detector import EscalationLevel, TriSignalLoopDetector
from kantan.agent.state import ShiftState

__all__ = [
    "AgentEngine",
    "AgentRunSummary",
    "EscalationLevel",
    "ShiftState",
    "TriSignalLoopDetector",
]
