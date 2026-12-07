"""Actor-layer security guardrails: provenance tagging, action diffs, and 3-tier PolicyGate."""

from kantan.security.action_diff import ActionDiff, build_action_diff
from kantan.security.policy_gate import (
    ApprovalHandler,
    PolicyDecision,
    PolicyGate,
    TerminalApprovalHandler,
    compute_action_hash,
)
from kantan.security.provenance import (
    TaggedContent,
    TrustLevel,
    format_untrusted_observation,
)

__all__ = [
    "ActionDiff",
    "ApprovalHandler",
    "PolicyDecision",
    "PolicyGate",
    "TaggedContent",
    "TerminalApprovalHandler",
    "TrustLevel",
    "build_action_diff",
    "compute_action_hash",
    "format_untrusted_observation",
]
