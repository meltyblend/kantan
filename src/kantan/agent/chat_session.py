"""Multi-turn conversational CUA orchestrator with on-demand vision and PolicyGate."""

import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from PIL import Image
from pydantic import BaseModel
from rich.console import Console
from rich.markup import escape

from kantan.agent.loop_detector import EscalationLevel, TriSignalLoopDetector
from kantan.chat_ui import (
    LiveChatStream,
    format_tool_header,
    prompt_chat_approval,
    render_assistant_markdown,
    render_blocked_tool,
    render_tool_result,
)
from kantan.config import KantanConfig
from kantan.execution.local_tools import LocalTools
from kantan.execution.router import ExecutionRouter
from kantan.inference.client import OpenAICompatibleVLMClient, build_user_observation_message
from kantan.inference.prompts import CONVERSATIONAL_SYSTEM_PROMPT, extract_tool_call
from kantan.ledger.store import TaskLedger
from kantan.os_adapter import get_os_adapter
from kantan.os_adapter.base import MonitorInfo, OSAdapter
from kantan.perception.browser_dom import ManagedBrowser
from kantan.perception.capture import CaptureHealth, TempScreenshotBuffer
from kantan.perception.coords import CoordinateTransform
from kantan.security.policy_gate import PolicyDecision, PolicyGate
from kantan.security.provenance import format_untrusted_observation
from kantan.status_bar import get_effort_profile
from kantan.types import (
    ActionResult,
    ActionType,
    ApprovalChoice,
    ExecutionMode,
    ProposedAction,
    ScreenshotRef,
    SecurityTier,
    StepTelemetry,
)

_OS_ACTIONS = frozenset(
    {
        ActionType.OS_CLICK,
        ActionType.OS_DOUBLE_CLICK,
        ActionType.OS_RIGHT_CLICK,
        ActionType.OS_TYPE,
        ActionType.OS_HOTKEY,
        ActionType.OS_SCROLL,
        ActionType.OS_MOVE,
    }
)

_BROWSER_ACTIONS = frozenset(
    {
        ActionType.BROWSER_NAVIGATE,
        ActionType.BROWSER_CLICK,
        ActionType.BROWSER_TYPE,
        ActionType.BROWSER_EXTRACT,
        ActionType.BROWSER_CLOSE,
    }
)

_POST_CAPTURE_BROWSER_ACTIONS = _BROWSER_ACTIONS - {ActionType.BROWSER_CLOSE}


class ChatTurnResult(BaseModel):
    """Outcome metrics and reply summary returned after one user turn."""

    reply_text: str = ""
    tool_calls: int = 0
    interrupted: bool = False
    stopped_by_user: bool = False
    tokens_used: int = 0
    compacted: bool = False


class _LazyOSAdapterProxy:
    """Proxy that defers platform OSAdapter instantiation until an OS action executes."""

    def __init__(self, resolver: Callable[[], OSAdapter]) -> None:
        self._resolver = resolver

    def __getattr__(self, name: str) -> Any:
        return getattr(self._resolver(), name)


def _safe_resolve_dir(path: Path) -> Path:
    """Resolve a directory path without raising OSError on restricted filesystems."""
    try:
        return path.expanduser().resolve()
    except (OSError, RuntimeError):
        return Path(os.path.abspath(str(path)))


def _truncate_text(text: str, max_chars: int) -> str:
    """Truncate text cleanly to max_chars with an ellipsis marker."""
    if len(text) <= max_chars:
        return text
    return text[: max(1, max_chars - 3)].rstrip() + "..."


class ChatSession:
    """Multi-turn conversational agent with fast text-first default and on-demand vision."""

    def __init__(
        self,
        config: KantanConfig,
        os_adapter: OSAdapter | None = None,
        vlm_client: Any | None = None,
        console: Console | None = None,
        approval_fn: Callable[[PolicyDecision], tuple[ApprovalChoice, str]] | None = None,
        browser: ManagedBrowser | None = None,
        ledger: TaskLedger | None = None,
    ) -> None:
        self.config = config
        self.console = console or Console()
        self._os_adapter: OSAdapter | None = os_adapter
        self._external_vlm_client: Any | None = vlm_client
        self._managed_vlm_client: OpenAICompatibleVLMClient | None = None
        self._managed_client_key: tuple[str, str, str, float] | None = None
        self._approval_fn = approval_fn
        self._browser: ManagedBrowser | None = browser
        self._ledger: TaskLedger | None = ledger

        self._workspace_dir: Path | None = None
        self._policy_gate: PolicyGate | None = None
        self._local_tools: LocalTools | None = None
        self._router: ExecutionRouter | None = None

        self.history: list[dict[str, Any]] = []
        self.session_allowed_actions: set[ActionType] = set()
        self.estimated_tokens: int = 0
        self.turn_count: int = 0
        self.task_id: str | None = None
        self._temp_buffer: TempScreenshotBuffer | None = None
        self._last_coord_transform: CoordinateTransform | None = None
        self._loop_detector = TriSignalLoopDetector()

        self._step_index: int = 0
        self._shift_index: int = 1
        self._last_shot_ref: ScreenshotRef | None = None
        self._consecutive_black_frames: int = 0
        self._swept_stale_shots: bool = False

    def _ensure_os_adapter(self) -> OSAdapter:
        if self._os_adapter is None:
            self._os_adapter = get_os_adapter()
        return self._os_adapter

    def _get_browser(self) -> ManagedBrowser:
        if self._browser is None:
            self._browser = ManagedBrowser(
                data_dir=self.config.data_dir,
                headless=self.config.headless_browser,
            )
        return self._browser

    def _get_ledger(self) -> TaskLedger:
        if self._ledger is None:
            self._ledger = TaskLedger(self.config.ledger_db_path)
        return self._ledger

    def _get_vlm_client(self) -> Any:
        if self._external_vlm_client is not None:
            return self._external_vlm_client

        key = (
            self.config.base_url,
            self.config.model,
            self.config.api_key,
            self.config.timeout_seconds,
        )
        if self._managed_vlm_client is not None and self._managed_client_key == key:
            return self._managed_vlm_client

        if self._managed_vlm_client is not None:
            try:
                self._managed_vlm_client.close()
            except Exception:
                pass

        self._managed_vlm_client = OpenAICompatibleVLMClient(
            base_url=self.config.base_url,
            model=self.config.model,
            api_key=self.config.api_key,
            timeout_seconds=self.config.timeout_seconds,
        )
        self._managed_client_key = key
        return self._managed_vlm_client

    def _sync_workspace(self) -> tuple[PolicyGate, LocalTools, ExecutionRouter]:
        """Keep PolicyGate, LocalTools, and ExecutionRouter synced with config.workspace_dir."""
        current_ws = _safe_resolve_dir(self.config.workspace_dir)
        if (
            self._workspace_dir != current_ws
            or self._policy_gate is None
            or self._local_tools is None
            or self._router is None
        ):
            self._workspace_dir = current_ws
            self._policy_gate = PolicyGate(allowed_roots=[current_ws])
            self._local_tools = LocalTools(workspace_dir=current_ws)
            adapter_proxy: Any = (
                self._os_adapter
                if self._os_adapter is not None
                else _LazyOSAdapterProxy(self._ensure_os_adapter)
            )
            self._router = ExecutionRouter(
                local_tools=self._local_tools,
                browser=self._get_browser(),
                os_adapter=adapter_proxy,
            )
        return self._policy_gate, self._local_tools, self._router

    @property
    def policy_gate(self) -> PolicyGate:
        """Return the active PolicyGate synchronized with `config.workspace_dir`."""
        gate, _, _ = self._sync_workspace()
        return gate

    @property
    def local_tools(self) -> LocalTools:
        """Return the active LocalTools synchronized with `config.workspace_dir`."""
        _, tools, _ = self._sync_workspace()
        return tools

    def _ensure_task(self, initial_goal: str, mode: ExecutionMode) -> str:
        """Lazily create a TaskLedger entry on first tool or vision activity."""
        if self.task_id is None:
            ledger = self._get_ledger()
            task = ledger.create_task(
                goal=_truncate_text(initial_goal.strip() or "chat session", 200),
                workspace=str(_safe_resolve_dir(self.config.workspace_dir)),
                mode=mode.value,
            )
            self.task_id = task.task_id
        return self.task_id

    def _record_step(
        self,
        *,
        initial_goal: str,
        mode: ExecutionMode,
        action: ProposedAction,
        tier: SecurityTier,
        status: str,
        observation_summary: str,
        result_summary: str,
        shot_ref: ScreenshotRef | None = None,
        latency_ms: float | None = None,
    ) -> None:
        task_id = self._ensure_task(initial_goal, mode)
        self._get_ledger().record_step(
            task_id=task_id,
            shift_index=self._shift_index,
            step_index=self._step_index,
            action_type=action.action.value,
            action_args=action.args,
            tier=tier.value,
            status=status,
            observation_summary=observation_summary[:200],
            result_summary=result_summary[:400],
            shot_ref=shot_ref,
            latency_ms=latency_ms,
        )

    def _ensure_temp_buffer(self) -> TempScreenshotBuffer:
        if not self._swept_stale_shots:
            self._swept_stale_shots = True
            try:
                TempScreenshotBuffer.sweep_stale_dirs(self.config.temp_shots_root)
            except OSError:
                pass
        if self._temp_buffer is None:
            self._temp_buffer = TempScreenshotBuffer(
                temp_shots_root=self.config.temp_shots_root,
                session_id=self.task_id,
                max_temp_shots=self.config.max_temp_shots,
            )
        return self._temp_buffer

    def _cleanup_temp_buffer(self) -> None:
        if self._temp_buffer is not None:
            try:
                self._temp_buffer.cleanup()
            except OSError:
                pass
            self._temp_buffer = None

    @contextmanager
    def _maybe_keep_awake(self, *, needed: bool) -> Iterator[None]:
        if not needed:
            yield
            return
        adapter: OSAdapter | None = self._os_adapter
        if adapter is None:
            try:
                adapter = self._ensure_os_adapter()
            except Exception:
                adapter = None
        if adapter is None:
            yield
            return
        with adapter.keep_awake():
            yield

    def _capture_observation(
        self,
        *,
        mode: ExecutionMode,
        prefix: str,
    ) -> tuple[ScreenshotRef, bytes, CaptureHealth, str, str]:
        """Capture a downscaled screenshot frame and structural window/DOM metadata."""
        temp_buffer = self._ensure_temp_buffer()
        structural_parts: list[str] = []
        window_title = ""
        monitor: MonitorInfo | None = None
        img: Image.Image

        browser_active = self._browser is not None and self._browser.is_started
        if mode == ExecutionMode.BROWSER and browser_active and self._browser is not None:
            img = self._browser.capture_screenshot()
            dom_snapshot = self._browser.extract_dom_snapshot()
            structural_parts.append(f"Browser DOM:\n{dom_snapshot}")
            window_title = "Browser"
        else:
            os_adapter = self._ensure_os_adapter()
            img, monitor = os_adapter.capture_monitor(0)
            win = os_adapter.active_window()
            if win is not None:
                window_title = win.title
                structural_parts.append(
                    f"Active Window: title={win.title!r} pid={win.pid} "
                    f"rect=({win.left},{win.top},{win.width}x{win.height})"
                )
            if browser_active and self._browser is not None:
                dom_snapshot = self._browser.extract_dom_snapshot()
                structural_parts.append(f"Browser DOM:\n{dom_snapshot}")

        shot_ref, jpeg_bytes, health = temp_buffer.save_frame(
            img,
            max_edge=self.config.max_image_edge,
            quality=self.config.jpeg_quality,
            prefix=prefix,
        )
        self._last_shot_ref = shot_ref

        if monitor is not None:
            self._last_coord_transform = CoordinateTransform.from_monitor_and_image(
                monitor,
                model_width=shot_ref.width,
                model_height=shot_ref.height,
            )

        if health == CaptureHealth.BLACK_OR_BLANK_FRAME:
            self._consecutive_black_frames += 1
        else:
            self._consecutive_black_frames = 0

        structural_text = "\n".join(structural_parts) or "No active window metadata."
        return shot_ref, jpeg_bytes, health, structural_text, window_title

    def _estimate_history_tokens(self) -> int:
        """Estimate token usage of the current text-only conversation history."""
        total_chars = 0
        for msg in self.history:
            total_chars += len(str(msg.get("content", ""))) + 16
        return max(0, total_chars // 4)

    def _should_compact(self) -> bool:
        limit = self.config.shift_token_limit
        if limit <= 0:
            return False
        threshold = int(limit * self.config.shift_reset_ratio)
        return self.estimated_tokens >= threshold

    def _build_messages(
        self,
        *,
        pending_obs_text: str | None = None,
        pending_jpeg: bytes | None = None,
    ) -> list[dict[str, Any]]:
        """Assemble API messages with strict role alternation and single-call image attachment."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": CONVERSATIONAL_SYSTEM_PROMPT}
        ]
        for item in self.history:
            role = str(item["role"])
            content = str(item["content"])
            if len(messages) > 1 and messages[-1]["role"] == role:
                messages[-1] = {
                    "role": role,
                    "content": f"{messages[-1]['content']}\n\n{content}",
                }
            else:
                messages.append({"role": role, "content": content})

        if pending_obs_text or pending_jpeg is not None:
            if len(messages) > 1 and messages[-1]["role"] == "user":
                base_text = str(messages[-1]["content"])
                combined = f"{base_text}\n\n{pending_obs_text}" if pending_obs_text else base_text
                messages[-1] = build_user_observation_message(combined, jpeg_bytes=pending_jpeg)
            else:
                messages.append(
                    build_user_observation_message(
                        pending_obs_text or "Observation attached.",
                        jpeg_bytes=pending_jpeg,
                    )
                )
        return messages

    def _invoke_model(
        self,
        messages: list[dict[str, Any]],
    ) -> tuple[str, ProposedAction | None, StepTelemetry, bool]:
        """Call stream_chat via LiveChatStream or fall back to propose_action for VLMClient."""
        client = self._get_vlm_client()
        stream_fn = getattr(client, "stream_chat", None)
        if callable(stream_fn):
            max_tokens, temperature, _ = get_effort_profile(self.config.effort)
            model_label = self.config.active_alias or self.config.model
            with LiveChatStream(self.console, model_label) as stream:
                raw_reply, telemetry = stream_fn(
                    messages,
                    on_token=stream.on_token,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                stream.finish()
            prose, action = extract_tool_call(raw_reply)
            return prose, action, telemetry, stream.streamed_live

        if self.console.is_terminal:
            with self.console.status(
                f"[dim]Thinking ({escape(self.config.model)})...[/dim]",
                spinner="dots",
            ):
                action, telemetry = client.propose_action(messages)
        else:
            action, telemetry = client.propose_action(messages)
        return "", action, telemetry, False

    @staticmethod
    def _format_assistant_tool_history(prose: str, action: ProposedAction) -> str:
        """Serialize an assistant tool turn compactly into text-only history."""
        payload = json.dumps(
            {
                "action": action.action.value,
                "args": action.args,
                "rationale": action.rationale,
            },
            ensure_ascii=False,
        )
        tool_block = f"```tool\n{payload}\n```"
        cleaned_prose = prose.strip()
        if cleaned_prose:
            return f"{cleaned_prose}\n\n{tool_block}"
        return tool_block

    def _update_token_accounting(
        self,
        telemetry: StepTelemetry,
        *,
        had_image: bool,
        reply_chars: int,
    ) -> int:
        """Update estimated context size and return token count consumed by this step."""
        step_tokens = telemetry.prompt_tokens + telemetry.completion_tokens
        if step_tokens > 0:
            self.estimated_tokens = step_tokens
            return step_tokens

        est_context = (
            self._estimate_history_tokens() + (reply_chars // 4) + (800 if had_image else 32)
        )
        self.estimated_tokens = est_context
        return est_context

    def send_message(
        self,
        user_text: str,
        *,
        attach_screen: bool = False,
        mode: ExecutionMode = ExecutionMode.AUTO,
        dry_run: bool = False,
        verbose: bool = False,
        max_tool_steps: int | None = None,
    ) -> ChatTurnResult:
        """Process one user turn with optional tool calls, approvals, and on-demand vision."""
        prior_history_len = len(self.history)
        prior_turn_count = self.turn_count
        tool_calls = 0
        turn_tokens = 0
        compacted = False

        self.history.append({"role": "user", "content": user_text})
        self.turn_count += 1

        pending_jpeg: bytes | None = None
        pending_obs_text: str | None = None
        _, _, effort_steps = get_effort_profile(self.config.effort)
        step_limit = (
            max(1, max_tool_steps)
            if max_tool_steps is not None
            else max(1, min(self.config.max_steps, effort_steps))
        )

        try:
            # Capture upfront ONLY when explicitly requested or in desktop/browser mode.
            if attach_screen or mode in {ExecutionMode.DESKTOP, ExecutionMode.BROWSER}:
                shot_ref, jpeg_bytes, health, structural_text, window_title = (
                    self._capture_observation(mode=mode, prefix="screen")
                )
                capture_action = ProposedAction(
                    action=ActionType.CAPTURE_SCREEN,
                    args={},
                    rationale="Attach current screen observation",
                )
                capture_result = ActionResult(
                    ok=True,
                    output=f"Captured {shot_ref.width}x{shot_ref.height} ({health.value})",
                    metadata={
                        "shot_id": shot_ref.shot_id,
                        "width": shot_ref.width,
                        "height": shot_ref.height,
                        "window_title": window_title,
                        "health": health.value,
                    },
                )
                render_tool_result(
                    self.console,
                    capture_action,
                    capture_result,
                    verbose=verbose,
                    tier=SecurityTier.TIER_1_AUTO,
                )
                if health == CaptureHealth.BLACK_OR_BLANK_FRAME:
                    self.console.print(
                        "[yellow]Warning: captured frame appears black or blank.[/yellow]"
                    )
                self._step_index += 1
                self._record_step(
                    initial_goal=user_text,
                    mode=mode,
                    action=capture_action,
                    tier=SecurityTier.TIER_1_AUTO,
                    status="ok",
                    observation_summary=structural_text,
                    result_summary=capture_result.output,
                    shot_ref=shot_ref,
                )
                obs_body = (
                    f"Attached screenshot: {shot_ref.width}x{shot_ref.height} "
                    f"(health={health.value}) | Mode: {mode.value}\n{structural_text}"
                )
                pending_obs_text = format_untrusted_observation("desktop_screen", obs_body)
                pending_jpeg = jpeg_bytes

            for _ in range(step_limit):
                had_image = pending_jpeg is not None
                messages = self._build_messages(
                    pending_obs_text=pending_obs_text,
                    pending_jpeg=pending_jpeg,
                )
                # Image bytes are attached strictly to this single model call.
                pending_jpeg = None
                pending_obs_text = None

                prose, action, telemetry, streamed_live = self._invoke_model(messages)
                turn_tokens += self._update_token_accounting(
                    telemetry,
                    had_image=had_image,
                    reply_chars=len(prose),
                )

                # 1. Pure conversational reply (no tool call)
                if action is None:
                    self.history.append({"role": "assistant", "content": prose})
                    if prose and not streamed_live:
                        render_assistant_markdown(self.console, prose)
                    if self._should_compact():
                        self.compact()
                        compacted = True
                    self._cleanup_temp_buffer()
                    return ChatTurnResult(
                        reply_text=prose,
                        tool_calls=tool_calls,
                        tokens_used=turn_tokens,
                        compacted=compacted,
                    )

                # 2. Control flow completion or question
                if action.action in {ActionType.TASK_COMPLETE, ActionType.ASK_USER}:
                    msg = str(
                        action.args.get("summary")
                        or action.args.get("question")
                        or prose
                        or "Done."
                    )
                    self.history.append({"role": "assistant", "content": msg})
                    if not streamed_live or msg.strip() != prose.strip():
                        render_assistant_markdown(self.console, msg)
                    if self._should_compact():
                        self.compact()
                        compacted = True
                    self._cleanup_temp_buffer()
                    return ChatTurnResult(
                        reply_text=msg,
                        tool_calls=tool_calls,
                        tokens_used=turn_tokens,
                        compacted=compacted,
                    )

                # Render any lead-in prose on non-TTY consoles before tool output
                if prose and not streamed_live:
                    render_assistant_markdown(self.console, prose)

                gate, _, router = self._sync_workspace()
                assistant_entry = self._format_assistant_tool_history(prose, action)

                # 3. On-demand CAPTURE_SCREEN
                if action.action == ActionType.CAPTURE_SCREEN:
                    decision = gate.evaluate(
                        action, session_allowed_actions=self.session_allowed_actions
                    )
                    tool_calls += 1
                    self._step_index += 1
                    try:
                        shot_ref, jpeg_bytes, health, structural_text, window_title = (
                            self._capture_observation(mode=mode, prefix="screen")
                        )
                    except Exception as exc:
                        err_result = ActionResult(
                            ok=False,
                            error=f"Screen capture failed: {exc}",
                        )
                        render_tool_result(
                            self.console,
                            action,
                            err_result,
                            verbose=verbose,
                            latency_ms=telemetry.latency_ms,
                            tier=decision.tier,
                        )
                        self._record_step(
                            initial_goal=user_text,
                            mode=mode,
                            action=action,
                            tier=decision.tier,
                            status="error",
                            observation_summary="capture_screen",
                            result_summary=err_result.error or "capture failed",
                            latency_ms=telemetry.latency_ms,
                        )
                        self.history.append({"role": "assistant", "content": assistant_entry})
                        self.history.append(
                            {
                                "role": "user",
                                "content": format_untrusted_observation(
                                    "capture_screen",
                                    f"Tool: CAPTURE_SCREEN (error)\nError: {err_result.error}",
                                ),
                            }
                        )
                        continue

                    capture_result = ActionResult(
                        ok=True,
                        output=f"Captured {shot_ref.width}x{shot_ref.height} ({health.value})",
                        metadata={
                            "shot_id": shot_ref.shot_id,
                            "width": shot_ref.width,
                            "height": shot_ref.height,
                            "window_title": window_title,
                            "health": health.value,
                        },
                    )
                    render_tool_result(
                        self.console,
                        action,
                        capture_result,
                        verbose=verbose,
                        latency_ms=telemetry.latency_ms,
                        tier=decision.tier,
                    )
                    if health == CaptureHealth.BLACK_OR_BLANK_FRAME:
                        self.console.print(
                            "[yellow]Warning: captured frame appears black or blank.[/yellow]"
                        )

                    self._record_step(
                        initial_goal=user_text,
                        mode=mode,
                        action=action,
                        tier=decision.tier,
                        status="ok",
                        observation_summary=structural_text,
                        result_summary=capture_result.output,
                        shot_ref=shot_ref,
                        latency_ms=telemetry.latency_ms,
                    )

                    obs_body = (
                        f"Screenshot captured: {shot_ref.width}x{shot_ref.height} "
                        f"(health={health.value})\n{structural_text}"
                    )
                    wrapped_obs = format_untrusted_observation("desktop_screen", obs_body)
                    self.history.append({"role": "assistant", "content": assistant_entry})
                    self.history.append({"role": "user", "content": wrapped_obs})
                    pending_jpeg = jpeg_bytes

                    if self._should_compact():
                        self.compact()
                        compacted = True
                    continue

                # 4. All other tools (File, CLI, Browser, OS GUI, WAIT, MILESTONE_COMPLETE)
                decision = gate.evaluate(
                    action, session_allowed_actions=self.session_allowed_actions
                )

                # Tier 3 Hard-Block
                if decision.tier == SecurityTier.TIER_3_BLOCKED:
                    render_blocked_tool(self.console, action, decision.reason)
                    self._step_index += 1
                    self._record_step(
                        initial_goal=user_text,
                        mode=mode,
                        action=action,
                        tier=decision.tier,
                        status="blocked",
                        observation_summary=format_tool_header(action),
                        result_summary=decision.reason,
                        latency_ms=telemetry.latency_ms,
                    )
                    self.history.append({"role": "assistant", "content": assistant_entry})
                    self.history.append(
                        {
                            "role": "user",
                            "content": (
                                f"POLICY DENIED (Tier 3 Hard-Block): {decision.reason} "
                                "Explain this cleanly to the user or choose a safe alternative."
                            ),
                        }
                    )
                    continue

                # Tier 2 Confirmation
                if decision.tier == SecurityTier.TIER_2_CONFIRM:
                    if dry_run:
                        self.console.print(
                            "[dim][DRY-RUN] Skipped Tier 2 action "
                            f"{escape(format_tool_header(action))}[/dim]"
                        )
                        tool_calls += 1
                        self._step_index += 1
                        self._record_step(
                            initial_goal=user_text,
                            mode=mode,
                            action=action,
                            tier=decision.tier,
                            status="dry_run",
                            observation_summary=format_tool_header(action),
                            result_summary="Dry-run skipped Tier 2 execution.",
                            latency_ms=telemetry.latency_ms,
                        )
                        self.history.append({"role": "assistant", "content": assistant_entry})
                        self.history.append(
                            {
                                "role": "user",
                                "content": (
                                    f"[DRY-RUN] Skipped Tier 2 action {action.action.value} "
                                    f"with args {action.args} because dry-run mode is enabled."
                                ),
                            }
                        )
                        continue

                    if self._approval_fn is not None:
                        choice, user_note = self._approval_fn(decision)
                    else:
                        choice, user_note = prompt_chat_approval(self.console, decision)

                    if choice == ApprovalChoice.STOP:
                        self._step_index += 1
                        self._record_step(
                            initial_goal=user_text,
                            mode=mode,
                            action=action,
                            tier=decision.tier,
                            status="stopped",
                            observation_summary=format_tool_header(action),
                            result_summary="Stopped by user at Tier 2 prompt.",
                            latency_ms=telemetry.latency_ms,
                        )
                        stop_msg = f"Stopped before executing {format_tool_header(action)}."
                        self.history.append({"role": "assistant", "content": stop_msg})
                        self._cleanup_temp_buffer()
                        return ChatTurnResult(
                            reply_text=stop_msg,
                            tool_calls=tool_calls,
                            stopped_by_user=True,
                            tokens_used=turn_tokens,
                            compacted=compacted,
                        )

                    if choice == ApprovalChoice.SKIP:
                        self._step_index += 1
                        note_clean = user_note.strip()
                        skip_summary = (
                            f"Skipped with user note: {note_clean}"
                            if note_clean
                            else "Skipped by user at Tier 2 prompt."
                        )
                        self._record_step(
                            initial_goal=user_text,
                            mode=mode,
                            action=action,
                            tier=decision.tier,
                            status="skipped",
                            observation_summary=format_tool_header(action),
                            result_summary=skip_summary,
                            latency_ms=telemetry.latency_ms,
                        )
                        self.history.append({"role": "assistant", "content": assistant_entry})
                        feedback = (
                            f"User declined this action. User note: {note_clean}"
                            if note_clean
                            else "User skipped this action."
                        )
                        self.history.append({"role": "user", "content": feedback})
                        continue

                    if choice == ApprovalChoice.ALWAYS:
                        self.session_allowed_actions.add(action.action)

                    token = gate.issue_approval_token(decision.action_hash)
                    if not gate.consume_approval_token(token, decision.action_hash):
                        raise RuntimeError("Single-use approval token verification failed.")

                # Tier 1 Auto (or approved Tier 2) execution
                tool_calls += 1
                self._step_index += 1

                if dry_run:
                    self.console.print(
                        f"[dim][dry-run] {escape(format_tool_header(action))}[/dim]"
                    )
                    dry_output = f"[dry-run] Would execute {action.action.value} {action.args}"
                    self._record_step(
                        initial_goal=user_text,
                        mode=mode,
                        action=action,
                        tier=decision.tier,
                        status="dry_run",
                        observation_summary=format_tool_header(action),
                        result_summary=dry_output,
                        latency_ms=telemetry.latency_ms,
                    )
                    self.history.append({"role": "assistant", "content": assistant_entry})
                    self.history.append(
                        {
                            "role": "user",
                            "content": format_untrusted_observation("dry_run", dry_output),
                        }
                    )
                    continue

                is_os_action = action.action in _OS_ACTIONS
                is_browser_action = action.action in _BROWSER_ACTIONS
                with self._maybe_keep_awake(needed=(is_os_action or is_browser_action)):
                    result = router.execute(action, coord_transform=self._last_coord_transform)

                render_tool_result(
                    self.console,
                    action,
                    result,
                    verbose=verbose,
                    latency_ms=telemetry.latency_ms,
                    tier=decision.tier,
                )

                post_shot_ref: ScreenshotRef | None = None
                post_structural = ""
                should_post_capture = result.ok and (
                    is_os_action or action.action in _POST_CAPTURE_BROWSER_ACTIONS
                )
                if should_post_capture:
                    try:
                        cap_mode = (
                            ExecutionMode.BROWSER
                            if (
                                is_browser_action
                                and self._browser is not None
                                and self._browser.is_started
                            )
                            else mode
                        )
                        post_shot_ref, post_jpeg, post_health, post_structural, _ = (
                            self._capture_observation(mode=cap_mode, prefix="post")
                        )
                        pending_jpeg = post_jpeg
                        if post_health == CaptureHealth.BLACK_OR_BLANK_FRAME:
                            self.console.print(
                                "[yellow]Warning: post-action frame appears black/blank.[/yellow]"
                            )
                    except Exception:
                        post_shot_ref = None

                step_status = "ok" if result.ok else "error"
                result_summary = result.output if result.ok else (result.error or "error")
                self._record_step(
                    initial_goal=user_text,
                    mode=mode,
                    action=action,
                    tier=decision.tier,
                    status=step_status,
                    observation_summary=post_structural or format_tool_header(action),
                    result_summary=result_summary,
                    shot_ref=post_shot_ref,
                    latency_ms=telemetry.latency_ms,
                )

                loop_dhash = post_shot_ref.dhash if post_shot_ref is not None else "0" * 16
                loop_structural = (
                    post_structural
                    if post_shot_ref is not None
                    else f"{action.action.value}:{result.ok}:{result.output[:200]}:{result.error}"
                )
                escalation = self._loop_detector.observe(
                    action=action,
                    structural_text=loop_structural,
                    image_dhash=loop_dhash,
                )

                obs_parts = [f"Tool: {action.action.value} ({step_status})"]
                if result.ok:
                    obs_parts.append(result.output or "(no output)")
                else:
                    obs_parts.append(f"Error: {result.error or 'Action failed'}")
                    if result.output:
                        obs_parts.append(f"Output:\n{result.output}")
                if post_shot_ref is not None:
                    obs_parts.append(
                        f"Post-action screenshot: {post_shot_ref.width}x{post_shot_ref.height}\n"
                        f"{post_structural}"
                    )
                obs_text = format_untrusted_observation(
                    action.action.value.lower(),
                    "\n".join(obs_parts),
                )

                self.history.append({"role": "assistant", "content": assistant_entry})

                if escalation == EscalationLevel.PAUSE_AND_ALERT:
                    guidance = self._loop_detector.guidance_message(escalation)
                    self.console.print(f"[yellow]{escape(guidance)}[/yellow]")
                    self.history.append({"role": "user", "content": obs_text})
                    self.history.append({"role": "assistant", "content": guidance})
                    self._cleanup_temp_buffer()
                    return ChatTurnResult(
                        reply_text=guidance,
                        tool_calls=tool_calls,
                        tokens_used=turn_tokens,
                        compacted=compacted,
                    )

                if escalation != EscalationLevel.OK:
                    guidance = self._loop_detector.guidance_message(escalation)
                    self.console.print(f"[yellow]{escape(guidance)}[/yellow]")
                    obs_text = f"{obs_text}\n\n{guidance}"

                self.history.append({"role": "user", "content": obs_text})
                self.estimated_tokens = max(
                    self.estimated_tokens + (len(obs_text) // 4),
                    self._estimate_history_tokens(),
                )

                if self._should_compact():
                    self.compact()
                    compacted = True

            limit_msg = f"Reached maximum tool steps ({step_limit}) for this turn."
            self.console.print(f"[yellow]{escape(limit_msg)}[/yellow]")
            self.history.append({"role": "assistant", "content": limit_msg})
            self._cleanup_temp_buffer()
            return ChatTurnResult(
                reply_text=limit_msg,
                tool_calls=tool_calls,
                tokens_used=turn_tokens,
                compacted=compacted,
            )
        except KeyboardInterrupt:
            del self.history[prior_history_len:]
            self.turn_count = prior_turn_count
            self.estimated_tokens = self._estimate_history_tokens()
            self._cleanup_temp_buffer()
            self.console.print("[yellow]Interrupted.[/yellow]")
            return ChatTurnResult(
                reply_text="",
                tool_calls=tool_calls,
                interrupted=True,
                tokens_used=turn_tokens,
                compacted=compacted,
            )

    def reset(self) -> None:
        """Clear conversation history, counters, task state, and temporary screenshots."""
        self.history.clear()
        self.estimated_tokens = 0
        self.turn_count = 0
        self.task_id = None
        self._step_index = 0
        self._shift_index = 1
        self._last_coord_transform = None
        self._last_shot_ref = None
        self._consecutive_black_frames = 0
        self._loop_detector.reset()
        self._cleanup_temp_buffer()

    def compact(self) -> str:
        """Compress older history into a rolling summary while keeping the last 2 turns."""
        self._cleanup_temp_buffer()
        self._shift_index += 1
        if self.task_id is not None and self._ledger is not None:
            self._ledger.increment_shift(self.task_id)

        keep_messages = 4
        if len(self.history) <= keep_messages:
            # Trim oversized observations in-place so auto-compact still relieves pressure.
            trimmed_any = False
            for item in self.history:
                content = str(item.get("content", ""))
                if len(content) > 1200:
                    item["content"] = _truncate_text(content, 1200)
                    trimmed_any = True
            self.estimated_tokens = self._estimate_history_tokens()
            if trimmed_any:
                return (
                    f"Trimmed oversized observations ({len(self.history)} messages, "
                    f"~{self.estimated_tokens} tokens)."
                )
            return (
                f"History already compact ({len(self.history)} messages, "
                f"~{self.estimated_tokens} tokens)."
            )

        older = self.history[:-keep_messages]
        recent = self.history[-keep_messages:]

        bullets: list[str] = []
        for msg in older:
            role = str(msg.get("role", "user"))
            content = str(msg.get("content", "")).strip()
            if not content:
                continue
            first_lines = [ln.strip() for ln in content.splitlines() if ln.strip()][:2]
            snippet = _truncate_text(" ".join(first_lines), 140)
            bullets.append(f"- {role}: {snippet}")

        if len(bullets) > 12:
            omitted = len(bullets) - 12
            bullets = [f"- ({omitted} earlier messages omitted)", *bullets[-12:]]

        summary_text = "\n".join(bullets) if bullets else "(earlier turns summarized)"
        summary_msg = {
            "role": "user",
            "content": (
                f"[Conversation Summary — compacted {len(older)} earlier messages]\n"
                f"{summary_text}"
            ),
        }
        self.history = [summary_msg, *recent]
        self.estimated_tokens = self._estimate_history_tokens()
        return (
            f"Compacted {len(older)} messages into rolling summary "
            f"({len(self.history)} messages, ~{self.estimated_tokens} tokens)."
        )

    def context_stats(self) -> dict[str, Any]:
        """Return turn count, message count, estimated token usage, and session allowlist."""
        token_limit = max(1, self.config.shift_token_limit)
        usage_pct = round(min(100.0, (self.estimated_tokens / token_limit) * 100.0), 1)
        return {
            "turns": self.turn_count,
            "messages": len(self.history),
            "estimated_tokens": self.estimated_tokens,
            "token_limit": self.config.shift_token_limit,
            "usage_pct": usage_pct,
            "session_allowed": sorted(a.value for a in self.session_allowed_actions),
        }

    def close(self) -> None:
        """Clean up temporary screenshots, managed browser, and managed HTTP client."""
        self._cleanup_temp_buffer()
        if self._browser is not None:
            try:
                self._browser.close()
            except Exception:
                pass
        if self._managed_vlm_client is not None:
            try:
                self._managed_vlm_client.close()
            except Exception:
                pass
            self._managed_vlm_client = None
            self._managed_client_key = None


__all__ = ["ChatSession", "ChatTurnResult"]
