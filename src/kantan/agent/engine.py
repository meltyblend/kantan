"""Core unified perceive -> think -> policy-gate -> act -> verify agent engine."""

import json
from dataclasses import dataclass
from typing import Any

from PIL import Image
from rich.console import Console

from kantan.agent.loop_detector import EscalationLevel, TriSignalLoopDetector
from kantan.agent.state import ShiftState
from kantan.config import KantanConfig
from kantan.execution.local_tools import LocalTools
from kantan.execution.router import ExecutionRouter
from kantan.inference.client import VLMClient, build_user_observation_message
from kantan.inference.prompts import LOCKED_SYSTEM_PROMPT
from kantan.ledger.store import TaskLedger
from kantan.os_adapter.base import MonitorInfo, OSAdapter
from kantan.perception.browser_dom import ManagedBrowser
from kantan.perception.capture import CaptureHealth, TempScreenshotBuffer
from kantan.perception.coords import CoordinateTransform
from kantan.security.policy_gate import ApprovalHandler, PolicyGate, TerminalApprovalHandler
from kantan.security.provenance import format_untrusted_observation
from kantan.types import (
    ActionResult,
    ActionType,
    ApprovalChoice,
    ExecutionMode,
    ScreenshotRef,
    SecurityTier,
)


@dataclass(frozen=True)
class AgentRunSummary:
    """Final outcome summary returned after an AgentEngine run."""

    task_id: str
    status: str
    summary: str
    steps_executed: int
    shifts_used: int
    start_shot: ScreenshotRef | None = None
    complete_shot: ScreenshotRef | None = None


class AgentEngine:
    """Executes one plain-language task through bounded work shifts and deterministic guardrails."""

    def __init__(
        self,
        config: KantanConfig,
        os_adapter: OSAdapter,
        vlm_client: VLMClient,
        ledger: TaskLedger | None = None,
        browser: ManagedBrowser | None = None,
        policy_gate: PolicyGate | None = None,
        approval_handler: ApprovalHandler | None = None,
        console: Console | None = None,
    ) -> None:
        self.config = config
        self.os_adapter = os_adapter
        self.vlm_client = vlm_client
        self.console = console or Console()
        self.ledger = ledger or TaskLedger(config.ledger_db_path)
        self.browser = browser or ManagedBrowser(
            data_dir=config.data_dir,
            headless=config.headless_browser,
        )
        self.local_tools = LocalTools(workspace_dir=config.workspace_dir)
        self.router = ExecutionRouter(
            local_tools=self.local_tools,
            browser=self.browser,
            os_adapter=self.os_adapter,
        )
        self.policy_gate = policy_gate or PolicyGate(allowed_roots=[config.workspace_dir])
        self.approval_handler = approval_handler or TerminalApprovalHandler(console=self.console)
        self.loop_detector = TriSignalLoopDetector()

    def _capture_surface(
        self,
        mode: ExecutionMode,
        temp_buffer: TempScreenshotBuffer,
        prefix: str,
    ) -> tuple[ScreenshotRef, bytes, CaptureHealth, CoordinateTransform | None, str]:
        """Capture current perception frame, coordinate transform, and structural context."""
        structural_parts: list[str] = []
        coord_transform: CoordinateTransform | None = None
        img: Image.Image
        monitor: MonitorInfo | None = None

        if mode == ExecutionMode.BROWSER and self.browser.is_started:
            img = self.browser.capture_screenshot()
            structural_parts.append(f"Browser DOM:\n{self.browser.extract_dom_snapshot()}")
        else:
            img, monitor = self.os_adapter.capture_monitor(0)
            win = self.os_adapter.active_window()
            if win is not None:
                structural_parts.append(
                    f"Active Window: title={win.title!r} pid={win.pid} "
                    f"rect=({win.left},{win.top},{win.width}x{win.height})"
                )
            if self.browser.is_started:
                structural_parts.append(f"Browser DOM:\n{self.browser.extract_dom_snapshot()}")

        shot_ref, jpeg_bytes, health = temp_buffer.save_frame(
            img,
            max_edge=self.config.max_image_edge,
            quality=self.config.jpeg_quality,
            prefix=prefix,
        )
        if monitor is not None:
            coord_transform = CoordinateTransform.from_monitor_and_image(
                monitor,
                model_width=shot_ref.width,
                model_height=shot_ref.height,
            )
        structural_text = "\n".join(structural_parts) or "No active window metadata."
        return shot_ref, jpeg_bytes, health, coord_transform, structural_text

    def _build_messages(
        self,
        state: ShiftState,
        observation_text: str,
        jpeg_bytes: bytes,
    ) -> list[dict[str, Any]]:
        ledger_summary = self.ledger.build_shift_summary(state.task_id)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": LOCKED_SYSTEM_PROMPT},
            {"role": "user", "content": f"TASK LEDGER CONTEXT:\n{ledger_summary}"},
        ]
        for item in state.recent_history:
            messages.append({"role": item["role"], "content": item["content"]})
        messages.append(build_user_observation_message(observation_text, jpeg_bytes=jpeg_bytes))
        return messages

    def _perform_shift_change(
        self,
        state: ShiftState,
        temp_buffer: TempScreenshotBuffer,
        milestone_title: str | None = None,
    ) -> None:
        if milestone_title:
            mid = self.ledger.add_milestone(state.task_id, milestone_title, status="completed")
            self.ledger.update_milestone(mid, "completed")
        new_shift = self.ledger.increment_shift(state.task_id)
        state.reset_for_new_shift(new_shift)
        self.loop_detector.reset()
        temp_buffer.cleanup()
        if self.browser.is_started:
            self.browser.recycle()
        self.console.print(
            f"[cyan]Shift change -> Shift #{new_shift} (context flushed, temp shots wiped).[/cyan]"
        )

    def run(
        self,
        goal: str,
        mode: ExecutionMode = ExecutionMode.AUTO,
        dry_run: bool = False,
    ) -> AgentRunSummary:
        """Run the full task lifecycle from Start snapshot through teardown."""
        TempScreenshotBuffer.sweep_stale_dirs(self.config.temp_shots_root)
        task = self.ledger.create_task(
            goal=goal,
            workspace=str(self.config.workspace_dir),
            mode=mode.value,
        )
        state = ShiftState(task_id=task.task_id, goal=goal)
        temp_buffer = TempScreenshotBuffer(
            temp_shots_root=self.config.temp_shots_root,
            session_id=task.task_id,
            max_temp_shots=self.config.max_temp_shots,
        )
        self.loop_detector.reset()

        start_shot: ScreenshotRef | None = None
        complete_shot: ScreenshotRef | None = None
        final_status = "completed"
        final_summary = "Reached step limit."

        with self.os_adapter.keep_awake():
            try:
                # Start Bookend Snapshot
                start_shot, _, start_health, _, _ = self._capture_surface(
                    mode=mode, temp_buffer=temp_buffer, prefix="start"
                )
                self.console.print(
                    f"[bold green]Start Bookend[/bold green] shot={start_shot.shot_id} "
                    f"({start_shot.width}x{start_shot.height}, health={start_health.value})"
                )

                while state.step_index < self.config.max_steps:
                    state.step_index += 1

                    # 1. Perceive
                    shot_ref, jpeg_bytes, health, coord_transform, structural_text = (
                        self._capture_surface(mode=mode, temp_buffer=temp_buffer, prefix="step")
                    )
                    state.last_shot_ref = shot_ref

                    if health == CaptureHealth.BLACK_OR_BLANK_FRAME:
                        state.consecutive_black_frames += 1
                        if state.consecutive_black_frames >= 2:
                            final_status = "halted_capture_unhealthy"
                            final_summary = (
                                "Halted: consecutive black/blank frames detected "
                                "(display locked, asleep, or secure prompt)."
                            )
                            break
                    else:
                        state.consecutive_black_frames = 0

                    obs_body = (
                        f"Step {state.step_index} | Screenshot size: "
                        f"{shot_ref.width}x{shot_ref.height} | Mode: {mode.value}\n"
                        f"{structural_text}"
                    )
                    wrapped_obs = format_untrusted_observation("desktop_and_dom", obs_body)

                    # 2. Think (Single Local/Remote VLM)
                    messages = self._build_messages(state, wrapped_obs, jpeg_bytes)
                    with self.console.status(
                        f"[dim]Step {state.step_index}: thinking ({self.config.model})...[/dim]",
                        spinner="dots",
                    ):
                        action, telemetry = self.vlm_client.propose_action(messages)
                    tokens_used = telemetry.prompt_tokens + telemetry.completion_tokens
                    if tokens_used <= 0:
                        tokens_used = len(wrapped_obs) // 4 + 1200
                    state.estimated_tokens += tokens_used

                    # 3. Actor-Layer Policy Gate
                    decision = self.policy_gate.evaluate(action)
                    self.console.print(
                        f"[bold]Step {state.step_index}[/bold] "
                        f"{action.action.value} [{decision.tier.value}] "
                        f"({telemetry.latency_ms:.0f} ms)"
                    )

                    if decision.tier == SecurityTier.TIER_3_BLOCKED:
                        self.ledger.record_step(
                            task_id=task.task_id,
                            shift_index=state.shift_index,
                            step_index=state.step_index,
                            action_type=action.action.value,
                            action_args=action.args,
                            tier=decision.tier.value,
                            status="blocked",
                            observation_summary=structural_text[:200],
                            result_summary=decision.reason,
                            shot_ref=shot_ref,
                            latency_ms=telemetry.latency_ms,
                        )
                        state.append_turn("assistant", json.dumps(action.model_dump(mode="json")))
                        state.append_turn(
                            "user",
                            f"POLICY DENIED (Tier 3 Hard-Block): {decision.reason} "
                            "Choose a different safe action.",
                        )
                        continue

                    if decision.tier == SecurityTier.TIER_2_CONFIRM:
                        choice = self.approval_handler.request_approval(decision)
                        if choice == ApprovalChoice.STOP:
                            self.ledger.record_step(
                                task_id=task.task_id,
                                shift_index=state.shift_index,
                                step_index=state.step_index,
                                action_type=action.action.value,
                                action_args=action.args,
                                tier=decision.tier.value,
                                status="stopped",
                                observation_summary=structural_text[:200],
                                result_summary="Stopped by user at Tier 2 prompt.",
                                shot_ref=shot_ref,
                                latency_ms=telemetry.latency_ms,
                            )
                            final_status = "stopped"
                            final_summary = "Stopped by user during Tier 2 approval."
                            break
                        if choice == ApprovalChoice.SKIP:
                            self.ledger.record_step(
                                task_id=task.task_id,
                                shift_index=state.shift_index,
                                step_index=state.step_index,
                                action_type=action.action.value,
                                action_args=action.args,
                                tier=decision.tier.value,
                                status="skipped",
                                observation_summary=structural_text[:200],
                                result_summary="Skipped by user at Tier 2 prompt.",
                                shot_ref=shot_ref,
                                latency_ms=telemetry.latency_ms,
                            )
                            state.append_turn(
                                "assistant", json.dumps(action.model_dump(mode="json"))
                            )
                            state.append_turn(
                                "user",
                                "User chose SKIP for that Tier 2 action. Try an alternative path.",
                            )
                            continue

                        token = self.policy_gate.issue_approval_token(decision.action_hash)
                        if not self.policy_gate.consume_approval_token(token, decision.action_hash):
                            raise RuntimeError("Single-use approval token verification failed.")

                    # 4. Act
                    if dry_run:
                        result = ActionResult(
                            ok=True,
                            output=f"[dry-run] Would execute {action.action.value} {action.args}",
                        )
                    else:
                        result = self.router.execute(action, coord_transform=coord_transform)

                    # 5. Verify & Loop Check
                    step_status = "ok" if result.ok else "error"
                    result_summary = result.output if result.ok else (result.error or "error")
                    self.ledger.record_step(
                        task_id=task.task_id,
                        shift_index=state.shift_index,
                        step_index=state.step_index,
                        action_type=action.action.value,
                        action_args=action.args,
                        tier=decision.tier.value,
                        status=step_status,
                        observation_summary=structural_text[:200],
                        result_summary=result_summary[:400],
                        shot_ref=shot_ref,
                        latency_ms=telemetry.latency_ms,
                    )

                    state.append_turn("assistant", json.dumps(action.model_dump(mode="json")))
                    state.append_turn(
                        "user",
                        f"Action result ({step_status}): {result_summary[:600]}",
                    )

                    if action.action == ActionType.TASK_COMPLETE:
                        final_status = "completed"
                        final_summary = str(action.args.get("summary") or result_summary)
                        break

                    if action.action == ActionType.ASK_USER:
                        final_status = "paused"
                        final_summary = str(action.args.get("question") or result_summary)
                        break

                    escalation = self.loop_detector.observe(
                        action=action,
                        structural_text=structural_text,
                        image_dhash=shot_ref.dhash,
                    )
                    if escalation == EscalationLevel.PAUSE_AND_ALERT:
                        final_status = "paused_loop"
                        final_summary = self.loop_detector.guidance_message(escalation)
                        break
                    if escalation != EscalationLevel.OK:
                        guidance = self.loop_detector.guidance_message(escalation)
                        self.console.print(f"[yellow]{guidance}[/yellow]")
                        state.append_turn("user", guidance)

                    # 6. Automatic Shift Change
                    if action.action == ActionType.MILESTONE_COMPLETE:
                        title = str(
                            action.args.get("title") or f"Milestone at step {state.step_index}"
                        )
                        self._perform_shift_change(state, temp_buffer, milestone_title=title)
                    elif state.should_shift_change(
                        self.config.shift_token_limit, self.config.shift_reset_ratio
                    ):
                        self._perform_shift_change(state, temp_buffer)

                # Complete Bookend Snapshot
                try:
                    complete_shot, _, end_health, _, _ = self._capture_surface(
                        mode=mode, temp_buffer=temp_buffer, prefix="complete"
                    )
                    self.console.print(
                        f"[bold green]Complete Bookend[/bold green] shot={complete_shot.shot_id} "
                        f"({complete_shot.width}x{complete_shot.height}, health={end_health.value})"
                    )
                except Exception:
                    complete_shot = None

                self.ledger.update_task_status(task.task_id, final_status, summary=final_summary)
                return AgentRunSummary(
                    task_id=task.task_id,
                    status=final_status,
                    summary=final_summary,
                    steps_executed=state.step_index,
                    shifts_used=state.shift_index,
                    start_shot=start_shot,
                    complete_shot=complete_shot,
                )
            except Exception as exc:
                self.ledger.update_task_status(task.task_id, "failed", summary=str(exc))
                raise
            finally:
                temp_buffer.cleanup()
                self.browser.close()
