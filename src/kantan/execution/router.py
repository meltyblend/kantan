"""Structured-first action execution router across LocalTools, ManagedBrowser, and OSAdapter."""

import time

from kantan.execution.local_tools import LocalTools
from kantan.os_adapter.base import OSAdapter
from kantan.perception.browser_dom import ManagedBrowser
from kantan.perception.coords import CoordinateTransform
from kantan.types import ActionResult, ActionType, ProposedAction


class ExecutionRouter:
    """Dispatches gated ProposedActions to the highest-reliability execution surface."""

    def __init__(
        self,
        local_tools: LocalTools,
        browser: ManagedBrowser,
        os_adapter: OSAdapter,
    ) -> None:
        self.local_tools = local_tools
        self.browser = browser
        self.os_adapter = os_adapter

    def _map_coords(
        self,
        action: ProposedAction,
        coord_transform: CoordinateTransform | None,
    ) -> tuple[int, int]:
        x = float(action.args.get("x", 0))
        y = float(action.args.get("y", 0))
        if coord_transform is None:
            return int(round(x)), int(round(y))
        normalized = action.coordinate_space == "normalized_1000"
        return coord_transform.model_to_screen(x, y, normalized_1000=normalized)

    def execute(
        self,
        action: ProposedAction,
        coord_transform: CoordinateTransform | None = None,
    ) -> ActionResult:
        """Execute a policy-approved action and return a normalized ActionResult."""
        atype = action.action
        args = action.args

        # 1. Local file & CLI tools
        if atype == ActionType.READ_FILE:
            return self.local_tools.read_file(str(args.get("path", "")))
        if atype == ActionType.EDIT_FILE:
            return self.local_tools.edit_file(
                path="" if args.get("path") is None else str(args.get("path")),
                old_text="" if args.get("old_text") is None else str(args.get("old_text")),
                new_text="" if args.get("new_text") is None else str(args.get("new_text")),
                replace_all=bool(args.get("replace_all", False)),
            )
        if atype == ActionType.WRITE_FILE:
            return self.local_tools.write_file(
                str(args.get("path", "")),
                str(args.get("content", "")),
            )
        if atype == ActionType.DELETE_FILE:
            return self.local_tools.delete_file(str(args.get("path", "")))
        if atype == ActionType.LIST_DIR:
            return self.local_tools.list_dir(str(args.get("path", ".")))
        if atype == ActionType.RUN_COMMAND:
            return self.local_tools.run_command(str(args.get("command", "")))
        if atype == ActionType.CAPTURE_SCREEN:
            return ActionResult(ok=True, output="Screen capture handled by perception loop.")

        # 2. Managed Playwright browser
        try:
            if atype == ActionType.BROWSER_NAVIGATE:
                msg = self.browser.navigate(str(args.get("url", "")))
                return ActionResult(ok=True, output=msg)
            if atype == ActionType.BROWSER_CLICK:
                msg = self.browser.click(str(args.get("selector", "")))
                return ActionResult(ok=True, output=msg)
            if atype == ActionType.BROWSER_TYPE:
                msg = self.browser.type_text(
                    str(args.get("selector", "")),
                    str(args.get("text", "")),
                    press_enter=bool(args.get("press_enter", False)),
                )
                return ActionResult(ok=True, output=msg)
            if atype == ActionType.BROWSER_EXTRACT:
                dom = self.browser.extract_dom_snapshot()
                return ActionResult(ok=True, output=dom)
            if atype == ActionType.BROWSER_CLOSE:
                self.browser.close()
                return ActionResult(ok=True, output="Closed managed browser.")
        except Exception as exc:
            return ActionResult(ok=False, error=f"Browser action failed: {exc}")

        # 3. OS GUI fallback (with ScreenSpace <-> ModelSpace mapping)
        try:
            if atype == ActionType.OS_MOVE:
                sx, sy = self._map_coords(action, coord_transform)
                self.os_adapter.move_mouse(sx, sy)
                return ActionResult(ok=True, output=f"Moved mouse to ({sx}, {sy})")
            if atype == ActionType.OS_CLICK:
                sx, sy = self._map_coords(action, coord_transform)
                self.os_adapter.click(sx, sy, button="left", clicks=1)
                return ActionResult(ok=True, output=f"Left-clicked ({sx}, {sy})")
            if atype == ActionType.OS_DOUBLE_CLICK:
                sx, sy = self._map_coords(action, coord_transform)
                self.os_adapter.click(sx, sy, button="left", clicks=2)
                return ActionResult(ok=True, output=f"Double-clicked ({sx}, {sy})")
            if atype == ActionType.OS_RIGHT_CLICK:
                sx, sy = self._map_coords(action, coord_transform)
                self.os_adapter.click(sx, sy, button="right", clicks=1)
                return ActionResult(ok=True, output=f"Right-clicked ({sx}, {sy})")
            if atype == ActionType.OS_SCROLL:
                sx, sy = self._map_coords(action, coord_transform)
                delta_y = int(args.get("delta_y", -3))
                self.os_adapter.scroll(sx, sy, delta_y=delta_y)
                return ActionResult(ok=True, output=f"Scrolled {delta_y} at ({sx}, {sy})")
            if atype == ActionType.OS_TYPE:
                text = str(args.get("text", ""))
                self.os_adapter.type_text(text)
                return ActionResult(ok=True, output=f"Typed {len(text)} chars via OS input")
            if atype == ActionType.OS_HOTKEY:
                keys = [str(k) for k in args.get("keys", [])]
                self.os_adapter.press_hotkey(keys)
                return ActionResult(ok=True, output=f"Pressed hotkey {'+'.join(keys)}")
        except Exception as exc:
            return ActionResult(ok=False, error=f"OS action failed: {exc}")

        # 4. Control flow
        if atype == ActionType.WAIT:
            secs = max(0.1, min(10.0, float(args.get("seconds", 1.0))))
            time.sleep(secs)
            return ActionResult(ok=True, output=f"Waited {secs:.1f}s")
        if atype == ActionType.MILESTONE_COMPLETE:
            title = str(args.get("title", "Milestone completed"))
            return ActionResult(ok=True, output=f"Milestone complete: {title}")
        if atype == ActionType.TASK_COMPLETE:
            summary = str(args.get("summary", "Task completed."))
            return ActionResult(ok=True, output=summary)
        if atype == ActionType.ASK_USER:
            question = str(args.get("question", "User input requested."))
            return ActionResult(ok=True, output=question)

        return ActionResult(ok=False, error=f"Unsupported action type: {atype}")
