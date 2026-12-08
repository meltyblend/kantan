"""Scoped local filesystem and CLI command execution tools."""

import difflib
import subprocess
from pathlib import Path

from kantan.types import ActionResult


class LocalTools:
    """Executes deterministic local file and command operations within a workspace."""

    def __init__(self, workspace_dir: Path) -> None:
        self.workspace_dir = workspace_dir.expanduser().resolve()

    def _resolve(self, raw_path: str) -> Path:
        p = Path(raw_path).expanduser()
        if not p.is_absolute():
            p = self.workspace_dir / p
        return p.resolve()

    def read_file(self, path: str, max_chars: int = 8000) -> ActionResult:
        """Read a UTF-8 text file safely, truncating output to max_chars."""
        try:
            target = self._resolve(path)
            if not target.is_file():
                return ActionResult(ok=False, error=f"File not found: {target}")
            text = target.read_text(encoding="utf-8", errors="replace")
            if len(text) > max_chars:
                text = text[:max_chars] + f"\n... [truncated {len(text) - max_chars} chars]"
            return ActionResult(ok=True, output=text, metadata={"path": str(target)})
        except Exception as exc:
            return ActionResult(ok=False, error=f"Failed to read {path}: {exc}")

    def edit_file(
        self,
        path: str,
        old_text: str,
        new_text: str,
        replace_all: bool = False,
    ) -> ActionResult:
        """Perform a surgical substring replacement in a UTF-8 text file."""
        try:
            target = self._resolve(path)
            if not target.is_file():
                return ActionResult(ok=False, error=f"File not found: {target}")
            if not old_text:
                return ActionResult(ok=False, error="old_text must be non-empty.")

            text = target.read_text(encoding="utf-8", errors="replace")
            count = text.count(old_text)
            if count == 0:
                return ActionResult(ok=False, error=f"old_text not found in {target}")
            if count > 1 and not replace_all:
                return ActionResult(
                    ok=False,
                    error=(
                        f"old_text matched {count} places in {target}; "
                        "provide more context or set replace_all=true"
                    ),
                )

            if replace_all:
                updated = text.replace(old_text, new_text)
                replaced_count = count
            else:
                updated = text.replace(old_text, new_text, 1)
                replaced_count = 1

            target.write_text(updated, encoding="utf-8")

            diff_lines = list(
                difflib.unified_diff(
                    text.splitlines(),
                    updated.splitlines(),
                    lineterm="",
                )
            )
            hunk_lines = diff_lines[2:]
            added = sum(1 for line in hunk_lines if line.startswith("+"))
            removed = sum(1 for line in hunk_lines if line.startswith("-"))

            return ActionResult(
                ok=True,
                output=f"Edited {target} (+{added}/-{removed} lines)",
                metadata={
                    "path": str(target),
                    "replacements": replaced_count,
                    "added_lines": added,
                    "removed_lines": removed,
                },
            )
        except Exception as exc:
            return ActionResult(ok=False, error=f"Failed to edit {path}: {exc}")

    def write_file(self, path: str, content: str) -> ActionResult:
        """Write UTF-8 text to a file, creating parent directories if needed."""
        try:
            target = self._resolve(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return ActionResult(
                ok=True,
                output=f"Wrote {len(content)} chars to {target}",
                metadata={"path": str(target)},
            )
        except Exception as exc:
            return ActionResult(ok=False, error=f"Failed to write {path}: {exc}")

    def delete_file(self, path: str) -> ActionResult:
        """Delete a single file."""
        try:
            target = self._resolve(path)
            if not target.exists():
                return ActionResult(ok=False, error=f"Path does not exist: {target}")
            if target.is_dir():
                return ActionResult(ok=False, error=f"Refusing to delete directory: {target}")
            target.unlink()
            return ActionResult(ok=True, output=f"Deleted {target}")
        except Exception as exc:
            return ActionResult(ok=False, error=f"Failed to delete {path}: {exc}")

    def list_dir(self, path: str = ".", max_entries: int = 100) -> ActionResult:
        """List entries in a directory up to max_entries."""
        try:
            target = self._resolve(path)
            if not target.is_dir():
                return ActionResult(ok=False, error=f"Directory not found: {target}")
            entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            lines: list[str] = []
            for entry in entries[:max_entries]:
                kind = "DIR " if entry.is_dir() else "FILE"
                lines.append(f"{kind} {entry.name}")
            if len(entries) > max_entries:
                lines.append(f"... [{len(entries) - max_entries} more entries]")
            return ActionResult(
                ok=True,
                output="\n".join(lines) if lines else "<empty directory>",
                metadata={"path": str(target), "count": len(entries)},
            )
        except Exception as exc:
            return ActionResult(ok=False, error=f"Failed to list {path}: {exc}")

    def run_command(self, command: str, timeout: int = 30) -> ActionResult:
        """Execute a shell command in workspace_dir with bounded timeout and output."""
        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=self.workspace_dir,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            combined = (proc.stdout or "") + (f"\n[stderr]\n{proc.stderr}" if proc.stderr else "")
            combined = combined.strip()
            if len(combined) > 8000:
                combined = combined[:8000] + "\n... [truncated]"
            return ActionResult(
                ok=(proc.returncode == 0),
                output=combined or f"(exit code {proc.returncode})",
                error=None if proc.returncode == 0 else f"Exit code {proc.returncode}",
                metadata={"returncode": proc.returncode},
            )
        except subprocess.TimeoutExpired:
            return ActionResult(ok=False, error=f"Command timed out after {timeout}s.")
        except Exception as exc:
            return ActionResult(ok=False, error=f"Command failed: {exc}")
