"""Cross-platform OS adapter protocol and display/window models."""

from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Literal, Protocol

from PIL import Image


@dataclass(frozen=True)
class MonitorInfo:
    """Physical display geometry and DPI scale factor."""

    index: int
    left: int
    top: int
    width: int
    height: int
    scale_factor: float = 1.0
    is_primary: bool = False


@dataclass(frozen=True)
class WindowInfo:
    """Metadata about the currently focused OS window."""

    title: str
    left: int
    top: int
    width: int
    height: int
    pid: int = 0


class OSAdapter(Protocol):
    """Abstract OS boundary separating Python orchestration from native platform APIs."""

    platform_name: str

    def list_monitors(self) -> list[MonitorInfo]:
        """Enumerate physical monitors."""
        ...

    def primary_monitor(self) -> MonitorInfo:
        """Return the primary display."""
        ...

    def capture_monitor(self, monitor_index: int = 0) -> tuple[Image.Image, MonitorInfo]:
        """Capture an RGB screenshot of the requested monitor."""
        ...

    def active_window(self) -> WindowInfo | None:
        """Return metadata for the foreground window, if available."""
        ...

    def move_mouse(self, x: int, y: int) -> None:
        """Move the mouse cursor to screen coordinates (x, y)."""
        ...

    def click(
        self,
        x: int,
        y: int,
        button: Literal["left", "right"] = "left",
        clicks: int = 1,
    ) -> None:
        """Move to (x, y) and perform a mouse click."""
        ...

    def scroll(self, x: int, y: int, delta_y: int) -> None:
        """Scroll vertically at (x, y); positive delta_y scrolls up, negative scrolls down."""
        ...

    def type_text(self, text: str) -> None:
        """Inject Unicode text input into the focused window."""
        ...

    def press_hotkey(self, keys: list[str]) -> None:
        """Press and release a key chord (e.g., ['ctrl', 'c'])."""
        ...

    def keep_awake(self) -> AbstractContextManager[None]:
        """Prevent display/system idle sleep for the duration of a task."""
        ...
