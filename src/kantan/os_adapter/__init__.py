"""OS adapter boundary and platform factory."""

import sys

from kantan.os_adapter.base import MonitorInfo, OSAdapter, WindowInfo


def get_os_adapter() -> OSAdapter:
    """Return the active platform's OSAdapter implementation."""
    if sys.platform == "win32":
        from kantan.os_adapter.windows import WindowsOSAdapter

        return WindowsOSAdapter()
    raise NotImplementedError(
        f"OSAdapter is not yet implemented for platform {sys.platform!r}. "
        "Implement the OSAdapter protocol in kantan.os_adapter for macOS/Linux."
    )


__all__ = ["MonitorInfo", "OSAdapter", "WindowInfo", "get_os_adapter"]
