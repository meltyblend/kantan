"""Windows OSAdapter using mss, Pillow, and Win32 ctypes (SendInput, DPI, keep-awake)."""

import ctypes
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

import mss
from PIL import Image

from kantan.os_adapter.base import MonitorInfo, WindowInfo

if sys.platform == "win32":
    from ctypes import wintypes

    ULONG_PTR = wintypes.WPARAM

    class _MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class _KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class _HARDWAREINPUT(ctypes.Structure):
        _fields_ = [
            ("uMsg", wintypes.DWORD),
            ("wParamL", wintypes.WORD),
            ("wParamH", wintypes.WORD),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [
            ("mi", _MOUSEINPUT),
            ("ki", _KEYBDINPUT),
            ("hi", _HARDWAREINPUT),
        ]

    class _INPUT(ctypes.Structure):
        _fields_ = [
            ("type", wintypes.DWORD),
            ("union", _INPUT_UNION),
        ]

    _INPUT_MOUSE = 0
    _INPUT_KEYBOARD = 1

    _MOUSEEVENTF_MOVE = 0x0001
    _MOUSEEVENTF_LEFTDOWN = 0x0002
    _MOUSEEVENTF_LEFTUP = 0x0004
    _MOUSEEVENTF_RIGHTDOWN = 0x0008
    _MOUSEEVENTF_RIGHTUP = 0x0010
    _MOUSEEVENTF_WHEEL = 0x0800
    _MOUSEEVENTF_VIRTUALDESK = 0x4000
    _MOUSEEVENTF_ABSOLUTE = 0x8000

    _KEYEVENTF_KEYUP = 0x0002
    _KEYEVENTF_UNICODE = 0x0004

    _SM_XVIRTUALSCREEN = 76
    _SM_YVIRTUALSCREEN = 77
    _SM_CXVIRTUALSCREEN = 78
    _SM_CYVIRTUALSCREEN = 79

    _MONITOR_DEFAULTTONEAREST = 2
    _MDT_EFFECTIVE_DPI = 0

    _ES_CONTINUOUS = 0x80000000
    _ES_SYSTEM_REQUIRED = 0x00000001
    _ES_DISPLAY_REQUIRED = 0x00000002

    _WHEEL_DELTA = 120

    _VK_MAP: dict[str, int] = {
        "backspace": 0x08,
        "tab": 0x09,
        "enter": 0x0D,
        "return": 0x0D,
        "shift": 0x10,
        "ctrl": 0x11,
        "control": 0x11,
        "alt": 0x12,
        "pause": 0x13,
        "capslock": 0x14,
        "esc": 0x1B,
        "escape": 0x1B,
        "space": 0x20,
        "pageup": 0x21,
        "pagedown": 0x22,
        "end": 0x23,
        "home": 0x24,
        "left": 0x25,
        "up": 0x26,
        "right": 0x27,
        "down": 0x28,
        "insert": 0x2D,
        "delete": 0x2E,
        "del": 0x2E,
        "win": 0x5B,
        "lwin": 0x5B,
        "rwin": 0x5C,
        **{f"f{i}": 0x70 + i - 1 for i in range(1, 13)},
        **{chr(c): c for c in range(ord("0"), ord("9") + 1)},
        **{chr(c): c - 32 for c in range(ord("a"), ord("z") + 1)},
    }


class WindowsOSAdapter:
    """Windows implementation of the OSAdapter protocol."""

    platform_name = "windows"

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("WindowsOSAdapter can only be instantiated on Windows.")
        self._user32 = ctypes.windll.user32
        self._kernel32 = ctypes.windll.kernel32
        self._shcore = getattr(ctypes.windll, "shcore", None)
        self._configure_signatures()
        self._enable_dpi_awareness()

    def _configure_signatures(self) -> None:
        self._user32.GetSystemMetrics.argtypes = [ctypes.c_int]
        self._user32.GetSystemMetrics.restype = ctypes.c_int

        self._user32.SendInput.argtypes = [
            wintypes.UINT,
            ctypes.POINTER(_INPUT),
            ctypes.c_int,
        ]
        self._user32.SendInput.restype = wintypes.UINT

        self._user32.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
        self._user32.MonitorFromPoint.restype = wintypes.HMONITOR

        self._user32.GetForegroundWindow.argtypes = []
        self._user32.GetForegroundWindow.restype = wintypes.HWND

        self._user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        self._user32.GetWindowTextLengthW.restype = ctypes.c_int

        self._user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        self._user32.GetWindowTextW.restype = ctypes.c_int

        self._user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        self._user32.GetWindowRect.restype = wintypes.BOOL

        self._user32.GetWindowThreadProcessId.argtypes = [
            wintypes.HWND,
            ctypes.POINTER(wintypes.DWORD),
        ]
        self._user32.GetWindowThreadProcessId.restype = wintypes.DWORD

        self._kernel32.SetThreadExecutionState.argtypes = [wintypes.DWORD]
        self._kernel32.SetThreadExecutionState.restype = wintypes.DWORD

        if self._shcore is not None:
            self._shcore.GetDpiForMonitor.argtypes = [
                wintypes.HMONITOR,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint),
                ctypes.POINTER(ctypes.c_uint),
            ]
            self._shcore.GetDpiForMonitor.restype = ctypes.c_long

    def _enable_dpi_awareness(self) -> None:
        try:
            # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 == (HANDLE)-4
            self._user32.SetProcessDpiAwarenessContext.argtypes = [wintypes.HANDLE]
            self._user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
            ok = self._user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
            if ok:
                return
        except Exception:
            pass
        try:
            self._user32.SetProcessDPIAware()
        except Exception:
            pass

    def _monitor_scale_factor(self, left: int, top: int, width: int, height: int) -> float:
        if self._shcore is None:
            return 1.0
        try:
            pt = wintypes.POINT(left + width // 2, top + height // 2)
            hmon = self._user32.MonitorFromPoint(pt, _MONITOR_DEFAULTTONEAREST)
            if not hmon:
                return 1.0
            dpi_x = ctypes.c_uint(96)
            dpi_y = ctypes.c_uint(96)
            hr = self._shcore.GetDpiForMonitor(
                hmon,
                _MDT_EFFECTIVE_DPI,
                ctypes.byref(dpi_x),
                ctypes.byref(dpi_y),
            )
            if hr == 0 and dpi_x.value > 0:
                return round(dpi_x.value / 96.0, 3)
        except Exception:
            pass
        return 1.0

    def list_monitors(self) -> list[MonitorInfo]:
        """Enumerate physical Windows monitors with origin and DPI scale."""
        monitors: list[MonitorInfo] = []
        with mss.mss() as sct:
            for idx, mon in enumerate(sct.monitors[1:]):
                left = int(mon["left"])
                top = int(mon["top"])
                width = int(mon["width"])
                height = int(mon["height"])
                scale = self._monitor_scale_factor(left, top, width, height)
                monitors.append(
                    MonitorInfo(
                        index=idx,
                        left=left,
                        top=top,
                        width=width,
                        height=height,
                        scale_factor=scale,
                        is_primary=(left == 0 and top == 0) or idx == 0,
                    )
                )
        return monitors

    def primary_monitor(self) -> MonitorInfo:
        """Return the primary monitor (index 0)."""
        monitors = self.list_monitors()
        for mon in monitors:
            if mon.left == 0 and mon.top == 0:
                return mon
        if not monitors:
            raise RuntimeError("No physical monitors detected.")
        return monitors[0]

    def capture_monitor(self, monitor_index: int = 0) -> tuple[Image.Image, MonitorInfo]:
        """Capture an RGB Pillow image of the specified monitor index."""
        monitors = self.list_monitors()
        if not monitors:
            raise RuntimeError("No physical monitors detected.")
        if monitor_index < 0 or monitor_index >= len(monitors):
            raise IndexError(f"Monitor index {monitor_index} out of range (0..{len(monitors)-1}).")

        info = monitors[monitor_index]
        with mss.mss() as sct:
            raw = sct.grab(sct.monitors[monitor_index + 1])
            img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        return img, info

    def active_window(self) -> WindowInfo | None:
        """Return metadata for the active foreground window."""
        hwnd = self._user32.GetForegroundWindow()
        if not hwnd:
            return None
        length = self._user32.GetWindowTextLengthW(hwnd)
        title = ""
        if length > 0:
            buf = ctypes.create_unicode_buffer(length + 1)
            self._user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value
        rect = wintypes.RECT()
        self._user32.GetWindowRect(hwnd, ctypes.byref(rect))
        pid = wintypes.DWORD(0)
        self._user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return WindowInfo(
            title=title,
            left=int(rect.left),
            top=int(rect.top),
            width=max(0, int(rect.right - rect.left)),
            height=max(0, int(rect.bottom - rect.top)),
            pid=int(pid.value),
        )

    def _to_virtual_abs(self, x: int, y: int) -> tuple[int, int]:
        vx = self._user32.GetSystemMetrics(_SM_XVIRTUALSCREEN)
        vy = self._user32.GetSystemMetrics(_SM_YVIRTUALSCREEN)
        vw = max(1, self._user32.GetSystemMetrics(_SM_CXVIRTUALSCREEN))
        vh = max(1, self._user32.GetSystemMetrics(_SM_CYVIRTUALSCREEN))
        nx = int(round(((x - vx) * 65535) / max(1, vw - 1)))
        ny = int(round(((y - vy) * 65535) / max(1, vh - 1)))
        nx = max(0, min(65535, nx))
        ny = max(0, min(65535, ny))
        return nx, ny

    def _send_inputs(self, inputs: list[_INPUT]) -> None:
        if not inputs:
            return
        arr = (_INPUT * len(inputs))(*inputs)
        sent = self._user32.SendInput(len(inputs), arr, ctypes.sizeof(_INPUT))
        if sent != len(inputs):
            raise OSError(f"SendInput sent {sent}/{len(inputs)} events.")

    def move_mouse(self, x: int, y: int) -> None:
        """Move the mouse cursor to absolute screen coordinates (x, y)."""
        nx, ny = self._to_virtual_abs(x, y)
        inp = _INPUT(type=_INPUT_MOUSE)
        inp.union.mi = _MOUSEINPUT(
            dx=nx,
            dy=ny,
            mouseData=0,
            dwFlags=_MOUSEEVENTF_MOVE | _MOUSEEVENTF_ABSOLUTE | _MOUSEEVENTF_VIRTUALDESK,
            time=0,
            dwExtraInfo=0,
        )
        self._send_inputs([inp])

    def click(
        self,
        x: int,
        y: int,
        button: Literal["left", "right"] = "left",
        clicks: int = 1,
    ) -> None:
        """Move cursor to (x, y) and click left or right button."""
        self.move_mouse(x, y)
        time.sleep(0.02)
        down_flag = _MOUSEEVENTF_LEFTDOWN if button == "left" else _MOUSEEVENTF_RIGHTDOWN
        up_flag = _MOUSEEVENTF_LEFTUP if button == "left" else _MOUSEEVENTF_RIGHTUP
        nx, ny = self._to_virtual_abs(x, y)
        events: list[_INPUT] = []
        for _ in range(max(1, clicks)):
            d = _INPUT(type=_INPUT_MOUSE)
            d.union.mi = _MOUSEINPUT(
                dx=nx,
                dy=ny,
                mouseData=0,
                dwFlags=down_flag | _MOUSEEVENTF_ABSOLUTE | _MOUSEEVENTF_VIRTUALDESK,
                time=0,
                dwExtraInfo=0,
            )
            u = _INPUT(type=_INPUT_MOUSE)
            u.union.mi = _MOUSEINPUT(
                dx=nx,
                dy=ny,
                mouseData=0,
                dwFlags=up_flag | _MOUSEEVENTF_ABSOLUTE | _MOUSEEVENTF_VIRTUALDESK,
                time=0,
                dwExtraInfo=0,
            )
            events.extend([d, u])
        self._send_inputs(events)

    def scroll(self, x: int, y: int, delta_y: int) -> None:
        """Scroll vertically at (x, y)."""
        self.move_mouse(x, y)
        nx, ny = self._to_virtual_abs(x, y)
        wheel_val = ctypes.c_uint32(delta_y * _WHEEL_DELTA).value
        inp = _INPUT(type=_INPUT_MOUSE)
        inp.union.mi = _MOUSEINPUT(
            dx=nx,
            dy=ny,
            mouseData=wheel_val,
            dwFlags=_MOUSEEVENTF_WHEEL | _MOUSEEVENTF_ABSOLUTE | _MOUSEEVENTF_VIRTUALDESK,
            time=0,
            dwExtraInfo=0,
        )
        self._send_inputs([inp])

    def type_text(self, text: str) -> None:
        """Inject Unicode characters via KEYEVENTF_UNICODE."""
        events: list[_INPUT] = []
        for ch in text:
            if ch == "\n":
                vk = _VK_MAP["enter"]
                d = _INPUT(type=_INPUT_KEYBOARD)
                d.union.ki = _KEYBDINPUT(wVk=vk, wScan=0, dwFlags=0, time=0, dwExtraInfo=0)
                u = _INPUT(type=_INPUT_KEYBOARD)
                u.union.ki = _KEYBDINPUT(
                    wVk=vk, wScan=0, dwFlags=_KEYEVENTF_KEYUP, time=0, dwExtraInfo=0
                )
                events.extend([d, u])
                continue
            code = ord(ch)
            d = _INPUT(type=_INPUT_KEYBOARD)
            d.union.ki = _KEYBDINPUT(
                wVk=0, wScan=code, dwFlags=_KEYEVENTF_UNICODE, time=0, dwExtraInfo=0
            )
            u = _INPUT(type=_INPUT_KEYBOARD)
            u.union.ki = _KEYBDINPUT(
                wVk=0,
                wScan=code,
                dwFlags=_KEYEVENTF_UNICODE | _KEYEVENTF_KEYUP,
                time=0,
                dwExtraInfo=0,
            )
            events.extend([d, u])
        self._send_inputs(events)

    def press_hotkey(self, keys: list[str]) -> None:
        """Press and release a hotkey chord (e.g., ['ctrl', 's'])."""
        vks: list[int] = []
        for k in keys:
            norm = k.strip().lower()
            if norm not in _VK_MAP:
                raise ValueError(f"Unsupported key name in hotkey: {k!r}")
            vks.append(_VK_MAP[norm])

        events: list[_INPUT] = []
        for vk in vks:
            d = _INPUT(type=_INPUT_KEYBOARD)
            d.union.ki = _KEYBDINPUT(wVk=vk, wScan=0, dwFlags=0, time=0, dwExtraInfo=0)
            events.append(d)
        for vk in reversed(vks):
            u = _INPUT(type=_INPUT_KEYBOARD)
            u.union.ki = _KEYBDINPUT(
                wVk=vk, wScan=0, dwFlags=_KEYEVENTF_KEYUP, time=0, dwExtraInfo=0
            )
            events.append(u)
        self._send_inputs(events)

    @contextmanager
    def keep_awake(self) -> Iterator[None]:
        """Acquire Windows execution state assertion to prevent idle sleep during a run."""
        self._kernel32.SetThreadExecutionState(
            _ES_CONTINUOUS | _ES_SYSTEM_REQUIRED | _ES_DISPLAY_REQUIRED
        )
        try:
            yield
        finally:
            self._kernel32.SetThreadExecutionState(_ES_CONTINUOUS)
