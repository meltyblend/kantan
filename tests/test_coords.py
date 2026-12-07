"""Property and unit tests for ScreenSpace <-> ModelSpace coordinate contract."""

from hypothesis import given, settings
from hypothesis import strategies as st

from kantan.os_adapter.base import MonitorInfo
from kantan.perception.coords import CoordinateTransform

_MONITOR_PRESETS = [
    MonitorInfo(index=0, left=0, top=0, width=1920, height=1080, scale_factor=1.0, is_primary=True),
    MonitorInfo(
        index=0, left=0, top=0, width=2560, height=1440, scale_factor=1.25, is_primary=True
    ),
    MonitorInfo(index=0, left=0, top=0, width=3840, height=2160, scale_factor=1.5, is_primary=True),
    MonitorInfo(index=0, left=0, top=0, width=2880, height=1800, scale_factor=2.0, is_primary=True),
    MonitorInfo(
        index=1, left=-1920, top=-1080, width=1920, height=1080, scale_factor=1.0, is_primary=False
    ),
]


def _model_size_for(mon: MonitorInfo, max_edge: int = 840) -> tuple[int, int]:
    scale = max_edge / float(max(mon.width, mon.height))
    return max(1, int(round(mon.width * scale))), max(1, int(round(mon.height * scale)))


@settings(max_examples=200, database=None)
@given(
    monitor=st.sampled_from(_MONITOR_PRESETS),
    rel_x_frac=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    rel_y_frac=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_roundtrip_error_under_3px_and_within_bounds(
    monitor: MonitorInfo,
    rel_x_frac: float,
    rel_y_frac: float,
) -> None:
    """Verify screen -> model_int -> screen stays in bounds with < 3 px error."""
    mw, mh = _model_size_for(monitor, max_edge=840)
    tf = CoordinateTransform.from_monitor_and_image(monitor, mw, mh)

    sx = monitor.left + int(round(rel_x_frac * (monitor.width - 1)))
    sy = monitor.top + int(round(rel_y_frac * (monitor.height - 1)))

    mx, my = tf.screen_to_model_int(sx, sy)
    assert 0 <= mx < mw
    assert 0 <= my < mh

    sx2, sy2 = tf.model_to_screen(mx, my)
    assert monitor.left <= sx2 < monitor.left + monitor.width
    assert monitor.top <= sy2 < monitor.top + monitor.height
    assert abs(sx2 - sx) < 3
    assert abs(sy2 - sy) < 3


def test_normalized_1000_corners_and_center() -> None:
    """Verify [0, 1000] normalized coordinates map accurately on negative-origin monitors."""
    mon = MonitorInfo(index=1, left=-1920, top=-1080, width=1920, height=1080, scale_factor=1.25)
    tf = CoordinateTransform.from_monitor_and_image(mon, 840, 473)

    tl_x, tl_y = tf.model_to_screen(0, 0, normalized_1000=True)
    assert (tl_x, tl_y) == (-1920, -1080)

    br_x, br_y = tf.model_to_screen(1000, 1000, normalized_1000=True)
    assert br_x == -1
    assert br_y == -1

    cx, cy = tf.model_to_screen(500, 500, normalized_1000=True)
    assert abs(cx - (-960)) <= 3
    assert abs(cy - (-540)) <= 3
