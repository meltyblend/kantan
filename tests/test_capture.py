"""Tests for screenshot downscaling, capture-health watchdog, and rolling temp buffer."""

from pathlib import Path

from PIL import Image, ImageDraw

from kantan.perception.capture import (
    CaptureHealth,
    TempScreenshotBuffer,
    check_frame_health,
    downscale_image,
)


def _textured_image(width: int = 1920, height: int = 1080) -> Image.Image:
    img = Image.new("RGB", (width, height), color=(30, 60, 120))
    draw = ImageDraw.Draw(img)
    draw.rectangle([100, 100, width - 100, height - 100], fill=(230, 230, 230))
    draw.line([(0, 0), (width, height)], fill=(200, 40, 40), width=12)
    return img


def test_downscale_preserves_aspect_ratio() -> None:
    img = _textured_image(1920, 1080)
    scaled = downscale_image(img, max_edge=840)
    assert max(scaled.size) == 840
    assert scaled.size == (840, 472) or scaled.size == (840, 473)


def test_capture_health_flags_black_frame() -> None:
    black = Image.new("RGB", (840, 472), color=(0, 0, 0))
    assert check_frame_health(black) == CaptureHealth.BLACK_OR_BLANK_FRAME

    healthy = _textured_image(840, 472)
    assert check_frame_health(healthy) == CaptureHealth.OK


def test_rolling_temp_buffer_and_stale_sweep(tmp_path: Path) -> None:
    root = tmp_path / "tmp_shots"
    stale_dir = root / "crashed_session"
    stale_dir.mkdir(parents=True)
    (stale_dir / "old.jpg").write_bytes(b"123")

    buf = TempScreenshotBuffer(root, session_id="active_sess", max_temp_shots=2)
    removed = TempScreenshotBuffer.sweep_stale_dirs(root, active_session_id="active_sess")
    assert removed == 1
    assert not stale_dir.exists()
    assert buf.session_dir.exists()

    img = _textured_image(1280, 720)
    for idx in range(4):
        ref, jpeg_bytes, health = buf.save_frame(img, max_edge=840, quality=75, prefix=f"s{idx}")
        assert health == CaptureHealth.OK
        assert len(jpeg_bytes) > 0
        assert Path(ref.path).exists()

    remaining = list(buf.session_dir.glob("*.jpg"))
    assert len(remaining) == 2

    buf.cleanup()
    assert not buf.session_dir.exists()
