"""Ephemeral rolling screenshot buffer, perceptual hashing, and capture health checks."""

import hashlib
import io
import shutil
import uuid
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

from PIL import Image, ImageStat

from kantan.types import ScreenshotRef


class CaptureHealth(str, Enum):
    """Health classification for captured screen frames."""

    OK = "OK"
    BLACK_OR_BLANK_FRAME = "BLACK_OR_BLANK_FRAME"
    FROZEN_FRAMES = "FROZEN_FRAMES"


def compute_dhash(img: Image.Image) -> str:
    """Compute a 64-bit difference hash (16-char hex) for perceptual comparison."""
    gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    pixels = list(gray.getdata())
    bits = 0
    for row in range(8):
        row_offset = row * 9
        for col in range(8):
            left = pixels[row_offset + col]
            right = pixels[row_offset + col + 1]
            bits = (bits << 1) | (1 if left > right else 0)
    return f"{bits:016x}"


def dhash_distance(h1: str, h2: str) -> int:
    """Compute Hamming distance between two 64-bit hex dHashes."""
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def check_frame_health(img: Image.Image) -> CaptureHealth:
    """Detect solid black, locked-display, or uniform blank frames."""
    stat = ImageStat.Stat(img.convert("L"))
    mean = stat.mean[0]
    stddev = stat.stddev[0]
    if stddev < 0.5 or (mean < 5.0 and stddev < 1.5):
        return CaptureHealth.BLACK_OR_BLANK_FRAME
    return CaptureHealth.OK


def downscale_image(img: Image.Image, max_edge: int = 840) -> Image.Image:
    """Downscale image preserving aspect ratio so long edge <= max_edge."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    longest = max(w, h)
    if longest <= max_edge or max_edge <= 0:
        return rgb
    scale = max_edge / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)


class TempScreenshotBuffer:
    """Manages an auto-pruning ephemeral directory of downscaled JPEG screenshots."""

    def __init__(
        self,
        temp_shots_root: Path,
        session_id: str | None = None,
        max_temp_shots: int = 6,
    ) -> None:
        self.temp_shots_root = temp_shots_root
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self.max_temp_shots = max(1, max_temp_shots)
        self.session_dir = self.temp_shots_root / self.session_id
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self._saved_files: list[Path] = []
        self._counter = 0

    @staticmethod
    def sweep_stale_dirs(
        temp_shots_root: Path,
        active_session_id: str | None = None,
    ) -> int:
        """Delete leftover temp session directories from crashed or previous runs."""
        if not temp_shots_root.exists():
            return 0
        removed = 0
        for entry in temp_shots_root.iterdir():
            if not entry.is_dir():
                continue
            if active_session_id is not None and entry.name == active_session_id:
                continue
            shutil.rmtree(entry, ignore_errors=True)
            removed += 1
        return removed

    def save_frame(
        self,
        img: Image.Image,
        max_edge: int = 840,
        quality: int = 75,
        prefix: str = "shot",
    ) -> tuple[ScreenshotRef, bytes, CaptureHealth]:
        """Downscale, check health, encode JPEG, store ephemerally, and enforce rolling cap."""
        self.session_dir.mkdir(parents=True, exist_ok=True)
        downscaled = downscale_image(img, max_edge=max_edge)
        health = check_frame_health(downscaled)
        dhash = compute_dhash(downscaled)

        buf = io.BytesIO()
        downscaled.save(buf, format="JPEG", quality=quality, optimize=True)
        jpeg_bytes = buf.getvalue()
        sha256 = hashlib.sha256(jpeg_bytes).hexdigest()

        self._counter += 1
        shot_id = f"{prefix}_{self._counter:04d}_{sha256[:8]}"
        file_path = self.session_dir / f"{shot_id}.jpg"
        file_path.write_bytes(jpeg_bytes)
        self._saved_files.append(file_path)

        while len(self._saved_files) > self.max_temp_shots:
            oldest = self._saved_files.pop(0)
            if oldest.exists():
                oldest.unlink(missing_ok=True)

        ref = ScreenshotRef(
            shot_id=shot_id,
            sha256=sha256,
            path=str(file_path),
            width=downscaled.width,
            height=downscaled.height,
            dhash=dhash,
            captured_at=datetime.now(timezone.utc).isoformat(),
        )
        return ref, jpeg_bytes, health

    def cleanup(self) -> None:
        """Delete the entire session temp directory and clear tracked files."""
        self._saved_files.clear()
        if self.session_dir.exists():
            shutil.rmtree(self.session_dir, ignore_errors=True)
