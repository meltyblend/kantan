"""Perception modules: coordinate transforms, temp screenshot buffer, and Playwright DOM."""

from kantan.perception.browser_dom import ManagedBrowser
from kantan.perception.capture import (
    CaptureHealth,
    TempScreenshotBuffer,
    check_frame_health,
    compute_dhash,
    dhash_distance,
    downscale_image,
)
from kantan.perception.coords import CoordinateTransform

__all__ = [
    "CaptureHealth",
    "CoordinateTransform",
    "ManagedBrowser",
    "TempScreenshotBuffer",
    "check_frame_health",
    "compute_dhash",
    "dhash_distance",
    "downscale_image",
]
