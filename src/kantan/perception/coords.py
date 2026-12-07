"""Single source of truth for ScreenSpace <-> ModelSpace coordinate mapping."""

from dataclasses import dataclass

from kantan.os_adapter.base import MonitorInfo


@dataclass(frozen=True)
class CoordinateTransform:
    """Bidirectional coordinate contract between downscaled model frames and physical screen."""

    screen_origin_x: int
    screen_origin_y: int
    screen_width: int
    screen_height: int
    model_width: int
    model_height: int
    scale_factor: float = 1.0

    def __post_init__(self) -> None:
        if self.screen_width <= 0 or self.screen_height <= 0:
            raise ValueError("screen_width and screen_height must be positive.")
        if self.model_width <= 0 or self.model_height <= 0:
            raise ValueError("model_width and model_height must be positive.")

    @classmethod
    def from_monitor_and_image(
        cls,
        monitor: MonitorInfo,
        model_width: int,
        model_height: int,
    ) -> "CoordinateTransform":
        """Construct a transform from a physical MonitorInfo and downscaled image dimensions."""
        return cls(
            screen_origin_x=monitor.left,
            screen_origin_y=monitor.top,
            screen_width=monitor.width,
            screen_height=monitor.height,
            model_width=model_width,
            model_height=model_height,
            scale_factor=monitor.scale_factor,
        )

    def model_to_screen(
        self,
        mx: float,
        my: float,
        normalized_1000: bool = False,
    ) -> tuple[int, int]:
        """Map model coordinates (pixels or [0, 1000] normalized) to physical screen pixels."""
        if normalized_1000:
            nx = max(0.0, min(1000.0, float(mx)))
            ny = max(0.0, min(1000.0, float(my)))
            sx = self.screen_origin_x + int(round((nx / 1000.0) * (self.screen_width - 1)))
            sy = self.screen_origin_y + int(round((ny / 1000.0) * (self.screen_height - 1)))
            return sx, sy

        mx_clamped = max(0.0, min(float(self.model_width - 1), float(mx)))
        my_clamped = max(0.0, min(float(self.model_height - 1), float(my)))

        sx = self.screen_origin_x + int(
            round((mx_clamped + 0.5) * (self.screen_width / self.model_width) - 0.5)
        )
        sy = self.screen_origin_y + int(
            round((my_clamped + 0.5) * (self.screen_height / self.model_height) - 0.5)
        )

        sx = max(self.screen_origin_x, min(self.screen_origin_x + self.screen_width - 1, sx))
        sy = max(self.screen_origin_y, min(self.screen_origin_y + self.screen_height - 1, sy))
        return sx, sy

    def screen_to_model(self, sx: int, sy: int) -> tuple[float, float]:
        """Map physical screen pixels to floating-point model image coordinates."""
        rel_x = max(0, min(self.screen_width - 1, sx - self.screen_origin_x))
        rel_y = max(0, min(self.screen_height - 1, sy - self.screen_origin_y))
        mx = (rel_x + 0.5) * (self.model_width / self.screen_width) - 0.5
        my = (rel_y + 0.5) * (self.model_height / self.screen_height) - 0.5
        mx = max(0.0, min(float(self.model_width - 1), mx))
        my = max(0.0, min(float(self.model_height - 1), my))
        return mx, my

    def screen_to_model_int(self, sx: int, sy: int) -> tuple[int, int]:
        """Map physical screen pixels to integer model image coordinates."""
        mx, my = self.screen_to_model(sx, sy)
        ix = max(0, min(self.model_width - 1, int(round(mx))))
        iy = max(0, min(self.model_height - 1, int(round(my))))
        return ix, iy
