"""Playwright Managed Chromium controller with DOM snapshot extraction."""

import io
import json
from pathlib import Path
from typing import Any

from PIL import Image


class BrowserNotReadyError(RuntimeError):
    """Raised when Playwright Chromium cannot be launched."""


class ManagedBrowser:
    """Isolated Playwright Chromium session stored under the Kantan data directory."""

    def __init__(self, data_dir: Path, headless: bool = False) -> None:
        self.profile_dir = data_dir / "managed_browser_profile"
        self.headless = headless
        self._playwright: Any = None
        self._context: Any = None
        self._page: Any = None

    @property
    def is_started(self) -> bool:
        """Return True if a managed Chromium context and page are active."""
        return self._context is not None and self._page is not None

    def ensure_started(self, headless: bool | None = None) -> Any:
        """Lazily launch the isolated Chromium persistent context and return the active page."""
        if self._page is not None:
            return self._page
        if headless is not None:
            self.headless = headless

        self.profile_dir.mkdir(parents=True, exist_ok=True)
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise BrowserNotReadyError(
                "Playwright is not installed. Run: pip install playwright"
            ) from exc

        try:
            self._playwright = sync_playwright().start()
            self._context = self._playwright.chromium.launch_persistent_context(
                user_data_dir=str(self.profile_dir),
                headless=self.headless,
                viewport={"width": 1280, "height": 800},
            )
            self._page = (
                self._context.pages[0] if self._context.pages else self._context.new_page()
            )
            return self._page
        except Exception as exc:
            self.close()
            raise BrowserNotReadyError(
                "Failed to launch Playwright Chromium. Install the browser binary with:\n"
                "  playwright install chromium\n"
                f"Underlying error: {exc}"
            ) from exc

    def navigate(self, url: str) -> str:
        """Navigate the managed browser page to an HTTP(S) URL."""
        page = self.ensure_started()
        page.goto(url, wait_until="domcontentloaded", timeout=30000)
        return f"Navigated to {page.url} (title: {page.title()})"

    def click(self, selector: str) -> str:
        """Click an element matching a Playwright selector."""
        page = self.ensure_started()
        page.locator(selector).first.click(timeout=10000)
        return f"Clicked {selector!r} on {page.url}"

    def type_text(self, selector: str, text: str, press_enter: bool = False) -> str:
        """Fill text into an input matching a Playwright selector."""
        page = self.ensure_started()
        locator = page.locator(selector).first
        locator.fill(text, timeout=10000)
        if press_enter:
            locator.press("Enter")
        return f"Typed {len(text)} chars into {selector!r}"

    def extract_dom_snapshot(self, max_elements: int = 60) -> str:
        """Extract a compact structured summary of the current page URL, title, and controls."""
        if not self.is_started:
            return "Managed browser is not currently open."
        page = self._page
        script = """
        (maxItems) => {
            const items = [];
            const sel = 'a, button, input, textarea, select, '
                + '[role="button"], [role="link"], [role="textbox"]';
            const nodes = document.querySelectorAll(sel);
            for (let i = 0; i < nodes.length && items.length < maxItems; i++) {
                const el = nodes[i];
                const rect = el.getBoundingClientRect();
                if (rect.width <= 0 || rect.height <= 0) continue;
                const tag = el.tagName.toLowerCase();
                const id = el.id ? '#' + el.id : '';
                const name = el.getAttribute('name') || '';
                const role = el.getAttribute('role') || '';
                const aria = el.getAttribute('aria-label') || '';
                const placeholder = el.getAttribute('placeholder') || '';
                const href = el.getAttribute('href') || '';
                const rawText = (el.innerText || el.value || '').trim();
                const text = rawText.replace(/\\s+/g, ' ').slice(0, 80);
                let selector = tag;
                if (id) selector = id;
                else if (name) selector = `${tag}[name="${name}"]`;
                else if (aria) selector = `${tag}[aria-label="${aria}"]`;
                items.push({
                    selector,
                    tag,
                    role,
                    text,
                    placeholder,
                    href: href.slice(0, 100),
                });
            }
            return {
                url: window.location.href,
                title: document.title,
                elements: items,
            };
        }
        """
        data = page.evaluate(script, max_elements)
        return json.dumps(data, ensure_ascii=False, indent=2)

    def capture_screenshot(self) -> Image.Image:
        """Capture the current browser viewport as an RGB Pillow Image."""
        page = self.ensure_started()
        png_bytes = page.screenshot(type="png")
        return Image.open(io.BytesIO(png_bytes)).convert("RGB")

    def recycle(self) -> None:
        """Close and reset the browser process during a shift change."""
        self.close()

    def close(self) -> None:
        """Close the Playwright context and stop the Playwright runtime."""
        if self._context is not None:
            try:
                self._context.close()
            except Exception:
                pass
            self._context = None
            self._page = None
        if self._playwright is not None:
            try:
                self._playwright.stop()
            except Exception:
                pass
            self._playwright = None
