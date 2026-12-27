"""Playwright-based Gemini web automation backend."""

from __future__ import annotations

import base64
import logging
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Iterator

from playwright.sync_api import (
    BrowserContext,
    Page,
    sync_playwright,
)
from playwright.sync_api import (
    TimeoutError as PlaywrightTimeoutError,
)

import gemini.selectors as sel
from gemini.config import GeminiWebConfig
from gemini.errors import (
    GeminiLoginRequired,
    GeminiRateLimited,
    GeminiSelectorError,
    GenerationTimeout,
)
from gemini.models import IMAGE_EXTS, GenerationResult, Scene

if TYPE_CHECKING:
    from playwright.sync_api import Playwright

logger = logging.getLogger(__name__)

_CHROMIUM_ARGS = [
    "--disable-blink-features=AutomationControlled",
    "--no-first-run",
    "--no-default-browser-check",
]

__all__ = ["GeminiWebGenerator", "IMAGE_EXTS", "validate_image_file"]


def validate_image_file(path: Path) -> tuple[bool, str]:
    """Pillow pre-check: file exists, opens, verifies, has non-trivial size and dimensions."""
    try:
        from PIL import Image  # lazy import

        if not path.exists():
            return False, f"File does not exist: {path}"
        if path.stat().st_size <= 1024:
            return False, f"File too small (<= 1KB): {path}"
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            width, height = img.size
        if width < 64 or height < 64:
            return False, f"Image dimensions too small ({width}x{height}), need >= 64x64"
        return True, ""
    except Exception as exc:
        return False, f"Validation failed: {exc}"


def build_prompt(scene: Scene, cfg: GeminiWebConfig) -> str:
    """Build the Gemini prompt from a scene and config template."""
    subject = (scene.image_prompt or scene.text or "").strip()
    return cfg.prompt_template.format(subject=subject, style=cfg.style_suffix)


@dataclass
class _Lane:
    """One in-flight generation tab tracked by the concurrent scheduler."""

    scene: Scene
    out_path: Path
    page: Page
    attempt: int
    deadline: float
    submit_deadline: float
    next_resubmit: float


class GeminiWebGenerator:
    """Satisfies the ImageGenerator protocol using Playwright against Gemini web."""

    def __init__(
        self,
        cfg: GeminiWebConfig,
        profile_dir: Path,
        gemini_url: str,
        headless: bool | None = None,
    ) -> None:
        self.cfg = cfg
        self.profile_dir = profile_dir
        self.gemini_url = gemini_url
        self.headless = cfg.headless if headless is None else headless

        self._playwright: Playwright | None = None
        self.context: BrowserContext | None = None

    def __enter__(self) -> "GeminiWebGenerator":
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        self._playwright = sync_playwright().start()
        self.context = self._playwright.chromium.launch_persistent_context(
            user_data_dir=str(self.profile_dir),
            headless=self.headless,
            args=_CHROMIUM_ARGS,
        )
        logger.info(
            "Browser context opened (headless=%s, profile=%s)", self.headless, self.profile_dir
        )
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self.context is not None:
            try:
                self.context.close()
            except Exception:
                logger.debug("Error closing browser context", exc_info=True)
        if self._playwright is not None:
            try:
                self._playwright.stop()
            except Exception:
                logger.debug("Error stopping playwright", exc_info=True)
        logger.info("Browser context closed")

    def ensure_logged_in(self) -> None:
        """Navigate to Gemini and verify we are authenticated."""
        if self.context is None:
            raise RuntimeError("GeminiWebGenerator must be used as a context manager")
        pages = self.context.pages
        page: Page = pages[0] if pages else self.context.new_page()

        logger.info("Checking login state at %s", self.gemini_url)
        page.goto(self.gemini_url, wait_until="domcontentloaded")

        try:
            # 30 s: some accounts' Gemini pages take >10 s to render the input after domcontentloaded.
            sel.find_first(page, "prompt_input", timeout_ms=30000)
            logger.info("Login verified — prompt input found")
            return
        except GeminiSelectorError:
            pass

        try:
            sel.find_first(page, "sign_in_marker", timeout_ms=4000)
            raise GeminiLoginRequired("Not logged in. Run: python gemini_login.py")
        except GeminiSelectorError:
            raise GeminiSelectorError(
                "Could not locate prompt_input or sign_in_marker on Gemini. "
                "The UI may have changed — update gemini/selectors.py."
            )

    def open_compose_tab(self) -> Page:
        """Open a fresh browser tab pointing at Gemini and wait for the input to appear."""
        if self.context is None:
            raise RuntimeError("GeminiWebGenerator must be used as a context manager")
        page = self.context.new_page()
        page.goto(self.gemini_url, wait_until="domcontentloaded")
        sel.find_first(page, "prompt_input", timeout_ms=20000)
        if self.cfg.temporary_chat:
            self.enable_temporary_chat(page)
        logger.debug("Compose tab ready")
        return page

    def enable_temporary_chat(self, page: Page) -> None:
        """Start a Gemini 'Temporary chat' so this generation isn't saved to history."""
        try:
            btn = sel.find_first(page, "temporary_chat_button", timeout_ms=6000)
        except GeminiSelectorError as err:
            logger.warning(
                "Temporary-chat button not found (%s); continuing in a normal chat. "
                "Update 'temporary_chat_button' in gemini/selectors.py if you want clean history.",
                err,
            )
            return
        try:
            btn.click()
            time.sleep(1.0)
            sel.find_first(page, "prompt_input", timeout_ms=10000)
            logger.info("Started a temporary Gemini chat (history stays clean)")
        except Exception as err:
            logger.warning("Could not start temporary chat (%s); continuing", err)

    def paste_prompt(self, page: Page, text: str) -> None:
        """Type the prompt text into the Gemini input field."""
        prompt_el = sel.find_first(page, "prompt_input", timeout_ms=10000)
        prompt_el.click()
        prompt_el.fill(text)
        if not prompt_el.inner_text().strip():
            logger.debug("fill() was a no-op on contenteditable; falling back to keyboard.type()")
            prompt_el.click()
            page.keyboard.type(text, delay=10)
        logger.debug("Prompt pasted (%d chars)", len(text))

    def attach_references(self, page: Page, paths: list[Path]) -> None:
        """Upload reference images via the file-chooser route with direct file_input fallback."""
        if not paths:
            return

        str_paths = [str(p) for p in paths]

        try:
            attach_btn = sel.find_first(page, "attach_button", timeout_ms=8000)
            attach_btn.click()
            menu_item = sel.find_first(page, "upload_file_menu_item", timeout_ms=6000)
            with page.expect_file_chooser(timeout=10000) as fc_info:
                menu_item.click()
            fc_info.value.set_files(str_paths)
            logger.debug("Attached %d file(s) via upload menu", len(paths))
        except Exception as primary_err:
            logger.warning("Upload-menu route failed (%s); trying file_input directly", primary_err)
            file_inputs = sel.SELECTORS["file_input"]
            last_err: Exception | None = None
            for css in file_inputs:
                try:
                    page.locator(css).first.set_input_files(str_paths)
                    logger.debug("Attached %d file(s) via file_input", len(paths))
                    break
                except Exception as e:
                    last_err = e
            else:
                raise GeminiSelectorError(
                    "Could not attach reference images via attach button or file input. "
                    "Update gemini/selectors.py."
                ) from last_err

        try:
            sel.find_first(
                page,
                "uploaded_thumbnail",
                timeout_ms=int(self.cfg.send_enable_timeout_sec * 1000),
            )
            logger.debug("Upload thumbnail(s) visible")
        except GeminiSelectorError:
            logger.debug("Upload thumbnails not detected; relying on settle delay")

        logger.debug("Waiting %.1fs for uploads to settle", self.cfg.upload_settle_sec)
        time.sleep(self.cfg.upload_settle_sec)

    def enable_image_generation(self, page: Page) -> None:
        """Turn on Gemini's 'Create image' tool so the model returns an image."""
        last_err: Exception | None = None
        for attempt in range(1, 3):
            try:
                attach_btn = sel.find_first(page, "attach_button", timeout_ms=8000)
                attach_btn.click()
                time.sleep(0.8)
                toggle = sel.find_first(page, "image_gen_toggle", timeout_ms=6000)
                # Gemini greys out "Create image" once the daily image quota is used up.
                if (toggle.get_attribute("aria-disabled") or "").lower() == "true":
                    page.keyboard.press("Escape")
                    last_err = GeminiRateLimited("'Create image' is disabled — Gemini image quota used up")
                    break
                if (toggle.get_attribute("aria-checked") or "").lower() == "true":
                    logger.debug("Image-generation tool already enabled")
                    page.keyboard.press("Escape")
                else:
                    toggle.click()
                    logger.info("Enabled Gemini image-generation tool")
                time.sleep(1.0)
                return
            except Exception as err:
                last_err = err
                logger.debug("Enable-image-tool attempt %d failed (%s)", attempt, err)
                try:
                    page.keyboard.press("Escape")
                except Exception:
                    pass
                time.sleep(0.8)
        if isinstance(last_err, GeminiRateLimited):
            raise last_err
        logger.warning("Could not enable image-generation tool (%s); continuing", last_err)

    def prepare_tab(self, scene: Scene, refs: list[Path]) -> Page:
        """Open a fresh tab, type the prompt, and attach reference images."""
        page = self.open_compose_tab()
        if self.cfg.enable_image_tool:
            self.enable_image_generation(page)
        prompt_text = build_prompt(scene, self.cfg)
        self.paste_prompt(page, prompt_text)
        self.attach_references(page, refs)
        return page

    def detect_rate_limit(self, page: Page) -> bool:
        """Return True if the page body contains any rate-limit/quota phrase."""
        try:
            body_text = page.inner_text("body").lower()
        except Exception:
            return False
        return any(phrase in body_text for phrase in sel.RATE_LIMIT_PHRASES)

    def _wait_send_enabled(self, send_btn, timeout_sec: float) -> bool:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            try:
                if send_btn.is_enabled():
                    return True
            except Exception:
                pass
            time.sleep(0.5)
        return False

    def _submit_once(self, page: Page, enable_budget_sec: float) -> None:
        try:
            send_btn = sel.find_first(page, "send_button", timeout_ms=5000)
        except GeminiSelectorError:
            send_btn = None

        if send_btn is not None:
            enabled = (
                send_btn.is_enabled()
                if enable_budget_sec <= 0
                else self._wait_send_enabled(send_btn, enable_budget_sec)
            )
            if enabled:
                try:
                    send_btn.click(timeout=10000)
                    logger.debug("Send button clicked")
                    return
                except PlaywrightTimeoutError:
                    logger.debug("Send click timed out; falling back to Enter")

        try:
            prompt_el = sel.find_first(page, "prompt_input", timeout_ms=5000)
            prompt_el.focus()
            page.keyboard.press("Enter")
            logger.debug("Pressed Enter to submit")
        except GeminiSelectorError:
            logger.debug("Could not submit: no Send button or prompt input found")

    def _image_ready(self, page: Page) -> bool:
        try:
            img_el = sel.find_first(page, "generated_image", timeout_ms=1000)
        except GeminiSelectorError:
            return False
        src = img_el.get_attribute("src") or ""
        box = img_el.bounding_box()
        return bool(src or (box and box.get("width", 0) > 0))

    def submit_and_wait(self, page: Page, timeout_sec: int) -> None:
        """Submit, then poll for a generated image, re-submitting periodically."""
        start = time.monotonic()
        deadline = start + timeout_sec
        submit_deadline = start + min(self.cfg.submit_window_sec, float(timeout_sec))
        poll_interval = self.cfg.image_poll_interval_sec
        logger.info("Submitting and waiting up to %ds for generated image …", timeout_sec)

        enable_budget = min(self.cfg.send_enable_timeout_sec, float(timeout_sec))
        self._submit_once(page, enable_budget)
        next_resubmit = time.monotonic() + self.cfg.resubmit_interval_sec

        while time.monotonic() < deadline:
            time.sleep(poll_interval)

            if self.detect_rate_limit(page):
                raise GeminiRateLimited("Gemini rate limit detected in page body")

            if self._image_ready(page):
                logger.info("Generated image appeared after %.0fs", time.monotonic() - start)
                return

            now = time.monotonic()
            if now < submit_deadline and now >= next_resubmit:
                logger.info("No image yet at %.0fs; re-submitting", now - start)
                self._submit_once(page, 0)
                next_resubmit = now + self.cfg.resubmit_interval_sec

        raise GenerationTimeout(f"No generated image appeared within {timeout_sec}s")

    def _log_image_action_candidates(self, img_el) -> None:
        try:
            labels = img_el.evaluate(
                """img => {
                    let node = img;
                    for (let i = 0; i < 6 && node.parentElement; i++) node = node.parentElement;
                    const els = node.querySelectorAll(
                        'button, a, [role="menuitem"], [role="button"]');
                    const out = [];
                    for (const b of els) {
                        const label = (b.getAttribute('aria-label')
                            || b.getAttribute('title') || b.textContent || '').trim();
                        const tag = b.tagName.toLowerCase();
                        out.push(tag + (label ? (':' + label.slice(0, 40)) : ''));
                    }
                    return out;
                }"""
            )
            logger.warning(
                "Download control not found — clickable elements near the image (tag:label): %s",
                labels,
            )
        except Exception as err:
            logger.debug("Could not dump image action candidates (%s)", err)

    def _download_via_button(self, page: Page, out_path: Path) -> bool:
        download_timeout_ms = int(self.cfg.download_timeout_sec * 1000)

        try:
            img_el = sel.find_first(page, "generated_image", timeout_ms=5000)
        except GeminiSelectorError:
            logger.debug("No generated image element to download")
            return False

        try:
            img_el.hover()
            time.sleep(0.6)
        except Exception:
            pass

        def click_and_capture(locator, what: str) -> bool:
            try:
                with page.expect_download(timeout=download_timeout_ms) as dl_info:
                    locator.click()
                dl_info.value.save_as(str(out_path))
                logger.debug("Download captured via %s", what)
                return True
            except PlaywrightTimeoutError:
                logger.debug(
                    "Clicking %s did not trigger a download within %.0fs",
                    what,
                    self.cfg.download_timeout_sec,
                )
                return False

        try:
            btn = sel.find_first(page, "image_download_button", timeout_ms=3000)
            if click_and_capture(btn, "direct download control"):
                return True
        except GeminiSelectorError:
            logger.debug("No direct download control visible")

        try:
            more = sel.find_first(page, "image_more_options_button", timeout_ms=3000)
            more.click()
            time.sleep(0.6)
            item = sel.find_first(page, "image_download_button", timeout_ms=4000)
            if click_and_capture(item, "more-options menu item"):
                return True
            page.keyboard.press("Escape")
        except GeminiSelectorError:
            logger.debug("No more-options menu / download item found")

        self._log_image_action_candidates(img_el)
        return False

    def download_latest_image(self, page: Page, out_path: Path) -> None:
        """Save the generated image to out_path via download button, canvas, or screenshot."""
        out_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            if self._download_via_button(page, out_path):
                logger.info("Image saved via download button → %s", out_path)
                return
        except Exception as err:
            logger.debug("Download-button route failed (%s); falling back to capture", err)

        img_el = sel.find_first(page, "generated_image", timeout_ms=5000)

        try:
            data_url = img_el.evaluate(
                """img => {
                    const c = document.createElement('canvas');
                    c.width = img.naturalWidth;
                    c.height = img.naturalHeight;
                    c.getContext('2d').drawImage(img, 0, 0);
                    return c.toDataURL('image/png');
                }"""
            )
            if data_url and data_url.startswith("data:image"):
                b64 = data_url.split(",", 1)[1]
                out_path.write_bytes(base64.b64decode(b64))
                logger.info("Image saved via canvas extraction → %s", out_path)
                return
            raise ValueError("canvas returned no image data")
        except Exception as err:
            logger.debug("Canvas extraction failed (%s); falling back to screenshot", err)

        img_el.screenshot(path=str(out_path))
        logger.info("Image saved via element screenshot → %s", out_path)

    def generate(self, scene: Scene, refs: list[Path], out_path: Path) -> GenerationResult:
        """AUTO-mode path: prepare → submit → wait → download → validate. Retries once."""
        last_note = ""

        for attempt in range(1, 3):
            page: Page | None = None
            try:
                page = self.prepare_tab(scene, refs)
                self.submit_and_wait(page, self.cfg.gen_timeout_sec)
                self.download_latest_image(page, out_path)
                ok, note = validate_image_file(out_path)
                if ok:
                    return GenerationResult(
                        index=scene.index,
                        ok=True,
                        out_path=str(out_path),
                        note=note,
                    )
                last_note = f"Validation failed: {note}"
                logger.warning("Scene %d attempt %d: %s", scene.index, attempt, last_note)

            except (GeminiRateLimited, GeminiLoginRequired):
                raise

            except Exception as exc:
                last_note = f"{type(exc).__name__}: {exc}"
                logger.warning("Scene %d attempt %d failed: %s", scene.index, attempt, last_note)

            finally:
                if page is not None:
                    try:
                        page.close()
                    except Exception:
                        logger.debug("Error closing page for scene %d", scene.index, exc_info=True)

            if attempt < 2:
                logger.info("Retrying scene %d …", scene.index)

        return GenerationResult(index=scene.index, ok=False, note=last_note)

    def _open_lane(self, scene: Scene, out_path: Path, refs: list[Path], attempt: int) -> _Lane:
        page = self.prepare_tab(scene, refs)
        timeout = float(self.cfg.gen_timeout_sec)
        enable_budget = min(self.cfg.send_enable_timeout_sec, timeout)
        self._submit_once(page, enable_budget)
        start = time.monotonic()
        return _Lane(
            scene=scene,
            out_path=out_path,
            page=page,
            attempt=attempt,
            deadline=start + timeout,
            submit_deadline=start + min(self.cfg.submit_window_sec, timeout),
            next_resubmit=start + self.cfg.resubmit_interval_sec,
        )

    def generate_concurrent(
        self,
        jobs: list[tuple[Scene, Path]],
        refs: list[Path],
        concurrency: int,
    ) -> Iterator[GenerationResult]:
        """Pipelined AUTO-mode generation across up to ``concurrency`` tabs at once."""
        queue: deque[tuple[Scene, Path, int]] = deque((s, p, 1) for s, p in jobs)
        lanes: list[_Lane] = []
        poll = self.cfg.image_poll_interval_sec

        def _close(page: Page) -> None:
            try:
                page.close()
            except Exception:
                logger.debug("Error closing lane page", exc_info=True)

        def _finish_or_retry(lane: _Lane, note: str) -> GenerationResult | None:
            if lane.attempt < 2:
                logger.info("Retrying scene %d …", lane.scene.index)
                queue.append((lane.scene, lane.out_path, lane.attempt + 1))
                return None
            return GenerationResult(index=lane.scene.index, ok=False, note=note)

        try:
            while queue or lanes:
                while queue and len(lanes) < concurrency:
                    scene, out_path, attempt = queue.popleft()
                    logger.info("Opening lane for scene %d (attempt %d)", scene.index, attempt)
                    lanes.append(self._open_lane(scene, out_path, refs, attempt))

                if not lanes:
                    break

                time.sleep(poll)
                now = time.monotonic()

                for lane in list(lanes):
                    page = lane.page

                    if self.detect_rate_limit(page):
                        raise GeminiRateLimited("Gemini rate limit detected in page body")

                    if self._image_ready(page):
                        try:
                            self.download_latest_image(page, lane.out_path)
                            ok, note = validate_image_file(lane.out_path)
                        except (GeminiRateLimited, GeminiLoginRequired):
                            raise
                        except Exception as exc:
                            ok, note = False, f"{type(exc).__name__}: {exc}"
                        lanes.remove(lane)
                        _close(page)
                        if ok:
                            logger.info("Scene %d: generated", lane.scene.index)
                            yield GenerationResult(
                                index=lane.scene.index,
                                ok=True,
                                out_path=str(lane.out_path),
                                note=note,
                            )
                        else:
                            result = _finish_or_retry(lane, f"Validation failed: {note}")
                            if result is not None:
                                yield result
                        continue

                    if now >= lane.deadline:
                        lanes.remove(lane)
                        _close(page)
                        result = _finish_or_retry(
                            lane,
                            f"No generated image appeared within {self.cfg.gen_timeout_sec}s",
                        )
                        if result is not None:
                            yield result
                        continue

                    if now < lane.submit_deadline and now >= lane.next_resubmit:
                        logger.info("Scene %d: no image yet; re-submitting", lane.scene.index)
                        self._submit_once(page, 0)
                        lane.next_resubmit = now + self.cfg.resubmit_interval_sec
        finally:
            for lane in lanes:
                _close(lane.page)
