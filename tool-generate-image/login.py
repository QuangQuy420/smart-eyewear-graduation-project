"""Log in to Gemini in a real browser window and save the session as one profile.

Each run makes the next profile (.gemini-profiles/profile-1, profile-2, …), one Google account
each; generate.py rotates through them when one runs out of image quota.

Usage:
    python login.py                # new profile with the next free number
    python login.py --profile 3    # log in again to profile-3 (e.g. after "login lost")
"""

from __future__ import annotations

import argparse
import logging
import sys

from tool_settings import (
    clear_quota,
    load_settings,
    next_profile_number,
    profile_dir_for,
    resolve_profile_dir,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

_CHROMIUM_ARGS = [
    "--disable-blink-features=AutomationControlled",
    "--no-first-run",
    "--no-default-browser-check",
]


def main() -> None:
    # Lazy import: this module stays importable without playwright installed.
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description="Log in to Gemini and save one browser profile.")
    parser.add_argument("--profile", type=int, help="profile number to (re)use; default: the next free one")
    args = parser.parse_args()

    settings = load_settings()
    if settings.gemini_browser_profile_dir:  # pinned in .env: no numbered profiles
        profile_dir = resolve_profile_dir(settings)
    else:
        profile_dir = profile_dir_for(args.profile or next_profile_number())
    url = settings.gemini_url

    profile_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Using browser profile: %s", profile_dir)

    with sync_playwright() as pw:
        context = pw.chromium.launch_persistent_context(
            user_data_dir=str(profile_dir),
            headless=False,
            args=_CHROMIUM_ARGS,
        )
        page = context.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=60_000)  # Gemini may never fire "load"

        print()
        print("=" * 60)
        print("Log in to your Google account in the browser window that just opened.")
        if sys.stdin.isatty():
            print("When you see the Gemini chat box, come back here and press Enter")
            print("to save the session and close the browser.")
        else:  # no keyboard (e.g. run with `!` from Claude Code): wait for the window to close
            print("When you see the Gemini chat box, CLOSE THE BROWSER WINDOW")
            print("to save the session.")
        print("=" * 60, flush=True)
        if sys.stdin.isatty():
            input()
        else:
            page.wait_for_event("close", timeout=0)

        context.close()

    clear_quota(profile_dir)
    print(f"Session saved in {profile_dir.name}. Run login.py again to add another account, or:")
    print("python generate.py faces/<shape>.csv --out output/synthetic --headless")


if __name__ == "__main__":
    main()
