"""Gemini settings resolved against this tool's folder, not the caller's working directory."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from gemini.config import Settings

TOOL_DIR = Path(__file__).resolve().parent


def load_settings() -> Settings:
    """Read `.env` from the tool folder (missing file is fine)."""
    return Settings(_env_file=TOOL_DIR / ".env")


def resolve_profile_dir(settings: Settings) -> Path:
    """The persistent Chromium profile holding the Gemini login; relative paths are tool-relative."""
    path = settings.resolve_profile_dir()
    return path if path.is_absolute() else TOOL_DIR / path


# Several Google accounts, one Chromium profile each: .gemini-profiles/profile-1, profile-2, …
# (`python login.py` makes the next one). generate.py rotates through them on quota exhaustion.
PROFILES_DIR = TOOL_DIR / ".gemini-profiles"
_QUOTA_FILE = PROFILES_DIR / "quota.json"
_PROFILE_NAME = re.compile(r"^profile-(\d+)$")
# Gemini's image quota resets within a day, at a time we cannot read reliably. A profile that ran
# out less than QUOTA_COOLDOWN ago is skipped; after that it is probed again (cheap: an exhausted
# account fails on its first image within a minute).
QUOTA_COOLDOWN = timedelta(hours=2)


def _has_login(path: Path) -> bool:
    return path.is_dir() and any(path.iterdir())


def list_profiles(settings: Settings) -> list[Path]:
    """Logged-in profiles in rotation order: profile-1, profile-2, … then the legacy .gemini-profile.

    GEMINI_BROWSER_PROFILE_DIR in .env pins a single profile (no rotation).
    """
    if settings.gemini_browser_profile_dir:
        return [resolve_profile_dir(settings)]
    numbered = []
    if PROFILES_DIR.is_dir():
        for child in PROFILES_DIR.iterdir():
            match = _PROFILE_NAME.match(child.name)
            if match and _has_login(child):
                numbered.append((int(match.group(1)), child))
    profiles = [path for _, path in sorted(numbered)]
    legacy = TOOL_DIR / ".gemini-profile"
    if _has_login(legacy):
        profiles.append(legacy)
    return profiles


def profile_dir_for(number: int) -> Path:
    return PROFILES_DIR / f"profile-{number}"


def next_profile_number() -> int:
    used = {
        int(m.group(1))
        for child in (PROFILES_DIR.iterdir() if PROFILES_DIR.is_dir() else [])
        if (m := _PROFILE_NAME.match(child.name)) and _has_login(child)
    }
    number = 1
    while number in used:
        number += 1
    return number


def _load_quota() -> dict[str, str]:
    try:
        return json.loads(_QUOTA_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def quota_exhausted_at(profile: Path) -> datetime | None:
    """When this profile last ran out of quota, if within QUOTA_COOLDOWN."""
    stamp = _load_quota().get(profile.name)
    if not stamp:
        return None
    when = datetime.fromisoformat(stamp)
    return when if datetime.now(timezone.utc) - when < QUOTA_COOLDOWN else None


def mark_quota_exhausted(profile: Path) -> None:
    quota = _load_quota()
    quota[profile.name] = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    _QUOTA_FILE.write_text(json.dumps(quota, indent=2) + "\n", encoding="utf-8")


def clear_quota(profile: Path) -> None:
    quota = _load_quota()
    if quota.pop(profile.name, None) is not None:
        _QUOTA_FILE.write_text(json.dumps(quota, indent=2) + "\n", encoding="utf-8")
