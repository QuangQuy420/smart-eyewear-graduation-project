"""Configuration for Gemini web automation."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class GeminiWebConfig(BaseModel):
    prompt_template: str = "{subject}{style}"
    style_suffix: str = ""
    default_reference_dir: Optional[str] = None
    concurrency: int = Field(default=1, ge=1, le=5)
    mode: Literal["assist", "auto"] = "auto"
    inter_request_delay_sec: float = 8.0
    gen_timeout_sec: int = 300
    image_poll_interval_sec: float = 5.0
    upload_settle_sec: float = 8.0
    send_enable_timeout_sec: float = 45.0
    submit_window_sec: float = 150.0
    resubmit_interval_sec: float = 15.0
    download_timeout_sec: float = 30.0
    browser_profile_dir: str = ".gemini-profile"
    headless: bool = False
    enable_image_tool: bool = True
    temporary_chat: bool = True


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_browser_profile_dir: Optional[str] = None
    gemini_url: str = "https://gemini.google.com/app"

    # Timing overrides (env wins over GeminiWebConfig defaults)
    gemini_upload_settle_sec: Optional[float] = None
    gemini_send_enable_timeout_sec: Optional[float] = None
    gemini_gen_timeout_sec: Optional[int] = None
    gemini_inter_request_delay_sec: Optional[float] = None
    gemini_concurrency: Optional[int] = None

    def resolve_profile_dir(self):
        from pathlib import Path

        return Path(self.gemini_browser_profile_dir or ".gemini-profile").expanduser()

    def resolve_gemini_web(self) -> GeminiWebConfig:
        cfg = GeminiWebConfig()
        overrides = {}
        if self.gemini_upload_settle_sec is not None:
            overrides["upload_settle_sec"] = self.gemini_upload_settle_sec
        if self.gemini_send_enable_timeout_sec is not None:
            overrides["send_enable_timeout_sec"] = self.gemini_send_enable_timeout_sec
        if self.gemini_gen_timeout_sec is not None:
            overrides["gen_timeout_sec"] = self.gemini_gen_timeout_sec
        if self.gemini_inter_request_delay_sec is not None:
            overrides["inter_request_delay_sec"] = self.gemini_inter_request_delay_sec
        if self.gemini_concurrency is not None:
            overrides["concurrency"] = self.gemini_concurrency
        return cfg.model_copy(update=overrides) if overrides else cfg
