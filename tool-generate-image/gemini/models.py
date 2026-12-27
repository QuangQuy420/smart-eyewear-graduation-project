"""Minimal domain models for Gemini web image generation."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

# Lives here rather than in gemini_web so callers can read it without importing playwright.
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


class Scene(BaseModel):
    model_config = ConfigDict(extra="allow")

    index: int
    text: str
    image_prompt: Optional[str] = None


class GenerationResult(BaseModel):
    index: int
    ok: bool
    out_path: Optional[str] = None
    note: str = ""


@runtime_checkable
class ImageGenerator(Protocol):
    def generate(self, scene: Scene, refs: list[Path], out_path: Path) -> GenerationResult: ...
