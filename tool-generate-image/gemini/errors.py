"""Gemini-specific exceptions."""

from __future__ import annotations


class GeminiError(Exception):
    """Base for all Gemini errors."""


class GeminiLoginRequired(GeminiError): ...


class GeminiSelectorError(GeminiError):
    """A Gemini DOM selector could not be located (UI likely changed)."""


class GeminiRateLimited(GeminiError): ...


class GenerationTimeout(GeminiError): ...


class ProjectNotFound(GeminiError): ...


class ReferenceImagesMissing(GeminiError): ...
