"""Text cleaning and Unicode normalization utilities for document ingestion."""

from __future__ import annotations

import re
import unicodedata

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_PAGE_NOISE_RE = re.compile(
    r"^\s*(?:page\s+\d+(?:\s+of\s+\d+)?|\d+\s*/\s*\d+|confidential\s*-\s*internal\s*use\s*only)\s*$",
    re.IGNORECASE,
)


def clean_text(
    text: str,
    *,
    preserve_indentation: bool = False,
    strip_page_noise: bool = True,
) -> str:
    """Normalize Unicode, line endings, whitespace, and optional page header/footer noise.

    Args:
        text: Raw extracted text.
        preserve_indentation: Keep leading spaces/tabs on lines (useful for Python/JSON code).
        strip_page_noise: Drop standalone page number or boilerplate footer lines.

    Returns:
        Cleaned UTF-8 text ready for chunking.
    """
    if not text:
        return ""

    normalized = unicodedata.normalize("NFKC", text)
    normalized = _ZERO_WIDTH_RE.sub("", normalized)
    normalized = (
        normalized.replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "--")
    )

    cleaned_lines: list[str] = []
    for raw_line in normalized.split("\n"):
        line = raw_line.rstrip()
        if strip_page_noise and _PAGE_NOISE_RE.match(line):
            continue
        if not preserve_indentation:
            line = _MULTI_SPACE_RE.sub(" ", line.strip())
        cleaned_lines.append(line)

    joined = "\n".join(cleaned_lines)
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined.strip()
