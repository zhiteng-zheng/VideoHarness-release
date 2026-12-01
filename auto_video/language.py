"""Language conventions for new productions and historical narration readers."""

from __future__ import annotations

import re

DEFAULT_OUTPUT_LANGUAGE = "en-US"
PIPELINE_LANGUAGE_POLICY_VERSION = "english-production-language-v1"
PIPELINE_LANGUAGE_PROMPT = """Write generated descriptions, summaries, rationales, review
findings, creative directions, and search wording in English. Write audience-facing narration,
subtitles, and title-card copy in the explicitly requested output language, defaulting to English.
The language of a user's brief or source material does not override the output language. Preserve
verbatim evidence quotes, OCR, source transcripts, immutable narration spans, identifiers, paths,
and proper names exactly when their contract requires it; explain them in English rather than
translating or fabricating the evidence. Never change the requested JSON schema."""


def narration_language(language: str | None, text: str = "") -> str:
    """Prefer explicit metadata; recognize older Chinese artifacts without it."""
    if language and language.strip():
        return language.strip()
    return "zh-CN" if re.search(r"[\u3400-\u9fff]", text) else DEFAULT_OUTPUT_LANGUAGE


def spoken_units(text: str, language: str) -> int:
    # Match the existing autonomous duration contract, including historical zh.
    if language.casefold().startswith("zh"):
        return sum(character.isalnum() for character in text)
    return len(text.split())


def spoken_units_per_second(language: str) -> float:
    return 4.2 if language.casefold().startswith("zh") else 2.4


def spoken_unit_definition(language: str) -> str:
    if language.casefold().startswith("zh"):
        return "Unicode letters and decimal digits; punctuation and whitespace excluded"
    return "Whitespace-separated spoken words, not letters or characters"


def english_sentence_spans(text: str) -> list[str]:
    """Lossless boundaries, keeping decimal points and common abbreviations intact."""
    rows: list[str] = []
    start = 0
    for match in re.finditer(r"[!?;\n]+|\.(?=\s|$)", text):
        end = match.end()
        if match.group() == "." and re.search(
            r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|vs|e\.g|i\.e|[A-Z]|(?:[A-Z]\.)+[A-Z])\.$",
            text[:end],
        ):
            continue
        while end < len(text) and text[end].isspace():
            end += 1
        if end > start:
            rows.append(text[start:end])
            start = end
    if start < len(text):
        rows.append(text[start:])
    return rows
