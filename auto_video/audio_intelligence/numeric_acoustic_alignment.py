"""Exact English number aliases with original text coordinates and speech edges.

Only complete equal numeric values match. Numeric interiors receive no invented
phoneme timestamps: their two outer anchors use the measured ASR span edges.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from typing import Any, Mapping, Sequence

_SMALL = dict(zip(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(),
    range(20),
))
_TENS = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10)))
_SCALES = {"thousand": 1000, "million": 10**6, "billion": 10**9}
_ORDINALS = dict(zip(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth".split(),
    list(_SMALL)[1:],
))
_ORDINALS.update({word[:-1] + "ieth": word for word in _TENS})
_ORDINALS.update({word + "th": word for word in ("hundred", *_SCALES)})
_NUMBER_WORDS = {*_SMALL, *_TENS, *_SCALES, *_ORDINALS, "hundred", "and", "point", "oh"}
_TOKEN = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?(?:st|nd|rd|th)?|[^\W\d_]+", re.UNICODE)


def _chars(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def _under_hundred(words: Sequence[str]) -> int | None:
    if len(words) == 1:
        return _SMALL.get(words[0], _TENS.get(words[0]))
    if len(words) == 2 and words[0] in _TENS and 0 < _SMALL.get(words[1], 100) < 10:
        return _TENS[words[0]] + _SMALL[words[1]]
    return None


def _group(words: Sequence[str]) -> int | None:
    if "hundred" not in words:
        return _under_hundred(words)
    if words.count("hundred") != 1:
        return None
    index = words.index("hundred")
    coefficient = _under_hundred(words[:index])
    if coefficient is None or coefficient <= 0:
        return None
    tail = list(words[index + 1:])
    if tail and tail[0] == "and":
        tail.pop(0)
        if not tail:
            return None
    rest = _under_hundred(tail) if tail else 0
    return None if rest is None else coefficient * 100 + rest


def _integer(words: Sequence[str]) -> int | None:
    if not words:
        return None
    # Conventional year readings, excluding ordinary tens-plus-ones cardinal.
    first = _under_hundred(words[:1])
    tail = list(words[1:])
    if len(tail) == 2 and tail[0] == "oh" and 0 <= _SMALL.get(tail[1], 100) < 10:
        second = _SMALL[tail[1]]
    else:
        second = _under_hundred(tail)
    if first is not None and 10 <= first <= 20 and second is not None and (
        first < 20 or second >= 10 or (tail and tail[0] == "oh")
    ):
        return first * 100 + second
    total, previous_scale, group_start = 0, 10**12, 0
    for index, word in enumerate(words):
        if word not in _SCALES:
            continue
        scale = _SCALES[word]
        coefficient = _group(words[group_start:index])
        if scale >= previous_scale or coefficient is None or not 0 < coefficient < 1000:
            return None
        total += coefficient * scale
        previous_scale, group_start = scale, index + 1
    tail = list(words[group_start:])
    if total and tail and tail[0] == "and":
        tail.pop(0)
        if not tail:
            return None
    rest = _group(tail) if tail else 0
    if rest is None or (total and rest >= previous_scale):
        return None
    return total + rest


def _number(words: Sequence[str]) -> str | None:
    words = list(words)
    if words and words[-1] in _ORDINALS:
        words[-1] = _ORDINALS[words[-1]]
    if words.count("point") == 1:
        index = words.index("point")
        whole, fractional = _integer(words[:index]), words[index + 1:]
        if whole is None or not fractional or any(not 0 <= _SMALL.get(w, 100) < 10 for w in fractional):
            return None
        return _canonical_number(str(whole) + "." + "".join(str(_SMALL[w]) for w in fractional))
    value = _integer(words)
    return None if value is None else str(value)


def _canonical_number(raw: str) -> str:
    # String normalization is exact even beyond Decimal's default precision.
    whole, _, fraction = raw.partition(".")
    whole = whole.lstrip("0") or "0"
    fraction = fraction.rstrip("0")
    return whole + ("." + fraction if fraction else "")


def _units(text: str) -> list[tuple[str, int, int]]:
    text = unicodedata.normalize("NFKC", text).casefold()
    # Whisper can timestamp "1" and ",178" as separate words. Joining only
    # valid three-digit thousands groups changes no alphanumeric coordinate.
    text = re.sub(r"(?<=\d)\s*,\s*(?=\d{3}(?!\d))", ",", text)
    tokens = list(_TOKEN.finditer(text))
    spans: dict[int, tuple[int, str]] = {}
    index = 0
    while index < len(tokens):
        token = tokens[index]
        # Embedded identifiers and signed quantities are deliberately not aliases.
        isolated = not ((token.start() and (text[token.start()-1].isalnum() or text[token.start()-1] in "+-"))
                        or (token.end() < len(text) and text[token.end()].isalnum()))
        if isolated and token.group()[0].isdigit():
            raw = re.sub(r"(?:st|nd|rd|th)$", "", token.group())
            spans[token.start()] = (token.end(), _canonical_number(raw.replace(",", "")))
        elif isolated and token.group() in _NUMBER_WORDS:
            end = index
            while end < len(tokens) and end < index + 16 and tokens[end].group() in _NUMBER_WORDS:
                if end > index and not re.fullmatch(r"[\s-]+", text[tokens[end-1].end():tokens[end].start()]):
                    break
                end += 1
            for stop in range(end, index, -1):
                value = _number([t.group() for t in tokens[index:stop]])
                if value is not None:
                    spans[token.start()] = (tokens[stop-1].end(), value)
                    index = stop - 1
                    break
        index += 1
    result, cursor, coordinate = [], 0, 0
    while cursor < len(text):
        if cursor in spans:
            end, value = spans[cursor]
            width = len(_chars(text[cursor:end]))
            result.append(("number:" + value, coordinate, coordinate + width))
            coordinate += width
            cursor = end
        else:
            char = text[cursor]
            if char.isalnum():
                result.append((char, coordinate, coordinate + 1))
                coordinate += 1
            cursor += 1
    return result


def number_equivalent_alignment(
    script_parts: Sequence[str], segments: Sequence[Mapping[str, Any]],
    timed_characters: Sequence[tuple[str, float, float]], audio_duration: float,
) -> tuple[list[tuple[int, float, float]], int, int, list[dict[str, Any]]]:
    """Match complete values; keep every anchor in the original script space."""
    script_units, offset = [], 0
    for part in script_parts:
        script_units.extend((token, start + offset, end + offset) for token, start, end in _units(part))
        offset += len(_chars(part))
    words = []
    for segment in segments:
        for word in segment["words"]:
            if not isinstance(word, Mapping):
                continue
            text = str(word.get("word") or "")
            start, end = float(word.get("start") or 0), float(word.get("end") or 0)
            if _chars(text) and end > start and start >= 0 and end <= audio_duration + .1:
                words.append(text)
    asr_units = _units(" ".join(words))
    if sum(end - start for _, start, end in asr_units) != len(timed_characters):
        raise ValueError("numeric alignment ASR coordinate mismatch")
    matcher = difflib.SequenceMatcher(None, [u[0] for u in script_units], [u[0] for u in asr_units], autojunk=False)
    anchors, script_matched, asr_matched, audit = [], 0, 0, []
    for block in matcher.get_matching_blocks():
        for index in range(block.size):
            token, first, last = script_units[block.a + index]
            _, asr_first, asr_last = asr_units[block.b + index]
            script_matched += last - first
            asr_matched += asr_last - asr_first
            left, right = timed_characters[asr_first], timed_characters[asr_last - 1]
            if token.startswith("number:"):
                anchors.append((first, left[1], left[1]))
                if last - first > 1:
                    anchors.append((last - 1, right[2], right[2]))
                else:
                    anchors[-1] = (first, left[1], right[2])
                audit.append({"value": token[7:], "script_start": first, "script_end": last,
                              "asr_start": asr_first, "asr_end": asr_last,
                              "measured_start": left[1], "measured_end": right[2]})
            else:
                anchors.append((first, left[1], left[2]))
    return anchors, script_matched, asr_matched, audit
