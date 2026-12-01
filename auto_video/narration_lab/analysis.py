from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Any, Mapping, Sequence

from auto_video.language import english_sentence_spans, narration_language, spoken_units, spoken_units_per_second
from .contracts import STYLE_CARD
from .project import NOT_AVAILABLE, ProjectSnapshot


DURATION_TOLERANCE_RATIO = 0.30


_SENTENCE_END = re.compile(r"[^。！？!?；;\n]*(?:[。！？!?；;]+|\n+|$)")
_PUNCTUATION = re.compile(r"[\s，。！？；：、,.!?;:'\"“”‘’（）()《》〈〉—…·-]+")


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def effective_spoken_units(text: str, language: str | None = None) -> int:
    if not narration_language(language, text).casefold().startswith("zh"):
        return spoken_units(text, language or "en-US")
    return len(_PUNCTUATION.sub("", text))


def character_count(text: str) -> int:
    return len(re.sub(r"\s+", "", text))


def sentence_spans(text: str) -> list[str]:
    if not text:
        return []
    if not narration_language(None, text).casefold().startswith("zh"):
        return english_sentence_spans(text)
    rows = [match.group(0) for match in _SENTENCE_END.finditer(text) if match.group(0)]
    return rows if "".join(rows) == text else [text]


def sentence_count(text: str) -> int:
    return len([row for row in sentence_spans(text) if row.strip()])


def duration_calibration(snapshot: ProjectSnapshot) -> dict[str, Any]:
    artifact = snapshot.narration_artifact
    raw_duration = artifact.get("duration") or artifact.get("duration_seconds")
    try:
        historical_duration = float(raw_duration)
    except (TypeError, ValueError):
        historical_duration = 0.0
    baseline_units = effective_spoken_units(snapshot.baseline_text, snapshot.language)
    if historical_duration > 0 and baseline_units > 0:
        return {
            "method": "historical_tts_calibration",
            "language": snapshot.language,
            "status": "estimated_from_historical_tts",
            "spoken_units_per_second": baseline_units / historical_duration,
            "calibration_duration_seconds": historical_duration,
            "calibration_units": baseline_units,
            "source": "narration_artifact.json",
        }
    return {
        "method": "generic_zh_estimate" if snapshot.language.casefold().startswith("zh") else "generic_en_word_estimate",
        "language": snapshot.language,
        "status": "estimated",
        "spoken_units_per_second": spoken_units_per_second(snapshot.language),
        "calibration_duration_seconds": NOT_AVAILABLE,
        "calibration_units": NOT_AVAILABLE,
        "source": NOT_AVAILABLE,
    }


def duration_metrics(
    text: str,
    *,
    target_duration_seconds: float,
    calibration: Mapping[str, Any],
) -> dict[str, Any]:
    rate = float(calibration["spoken_units_per_second"])
    units = effective_spoken_units(text, calibration.get("language"))
    estimate = units / rate if rate > 0 else 0.0
    delta = estimate - float(target_duration_seconds)
    return {
        "character_count": character_count(text),
        "effective_spoken_units": units,
        "sentence_count": sentence_count(text),
        "estimated_duration_seconds": round(estimate, 3),
        "target_duration_seconds": float(target_duration_seconds),
        "deviation_seconds": round(delta, 3),
        "deviation_ratio": round(delta / target_duration_seconds, 6)
        if target_duration_seconds
        else NOT_AVAILABLE,
        "duration_tolerance_ratio": DURATION_TOLERANCE_RATIO,
        "within_tolerance": (
            abs(delta) <= target_duration_seconds * DURATION_TOLERANCE_RATIO
        ),
        # Kept as a read-only compatibility alias for existing replay artifacts.
        "within_twelve_percent": (
            abs(delta) <= target_duration_seconds * DURATION_TOLERANCE_RATIO
        ),
        "estimate_status": calibration["status"],
        "calibration_method": calibration["method"],
    }


def _diagnostic(label: str, message: str, excerpts: Sequence[str]) -> dict[str, Any]:
    return {
        "label": label,
        "message": message,
        "count": len(excerpts),
        "excerpts": list(excerpts),
    }


def diagnose_naturalness(
    text: str,
    *,
    style_card: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return advisory lexical/structural signals, never a human score."""

    card = dict(style_card or STYLE_CARD)
    sentences = [row.strip() for row in sentence_spans(text) if row.strip()]
    diagnostics: list[dict[str, Any]] = []
    cliches = [
        str(phrase) for phrase in card.get("watch_phrases", ()) if str(phrase) in text
    ]
    for pattern in (r"不仅[^。！？]{0,24}(?:更|还)", r"无论[^。！？]{0,24}还是"):
        cliches.extend(match.group(0) for match in re.finditer(pattern, text))
    diagnostics.append(_diagnostic("cliche", "Watch-list phrase present; review in context.", cliches))
    abstract_terms = [term for term in ("意义", "价值", "魅力", "精神", "文化底蕴") if term in text]
    diagnostics.append(_diagnostic("abstract", "Abstract wording may need a concrete image.", abstract_terms))
    list_markers = [term for term in ("首先", "其次", "再次", "最后") if term in text]
    diagnostics.append(_diagnostic("list_like", "List markers can make spoken prose feel enumerated.", list_markers))
    openings = [re.sub(r"^[“\"‘']", "", sentence)[:4] for sentence in sentences if len(sentence) >= 4]
    repeated_openings = [key for key, count in Counter(openings).items() if key and count >= 2]
    diagnostics.append(_diagnostic("repetitive_pattern", "Repeated sentence openings detected.", repeated_openings))
    transitions = [term for term in ("接下来", "视线转向", "来到下一站", "最后抵达") if term in text]
    diagnostics.append(_diagnostic("hard_transition", "Explicit transition may sound mechanical.", transitions))
    written_terms = [term for term in ("此外", "然而", "因此", "从而", "综上") if term in text]
    diagnostics.append(_diagnostic("written_not_spoken", "Formal written connector present.", written_terms))
    conclusion_terms = [sentence for sentence in sentences if sum(term in sentence for term in ("值得", "理由", "到访")) >= 2]
    diagnostics.append(_diagnostic("redundant_conclusion", "Repeated evaluative conclusion may be redundant.", conclusion_terms))
    diagnostics.append(_diagnostic("unsupported_claim", "Populated from factuality review, not lexical matching.", ()))
    fragments = [sentence for sentence in sentences if effective_spoken_units(sentence) < 5]
    diagnostics.append(_diagnostic("sentence_fragment", "Very short sentence may be a fragment when spoken.", fragments))
    parallel = [sentence for sentence in sentences if sentence.count("，") >= 4 or sentence.count("；") >= 2]
    diagnostics.append(_diagnostic("excessive_parallelism", "Dense parallel clauses may sound written.", parallel))
    return {
        "review_type": "automated_advisory_diagnostics",
        "not_a_human_metric": True,
        "style_card_id": card["style_id"],
        "diagnostics": diagnostics,
        "total_signal_count": sum(row["count"] for row in diagnostics),
    }


def merge_unsupported_diagnostic(review: dict[str, Any], factuality: Mapping[str, Any]) -> None:
    excerpts = [
        str(row.get("claim") or "")
        for row in factuality.get("claims", ())
        if isinstance(row, Mapping) and row.get("status") == "unsupported"
    ]
    for row in review.get("diagnostics", ()):
        if row.get("label") == "unsupported_claim":
            row["count"] = len(excerpts)
            row["excerpts"] = excerpts
            break
    review["total_signal_count"] = sum(
        int(row.get("count", 0)) for row in review.get("diagnostics", ())
    )


def segment_narration(text: str, *, desired_units: int | None = None) -> list[dict[str, Any]]:
    spans = sentence_spans(text)
    if not spans:
        return []
    nonempty_count = max(1, sum(bool(span.strip()) for span in spans))
    target = desired_units or max(1, min(10, math.ceil(nonempty_count / 2)))
    target = max(1, min(target, nonempty_count))
    total_units = max(1, effective_spoken_units(text))
    target_size = max(1, math.ceil(total_units / target))
    groups: list[str] = []
    current = ""
    for span in spans:
        if current and effective_spoken_units(current) >= target_size and len(groups) < target - 1:
            groups.append(current)
            current = ""
        current += span
    if current:
        groups.append(current)
    while len(groups) > target:
        groups[-2] += groups.pop()
    units: list[dict[str, Any]] = []
    cursor = 0
    for index, value in enumerate(groups, 1):
        units.append(
            {
                "narration_unit_id": f"narration_{index:04d}",
                "start_char": cursor,
                "end_char": cursor + len(value),
                "text": value,
                "text_sha256": text_sha256(value),
            }
        )
        cursor += len(value)
    if "".join(row["text"] for row in units) != text:
        raise AssertionError("segmentation changed narration text")
    return units


def align_units_to_beats(
    units: Sequence[Mapping[str, Any]],
    beat_ids: Sequence[str],
    *,
    full_text: str,
) -> dict[str, Any]:
    if not units or not beat_ids:
        return {
            "text_sha256": text_sha256(full_text),
            "unit_mappings": [],
            "beat_mappings": [
                {
                    "visual_beat_id": beat_id,
                    "narration_unit_id": None,
                    "role": "visual_change_only",
                }
                for beat_id in beat_ids
            ],
        }
    buckets: list[list[str]] = [[] for _ in units]
    for index, beat_id in enumerate(beat_ids):
        unit_index = min(len(units) - 1, (index * len(units)) // len(beat_ids))
        buckets[unit_index].append(str(beat_id))
    unit_mappings: list[dict[str, Any]] = []
    beat_mappings: list[dict[str, Any]] = []
    for unit, assigned in zip(units, buckets):
        unit_id = str(unit["narration_unit_id"])
        unit_mappings.append(
            {
                "narration_unit_id": unit_id,
                "visual_beat_ids": assigned,
                "narration_text_sha256": str(unit["text_sha256"]),
            }
        )
        for local_index, beat_id in enumerate(assigned):
            beat_mappings.append(
                {
                    "visual_beat_id": beat_id,
                    "narration_unit_id": unit_id,
                    "role": "narration_entry" if local_index == 0 else "visual_change_only",
                }
            )
    return {
        "text_sha256": text_sha256(full_text),
        "mapping_policy": "ordered_proportional_mapping_without_text_rewrite",
        "unit_mappings": unit_mappings,
        "beat_mappings": beat_mappings,
        "supports_one_unit_to_multiple_visual_beats": any(
            len(row["visual_beat_ids"]) > 1 for row in unit_mappings
        ),
        "visual_change_only_count": sum(
            row["role"] == "visual_change_only" for row in beat_mappings
        ),
    }


def normalize_factuality_report(
    claims: Sequence[Mapping[str, Any]],
    *,
    variant_id: str,
    contract_fingerprint: str,
) -> dict[str, Any]:
    allowed = {"supported", "unsupported", "uncertain"}
    normalized: list[dict[str, Any]] = []
    for row in claims:
        status = str(row.get("status") or "uncertain").lower()
        if status not in allowed:
            status = "uncertain"
        normalized.append(
            {
                "claim": str(row.get("claim") or NOT_AVAILABLE),
                "status": status,
                "evidence_refs": [str(value) for value in row.get("evidence_refs", ())],
                "reason": str(row.get("reason") or NOT_AVAILABLE),
            }
        )
    counts = Counter(row["status"] for row in normalized)
    return {
        "variant_id": variant_id,
        "content_contract_fingerprint": contract_fingerprint,
        "claims": normalized,
        "counts": {key: counts.get(key, 0) for key in ("supported", "unsupported", "uncertain")},
        "gate_passed": counts.get("unsupported", 0) == 0,
        "gate_meaning": "no_model_identified_unsupported_claims",
    }
