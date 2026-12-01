from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence


YOUTUBE_SEARCH_QUERY_MAX_CHARS = 120


_LEADING_EDIT_WORDS = re.compile(
    r"^(?:请|帮我|麻烦|根据|利用|使用|把|将|制作|生成|剪辑|剪一个|做一个|做成|"
    r"create|make|edit)\s*",
    re.IGNORECASE,
)
_ASCII_ENTITY = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9&.'’\-]*(?:\s+[A-Za-z0-9&.'’\-]+){0,4}"
)
_QUOTED = re.compile(r"[\"'“‘《](.*?)[\"'”’》]")
_GENERIC_ASCII = {
    "youtube",
    "video",
    "videos",
    "documentary",
    "footage",
    "b roll",
    "mp4",
}


class StructuredInferenceBackend(Protocol):
    model_name: str

    def infer_json(
        self,
        *,
        task: str,
        system_prompt: str,
        user_payload: Mapping[str, Any],
        response_schema: Mapping[str, Any],
        images: Sequence[tuple[str, str]] = (),
    ) -> dict[str, Any]: ...


class YouTubeQueryPlanner(Protocol):
    def plan(self, instruction: str, *, max_queries: int) -> tuple[str, ...]: ...

    def identity(self) -> dict[str, Any]: ...


class YouTubeQueryRepairer(Protocol):
    def repair_failed_queries(
        self,
        instruction: str,
        *,
        failures: Sequence[Mapping[str, Any]],
        successful_queries: Sequence[str],
    ) -> tuple[dict[str, Any], ...]: ...

    def identity(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class DeterministicYouTubeQueryPlanner:
    name: str = "instruction-query-rules-v1"
    fallback_reason: str = ""

    def plan(self, instruction: str, *, max_queries: int) -> tuple[str, ...]:
        return build_instruction_queries(instruction, max_queries=max_queries)

    def identity(self) -> dict[str, Any]:
        identity: dict[str, Any] = {
            "name": self.name,
            "type": "deterministic",
            "fallback_used": bool(self.fallback_reason),
        }
        if self.fallback_reason:
            identity["fallback_reason"] = self.fallback_reason
        return identity


@dataclass(frozen=True)
class LLMYouTubeQueryPlanner:
    backend: StructuredInferenceBackend
    last_repair_decision: dict[str, Any] = field(default_factory=dict, init=False)

    def plan(self, instruction: str, *, max_queries: int) -> tuple[str, ...]:
        if not instruction.strip():
            raise ValueError("YouTube query planning requires a non-empty instruction")
        response = self.backend.infer_json(
            task="youtube_material_search_queries",
            system_prompt=(
                "Turn the user's video-creation instruction into independent YouTube "
                "search queries for finding source footage. Cover named subjects and "
                "the important visual contexts separately. Use searchable wording, keep "
                "proper names unchanged, avoid invented facts, URLs, and editing commands."
                " Write search wording in English, preserving the subjects' proper names."
            ),
            user_payload={"instruction": instruction.strip(), "max_queries": max_queries},
            response_schema={
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "queries": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": max_queries,
                        "items": {
                            "type": "string",
                            "minLength": 2,
                            "maxLength": YOUTUBE_SEARCH_QUERY_MAX_CHARS,
                        },
                    }
                },
                "required": ["queries"],
            },
        )
        queries = _unique_queries(response.get("queries") or (), max_queries=max_queries)
        if not queries:
            raise ValueError("LLM query planner returned no usable YouTube queries")
        return queries

    def identity(self) -> dict[str, Any]:
        return {
            "name": "structured-llm-youtube-query-planner-v1",
            "type": "llm",
            "model": str(getattr(self.backend, "model_name", "")),
            "fallback_used": False,
        }

    def repair_failed_queries(
        self,
        instruction: str,
        *,
        failures: Sequence[Mapping[str, Any]],
        successful_queries: Sequence[str],
    ) -> tuple[dict[str, Any], ...]:
        compact_failures = tuple(
            {
                "query_index": int(value["query_index"]),
                "original_query": str(value.get("original_query") or ""),
                "effective_query": str(value.get("effective_query") or ""),
                "error_type": str(value.get("error_type") or ""),
                "error": str(value.get("error") or ""),
            }
            for value in failures
        )
        if not compact_failures:
            return ()
        indices = [value["query_index"] for value in compact_failures]
        response = self.backend.infer_json(
            task="youtube_material_search_query_repair",
            system_prompt=(
                "Repair only the YouTube search queries that failed to produce a results "
                "page. Use the supplied per-query error feedback. Preserve the intended "
                "subject and proper names, but make each replacement an independent, concise "
                "English search phrase of roughly 4 to 12 useful terms. Remove prose, query "
                "stuffing, corrupted characters, URLs, and editing instructions. Do not "
                "rewrite successful queries. Return exactly one materially revised query for "
                "each failed query_index."
            ),
            user_payload={
                "instruction": instruction.strip(),
                "failed_queries": list(compact_failures),
                "successful_queries": [str(value) for value in successful_queries],
            },
            response_schema={
                "type": "object",
                "additionalProperties": False,
                "required": ["repairs"],
                "properties": {
                    "repairs": {
                        "type": "array",
                        "minItems": len(indices),
                        "maxItems": len(indices),
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["query_index", "repaired_query", "reason"],
                            "properties": {
                                "query_index": {"type": "integer", "enum": indices},
                                "repaired_query": {
                                    "type": "string",
                                    "minLength": 2,
                                    "maxLength": YOUTUBE_SEARCH_QUERY_MAX_CHARS,
                                },
                                "reason": {"type": "string", "minLength": 1},
                            },
                        },
                    }
                },
            },
        )
        repairs = tuple(dict(value) for value in response.get("repairs") or ())
        returned_indices = [int(value.get("query_index", -1)) for value in repairs]
        if len(set(returned_indices)) != len(returned_indices) or set(returned_indices) != set(indices):
            raise ValueError("Sol query repair did not return exactly one repair per failed query")
        by_index = {value["query_index"]: value for value in compact_failures}
        normalized: list[dict[str, Any]] = []
        for value in repairs:
            query_index = int(value["query_index"])
            repaired_query = normalize_youtube_search_query(value.get("repaired_query"))
            if len(repaired_query) < 2:
                raise ValueError(f"Sol query repair {query_index} is empty after normalization")
            if repaired_query.casefold() == by_index[query_index]["effective_query"].casefold():
                raise ValueError(f"Sol query repair {query_index} repeated the failed query")
            normalized.append(
                {
                    "query_index": query_index,
                    "original_query": by_index[query_index]["original_query"],
                    "failed_query": by_index[query_index]["effective_query"],
                    "repaired_query": repaired_query,
                    "reason": str(value.get("reason") or "").strip(),
                }
            )
        normalized.sort(key=lambda value: int(value["query_index"]))
        self.last_repair_decision.clear()
        self.last_repair_decision.update(
            {
                "failures": list(compact_failures),
                "successful_queries": [str(value) for value in successful_queries],
                "repairs": [dict(value) for value in normalized],
            }
        )
        return tuple(normalized)

    def repair_unusable_candidate_queries(
        self, instruction: str, *, failures: Sequence[Mapping[str, Any]],
        successful_queries: Sequence[str],
    ) -> tuple[dict[str, Any], ...]:
        """Reword exhausted media searches without changing their footage needs."""
        indices = [int(row["query_index"]) for row in failures]
        response = self.backend.infer_json(
            task="youtube_material_unusable_candidate_query_repair",
            system_prompt=(
                "The supplied footage queries returned videos, but their eligible "
                "replacement pools are exhausted after verified media/download failures. "
                "Produce one or two materially different, concise English search phrases "
                "(roughly 4 to 12 useful terms) for EACH failed query_index. Keep its "
                "intended subjects and visual need; do not rewrite successful queries, "
                "change the script, invent facts, or select videos. Address the observed "
                "failure reasons: when portrait/Shorts dominate, seek regular landscape "
                "documentary, interview or scene footage instead of more short clips; "
                "when files are oversized or downloads time out, seek practical shorter "
                "regular videos; when decoded streams are corrupt, seek alternative "
                "uploads of the same subject. Search wording is only candidate generation, never "
                "proof of dimensions, relevance, provenance or successful download. "
                "Do not repeat any previous_search_queries supplied in the feedback."
            ),
            user_payload={"instruction": instruction.strip(), "failed_queries": list(failures),
                          "successful_queries": list(successful_queries)},
            response_schema={
                "type": "object", "additionalProperties": False, "required": ["repairs"],
                "properties": {"repairs": {
                    "type": "array", "minItems": len(indices), "maxItems": 2 * len(indices),
                    "items": {"type": "object", "additionalProperties": False,
                        "required": ["query_index", "repaired_query", "reason"],
                        "properties": {
                            "query_index": {"type": "integer", "enum": indices},
                            "repaired_query": {"type": "string", "minLength": 2,
                                               "maxLength": YOUTUBE_SEARCH_QUERY_MAX_CHARS},
                            "reason": {"type": "string", "minLength": 1},
                        }},
                }},
            },
        )
        originals = {int(row["query_index"]): str(row["original_query"]) for row in failures}
        repairs, seen, counts = [], set(), {index: 0 for index in indices}
        for row in response.get("repairs", ()):
            index = int(row["query_index"])
            if index not in originals:
                raise ValueError("acquisition query repair invented a query index")
            query = normalize_youtube_search_query(row["repaired_query"])
            key = query.casefold()
            if len(query) < 2 or key == originals[index].casefold() or key in seen:
                raise ValueError("acquisition query repair is empty, unchanged or duplicated")
            seen.add(key)
            counts[index] += 1
            repairs.append({"query_index": index, "original_query": originals[index],
                            "repaired_query": query, "reason": str(row["reason"])})
        if any(not 1 <= count <= 2 for count in counts.values()):
            raise ValueError("acquisition query repair must cover every failed query once or twice")
        return tuple(repairs)


@dataclass
class FallbackYouTubeQueryPlanner:
    primary: YouTubeQueryPlanner
    fallback: YouTubeQueryPlanner = DeterministicYouTubeQueryPlanner()
    fallback_reason: str = ""

    def plan(self, instruction: str, *, max_queries: int) -> tuple[str, ...]:
        try:
            return self.primary.plan(instruction, max_queries=max_queries)
        except Exception as exc:
            self.fallback_reason = f"{type(exc).__name__}: {exc}"
            return self.fallback.plan(instruction, max_queries=max_queries)

    def identity(self) -> dict[str, Any]:
        if not self.fallback_reason:
            return self.primary.identity()
        identity = self.fallback.identity()
        identity.update(
            {
                "fallback_used": True,
                "primary": self.primary.identity(),
                "fallback_reason": self.fallback_reason,
            }
        )
        return identity

    def repair_failed_queries(
        self,
        instruction: str,
        *,
        failures: Sequence[Mapping[str, Any]],
        successful_queries: Sequence[str],
    ) -> tuple[dict[str, Any], ...]:
        repair = getattr(self.primary, "repair_failed_queries", None)
        if not callable(repair):
            raise RuntimeError("configured primary query planner cannot repair failed queries")
        return repair(
            instruction,
            failures=failures,
            successful_queries=successful_queries,
        )

    def repair_unusable_candidate_queries(self, instruction: str, *, failures,
                                         successful_queries):
        repair = getattr(self.primary, "repair_unusable_candidate_queries", None)
        if not callable(repair):
            raise RuntimeError("configured primary query planner cannot repair exhausted media queries")
        return repair(instruction, failures=failures, successful_queries=successful_queries)


def build_instruction_queries(instruction: str, *, max_queries: int = 6) -> tuple[str, ...]:
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("YouTube search requires a non-empty instruction")
    if not 1 <= max_queries <= 12:
        raise ValueError("max_queries must be between 1 and 12")
    normalized = re.sub(r"\s+", " ", instruction).strip()
    cleaned = normalized
    for _ in range(4):
        updated = _LEADING_EDIT_WORDS.sub("", cleaned).strip(" ，,。.!！?？;；")
        if updated == cleaned:
            break
        cleaned = updated

    candidates: list[str] = []
    for match in _QUOTED.finditer(normalized):
        value = _clean_query(match.group(1))
        if value:
            candidates.append(f"{value} documentary footage")

    for match in _ASCII_ENTITY.finditer(normalized):
        value = _clean_query(match.group(0))
        if value.casefold() in _GENERIC_ASCII or len(value) < 2:
            continue
        # Long lower-case runs are usually prose, not named entities.
        words = value.split()
        if len(words) > 2 and all(word[:1].islower() for word in words):
            continue
        candidates.append(f"{value} documentary footage")

    segments = re.split(r"[、,，;；]|(?:\s+(?:和|与|及|以及|vs\.?|versus)\s+)", cleaned)
    for segment in segments:
        value = _clean_query(segment)
        if 2 <= len(value) <= 70 and value != cleaned:
            candidates.append(f"{value} documentary footage")

    if cleaned:
        candidates.append(f"{cleaned[:120]} documentary footage")
    return _unique_queries(candidates, max_queries=max_queries)


def explicit_or_planned_queries(
    instruction: str,
    explicit_queries: Sequence[str],
    *,
    planner: YouTubeQueryPlanner,
    max_queries: int,
) -> tuple[str, ...]:
    explicit = _unique_queries(explicit_queries, max_queries=max_queries)
    if explicit:
        return explicit
    return planner.plan(instruction, max_queries=max_queries)


def _unique_queries(values: Sequence[Any], *, max_queries: int) -> tuple[str, ...]:
    result: list[str] = []
    seen: set[str] = set()
    for raw in values:
        value = normalize_youtube_search_query(raw)
        key = value.casefold()
        if len(value) < 2 or key in seen:
            continue
        seen.add(key)
        result.append(value)
        if len(result) >= max_queries:
            break
    return tuple(result)


def normalize_youtube_search_query(
    value: Any,
    *,
    max_chars: int = YOUTUBE_SEARCH_QUERY_MAX_CHARS,
) -> str:
    """Return a compact, valid query without splitting its final token.

    Structured model output can legally reach its schema length boundary.  A
    byte-oriented upstream truncation may then leave U+FFFD replacement
    characters or a partial final word.  YouTube is also substantially more
    reliable with a concise search phrase than with a prose-length query.
    """

    if max_chars < 2:
        raise ValueError("YouTube search query maximum must be at least 2")
    text = str(value or "")
    text = "".join(
        " " if character == "\ufffd" or unicodedata.category(character) in {"Cc", "Cs"}
        else character
        for character in text
    )
    text = _clean_query(text)
    if len(text) <= max_chars:
        return text
    prefix = text[: max_chars + 1]
    boundary = prefix.rfind(" ")
    if boundary >= max(2, max_chars // 2):
        prefix = prefix[:boundary]
    else:
        prefix = prefix[:max_chars]
    return _clean_query(prefix)


def _clean_query(value: str) -> str:
    value = re.sub(r"https?://\S+", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip(" \t\r\n，,。.!！?？;；:：|/")
