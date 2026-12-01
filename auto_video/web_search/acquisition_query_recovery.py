"""Bounded API recovery of exhausted footage searches, with query provenance."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from auto_video.shot_intelligence.render_tools import write_json_atomic
from .schema import YouTubeCandidate

POLICY = "exhausted-footage-query-recovery-v1"
MAX_REPAIRS_PER_QUERY = 2


def audited_material_query_aliases(original_queries: Sequence[str], acquisition_dir: Path) -> dict[str, str]:
    """Compose exact normalization and recorded repairs back to signed needs."""
    from .query_planner import normalize_youtube_search_query
    aliases: dict[str, str] = {}

    def add(query: str, origin: str) -> None:
        root = aliases.get(origin, origin)
        if root not in original_queries or query == root:
            return
        if query in original_queries or (query in aliases and aliases[query] != root):
            raise ValueError("material query alias has ambiguous original queries")
        aliases[query] = root

    for original in original_queries:
        add(normalize_youtube_search_query(original), original)
    attempts_path = acquisition_dir / "youtube_search_attempts.json"
    if attempts_path.is_file():
        attempts = json.loads(attempts_path.read_text())
        for attempt in attempts.get("attempts", ()):
            repair = attempt.get("query_repair", {})
            if repair.get("status") != "succeeded":
                continue
            for row in repair.get("repairs", ()):
                query, origin = str(row["repaired_query"]).strip(), str(row["original_query"]).strip()
                add(query, origin)
                add(normalize_youtube_search_query(query), origin)
    expansion_path = acquisition_dir / "youtube_search_expansion.json"
    if expansion_path.is_file():
        expansion = json.loads(expansion_path.read_text())
        for query, origin in query_origin_map(expansion, (*original_queries, *aliases)).items():
            add(query, origin)
            add(normalize_youtube_search_query(query), origin)
    return aliases


def query_origin_map(expansion: Mapping[str, Any], original_queries: Sequence[str]) -> dict[str, str]:
    # Only an exact known generated variant, or an audited API-origin mapping,
    # may inherit a requirement. Substring similarity is not provenance.
    origins: dict[str, str] = {}
    variants: dict[str, list[str]] = {}
    for original in original_queries:
        variant = re.sub(r"\b4k\b", "720p", original, flags=re.I) + " short footage"
        variants.setdefault(variant, []).append(original)
    for attempt in expansion.get("attempts", ()):
        for query in attempt.get("queries", ()):
            if query not in original_queries and len(variants.get(query, ())) == 1:
                origins[query] = variants[query][0]
        for query, origin in attempt.get("query_origins", {}).items():
            if origin not in original_queries or query not in attempt.get("queries", ()):
                raise ValueError("acquisition expansion query origin is invalid")
            if query in origins and origins[query] != origin:
                raise ValueError("acquisition expansion query has conflicting origins")
            origins[query] = origin
    return origins


def bind_query_origins(candidate: YouTubeCandidate, origins: Mapping[str, str]) -> YouTubeCandidate:
    queries = tuple(dict.fromkeys((*candidate.matched_queries,
        *(origins[q] for q in candidate.matched_queries if q in origins))))
    return replace(candidate, matched_queries=queries) if queries != candidate.matched_queries else candidate


def next_repair_plan(
    planner: Any, *, instruction: str, original_queries: Sequence[str],
    focused_queries: Sequence[str], failed_candidates: Sequence[Mapping[str, Any]],
    tried: set[tuple[tuple[str, ...], int]], result_limit: int, checkpoint_path: Path,
) -> tuple[dict[str, Any], ...]:
    """Consume before calling; replay accepted plans without resetting budgets."""
    repair = getattr(planner, "repair_unusable_candidate_queries", None)
    if not callable(repair):
        return ()
    instruction_hash = hashlib.sha256(instruction.encode()).hexdigest()
    journal = json.loads(checkpoint_path.read_text()) if checkpoint_path.exists() else {
        "policy": POLICY, "original_queries": list(original_queries),
        "instruction_sha256": instruction_hash, "decisions": [],
    }
    if (journal.get("policy") != POLICY or journal.get("original_queries") != list(original_queries)
            or journal.get("instruction_sha256") != instruction_hash):
        raise ValueError("acquisition query recovery checkpoint identity mismatch")
    identity = dict(planner.identity())
    decisions = journal["decisions"]
    for decision in decisions:
        rows = decision.get("repairs", [])
        queries = tuple(row["repaired_query"] for row in rows)
        if (decision.get("status") == "accepted" and decision.get("planner") == identity
                and set(decision["focused_queries"]).issubset(focused_queries)
                and (queries, result_limit) not in tried):
            return tuple(rows)
    eligible = [q for q in focused_queries if sum(q in d["focused_queries"] for d in decisions)
                < MAX_REPAIRS_PER_QUERY]
    if not eligible:
        return ()
    counts = dict(Counter(str(row.get("error_type") or "unknown") for row in failed_candidates))
    failures = [{"query_index": list(original_queries).index(query), "original_query": query,
                 "error_type": "EligibleCandidatePoolExhausted", "failure_counts": counts,
                 "recent_media_failures": [dict(row) for row in failed_candidates[-8:]],
                 "previous_search_queries": sorted({q for qs, _ in tried for q in qs})}
                for query in eligible]
    context = {"instruction": instruction, "focused_queries": eligible, "failures": failures,
               "planner": identity}
    decision = {"focused_queries": eligible, "planner": identity, "status": "started",
                "input_sha256": hashlib.sha256(json.dumps(context, sort_keys=True,
                    ensure_ascii=False).encode()).hexdigest()}
    decisions.append(decision)
    write_json_atomic(checkpoint_path, journal)  # Interrupted calls still consume a slot.
    try:
        rows = repair(instruction, failures=failures,
                      successful_queries=[q for q in original_queries if q not in eligible])
        # Do not trust a custom planner to bypass the same scope/count contract.
        seen, counts_by_query = set(), Counter()
        for row in rows:
            origin, query = row["original_query"], row["repaired_query"]
            if (origin not in eligible or not query or query == origin or query in seen
                    or any(query.casefold() == q.casefold() for qs, _ in tried for q in qs)):
                raise ValueError("acquisition query recovery returned invalid or duplicate scope")
            seen.add(query)
            counts_by_query[origin] += 1
        if any(not 1 <= counts_by_query[q] <= 2 for q in eligible):
            raise ValueError("acquisition query recovery omitted or overspent a query")
        decision.update(status="accepted", repairs=[dict(row) for row in rows])
    except Exception as error:
        decision.update(status="failed", error_type=type(error).__name__)
        write_json_atomic(checkpoint_path, journal)
        raise
    write_json_atomic(checkpoint_path, journal)
    return tuple(rows)
