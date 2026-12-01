from __future__ import annotations

import copy
import json
import os
import re
import time
import uuid
from concurrent.futures import (
    FIRST_COMPLETED,
    CancelledError,
    Future,
    ThreadPoolExecutor,
    wait,
)
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

from auto_video.multi_source import MultiSourceCorpus
from auto_video.multi_source.editing.common import fingerprint
from auto_video.multi_source.editing.routing import project_beat_retrieval_text
from auto_video.multi_source.editing.routing_schema import (
    BeatCandidatePool,
    BeatCandidatePoolSet,
    BeatSourceRoute,
    BeatSourceRoutingPlan,
    narrative_beats_fingerprint,
)
from auto_video.multi_source.retrieval_schema import (
    MultiSourceRetrievalCandidate,
    MultiSourceRetrievalQuery,
)
from auto_video.shot_intelligence.narrative_schema import NarrativeBeatDocument
from auto_video.shot_intelligence.semantic_candidate_ranker import (
    SemanticCandidateRanker,
    prepare_production_semantic_query,
)
from auto_video.source_identity import make_namespaced_id

from .behavior import (
    DEFAULT_PRODUCTION_VISUAL_PROFILE,
    OPTIMIZED_VISUAL_V1,
    validate_production_visual_profile,
)
from .production_schema import (
    PRODUCTION_MULTI_SOURCE_RETRIEVAL_VERSION,
    ProductionBeatCandidatePool,
    ProductionBeatCandidatePoolSet,
    ProductionSemanticCandidate,
)


_COMPLETED_SOURCE_CHECKPOINT_VERSION = "1.0.0"
_COMPLETED_SOURCE_CHECKPOINT_DIR = ".completed_source_retrieval_cache"
_COMPLETED_BEAT_CHECKPOINT_VERSION = "1.0.0"
_COMPLETED_BEAT_CHECKPOINT_DIR = ".completed_beat_retrieval_cache"
_BEAT_RETRIEVAL_CONTRACT_VERSION = "source-beat-retrieval-contract-v2-distinct-source"
_CONTEXTUAL_RETRIEVAL_CONTRACT_VERSION = "contextual-retrieval-contract-v2-tiered"
_PRODUCTION_SOURCE_RETRIEVAL_POLICY_VERSION = (
    "sol-primary-local-safety-050-030-v8-strict-source-speech-subtitle-gate"
)
# A targeted refresh used to force one Sol/VLM request per candidate. Four
# independent candidate contracts fit the already validated chapter envelope,
# while candidate-level validation and one-item repair remain unchanged.
_TARGETED_VISUAL_BATCH_SIZE = 4
_DEFAULT_MAX_CONCURRENT_SOURCE_RETRIEVALS = 4
_MAX_CONCURRENT_SOURCE_RETRIEVALS = 32


def _select_gate_passing_candidates(
    ordered_candidates: list[ProductionSemanticCandidate],
    *,
    target_candidate_count: int,
    minimum_distinct_source_count: int,
    minimum_raw_clip_duration: float,
) -> tuple[list[ProductionSemanticCandidate], set[str]]:
    """Select bounded Top-K while preserving a hard routed-source floor.

    Score ordering is still authoritative after every production gate has
    passed, but a multi-source montage cannot satisfy its declared source
    cardinality if one lower-scoring source is allowed to fall wholly outside
    Top-K. Reserve a transition-safe candidate from enough distinct sources
    first, then fill the remaining slots in the original order. No rejected
    candidate is promoted and no semantic, VLM, quality, or identity threshold
    changes.
    """

    limit = max(0, int(target_candidate_count))
    if limit == 0 or not ordered_candidates:
        return [], set()
    required = min(
        max(1, int(minimum_distinct_source_count)),
        limit,
    )
    if required <= 1:
        return list(ordered_candidates[:limit]), set()

    candidates_by_source: dict[str, list[ProductionSemanticCandidate]] = {}
    order_by_id = {
        candidate.qualified_shot_id: index
        for index, candidate in enumerate(ordered_candidates)
    }
    for candidate in ordered_candidates:
        candidates_by_source.setdefault(candidate.source_id, []).append(candidate)

    # A source head shorter than the assignment policy's transition-safe
    # minimum is not enough to satisfy a hard source floor. Prefer the
    # highest-ranked candidate that is long enough; if none exists, retain the
    # longest audited candidate so the later exact capacity report can fail
    # honestly rather than because another source crowded it out of Top-K.
    primary_by_source: dict[str, ProductionSemanticCandidate] = {}
    for source_id, candidates in candidates_by_source.items():
        feasible = [
            candidate
            for candidate in candidates
            if candidate.source_end - candidate.source_start
            >= minimum_raw_clip_duration - 1e-6
        ]
        primary_by_source[source_id] = (
            feasible[0]
            if feasible
            else max(
                candidates,
                key=lambda candidate: (
                    candidate.source_end - candidate.source_start,
                    -order_by_id[candidate.qualified_shot_id],
                ),
            )
        )
    reserved = sorted(
        primary_by_source.values(),
        key=lambda candidate: (
            0
            if candidate.source_end - candidate.source_start
            >= minimum_raw_clip_duration - 1e-6
            else 1,
            order_by_id[candidate.qualified_shot_id],
        ),
    )[:required]
    reserved_ids = {
        candidate.qualified_shot_id for candidate in reserved
    }
    selected_ids = set(reserved_ids)
    for candidate in ordered_candidates:
        if len(selected_ids) >= limit:
            break
        selected_ids.add(candidate.qualified_shot_id)
    selected = [
        candidate
        for candidate in ordered_candidates
        if candidate.qualified_shot_id in selected_ids
    ]
    return selected[:limit], reserved_ids


class ProductionMultiSourceCandidateRetriever:
    """Route first, run the existing production LLM/VLM ranker per source, then qualify."""

    def __init__(
        self,
        corpus: MultiSourceCorpus,
        beats: NarrativeBeatDocument,
        routing: BeatSourceRoutingPlan,
        *,
        rankers: Mapping[str, SemanticCandidateRanker],
        source_display_names: Mapping[str, str],
        user_instruction: str,
        visual_profile: str = DEFAULT_PRODUCTION_VISUAL_PROFILE,
        require_live_backends: bool = True,
        minimum_clip_duration: float = 1.0,
        transition_buffer_seconds: float = 0.12,
        max_concurrent_source_retrievals: int = (
            _DEFAULT_MAX_CONCURRENT_SOURCE_RETRIEVALS
        ),
    ) -> None:
        if not isinstance(corpus, MultiSourceCorpus):
            raise ValueError("production retriever requires MultiSourceCorpus")
        if not isinstance(beats, NarrativeBeatDocument):
            raise ValueError("production retriever requires NarrativeBeatDocument")
        routing.validate_context(beats, corpus)
        instruction = str(user_instruction).strip()
        if not instruction:
            raise ValueError("production multi-source retrieval requires user_instruction")
        if (
            isinstance(max_concurrent_source_retrievals, bool)
            or not isinstance(max_concurrent_source_retrievals, int)
            or not 1
            <= max_concurrent_source_retrievals
            <= _MAX_CONCURRENT_SOURCE_RETRIEVALS
        ):
            raise ValueError(
                "max_concurrent_source_retrievals must be an integer in [1, 32]"
            )
        if minimum_clip_duration <= 0 or transition_buffer_seconds < 0:
            raise ValueError(
                "production candidate selection requires a positive minimum clip "
                "duration and non-negative transition buffer"
            )
        expected = {source.source_id for source in corpus.registry.sources}
        if set(rankers) != expected or set(source_display_names) != expected:
            raise ValueError("production rankers/display names must exactly cover corpus sources")
        normalized_rankers: dict[str, SemanticCandidateRanker] = {}
        names: dict[str, str] = {}
        identities: dict[str, Any] = {}
        for source_id in sorted(expected):
            ranker = rankers[source_id]
            if not isinstance(ranker, SemanticCandidateRanker):
                raise ValueError(
                    f"source {source_id} production ranker must be SemanticCandidateRanker"
                )
            identity = ranker.identity()
            _reject_fixture_retrieval_identity(identity, source_id)
            if require_live_backends:
                _require_live_identity(identity, source_id)
            name = str(source_display_names[source_id]).strip()
            if not name:
                raise ValueError(f"source {source_id} display name must not be empty")
            normalized_rankers[source_id] = ranker
            names[source_id] = name
            identities[source_id] = identity
        self.corpus = corpus
        self.beats = beats
        self.routing = routing
        self.rankers = normalized_rankers
        self.source_display_names = names
        self.user_instruction = instruction
        self.visual_profile = validate_production_visual_profile(visual_profile)
        self.require_live_backends = require_live_backends
        self.minimum_clip_duration = float(minimum_clip_duration)
        self.transition_buffer_seconds = float(transition_buffer_seconds)
        # This is an execution-only setting: changing worker count must not
        # invalidate semantic content caches or alter output fingerprints.
        self.max_concurrent_source_retrievals = max_concurrent_source_retrievals
        self.backend_fingerprint = fingerprint(
            {
                "version": PRODUCTION_MULTI_SOURCE_RETRIEVAL_VERSION,
                # A gate-policy change must invalidate serialized root pools,
                # not just the per-source model checkpoint.  This guarantees
                # that existing candidates are re-gated under the current
                # direct/contextual support policy before assignment can call
                # a global shortfall an evidence shortage and deepen Top-K.
                "production_support_policy": _PRODUCTION_SOURCE_RETRIEVAL_POLICY_VERSION,
                # Candidate-pool reuse and monotonic retention are observable
                # retrieval behavior.  Bind the selected behavior profile so a
                # resume can never reuse pools created under the other policy.
                "visual_profile": self.visual_profile,
                "minimum_clip_duration": self.minimum_clip_duration,
                "transition_buffer_seconds": self.transition_buffer_seconds,
                "require_live_backends": require_live_backends,
                "rankers": {key: identities[key] for key in sorted(identities)},
            }
        )

    def build(
        self,
        *,
        candidates_per_beat: int = 10,
        reusable_pools: ProductionBeatCandidatePoolSet | None = None,
        refresh_beat_ids: set[str] | None = None,
        allow_unaffected_backend_migration: bool = False,
    ) -> ProductionBeatCandidatePoolSet:
        if not 1 <= candidates_per_beat <= 100:
            raise ValueError("production candidates_per_beat must be in [1, 100]")
        if refresh_beat_ids is not None:
            known_beat_ids = {beat.beat_id for beat in self.beats.beats}
            unknown = set(refresh_beat_ids) - known_beat_ids
            if unknown:
                raise ValueError(
                    "production refresh_beat_ids contain unknown beats: "
                    + ", ".join(sorted(unknown))
                )
            refresh_beat_ids = set(refresh_beat_ids)
        if allow_unaffected_backend_migration and not refresh_beat_ids:
            raise ValueError(
                "unaffected backend migration requires explicit refresh_beat_ids"
            )
        reusable_by_beat: dict[str, ProductionBeatCandidatePool] = {}
        monotonic_prior_by_beat: dict[str, ProductionBeatCandidatePool] = {}
        monotonic_route_expansion_beat_ids: set[str] = set()
        monotonic_route_reselection_beat_ids: set[str] = set()
        queries_by_beat: dict[str, MultiSourceRetrievalQuery] = {}
        backend_contract_unchanged = (
            reusable_pools is not None
            and reusable_pools.production_backend_fingerprint
            == self.backend_fingerprint
        )
        if (
            reusable_pools is not None
            and reusable_pools.project_id == self.corpus.project_id
            and (
                reusable_pools.production_backend_fingerprint
                == self.backend_fingerprint
                or allow_unaffected_backend_migration
            )
        ):
            # A corpus extension changes the root corpus fingerprint even when
            # an existing beat still searches the exact same unchanged sources.
            # Validate source assets per pool so those unaffected pools remain
            # reusable while changed or newly routed pools fail closed below.
            # These are read-only identities for this build invocation. Hashing
            # a complete source catalog once per candidate serialized the same
            # large object thousands of times before any ready API work began.
            source_catalog_fingerprints = {
                bundle.source_id: bundle.shot_catalog_fingerprint
                for bundle in self.corpus.bundles
            }
            require_complete_source_evidence = (
                reusable_pools.corpus_fingerprint != self.corpus.fingerprint
            )
            prior_by_beat = {
                pool.beat_id: pool
                for pool in reusable_pools.pools
                if self._prior_pool_source_assets_compatible(
                    pool,
                    require_complete_source_evidence=require_complete_source_evidence,
                    source_catalog_fingerprints=source_catalog_fingerprints,
                )
            }
        else:
            prior_by_beat = {}
        for beat in self.beats.beats:
            route = self.routing.require_route(beat.beat_id)
            prior = prior_by_beat.get(beat.beat_id)
            retrieval_text = _project_production_beat_retrieval_text(beat, route)
            if (
                backend_contract_unchanged
                and prior is not None
                and prior.route_fingerprint == route.fingerprint
            ):
                prior_contract_query = MultiSourceRetrievalQuery(
                    query_id=f"production_{beat.beat_id}",
                    text=retrieval_text,
                    top_k=prior.requested_candidate_count,
                    allowed_source_ids=route.allowed_source_ids,
                    forbidden_source_ids=route.forbidden_source_ids,
                )
                if (
                    prior.query_fingerprint == prior_contract_query.fingerprint
                    and tuple(prior.searched_source_ids)
                    == prior_contract_query.validate_corpus(self.corpus)
                ):
                    # A larger Top-K request changes only retrieval depth.  It
                    # does not invalidate candidates that already passed the
                    # same corpus, route, text/support, and backend contract.
                    # A targeted backend migration may reuse *unrefreshed*
                    # pools, but a refreshed beat must be re-gated entirely by
                    # the new backend; retaining its old accepted rows here
                    # would override a current LLM/VLM rejection.
                    monotonic_prior_by_beat[beat.beat_id] = prior
            elif (
                self.visual_profile == OPTIMIZED_VISUAL_V1
                and backend_contract_unchanged
                and prior is not None
                and _prior_pool_contract_matches_route_expansion(
                    prior,
                    beat=beat,
                    route=route,
                    corpus=self.corpus,
                )
            ):
                # An audited route recovery only adds searched sources; it does
                # not invalidate evidence that already passed the same beat and
                # backend contract on a still-allowed source.  Treat that change
                # as a monotonic recall expansion so a non-deterministic refresh
                # cannot turn known usable capacity into a false shortage.
                monotonic_prior_by_beat[beat.beat_id] = prior
                monotonic_route_expansion_beat_ids.add(beat.beat_id)
            elif (
                self.visual_profile == OPTIMIZED_VISUAL_V1
                and backend_contract_unchanged
                and prior is not None
                and prior_pool_contract_matches_current_beat(
                    prior,
                    beat=beat,
                    corpus=self.corpus,
                )
                and any(
                    candidate.source_id in route.allowed_source_ids
                    for candidate in prior.accepted_candidates
                )
            ):
                # Planning may add a better source while dropping unrelated
                # members of an earlier broad route.  Preserve accepted rows
                # only from sources that remain explicitly allowed, after the
                # exact old query proves the beat/support contract unchanged.
                monotonic_prior_by_beat[beat.beat_id] = prior
                monotonic_route_reselection_beat_ids.add(beat.beat_id)
            effective_candidate_count = candidates_per_beat
            if route.minimum_distinct_source_count > 100:
                raise ValueError(
                    f"route {beat.beat_id} requires more than 100 distinct sources; "
                    "bounded production Top-K cannot represent that contract"
                )
            effective_candidate_count = max(
                effective_candidate_count,
                route.minimum_distinct_source_count,
            )
            if (
                prior is not None
                and (
                    prior.route_fingerprint == route.fingerprint
                    or beat.beat_id in monotonic_route_expansion_beat_ids
                )
                and (
                    (
                        refresh_beat_ids is not None
                        and beat.beat_id not in refresh_beat_ids
                    )
                    or prior.requested_candidate_count > candidates_per_beat
                )
            ):
                # Never shrink a compatible, already-qualified pool.  A deeper
                # retry caused by one uncovered beat must not invalidate every
                # other pool merely because top_k changed, and a later
                # evidence-capacity replan must not turn depth 15/20 results back
                # into fresh depth-10 model calls.  Preserve the stronger prior
                # query contract unless this exact beat is explicitly deepened.
                effective_candidate_count = prior.requested_candidate_count
            effective_candidate_count = max(
                effective_candidate_count,
                route.minimum_distinct_source_count,
            )
            query = MultiSourceRetrievalQuery(
                query_id=f"production_{beat.beat_id}",
                text=retrieval_text,
                top_k=effective_candidate_count,
                allowed_source_ids=route.allowed_source_ids,
                forbidden_source_ids=route.forbidden_source_ids,
            )
            queries_by_beat[beat.beat_id] = query
            graded_contextual_recheck = (
                prior is not None
                and _requires_graded_contextual_recheck(prior)
            )
            if (
                prior is not None
                and (
                    refresh_beat_ids is None
                    or beat.beat_id not in refresh_beat_ids
                )
                and not graded_contextual_recheck
                and prior.route_fingerprint == route.fingerprint
                and prior.query_fingerprint == query.fingerprint
                and prior.requested_candidate_count == effective_candidate_count
                and tuple(prior.searched_source_ids) == query.validate_corpus(self.corpus)
            ):
                reusable_by_beat[beat.beat_id] = prior
        source_results = self._retrieve_sources(
            candidates_per_beat,
            affected_beat_ids={
                beat.beat_id
                for beat in self.beats.beats
                if beat.beat_id not in reusable_by_beat
            },
        )
        pools: list[ProductionBeatCandidatePool] = []
        for beat in self.beats.beats:
            route = self.routing.require_route(beat.beat_id)
            query = queries_by_beat[beat.beat_id]
            if beat.beat_id in reusable_by_beat:
                pools.append(reusable_by_beat[beat.beat_id])
                continue
            searched = query.validate_corpus(self.corpus)
            eligible_rows: list[dict[str, Any]] = []
            rejected_records: list[ProductionSemanticCandidate] = []
            source_counts: dict[str, int] = {}
            for source_id in searched:
                eligible, rejected, count = source_results[source_id][beat.beat_id]
                source_counts[source_id] = count
                eligible_rows.extend(eligible)
                rejected_records.extend(rejected)
            eligible_rows.sort(
                key=lambda row: (
                    -float(row["score"]),
                    -float(row["narrative_fit"]),
                    -float(row["vlm_evidence"]),
                    str(row["source_id"]),
                    float(row["source_start"]),
                    str(row["qualified_shot_id"]),
                )
            )
            target_candidate_count = query.top_k
            current_gate_passing = {
                row["qualified_shot_id"]: self._candidate_from_eligible(
                    row,
                    status="accepted",
                    global_rank=index,
                )
                for index, row in enumerate(eligible_rows, 1)
            }
            prior = monotonic_prior_by_beat.get(beat.beat_id)
            retained_prior_ids: set[str] = set()
            if prior is not None:
                for candidate in prior.accepted_candidates:
                    if candidate.source_id not in route.allowed_source_ids:
                        continue
                    if candidate.qualified_shot_id not in current_gate_passing:
                        current_gate_passing[candidate.qualified_shot_id] = candidate
                        retained_prior_ids.add(candidate.qualified_shot_id)
            ordered_gate_passing = sorted(
                current_gate_passing.values(),
                key=lambda value: (
                    # Capacity must be monotonic across candidate-depth retries
                    # and audited route expansion.  Keep already-qualified rows
                    # inside the bounded Top-K before filling the remaining slots
                    # with newly retrieved evidence.
                    0
                    if self.visual_profile == OPTIMIZED_VISUAL_V1
                    and value.qualified_shot_id in retained_prior_ids
                    else 1,
                    -float(value.score),
                    -float(value.narrative_fit),
                    -float(value.vlm_evidence),
                    value.source_id,
                    value.source_start,
                    value.qualified_shot_id,
                ),
            )
            selected_gate_passing, diversity_reserved_ids = (
                _select_gate_passing_candidates(
                    ordered_gate_passing,
                    target_candidate_count=target_candidate_count,
                    minimum_distinct_source_count=(
                        route.minimum_distinct_source_count
                    ),
                    minimum_raw_clip_duration=(
                        self.minimum_clip_duration
                        + 2.0 * self.transition_buffer_seconds
                    ),
                )
            )
            naive_top_k_ids = {
                candidate.qualified_shot_id
                for candidate in ordered_gate_passing[:target_candidate_count]
            }
            accepted = [
                replace(
                    candidate,
                    candidate_status="accepted",
                    production_gate_passed=True,
                    rejection_reasons=(),
                    global_rank=index,
                    selection_reason=(
                        "retained prior gate-passing candidate under monotonic "
                        "candidate-depth or route expansion"
                        if candidate.qualified_shot_id in retained_prior_ids
                        else "best gate-passing candidate reserved for hard routed-source diversity"
                        if candidate.qualified_shot_id in diversity_reserved_ids
                        and candidate.qualified_shot_id not in naive_top_k_ids
                        else "highest eligible production score under explicit source route"
                    ),
                )
                for index, candidate in enumerate(
                    selected_gate_passing, 1
                )
            ]
            accepted_ids = {
                candidate.qualified_shot_id for candidate in selected_gate_passing
            }
            not_selected = [
                replace(
                    candidate,
                    candidate_status="not_selected",
                    production_gate_passed=True,
                    rejection_reasons=("eligible candidate outside global top-k",),
                    global_rank=None,
                    selection_reason="",
                )
                for candidate in ordered_gate_passing
                if candidate.qualified_shot_id not in accepted_ids
            ]
            gate_passing_ids = set(current_gate_passing)
            rejected_records = [
                candidate
                for candidate in rejected_records
                if candidate.qualified_shot_id not in gate_passing_ids
            ]
            rejected_records.sort(key=lambda value: (value.source_id, value.source_start, value.qualified_shot_id))
            candidates = tuple([*accepted, *not_selected, *rejected_records])
            pools.append(
                ProductionBeatCandidatePool(
                    beat_id=beat.beat_id,
                    route_fingerprint=route.fingerprint,
                    query_fingerprint=query.fingerprint,
                    requested_candidate_count=target_candidate_count,
                    searched_source_ids=searched,
                    source_candidate_counts=source_counts,
                    candidates=candidates,
                    insufficient_candidates=len(accepted) < target_candidate_count,
                )
            )
        result = ProductionBeatCandidatePoolSet(
            project_id=self.corpus.project_id,
            narrative_beats_fingerprint=narrative_beats_fingerprint(self.beats),
            corpus_fingerprint=self.corpus.fingerprint,
            routing_plan_fingerprint=self.routing.fingerprint,
            production_backend_fingerprint=self.backend_fingerprint,
            pools=tuple(pools),
        )
        result.validate_context(self.beats, self.routing, self.corpus)
        return result

    def _retrieve_sources(
        self,
        top_k: int,
        *,
        affected_beat_ids: set[str] | None = None,
    ) -> dict[
        str,
        dict[str, tuple[list[dict[str, Any]], list[ProductionSemanticCandidate], int]],
    ]:
        """Run independent per-source Sol transactions with bounded HTTP concurrency.

        A source owns its ranker, backend sessions/audit lists, cache directory and
        checkpoint directory.  Keeping the concurrency boundary here therefore
        permits multiple simultaneous source transactions without sharing mutable
        per-request state. Source transactions are coordination workers and may be
        deliberately oversubscribed relative to the Sol request limit so another
        source can enqueue ready work while a sibling crosses a local phase
        boundary. The shared physical request limiter remains authoritative for
        the number of concurrent Sol HTTP attempts. Submission uses a rolling
        window: after the first
        observed failure no additional source is started, already-running sources
        are allowed to finish their content-addressed checkpoints, and the lowest
        source ordinal failure is re-raised deterministically.
        """

        source_ids = sorted(self.rankers)
        if not source_ids:
            return {}
        worker_limit = min(self.max_concurrent_source_retrievals, len(source_ids))
        if worker_limit == 1:
            return self._retrieve_sources_serial(
                top_k,
                affected_beat_ids=affected_beat_ids,
                source_ids=source_ids,
            )

        completed: dict[
            str,
            dict[
                str,
                tuple[list[dict[str, Any]], list[ProductionSemanticCandidate], int],
            ],
        ] = {}
        failures: dict[int, Exception] = {}
        in_flight: dict[Future[Any], tuple[int, str]] = {}
        next_ordinal = 0

        def submit_one(executor: ThreadPoolExecutor, ordinal: int) -> None:
            source_id = source_ids[ordinal]
            future = executor.submit(
                self._retrieve_source_transaction,
                source_id,
                top_k,
                affected_beat_ids=affected_beat_ids,
            )
            in_flight[future] = (ordinal, source_id)

        with ThreadPoolExecutor(
            max_workers=worker_limit,
            thread_name_prefix="sol-source-retrieval",
        ) as executor:
            while next_ordinal < worker_limit:
                submit_one(executor, next_ordinal)
                next_ordinal += 1

            while in_flight and not failures:
                newly_done, _ = wait(tuple(in_flight), return_when=FIRST_COMPLETED)
                # Drain every completion already visible at this boundary before
                # deciding whether the rolling window may submit more work.
                done = set(newly_done)
                done.update(future for future in in_flight if future.done())
                for future in sorted(done, key=lambda item: in_flight[item][0]):
                    ordinal, source_id = in_flight.pop(future)
                    try:
                        completed[source_id] = future.result()
                    except CancelledError:
                        continue
                    except Exception as exc:
                        failures[ordinal] = exc
                if failures:
                    break
                while (
                    next_ordinal < len(source_ids)
                    and len(in_flight) < worker_limit
                ):
                    submit_one(executor, next_ordinal)
                    next_ordinal += 1

            if failures:
                # Do not submit replacements.  Cancel work which has not begun,
                # then let active Sol requests settle so their per-source caches
                # remain reusable on resume.
                for future in in_flight:
                    future.cancel()
                for future in sorted(
                    tuple(in_flight), key=lambda item: in_flight[item][0]
                ):
                    ordinal, source_id = in_flight[future]
                    try:
                        completed[source_id] = future.result()
                    except CancelledError:
                        continue
                    except Exception as exc:
                        failures[ordinal] = exc
                raise failures[min(failures)]

        return {source_id: completed[source_id] for source_id in source_ids}

    def _retrieve_source_transaction(
        self,
        source_id: str,
        top_k: int,
        *,
        affected_beat_ids: set[str] | None,
    ) -> dict[
        str,
        tuple[list[dict[str, Any]], list[ProductionSemanticCandidate], int],
    ]:
        return self._retrieve_sources_serial(
            top_k,
            affected_beat_ids=affected_beat_ids,
            source_ids=(source_id,),
        )[source_id]

    def _retrieve_sources_serial(
        self,
        top_k: int,
        *,
        affected_beat_ids: set[str] | None = None,
        source_ids: list[str] | tuple[str, ...] | None = None,
    ) -> dict[
        str,
        dict[str, tuple[list[dict[str, Any]], list[ProductionSemanticCandidate], int]],
    ]:
        results: dict[
            str,
            dict[str, tuple[list[dict[str, Any]], list[ProductionSemanticCandidate], int]],
        ] = {}
        active_source_ids = sorted(self.rankers) if source_ids is None else list(source_ids)
        for source_id in active_source_ids:
            bundle = next(
                value for value in self.corpus.bundles if value.source_id == source_id
            )
            ranker = self.rankers[source_id]
            catalog_payload = bundle.shot_catalog.to_dict()
            active_beats = [
                beat
                for beat in self.beats.beats
                if source_id in self.routing.require_route(beat.beat_id).allowed_source_ids
                and (
                    affected_beat_ids is None
                    or beat.beat_id in affected_beat_ids
                )
            ]
            if not active_beats:
                results[source_id] = {}
                continue
            beat_cache_keys = {
                beat.beat_id: self._source_beat_cache_key(
                    source_id=source_id,
                    bundle=bundle,
                    ranker=ranker,
                    beat=beat,
                    top_k=top_k,
                )
                for beat in active_beats
            }
            source_cache_key = fingerprint(
                {
                    "version": "production-source-retrieval-memory-checkpoint-v1",
                    "production_support_policy": _PRODUCTION_SOURCE_RETRIEVAL_POLICY_VERSION,
                    "source_id": source_id,
                    "transcript_fingerprint": bundle.transcript_fingerprint,
                    "shot_catalog_fingerprint": bundle.shot_catalog_fingerprint,
                    "narrative_beats_fingerprint": narrative_beats_fingerprint(self.beats),
                    "routing_plan_fingerprint": self.routing.fingerprint,
                    "backend_fingerprint": self.backend_fingerprint,
                    "user_instruction": self.user_instruction,
                    "top_k": top_k,
                    "affected_beat_ids": (
                        sorted(affected_beat_ids)
                        if affected_beat_ids is not None
                        else None
                    ),
                    "active_beat_ids": [beat.beat_id for beat in active_beats],
                }
            )
            memo = getattr(ranker, "_multi_source_completed_source_cache", None)
            if not isinstance(memo, dict):
                memo = {}
                setattr(ranker, "_multi_source_completed_source_cache", memo)
            cached_source_result = memo.get(source_cache_key)
            if isinstance(cached_source_result, dict):
                results[source_id] = copy.deepcopy(cached_source_result)
                continue
            cached_source_result = self._load_completed_source_checkpoint(
                ranker=ranker,
                source_id=source_id,
                source_cache_key=source_cache_key,
                expected_beat_ids={beat.beat_id for beat in active_beats},
            )
            if cached_source_result is not None:
                for beat in active_beats:
                    self._write_completed_beat_checkpoint(
                        ranker=ranker,
                        source_id=source_id,
                        beat_id=beat.beat_id,
                        beat_cache_key=beat_cache_keys[beat.beat_id],
                        source_result=cached_source_result[beat.beat_id],
                    )
                memo[source_cache_key] = copy.deepcopy(cached_source_result)
                results[source_id] = cached_source_result
                continue
            source_result: dict[
                str,
                tuple[list[dict[str, Any]], list[ProductionSemanticCandidate], int],
            ] = {}
            for beat in active_beats:
                restored = self._load_completed_beat_checkpoint(
                    ranker=ranker,
                    source_id=source_id,
                    beat_id=beat.beat_id,
                    beat_cache_key=beat_cache_keys[beat.beat_id],
                )
                if restored is not None:
                    source_result[beat.beat_id] = restored
            missing_beats = [
                beat for beat in active_beats if beat.beat_id not in source_result
            ]
            if not missing_beats:
                memo[source_cache_key] = copy.deepcopy(source_result)
                self._write_completed_source_checkpoint(
                    ranker=ranker,
                    source_id=source_id,
                    source_cache_key=source_cache_key,
                    source_result=source_result,
                )
                results[source_id] = source_result
                continue
            prepared_by_beat: dict[str, list[dict[str, Any]]] = {}
            rejected_by_beat: dict[str, list[dict[str, str]]] = {}
            queries: dict[str, dict[str, Any]] = {}
            for beat in missing_beats:
                context, prepared, hard_rejected = prepare_production_semantic_query(
                    bundle.transcript,
                    self.beats,
                    catalog_payload,
                    beat_id=beat.beat_id,
                    user_instruction=_semantic_instruction_for_beat(
                        self.user_instruction,
                        beat,
                        self.routing.require_route(beat.beat_id),
                    ),
                    config=ranker.config,
                    allow_source_reuse=True,
                )
                for row in prepared:
                    row["source_id"] = source_id
                prepared_by_beat[beat.beat_id] = prepared
                rejected_by_beat[beat.beat_id] = hard_rejected
                queries[beat.beat_id] = {
                    "query_context": context,
                    "candidates": prepared,
                }
            batch = ranker.rank_query_batch(
                beats=missing_beats,
                queries=queries,
                top_k=top_k,
                allow_empty=True,
                visual_batch_size_override=(
                    _TARGETED_VISUAL_BATCH_SIZE
                    if affected_beat_ids is not None
                    and len(affected_beat_ids) < len(self.beats.beats)
                    else None
                ),
            )
            computed_source_result = {
                beat.beat_id: self._convert_source_beat(
                    beat_id=beat.beat_id,
                    source_id=source_id,
                    bundle=bundle,
                    ranker=ranker,
                    catalog_payload=catalog_payload,
                    result=batch["beats"][beat.beat_id],
                    prepared=prepared_by_beat[beat.beat_id],
                    hard_rejected=rejected_by_beat[beat.beat_id],
                )
                for beat in missing_beats
            }
            for beat in missing_beats:
                value = computed_source_result[beat.beat_id]
                source_result[beat.beat_id] = value
                self._write_completed_beat_checkpoint(
                    ranker=ranker,
                    source_id=source_id,
                    beat_id=beat.beat_id,
                    beat_cache_key=beat_cache_keys[beat.beat_id],
                    source_result=value,
                )
            memo[source_cache_key] = copy.deepcopy(source_result)
            self._write_completed_source_checkpoint(
                ranker=ranker,
                source_id=source_id,
                source_cache_key=source_cache_key,
                source_result=source_result,
            )
            results[source_id] = source_result
        return results

    def _prior_pool_source_assets_compatible(
        self,
        pool: ProductionBeatCandidatePool,
        *,
        require_complete_source_evidence: bool,
        source_catalog_fingerprints: Mapping[str, str] | None = None,
    ) -> bool:
        try:
            bundles = {bundle.source_id: bundle for bundle in self.corpus.bundles}
            for source_id in pool.searched_source_ids:
                self.corpus.registry.require(source_id)
            observed_sources = {candidate.source_id for candidate in pool.candidates}
            if (
                require_complete_source_evidence
                and observed_sources != set(pool.searched_source_ids)
            ):
                # A zero-row source carries no catalog fingerprint in the old
                # pool, so it cannot be proven unchanged across a corpus-root
                # change. Recompute that pool rather than reuse an old absence.
                return False
            for candidate in pool.candidates:
                candidate.validate_corpus(self.corpus)
                bundle = bundles[candidate.source_id]
                if (
                    candidate.source_catalog_fingerprint
                    != (source_catalog_fingerprints[candidate.source_id]
                        if source_catalog_fingerprints is not None
                        else bundle.shot_catalog_fingerprint)
                    or candidate.expected_entity
                    != self.source_display_names[candidate.source_id]
                ):
                    return False
            return True
        except (KeyError, TypeError, ValueError):
            return False

    def _source_beat_cache_key(
        self,
        *,
        source_id: str,
        bundle: Any,
        ranker: SemanticCandidateRanker,
        beat: Any,
        top_k: int,
    ) -> str:
        route = self.routing.require_route(beat.beat_id)
        return fingerprint(
            {
                "version": _BEAT_RETRIEVAL_CONTRACT_VERSION,
                "production_support_policy": _PRODUCTION_SOURCE_RETRIEVAL_POLICY_VERSION,
                "source_id": source_id,
                "source_display_name": self.source_display_names[source_id],
                "transcript_fingerprint": bundle.transcript_fingerprint,
                "shot_catalog_fingerprint": bundle.shot_catalog_fingerprint,
                # Bind only this source's actual model/config identity. Adding
                # another source with the same backend must not invalidate
                # already verified results for this one.
                "ranker_identity": ranker.identity(),
                "semantic_instruction": _semantic_instruction_for_beat(
                    self.user_instruction,
                    beat,
                    route,
                ),
                "top_k": top_k,
                "beat": beat.to_dict(),
                # Retrieval for one source depends on the effective allowed
                # montage, not on audit rationale or newly forbidden sources
                # that were never candidates for this source.
                "route": {
                    "routing_mode": route.routing_mode,
                    "allowed_source_ids": list(route.allowed_source_ids),
                    "minimum_distinct_source_count": (
                        route.minimum_distinct_source_count
                    ),
                },
                # The semantic ranker now exposes only ordered narration text
                # as global context.  Reclassifying a different beat therefore
                # cannot invalidate this beat's verified candidates.
                "ordered_narrative_text": [
                    {"beat_id": row.beat_id, "text": row.text}
                    for row in self.beats.beats
                ],
            }
        )

    def _load_completed_beat_checkpoint(
        self,
        *,
        ranker: SemanticCandidateRanker,
        source_id: str,
        beat_id: str,
        beat_cache_key: str,
    ) -> tuple[list[dict[str, Any]], list[ProductionSemanticCandidate], int] | None:
        path = _completed_beat_checkpoint_path(ranker, beat_cache_key)
        if not path.is_file():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return None
            recorded_fingerprint = raw.get("fingerprint")
            unsigned = {key: value for key, value in raw.items() if key != "fingerprint"}
            if recorded_fingerprint != fingerprint(unsigned):
                return None
            if set(raw) != {
                "schema_version",
                "cache_key",
                "source_id",
                "beat_id",
                "result",
                "fingerprint",
            }:
                return None
            if (
                raw["schema_version"] != _COMPLETED_BEAT_CHECKPOINT_VERSION
                or raw["cache_key"] != beat_cache_key
                or raw["source_id"] != source_id
                or raw["beat_id"] != beat_id
                or not isinstance(raw["result"], dict)
            ):
                return None
            row = raw["result"]
            if set(row) != {"eligible", "rejected", "candidate_count"}:
                return None
            if not isinstance(row["eligible"], list) or not isinstance(row["rejected"], list):
                return None
            candidate_count = row["candidate_count"]
            if (
                isinstance(candidate_count, bool)
                or not isinstance(candidate_count, int)
                or candidate_count < len(row["eligible"])
            ):
                return None
            eligible: list[dict[str, Any]] = []
            for value in row["eligible"]:
                if not isinstance(value, dict) or value.get("source_id") != source_id:
                    return None
                candidate = self._candidate_from_eligible(
                    value,
                    status="accepted",
                    global_rank=1,
                )
                candidate.validate_corpus(self.corpus)
                eligible.append(copy.deepcopy(value))
            rejected: list[ProductionSemanticCandidate] = []
            for value in row["rejected"]:
                candidate = ProductionSemanticCandidate.from_dict(value)
                if candidate.source_id != source_id:
                    return None
                candidate.validate_corpus(self.corpus)
                rejected.append(candidate)
            return eligible, rejected, candidate_count
        except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
            return None

    @staticmethod
    def _write_completed_beat_checkpoint(
        *,
        ranker: SemanticCandidateRanker,
        source_id: str,
        beat_id: str,
        beat_cache_key: str,
        source_result: tuple[
            list[dict[str, Any]], list[ProductionSemanticCandidate], int
        ],
    ) -> None:
        eligible, rejected, candidate_count = source_result
        result = {
            "eligible": copy.deepcopy(eligible),
            "rejected": [candidate.to_dict() for candidate in rejected],
            "candidate_count": candidate_count,
        }
        unsigned = {
            "schema_version": _COMPLETED_BEAT_CHECKPOINT_VERSION,
            "cache_key": beat_cache_key,
            "source_id": source_id,
            "beat_id": beat_id,
            "result": result,
        }
        payload = {**unsigned, "fingerprint": fingerprint(unsigned)}
        try:
            _write_json_atomic(
                _completed_beat_checkpoint_path(ranker, beat_cache_key),
                payload,
            )
        except (OSError, TypeError, ValueError):
            return

    def _load_completed_source_checkpoint(
        self,
        *,
        ranker: SemanticCandidateRanker,
        source_id: str,
        source_cache_key: str,
        expected_beat_ids: set[str],
    ) -> dict[
        str,
        tuple[list[dict[str, Any]], list[ProductionSemanticCandidate], int],
    ] | None:
        path = _completed_source_checkpoint_path(ranker, source_cache_key)
        if not path.is_file():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return None
            recorded_fingerprint = raw.get("fingerprint")
            unsigned = {key: value for key, value in raw.items() if key != "fingerprint"}
            if recorded_fingerprint != fingerprint(unsigned):
                return None
            if set(raw) != {
                "schema_version",
                "cache_key",
                "source_id",
                "beats",
                "fingerprint",
            }:
                return None
            if (
                raw["schema_version"] != _COMPLETED_SOURCE_CHECKPOINT_VERSION
                or raw["cache_key"] != source_cache_key
                or raw["source_id"] != source_id
                or not isinstance(raw["beats"], dict)
                or set(raw["beats"]) != expected_beat_ids
            ):
                return None
            restored: dict[
                str,
                tuple[list[dict[str, Any]], list[ProductionSemanticCandidate], int],
            ] = {}
            for beat_id in sorted(expected_beat_ids):
                row = raw["beats"][beat_id]
                if not isinstance(row, dict) or set(row) != {
                    "eligible",
                    "rejected",
                    "candidate_count",
                }:
                    return None
                if not isinstance(row["eligible"], list) or not isinstance(row["rejected"], list):
                    return None
                candidate_count = row["candidate_count"]
                if (
                    isinstance(candidate_count, bool)
                    or not isinstance(candidate_count, int)
                    or candidate_count < len(row["eligible"])
                ):
                    return None
                eligible: list[dict[str, Any]] = []
                for value in row["eligible"]:
                    if not isinstance(value, dict) or value.get("source_id") != source_id:
                        return None
                    candidate = self._candidate_from_eligible(
                        value,
                        status="accepted",
                        global_rank=1,
                    )
                    candidate.validate_corpus(self.corpus)
                    eligible.append(copy.deepcopy(value))
                rejected: list[ProductionSemanticCandidate] = []
                for value in row["rejected"]:
                    candidate = ProductionSemanticCandidate.from_dict(value)
                    if candidate.source_id != source_id:
                        return None
                    candidate.validate_corpus(self.corpus)
                    rejected.append(candidate)
                restored[beat_id] = (eligible, rejected, candidate_count)
            return restored
        except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
            return None

    @staticmethod
    def _write_completed_source_checkpoint(
        *,
        ranker: SemanticCandidateRanker,
        source_id: str,
        source_cache_key: str,
        source_result: Mapping[
            str,
            tuple[list[dict[str, Any]], list[ProductionSemanticCandidate], int],
        ],
    ) -> None:
        beats: dict[str, dict[str, Any]] = {}
        for beat_id in sorted(source_result):
            eligible, rejected, candidate_count = source_result[beat_id]
            beats[beat_id] = {
                "eligible": copy.deepcopy(eligible),
                "rejected": [candidate.to_dict() for candidate in rejected],
                "candidate_count": candidate_count,
            }
        unsigned = {
            "schema_version": _COMPLETED_SOURCE_CHECKPOINT_VERSION,
            "cache_key": source_cache_key,
            "source_id": source_id,
            "beats": beats,
        }
        payload = {**unsigned, "fingerprint": fingerprint(unsigned)}
        try:
            _write_json_atomic(
                _completed_source_checkpoint_path(ranker, source_cache_key),
                payload,
            )
        except (OSError, TypeError, ValueError):
            # This checkpoint only removes reconstruction work after a process
            # restart. A filesystem/cache failure must not invalidate live,
            # already-qualified retrieval results.
            return

    def _convert_source_beat(
        self,
        *,
        beat_id: str,
        source_id: str,
        bundle: Any,
        ranker: SemanticCandidateRanker,
        catalog_payload: Mapping[str, Any],
        result: Mapping[str, Any],
        prepared: list[dict[str, Any]],
        hard_rejected: list[dict[str, str]],
    ) -> tuple[list[dict[str, Any]], list[ProductionSemanticCandidate], int]:
        shot_payloads = {str(value["shot_id"]): value for value in catalog_payload["shots"]}
        prepared_by_id = {str(row["shot_id"]): row for row in prepared}
        reject_reasons: dict[str, list[str]] = {}
        for row in hard_rejected:
            reject_reasons.setdefault(str(row["shot_id"]), []).append(str(row["reason"]))
        for field in ("llm_rejected_candidates", "vlm_rejected_candidates", "global_constraint_rejections"):
            for row in result.get(field, []):
                reject_reasons.setdefault(str(row["shot_id"]), []).append(str(row["reason"]))
        vlm_identity = fingerprint(ranker.identity()["vlm"])
        eligible: list[dict[str, Any]] = []
        ranked_ids: set[str] = set()
        for per_source_rank, row in enumerate(result.get("ranked_candidates", []), 1):
            shot_id = str(row["shot_id"])
            ranked_ids.add(shot_id)
            shot = self.corpus.require_shot(make_namespaced_id(source_id, shot_id))
            entity_status, entity_evidence = _entity_consistency(
                shot_payloads[shot_id],
                expected_source_id=source_id,
                display_names=self.source_display_names,
            )
            reasons: list[str] = []
            if entity_status == "mismatch":
                reasons.append("semantic/VLM catalog evidence identifies a conflicting source entity")
            base = prepared_by_id[shot_id]
            if reasons:
                reject_reasons.setdefault(shot_id, []).extend(reasons)
                continue
            eligible.append(
                {
                    "source_id": source_id, "shot_id": shot_id,
                    "qualified_shot_id": make_namespaced_id(source_id, shot_id),
                    "source_start": float(row["source_start"]), "source_end": float(row["source_end"]),
                    "shot_description": shot.visual_description,
                    "score": float(row["score"]),
                    "semantic_score": float(row["semantic_relevance"]),
                    "narrative_fit": float(row["narrative_fit"]),
                    "vlm_evidence": float(row["visual_evidence"]),
                    "quality_score": float(base["quality_score"]),
                    "entity_consistency": entity_status,
                    "expected_entity": self.source_display_names[source_id],
                    "observed_entity_evidence": entity_evidence,
                    "source_catalog_fingerprint": bundle.shot_catalog_fingerprint,
                    "vlm_cache_identity": vlm_identity,
                    "per_source_rank": per_source_rank,
                    "support_mode": str(row["support_mode"]),
                }
            )
        rejected: list[ProductionSemanticCandidate] = []
        for shot_id, reasons in sorted(reject_reasons.items()):
            shot = self.corpus.require_shot(make_namespaced_id(source_id, shot_id))
            prepared_row = prepared_by_id.get(shot_id)
            entity_status, evidence = _entity_consistency(
                shot_payloads[shot_id], expected_source_id=source_id, display_names=self.source_display_names
            )
            rejected.append(
                ProductionSemanticCandidate(
                    candidate_id=make_namespaced_id(source_id, shot_id),
                    qualified_shot_id=make_namespaced_id(source_id, shot_id),
                    source_id=source_id, shot_id=shot_id,
                    source_start=shot.start_time, source_end=shot.end_time,
                    shot_description=shot.visual_description,
                    score=None, semantic_score=None, narrative_fit=None, vlm_evidence=None,
                    quality_score=float(prepared_row["quality_score"]) if prepared_row is not None else 0.0,
                    entity_consistency=entity_status,
                    expected_entity=self.source_display_names[source_id],
                    observed_entity_evidence=evidence,
                    candidate_status="rejected", production_gate_passed=False,
                    rejection_reasons=tuple(dict.fromkeys(reasons)),
                    source_catalog_fingerprint=bundle.shot_catalog_fingerprint,
                    vlm_cache_identity=vlm_identity, per_source_rank=None, global_rank=None,
                    support_mode="unknown", selection_reason="",
                )
            )
        return eligible, rejected, len(prepared)

    @staticmethod
    def _candidate_from_eligible(
        row: Mapping[str, Any], *, status: str, global_rank: int | None
    ) -> ProductionSemanticCandidate:
        selected = status == "accepted"
        return ProductionSemanticCandidate(
            candidate_id=row["qualified_shot_id"], qualified_shot_id=row["qualified_shot_id"],
            source_id=row["source_id"], shot_id=row["shot_id"],
            source_start=row["source_start"], source_end=row["source_end"],
            shot_description=row["shot_description"], score=row["score"],
            semantic_score=row["semantic_score"], narrative_fit=row["narrative_fit"],
            vlm_evidence=row["vlm_evidence"], quality_score=row["quality_score"],
            entity_consistency=row["entity_consistency"], expected_entity=row["expected_entity"],
            observed_entity_evidence=tuple(row["observed_entity_evidence"]),
            candidate_status=status, production_gate_passed=True,
            rejection_reasons=() if selected else ("eligible candidate outside global top-k",),
            source_catalog_fingerprint=row["source_catalog_fingerprint"],
            vlm_cache_identity=row["vlm_cache_identity"],
            per_source_rank=row["per_source_rank"], global_rank=global_rank,
            support_mode=row["support_mode"],
            selection_reason=(
                "highest eligible production score under explicit source route"
                if selected else ""
            ),
        )


def _project_production_beat_retrieval_text(beat: Any, route: Any) -> str:
    """Bind support semantics that can change candidate legality into the query.

    The legacy projection intentionally omitted audit metadata, but support mode is
    not audit-only: changing direct evidence to contextual illustration changes
    which LLM/VLM results are legal. Include the contract only where contextual
    behavior materially differs, preserving compatible direct-evidence caches.
    """

    text = project_beat_retrieval_text(beat)
    contextual = beat.visual_support_requirement == "contextual_support_allowed"
    if not contextual:
        return text
    parts = [
        text,
        f"support contract: {_CONTEXTUAL_RETRIEVAL_CONTRACT_VERSION}",
        "contextual illustration is legal and must not be treated as direct proof",
        "required actions are narration hints only, not individual visual gates",
        "require same-subject identity, non-contradiction, and narrative fit",
    ]
    if route.minimum_distinct_source_count > 1:
        parts.append(
            "hard multi-source montage: each candidate may support one attributable "
            "company or clause; the final assignment must combine at least "
            f"{route.minimum_distinct_source_count} distinct routed sources"
        )
    elif route.routing_mode == "multi_source":
        parts.append(
            "multiple eligible source alternatives: one verified source may cover "
            "the beat; source diversity is not a hard requirement"
        )
    return " | ".join(parts)


def _prior_pool_contract_matches_route_expansion(
    prior: ProductionBeatCandidatePool,
    *,
    beat: Any,
    route: BeatSourceRoute,
    corpus: MultiSourceCorpus,
) -> bool:
    """Prove that ``route`` only widened the prior retrieval contract.

    A pool serializes its searched source domain and exact query fingerprint,
    but not the full route object that produced it.  Reconstruct that old query
    from the current beat plus the sources removed from today's forbidden set.
    This admits only a strict source superset with unchanged beat/support text;
    reroutes and rewritten beats continue to fail closed.
    """

    prior_sources = tuple(prior.searched_source_ids)
    prior_source_set = set(prior_sources)
    current_source_set = set(route.allowed_source_ids)
    if not prior_source_set or not prior_source_set < current_source_set:
        return False
    if route.minimum_distinct_source_count > len(prior_sources):
        return False
    if prior_source_set.intersection(route.forbidden_source_ids):
        return False
    if any(
        candidate.source_id not in prior_source_set
        for candidate in prior.accepted_candidates
    ):
        return False
    added_sources = current_source_set.difference(prior_source_set)
    source_order = {
        source.source_id: index for index, source in enumerate(corpus.registry.sources)
    }
    if not current_source_set.issubset(source_order):
        return False
    # Routes are allowed to omit an explicit forbidden complement.  Recovery
    # preserves that list while removing any newly allowed source, so the prior
    # query used either today's remaining forbidden set or that set plus the
    # newly added sources.  Accept only when one exact query fingerprint proves
    # which representation was serialized.
    forbidden_options = {
        tuple(
            sorted(set(route.forbidden_source_ids), key=source_order.__getitem__)
        ),
        tuple(
            sorted(
                set(route.forbidden_source_ids).union(added_sources),
                key=source_order.__getitem__,
            )
        ),
    }
    for inferred_forbidden in forbidden_options:
        inferred_prior_route = BeatSourceRoute(
            beat_id=route.beat_id,
            routing_mode="exclusive" if len(prior_sources) == 1 else "multi_source",
            allowed_source_ids=prior_sources,
            forbidden_source_ids=inferred_forbidden,
            minimum_distinct_source_count=(
                route.minimum_distinct_source_count
            ),
        )
        prior_query = MultiSourceRetrievalQuery(
            query_id=f"production_{route.beat_id}",
            text=_project_production_beat_retrieval_text(beat, inferred_prior_route),
            top_k=prior.requested_candidate_count,
            allowed_source_ids=inferred_prior_route.allowed_source_ids,
            forbidden_source_ids=inferred_prior_route.forbidden_source_ids,
        )
        if (
            prior.query_fingerprint == prior_query.fingerprint
            and tuple(prior.searched_source_ids)
            == prior_query.validate_corpus(corpus)
        ):
            return True
    return False


def prior_pool_contract_matches_current_beat(
    prior: ProductionBeatCandidatePool,
    *,
    beat: Any,
    corpus: MultiSourceCorpus,
) -> bool:
    """Prove that a prior pool was queried for today's exact beat contract.

    Planning may replace one routed source with another even though the old
    source already produced accepted shots.  The pool does not serialize the
    complete old route, but it does bind the searched source domain and exact
    retrieval-query fingerprint.  Reconstruct the normal route encodings and
    accept only an exact fingerprint match.  This proves beat/support identity;
    it does not automatically re-accept any old candidate under a new backend.
    """

    prior_sources = tuple(prior.searched_source_ids)
    if not prior_sources:
        return False
    source_order = {
        source.source_id: index
        for index, source in enumerate(corpus.registry.sources)
    }
    if not set(prior_sources).issubset(source_order):
        return False
    complement = tuple(
        source_id
        for source_id in source_order
        if source_id not in set(prior_sources)
    )
    # Planner routes normally serialize the full forbidden complement while
    # hand-authored and legacy routes commonly omit it.  Trying both remains
    # fail-closed because the stored query fingerprint must match exactly.
    forbidden_options = {(), complement}
    routing_mode = "exclusive" if len(prior_sources) == 1 else "multi_source"
    for minimum_distinct_source_count in range(1, len(prior_sources) + 1):
        for inferred_forbidden in forbidden_options:
            inferred_prior_route = BeatSourceRoute(
                beat_id=beat.beat_id,
                routing_mode=routing_mode,
                allowed_source_ids=prior_sources,
                forbidden_source_ids=inferred_forbidden,
                minimum_distinct_source_count=minimum_distinct_source_count,
            )
            prior_query = MultiSourceRetrievalQuery(
                query_id=f"production_{beat.beat_id}",
                text=_project_production_beat_retrieval_text(
                    beat, inferred_prior_route
                ),
                top_k=prior.requested_candidate_count,
                allowed_source_ids=inferred_prior_route.allowed_source_ids,
                forbidden_source_ids=inferred_prior_route.forbidden_source_ids,
            )
            if (
                prior.query_fingerprint == prior_query.fingerprint
                and tuple(prior.searched_source_ids)
                == prior_query.validate_corpus(corpus)
            ):
                return True
    return False


def _requires_graded_contextual_recheck(
    pool: ProductionBeatCandidatePool,
) -> bool:
    """Migrate only old empty pools that rejected a legitimate context mode.

    Pre-graded pools serialized all rejected candidates with support_mode=unknown,
    but retained the model-authored mode in the audit reason.  This narrow check
    lets an old zero-result factual beat be re-gated once under the new local
    policy without invalidating or reranking already useful sibling pools.
    """

    if pool.accepted_candidates:
        return False
    return any(
        "mode 'contextual_illustration'" in reason
        or 'mode "contextual_illustration"' in reason
        for candidate in pool.candidates
        for reason in candidate.rejection_reasons
    )


def _semantic_instruction_for_beat(instruction: str, beat: Any, route: Any) -> str:
    if beat.visual_support_requirement != "contextual_support_allowed":
        return instruction
    contextual_instruction = (
        instruction
        + " For this contextual-support beat, required_actions are narration hints, "
        "not item-by-item visual gates. Keep same-subject, identity-consistent, "
        "non-contradictory footage with genuine narrative fit even when those actions "
        "are not visible. Do not label it as direct proof."
    )
    if route.minimum_distinct_source_count <= 1:
        return contextual_instruction
    return (
        contextual_instruction
        + " For this explicitly hard multi-source contextual beat, evaluate each "
        "shot as one component of a montage. A candidate may be retained when it "
        "contextually supports one clearly attributable company or clause; do not "
        "require one shot to depict or prove every company in the narration. Keep "
        "wrong-company, contradiction, generic-topic, duplicate, and quality gates."
    )


def _completed_source_checkpoint_path(
    ranker: SemanticCandidateRanker,
    source_cache_key: str,
) -> Path:
    return (
        Path(ranker.artifact_root)
        / _COMPLETED_SOURCE_CHECKPOINT_DIR
        / f"{source_cache_key}.json"
    )


def _completed_beat_checkpoint_path(
    ranker: SemanticCandidateRanker,
    beat_cache_key: str,
) -> Path:
    return (
        Path(ranker.artifact_root)
        / _COMPLETED_BEAT_CHECKPOINT_DIR
        / beat_cache_key[:2]
        / f"{beat_cache_key}.json"
    )


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / (
        f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        for attempt in range(6):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt >= 5:
                    raise
                time.sleep(0.02 * (attempt + 1))
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def project_production_pools_for_assignment(
    production: ProductionBeatCandidatePoolSet,
    beats: NarrativeBeatDocument,
    routing: BeatSourceRoutingPlan,
    corpus: MultiSourceCorpus,
) -> BeatCandidatePoolSet:
    """Losslessly project only production-gate-passing top-k rows to the MVP solver."""

    production.validate_context(beats, routing, corpus)
    pools: list[BeatCandidatePool] = []
    for source_pool in production.pools:
        candidates = tuple(
            MultiSourceRetrievalCandidate(
                candidate_id=value.qualified_shot_id,
                qualified_shot_id=value.qualified_shot_id,
                source_id=value.source_id,
                shot_id=value.shot_id,
                source_start=value.source_start,
                source_end=value.source_end,
                score=float(value.score),
                semantic_score=float(value.score),
                rank=int(value.global_rank),
                per_source_rank=int(value.per_source_rank),
                retrieval_method=PRODUCTION_MULTI_SOURCE_RETRIEVAL_VERSION,
                source_catalog_fingerprint=value.source_catalog_fingerprint,
                query_fingerprint=source_pool.query_fingerprint,
            )
            for value in source_pool.accepted_candidates
        )
        pools.append(
            BeatCandidatePool(
                beat_id=source_pool.beat_id,
                route_fingerprint=source_pool.route_fingerprint,
                query_fingerprint=source_pool.query_fingerprint,
                retrieval_result_fingerprint=source_pool.fingerprint,
                requested_candidate_count=source_pool.requested_candidate_count,
                candidates=candidates,
                searched_source_ids=source_pool.searched_source_ids,
                source_candidate_counts=source_pool.source_candidate_counts,
            )
        )
    result = BeatCandidatePoolSet(
        project_id=production.project_id,
        narrative_beats_fingerprint=production.narrative_beats_fingerprint,
        corpus_fingerprint=production.corpus_fingerprint,
        routing_plan_fingerprint=production.routing_plan_fingerprint,
        retrieval_config_fingerprint=production.production_backend_fingerprint,
        pools=tuple(pools),
    )
    result.validate_context(
        beats,
        routing,
        corpus,
        expected_retrieval_config_fingerprint=production.production_backend_fingerprint,
    )
    return result


def _entity_consistency(
    shot: Mapping[str, Any],
    *,
    expected_source_id: str,
    display_names: Mapping[str, str],
) -> tuple[str, tuple[str, ...]]:
    entities = shot.get("entities") if isinstance(shot.get("entities"), Mapping) else {}
    visible = " ".join(
        [
            str(shot.get("visual_description") or ""),
            str(shot.get("ocr_text") or ""),
            *[str(item) for key in ("people", "objects", "locations") for item in entities.get(key, [])],
        ]
    ).casefold()
    matches = tuple(
        display_names[source_id]
        for source_id in sorted(display_names)
        if re.search(
            rf"(?<!\w){re.escape(display_names[source_id].casefold())}(?!\w)",
            visible,
        )
    )
    expected = display_names[expected_source_id]
    if expected in matches:
        return "match", matches
    conflicts = tuple(value for value in matches if value != expected)
    if conflicts:
        return "mismatch", conflicts
    return "unknown", ()


def _reject_fixture_retrieval_identity(identity: Mapping[str, Any], source_id: str) -> None:
    flattened = repr(identity).casefold()
    forbidden = ("hashing", "hash-embedding", "fixture-asr", "nullvisualanalyzer")
    if any(value in flattened for value in forbidden):
        raise ValueError(
            f"source {source_id} production semantic retrieval cannot use fixture/hash backend"
        )


def _require_live_identity(identity: Mapping[str, Any], source_id: str) -> None:
    for name in ("llm", "vlm"):
        value = identity.get(name)
        if not isinstance(value, Mapping):
            raise ValueError(f"source {source_id} production ranker lacks {name} identity")
        if value.get("credential_present") is not True or not value.get("model"):
            raise ValueError(
                f"source {source_id} production {name} backend is unavailable or uncredentialed"
            )
