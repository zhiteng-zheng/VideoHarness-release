from __future__ import annotations

from auto_video.multi_source import MultiSourceCorpus
from auto_video.multi_source.retrieval import MultiSourceCandidateRetriever
from auto_video.multi_source.retrieval_schema import MultiSourceRetrievalQuery
from auto_video.shot_intelligence.narrative_schema import NarrativeBeat, NarrativeBeatDocument

from .routing_schema import (
    BeatCandidatePool,
    BeatCandidatePoolSet,
    BeatSourceRoutingPlan,
)


def project_beat_retrieval_text(beat: NarrativeBeat) -> str:
    """Project only narrative/visual semantics; routing audit text is deliberately absent."""

    if not isinstance(beat, NarrativeBeat):
        raise ValueError("beat retrieval projection requires NarrativeBeat")
    parts = [beat.text]
    is_atomic_montage_child = beat.visual_support_mode == "montage_sequence"
    entities = (
        tuple(beat.entity_scope)
        if is_atomic_montage_child
        else (*beat.entities.people, *beat.entities.locations, *beat.entities.events)
    )
    visual = (
        beat.atomic_visual_contract
        if beat.visual_obligation_id
        else beat.visual_requirements
    )
    if entities:
        parts.append("entities: " + ", ".join(entities))
    if visual.required_entities:
        parts.append("visual entities: " + ", ".join(visual.required_entities))
    if visual.required_actions:
        parts.append("actions: " + ", ".join(visual.required_actions))
    if visual.preferred_scene_types:
        parts.append("scenes: " + ", ".join(visual.preferred_scene_types))
    if beat.time_period and beat.time_period != "unknown":
        parts.append("time period: " + beat.time_period)
    if beat.entity_scope:
        parts.append("atomic entity scope: " + ", ".join(beat.entity_scope))
    if is_atomic_montage_child:
        parts.append(
            "atomic montage child: validate only this visual obligation, not the "
            "complete parent narration unit"
        )
    return " | ".join(part.strip() for part in parts if part.strip())


def build_beat_candidate_pool_set(
    beats: NarrativeBeatDocument,
    routing_plan: BeatSourceRoutingPlan,
    corpus: MultiSourceCorpus,
    retriever: MultiSourceCandidateRetriever,
    *,
    candidates_per_beat: int = 10,
) -> BeatCandidatePoolSet:
    if not isinstance(beats, NarrativeBeatDocument):
        raise ValueError("candidate pool builder requires NarrativeBeatDocument")
    routing_plan.validate_context(beats, corpus)
    if retriever.corpus.fingerprint != corpus.fingerprint:
        raise ValueError("candidate pool retriever uses a different corpus")
    pools: list[BeatCandidatePool] = []
    for beat in beats.beats:
        route = routing_plan.require_route(beat.beat_id)
        query = MultiSourceRetrievalQuery(
            query_id=f"retrieval_{beat.beat_id}",
            text=project_beat_retrieval_text(beat),
            top_k=candidates_per_beat,
            allowed_source_ids=route.allowed_source_ids,
            forbidden_source_ids=route.forbidden_source_ids,
        )
        result = retriever.retrieve(query)
        pool = BeatCandidatePool(
            beat_id=beat.beat_id,
            route_fingerprint=route.fingerprint,
            query_fingerprint=query.fingerprint,
            retrieval_result_fingerprint=result.fingerprint,
            requested_candidate_count=candidates_per_beat,
            candidates=result.candidates,
            searched_source_ids=result.searched_source_ids,
            source_candidate_counts=result.source_candidate_counts,
        )
        pool.validate_context(route, corpus)
        pools.append(pool)
    result = BeatCandidatePoolSet(
        project_id=corpus.project_id,
        narrative_beats_fingerprint=routing_plan.narrative_beats_fingerprint,
        corpus_fingerprint=corpus.fingerprint,
        routing_plan_fingerprint=routing_plan.fingerprint,
        retrieval_config_fingerprint=retriever.retrieval_config_fingerprint,
        pools=tuple(pools),
    )
    result.validate_context(
        beats, routing_plan, corpus,
        expected_retrieval_config_fingerprint=retriever.retrieval_config_fingerprint,
    )
    return result
