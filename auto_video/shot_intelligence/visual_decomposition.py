from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from auto_video.multi_source.editing.common import fingerprint
from auto_video.multi_source.editing.routing_schema import (
    BeatSourceRoute,
    BeatSourceRoutingPlan,
    SourceCardinalityGroup,
    narrative_beats_fingerprint,
)
from auto_video.narration_authority.authority import validate_audience_ready

from .narrative_schema import (
    NARRATIVE_SCHEMA_VERSION,
    NarrativeBeat,
    NarrativeBeatDocument,
)


VISUAL_DECOMPOSITION_VERSION = (
    "atomic-visual-contract-v22-complete-relational-spans"
)
_MONTAGE_LEVEL_ACTION = re.compile(
    r"(?:依次|并列|串联|切换|过渡|对照|轮流|分别|对应|逐一|各自|montage|sequence)",
    re.I,
)
_MONTAGE_LEVEL_CONSTRAINT = re.compile(
    r"(?:不得遗漏|全部|所有|每一|任一|整组|whole|all\s+of)", re.I
)
_MONTAGE_SCENE = re.compile(
    r"(?:蒙太奇|拼接|混剪|对照(?:剪辑)?|递进剪辑|montage|intercut|contrast)",
    re.I,
)
_COLLECTIVE_OR_DEICTIC_NARRATION = re.compile(
    r"(?:这|那)(?:些|几|[一二两三四五六七八九十百\d]+(?:个|类|处|地|站|项)?)"
    r"|(?:它|他|她)们|(?:上述|前述|以上|以下)(?:这些?)?"
    r"|每一(?:个|处|地|站|项|类)?|各(?:个|处|地|站|项|类|自)"
    r"|\b(?:these|those|they|them|each(?:\s+one)?|all\s+of\s+(?:them|these|those))\b",
    re.I,
)
_COMPOUND_NARRATION = re.compile(
    r"(?:、|分别|同时|既.{0,24}(?:又|也)|不仅.{0,24}(?:还|也)|"
    r"一方面.{0,24}另一方面)",
    re.I,
)
_MULTI_ENTITY_CONSTRAINT = re.compile(
    r"(?:不得遗漏|避免遗漏|任一|每一|单一.{0,8}(?:代替|代表)|"
    r"两地|多地|混作同一)",
    re.I,
)
_COLLECTIVE_RESULT_CLAUSE = re.compile(
    r"(?:让|使|令|共同|一起|连成|形成|构成|带来|成为|汇成|组合|交织|串联|整体|"
    r"\bcollectively\b|\btogether\b|\bcombine[sd]?\b|\bforms?\b|"
    r"\bcreates?\b)",
    re.I,
)


@dataclass(frozen=True)
class VisualDecompositionResult:
    beats: NarrativeBeatDocument
    routing: BeatSourceRoutingPlan
    report: dict[str, Any]

    @property
    def routes(self) -> tuple[BeatSourceRoute, ...]:
        """Compatibility projection for callers that only need route rows."""

        return self.routing.routes


def decompose_visual_beats(
    beats: NarrativeBeatDocument,
    routing: BeatSourceRoutingPlan,
) -> VisualDecompositionResult:
    """Project narration units into ordered, single-obligation visual beats.

    This operation does not alter narration prose.  Normally, a compound unit is
    split into contiguous text fragments whose concatenation is byte-for-byte
    equal to the parent unit.  A generic collective/deictic montage cannot safely
    bind unnamed obligations to invented text fragments, so its atomic children
    are visual-only and share the complete parent narration span.  The global
    solver receives ordinary atomic beat identities and its uniqueness/evidence
    constraints therefore remain unchanged.
    """

    if not isinstance(beats, NarrativeBeatDocument):
        raise TypeError("visual decomposition requires NarrativeBeatDocument")
    if not isinstance(routing, BeatSourceRoutingPlan):
        raise TypeError("visual decomposition requires BeatSourceRoutingPlan")
    expected_ids = {beat.beat_id for beat in beats.beats}
    if {route.beat_id for route in routing.routes} != expected_ids:
        raise ValueError("visual decomposition routing does not cover parent beats")

    narration_text = beats.source_script or "".join(
        beat.text for beat in beats.beats
    )
    audience = validate_audience_ready(narration_text)
    if not audience["gate_passed"]:
        raise ValueError(
            "visual decomposition requires audience-ready narration; "
            + "; ".join(audience["production_metadiscourse_hits"])
        )

    output_rows: list[dict[str, Any]] = []
    output_routes: list[BeatSourceRoute] = []
    source_cardinality_groups: list[SourceCardinalityGroup] = []
    normalized_single_shot_source_cardinality_parent_ids: set[str] = set()
    normalized_inferred_montage_source_cardinality_parent_ids: set[str] = set()
    normalized_contextual_support_parent_ids: set[str] = set()
    narration_level_collective_action_parent_ids: set[str] = set()
    mappings: list[dict[str, Any]] = []
    collective_shared_span_parent_ids: set[str] = set()
    for parent in beats.beats:
        parent_route = routing.require_route(parent.beat_id)
        try:
            _validate_declared_sol_narration_anchors(parent)
            declared_spans = parent.visual_requirements.spoken_spans
            collective_obligations = None
            if len(declared_spans) == 1 and _COLLECTIVE_OR_DEICTIC_NARRATION.search(parent.text):
                # Unnamed collective montages have no item-level spoken cuts.
                # Keep their established shared-parent visual-only semantics.
                try:
                    legacy_obligations = _atomic_obligations(parent)
                except ValueError:
                    legacy_obligations = []
                if len(legacy_obligations) > 1 and all(
                    row.get("_text_alignment_mode") == "collective_shared_span_visual_only"
                    for row in legacy_obligations
                ):
                    collective_obligations = legacy_obligations
                    declared_spans = ()
            if declared_spans:
                obligations, spans = _declared_spoken_span_contracts(parent, parent_route)
            else:
                obligations = collective_obligations or _atomic_obligations(parent)
            narration_level_collective_actions = tuple(
                dict.fromkeys(
                    action
                    for obligation in obligations
                    for action in obligation.get(
                        "_narration_level_collective_actions", ()
                    )
                )
            )
            if narration_level_collective_actions:
                narration_level_collective_action_parent_ids.add(parent.beat_id)
            collective_shared_span = bool(
                len(obligations) > 1
                and all(
                    obligation.get("_text_alignment_mode")
                    == "collective_shared_span_visual_only"
                    for obligation in obligations
                )
            )
            if collective_shared_span:
                collective_shared_span_parent_ids.add(parent.beat_id)
                spans = [(0, len(parent.text))] * len(obligations)
            elif not declared_spans:
                spans = _partition_text(parent.text, obligations)
        except ValueError as exc:
            raise ValueError(
                _parent_failure_message(parent, str(exc))
            ) from exc
        route_slices = (
            [tuple(obligation["_allowed_source_ids"]) for obligation in obligations]
            if declared_spans else _route_slices(parent_route, len(obligations))
        )
        montage = len(obligations) > 1
        effective_support_requirement = parent.visual_support_requirement
        if (
            montage
            and narration_level_collective_actions
            and effective_support_requirement == "direct_evidence_required"
        ):
            # The result clause is owned by the narration unit and is jointly
            # illustrated by the ordered child sequence.  Requiring each
            # ordinary child scene to prove the complete result clause recreates
            # the compound single-shot contract that decomposition removed.
            # Keep entity, route, quality, wrong-subject, uniqueness, and VLM
            # gates, but grade each child as contextual support for the shared
            # spoken result.
            effective_support_requirement = "contextual_support_allowed"
            normalized_contextual_support_parent_ids.add(parent.beat_id)
        if (
            montage
            and effective_support_requirement == "direct_evidence_required"
            and parent.type
            in {
                "opinion_or_evaluation",
                "emotional_statement",
                "narrative_transition",
                "rhetorical_statement",
            }
        ):
            # A subjective, rhetorical, or connective parent can be illustrated
            # honestly by several same-subject child shots without requiring
            # every shot to prove the complete narration-level judgment.  The
            # entity, route, VLM quality, and wrong-subject gates remain active.
            effective_support_requirement = "contextual_support_allowed"
            normalized_contextual_support_parent_ids.add(parent.beat_id)
        child_ids = tuple(
            f"{parent.beat_id}_v{index:02d}"
            for index in range(1, len(obligations) + 1)
        ) if montage else (parent.beat_id,)
        explicit_cross_source_montage = (
            montage
            and parent.visual_support_mode == "montage_sequence"
            and parent_route.minimum_distinct_source_count > 1
        )
        if explicit_cross_source_montage:
            if parent_route.minimum_distinct_source_count > len(child_ids):
                raise ValueError(
                    "parent montage minimum_distinct_source_count exceeds atomic "
                    f"child count; {_parent_identity(parent)}; refusing solver "
                    "downgrade"
                )
            source_cardinality_groups.append(
                SourceCardinalityGroup(
                    group_id=parent.narration_unit_id or parent.beat_id,
                    beat_ids=child_ids,
                    minimum_distinct_source_count=(
                        parent_route.minimum_distinct_source_count
                    ),
                    rationale=(
                        "Hard parent route source cardinality projected across "
                        "atomic visual children without positional source pairing."
                    ),
                )
            )
        elif montage and parent_route.minimum_distinct_source_count > 1:
            # Atomic entity children already enforce their own subject identity.
            # A route produced before decomposition may use source count as a
            # proxy for a list of subjects, but source files are provenance, not
            # visible semantics.  Keep the bounded source pool while treating
            # its members as alternatives unless the parent explicitly declared
            # a cross-source montage contract.
            normalized_inferred_montage_source_cardinality_parent_ids.add(
                parent.beat_id
            )
        atomic_route_minimum = parent_route.minimum_distinct_source_count
        if not montage and atomic_route_minimum > 1:
            # A single-shot visual obligation can consume exactly one source.
            # Multiple allowed sources are alternatives, not a requirement to
            # splice several source files into the same atomic beat.  Genuine
            # cross-source montage cardinality is preserved above as a group
            # spanning multiple child visual beats.
            atomic_route_minimum = 1
            normalized_single_shot_source_cardinality_parent_ids.add(
                parent.beat_id
            )
        for index, (obligation, span, allowed_sources) in enumerate(
            zip(obligations, spans, route_slices), start=1
        ):
            child_id = child_ids[index - 1]
            child_start, child_end = span
            # NarrativeBeat permits empty text for visual-only rows.  Keeping it
            # empty is important here: the atomic retrieval contract is the
            # visual query, while the complete spoken prose remains owned by the
            # parent narration unit and its shared span.
            child_text = (
                ""
                if collective_shared_span
                else parent.text[child_start:child_end]
            )
            child_visual_only = parent.visual_only or collective_shared_span
            child_type = obligation.get("_span_type") or (
                "opinion_or_evaluation"
                if (
                    collective_shared_span
                    and narration_level_collective_actions
                    and parent.type == "concrete_action"
                )
                else parent.type
            )
            contract = {
                "required_entities": list(obligation["required_entities"]),
                "required_actions": list(obligation["required_actions"]),
                "preferred_scene_types": list(obligation["preferred_scene_types"]),
                "negative_constraints": list(obligation["negative_constraints"]),
            }
            child_entities = {
                "people": [],
                "locations": list(obligation["entity_scope"]),
                "events": list(obligation["required_actions"]),
            }
            child_row = {
                **parent.to_dict(),
                "beat_id": child_id,
                "text": child_text,
                "type": child_type,
                "entities": child_entities,
                "visual_requirements": contract,
                "narration_unit_id": parent.narration_unit_id or parent.beat_id,
                "visual_beat_id": child_id,
                "visual_support_mode": (
                    "visual_only"
                    if child_visual_only
                    else "single_shot" if declared_spans
                    else "montage_sequence" if montage else "single_shot"
                ),
                "visual_obligation_id": f"{parent.beat_id}_obligation_{index:02d}",
                "atomic_visual_contract": contract,
                "entity_scope": list(obligation["entity_scope"]),
                "visual_support_requirement": obligation.get("_span_evidence") or effective_support_requirement,
                "evidence_requirement": obligation.get("_span_evidence") or effective_support_requirement,
                "visual_only": child_visual_only,
                "sequence_order": index,
                "shared_narration_span": {
                    "parent_start": 0,
                    "parent_end": len(parent.text),
                    "child_start": child_start,
                    "child_end": child_end,
                },
            }
            child = NarrativeBeat.from_dict(child_row)
            output_rows.append(child.to_dict())
            routing_mode = "exclusive" if len(allowed_sources) == 1 else "multi_source"
            output_routes.append(
                BeatSourceRoute(
                    beat_id=child_id,
                    routing_mode=routing_mode,
                    allowed_source_ids=tuple(allowed_sources),
                    forbidden_source_ids=tuple(
                        source_id
                        for source_id in (
                            *parent_route.allowed_source_ids,
                            *parent_route.forbidden_source_ids,
                        )
                        if source_id not in allowed_sources
                    ),
                    minimum_distinct_source_count=(
                        1
                        if montage
                        else atomic_route_minimum
                    ),
                    rationale=(
                        f"Atomic visual obligation {index}/{len(obligations)} projected "
                        f"from narration unit {parent.beat_id}; parent route: "
                        f"{parent_route.rationale}"
                    ),
                )
            )
            mappings.append(
                {
                    "narration_unit_id": (
                        parent.narration_unit_id or parent.beat_id
                    ),
                    "visual_beat_id": child_id,
                    "visual_support_mode": child.visual_support_mode,
                    "visual_obligation_id": child.visual_obligation_id,
                    "atomic_visual_contract": contract,
                    "entity_scope": list(child.entity_scope),
                    "evidence_requirement": child.evidence_requirement,
                    "visual_only": child.visual_only,
                    "sequence_order": child.sequence_order,
                    "shared_narration_span": dict(child.shared_narration_span),
                    "allowed_source_ids": list(allowed_sources),
                    "text_alignment_mode": str(
                        obligation.get(
                            "_text_alignment_mode", "single_obligation"
                        )
                    ),
                    "spoken_text_copied": not child_visual_only,
                    "source_order_pairing_inferred": False,
                    "parent_minimum_distinct_source_count": (
                        parent_route.minimum_distinct_source_count
                    ),
                    "atomic_minimum_distinct_source_count": (
                        1 if montage else atomic_route_minimum
                    ),
                    "parent_evidence_requirement": (
                        parent.visual_support_requirement
                    ),
                    "atomic_evidence_requirement": child.visual_support_requirement,
                    "parent_narration_type": parent.type,
                    "atomic_visual_type": child.type,
                    "narration_level_collective_actions": list(
                        narration_level_collective_actions
                    ),
                }
            )

    visual_document = NarrativeBeatDocument.from_dict(
        {
            "schema_version": NARRATIVE_SCHEMA_VERSION,
            "source_script": beats.source_script,
            "planner": {
                **dict(beats.planner),
                "visual_decomposition_version": VISUAL_DECOMPOSITION_VERSION,
                "parent_narrative_beats_fingerprint": fingerprint(beats.to_dict()),
            },
            "beats": output_rows,
        }
    )
    children_by_parent: dict[str, list[NarrativeBeat]] = {}
    for child in visual_document.beats:
        children_by_parent.setdefault(child.narration_unit_id, []).append(child)
    for parent in beats.beats:
        parent_id = parent.narration_unit_id or parent.beat_id
        children = children_by_parent.get(parent_id, [])
        if parent.beat_id in collective_shared_span_parent_ids:
            expected_span = {
                "parent_start": 0,
                "parent_end": len(parent.text),
                "child_start": 0,
                "child_end": len(parent.text),
            }
            if not children or any(
                child.text
                or not child.visual_only
                or child.shared_narration_span != expected_span
                for child in children
            ):
                raise ValueError(
                    "collective visual-only decomposition does not preserve the "
                    "complete shared parent narration span; "
                    + _parent_identity(parent)
                )
        elif "".join(child.text for child in children) != parent.text:
            raise ValueError(
                "visual decomposition duplicated or lost narration text; "
                + _parent_identity(parent)
            )
    visual_routing = BeatSourceRoutingPlan(
        project_id=routing.project_id,
        narrative_beats_fingerprint=narrative_beats_fingerprint(visual_document),
        corpus_fingerprint=routing.corpus_fingerprint,
        routes=tuple(output_routes),
        source_cardinality_groups=tuple(source_cardinality_groups),
    )
    report = {
        "schema_version": VISUAL_DECOMPOSITION_VERSION,
        "parent_narrative_beats_fingerprint": fingerprint(beats.to_dict()),
        "visual_beats_fingerprint": fingerprint(visual_document.to_dict()),
        "visual_routing_fingerprint": visual_routing.fingerprint,
        "narration_unit_count": len(beats.beats),
        "visual_beat_count": len(visual_document.beats),
        "one_to_one_required": False,
        "narration_roundtrip_exact": True,
        "collective_shared_span_visual_only_parent_count": len(
            collective_shared_span_parent_ids
        ),
        "solver_constraints_changed": bool(
            source_cardinality_groups
            or normalized_single_shot_source_cardinality_parent_ids
            or normalized_inferred_montage_source_cardinality_parent_ids
        ),
        "solver_constraint_projection": (
            "montage_group_and_single_shot_cardinality_normalization"
            if source_cardinality_groups
            and normalized_single_shot_source_cardinality_parent_ids
            else "parent_minimum_distinct_source_count_as_atomic_group"
            if source_cardinality_groups
            else "single_shot_source_pool_cardinality_normalized_to_one"
            if normalized_single_shot_source_cardinality_parent_ids
            or normalized_inferred_montage_source_cardinality_parent_ids
            else "ordinary_atomic_route_constraints_unchanged"
        ),
        "source_cardinality_group_count": len(source_cardinality_groups),
        "source_cardinality_groups": [
            value.to_dict() for value in source_cardinality_groups
        ],
        "normalized_single_shot_source_cardinality_parent_ids": sorted(
            normalized_single_shot_source_cardinality_parent_ids
        ),
        "normalized_inferred_montage_source_cardinality_parent_ids": sorted(
            normalized_inferred_montage_source_cardinality_parent_ids
        ),
        "evidence_threshold_changed": bool(
            normalized_contextual_support_parent_ids
        ),
        "normalized_contextual_support_parent_ids": sorted(
            normalized_contextual_support_parent_ids
        ),
        "narration_level_collective_action_parent_ids": sorted(
            narration_level_collective_action_parent_ids
        ),
        "source_route_projection": "preserve_parent_domain_no_positional_pairing",
        "source_order_pairing_inferred": False,
        "mappings": mappings,
    }
    report["fingerprint"] = fingerprint(report)
    return VisualDecompositionResult(
        beats=visual_document,
        routing=visual_routing,
        report=report,
    )


def _parent_identity(beat: NarrativeBeat) -> str:
    return (
        f"parent beat_id={beat.beat_id}; narration_unit_id="
        f"{beat.narration_unit_id or beat.beat_id}"
    )


def _parent_failure_message(beat: NarrativeBeat, message: str) -> str:
    return f"{message}; {_parent_identity(beat)}"


def _atomic_obligations(beat: NarrativeBeat) -> list[dict[str, Any]]:
    visual = beat.visual_requirements
    entities = list(visual.required_entities)
    raw_actions = list(visual.required_actions)
    entity_anchors = list(visual.required_entity_anchors)
    action_anchors = list(visual.required_action_anchors)
    cross_entity_actions = {
        value
        for value in raw_actions
        if _action_spans_multiple_entities(value, entities)
    }
    action_records = [
        (
            index,
            value,
            action_anchors[index] if index < len(action_anchors) else "",
        )
        for index, value in enumerate(raw_actions)
        if not _MONTAGE_LEVEL_ACTION.search(value)
        and value not in cross_entity_actions
    ]
    actions = [value for _, value, _ in action_records]
    scenes = [_atomic_scene_label(value) for value in visual.preferred_scene_types]
    negatives = [
        value
        for value in visual.negative_constraints
        if not _MONTAGE_LEVEL_CONSTRAINT.search(value)
    ]
    if _single_shot_action_governs_coordinated_entities(
        beat,
        entity_anchors=entity_anchors,
        action_anchors=action_anchors,
    ):
        # A verb phrase immediately followed by coordinated objects describes
        # one observable relation, not an action-only shot followed by one shot
        # per object.  Preserve the planner's explicit single-shot contract and
        # keep every entity/action gate on that one visual obligation.
        return [
            {
                "entity_scope": tuple(entities),
                "required_entities": tuple(entities),
                "required_actions": tuple(actions),
                "preferred_scene_types": tuple(scenes),
                "negative_constraints": tuple(negatives),
                "_text_alignment_mode": "single_obligation",
            }
        ]
    explicit_montage = beat.visual_support_mode == "montage_sequence" or bool(
        cross_entity_actions
    ) or any(
        _MONTAGE_LEVEL_ACTION.search(value) for value in raw_actions
    ) or any(_MONTAGE_SCENE.search(value) for value in visual.preferred_scene_types)
    initial_action_targets = [
        _action_entity_target(action, entities, beat=beat) for action in actions
    ]
    independently_observable_actions = {
        target for target in initial_action_targets if target is not None
    }
    positionally_independent_sol_action_count = sum(
        1
        for _, _, action_anchor in action_records
        if action_anchor
        and not any(
            _declared_sol_anchors_overlap(
                beat.text,
                action_anchor,
                entity_anchor,
            )
            for entity_anchor in entity_anchors
        )
    )
    direct_support = beat.visual_support_requirement in {
        "direct_evidence_required",
        "speaker_attribution_preferred",
    }
    strong_contextual_montage = (
        beat.visual_support_requirement == "contextual_support_allowed"
        and (
            explicit_montage
            or _entities_have_separate_clause_anchors(
                beat.text,
                entities=entities,
                entity_anchors=entity_anchors,
            )
            or (len(entities) >= 3 and len(scenes) >= 3)
            or (
                len(entities) > 1
                and len(scenes) > 1
                and _COMPOUND_NARRATION.search(beat.text) is not None
            )
            or any(_MULTI_ENTITY_CONSTRAINT.search(value) for value in negatives)
        )
    )
    entity_driven_atomic_decomposition = (
        len(entities) > 1
        and (
            explicit_montage
            or strong_contextual_montage
            or direct_support
            or (
                len(actions) > 1
                and len(independently_observable_actions) > 1
            )
            or (
                direct_support
                and bool(independently_observable_actions)
            )
        )
        and (
            direct_support
            or strong_contextual_montage
            or beat.visual_support_mode == "montage_sequence"
        )
    )
    needs_atomic_decomposition = (
        entity_driven_atomic_decomposition
        or (
            positionally_independent_sol_action_count > 0
            and len(entities) + positionally_independent_sol_action_count > 1
        )
    )
    if not needs_atomic_decomposition:
        return [
            {
                "entity_scope": tuple(entities),
                "required_entities": tuple(entities),
                "required_actions": tuple(actions),
                "preferred_scene_types": tuple(scenes),
                "negative_constraints": tuple(negatives),
                "_text_alignment_mode": "single_obligation",
            }
        ]

    shared_context, atomic_entities, atomic_entity_indexes = (
        _shared_parent_location_context(
        beat, entities
        )
    )
    obligations = [
        {
            "entity_scope": tuple(dict.fromkeys((*shared_context, entity))),
            "required_entities": (entity,),
            "required_actions": (),
            "preferred_scene_types": (),
            "negative_constraints": tuple(negatives),
            "_sol_narration_anchor": (
                entity_anchors[original_index]
                if original_index < len(entity_anchors)
                else ""
            ),
        }
        for entity, original_index in zip(
            atomic_entities, atomic_entity_indexes
        )
    ]
    if not obligations:
        obligations = [
            {
                "entity_scope": shared_context,
                "required_entities": (),
                "required_actions": (action,),
                "preferred_scene_types": (),
                "negative_constraints": tuple(negatives),
                "_sol_narration_anchor": action_anchor,
            }
            for _, action, action_anchor in action_records
        ]
        actions = []
        action_records = []

    action_targets = [
        _action_entity_target(action, atomic_entities, beat=beat)
        for action in actions
    ]
    narration_level_collective_actions: tuple[str, ...] = ()
    if (
        actions
        and all(target is None for target in action_targets)
        and _actions_describe_collective_montage_result(
            beat.text,
            atomic_entities,
            actions,
        )
    ):
        # Planner arrays do not establish entity/action ownership.  When every
        # entity is named first and the otherwise-unbound actions occur later as
        # one collective result clause, assigning action N to entity N invents
        # a single-shot proof contract that the narration never made.  Keep the
        # actions at narration-unit level and let the ordered entity shots
        # jointly illustrate the summary.  Each child retains the parent's
        # direct entity, route, quality, VLM, and uniqueness gates.
        narration_level_collective_actions = tuple(actions)
        actions = []
        action_records = []
        action_targets = []
    unmatched_legacy_actions: list[str] = []
    anchored_action_obligations: list[dict[str, Any]] = []
    for (_, action, action_anchor), target in zip(
        action_records,
        action_targets,
    ):
        action_is_colocated = False
        if action_anchor and target is not None:
            action_is_colocated = _declared_sol_anchors_overlap(
                beat.text,
                str(obligations[target].get("_sol_narration_anchor") or ""),
                action_anchor,
            )
        if target is not None and (not action_anchor or action_is_colocated):
            obligations[target]["required_actions"] = (
                *obligations[target]["required_actions"],
                action,
            )
        elif action_anchor:
            # A declared Sol action anchor is positional authority.  If it is
            # not co-located with the locally matched entity anchor, the action
            # is a separate visual obligation at its own narration position.
            # This also prevents a weak lexical match (for example Toronto in
            # Toronto Island) from transporting a late action to an early city
            # mention.
            anchored_action_obligations.append(
                {
                    "entity_scope": (
                        tuple(obligations[target]["entity_scope"])
                        if target is not None
                        else shared_context
                    ),
                    "required_entities": (),
                    "required_actions": (action,),
                    "preferred_scene_types": (),
                    "negative_constraints": tuple(negatives),
                    "_sol_narration_anchor": action_anchor,
                }
            )
        else:
            unmatched_legacy_actions.append(action)

    obligations.extend(anchored_action_obligations)

    # Historical plans without Sol action anchors retain their deterministic
    # compatibility behavior.  Anchored actions never enter this positional
    # fallback: they were already bound to their own declared narration span.
    obligations = _order_obligations_by_narration(
        beat.text,
        obligations,
        fail_on_incomplete=False,
    )
    still_unmatched: list[str] = []
    for action in unmatched_legacy_actions:
        available = next(
            (
                obligation
                for obligation in obligations
                if not obligation["required_actions"]
            ),
            None,
        )
        if available is None:
            still_unmatched.append(action)
            continue
        # Obligations have already been put in narration mention order.  Prefer
        # the first still-unclaimed narrated obligation over inventing an extra
        # action-only child when an action uses different vocabulary.
        available["required_actions"] = (action,)
    unmatched_legacy_actions = still_unmatched
    for action in unmatched_legacy_actions:
        obligations.append(
            {
                "entity_scope": shared_context,
                "required_entities": (),
                "required_actions": (action,),
                "preferred_scene_types": (),
                "negative_constraints": tuple(negatives),
                "_sol_narration_anchor": "",
            }
        )
    if narration_level_collective_actions:
        obligations = [dict(obligation) for obligation in obligations]
        for obligation in obligations:
            obligation["_narration_level_collective_actions"] = (
                narration_level_collective_actions
            )
            # The suffix describes the collection as a whole, so assigning its
            # acoustic/text span to the final entity would make that one child
            # carry most of the narration duration.  The atomic children are
            # instead visual-only sequence members sharing the complete parent
            # clock; canonical narration remains solely on the parent unit.
            obligation["_text_alignment_mode"] = (
                "collective_shared_span_visual_only"
            )
    for scene in scenes:
        target = _best_scene_obligation_target(
            scene,
            obligations,
            narration_text=beat.text,
        )
        if target is None:
            # Scene types are retrieval preferences, not evidence obligations.
            # Never attach an unrelated preference merely because planner lists
            # happen to have the same length.  A synonym rescue below requires
            # both a real narration anchor and a unique lexical relation to one
            # obligation.
            continue
        obligation = obligations[target]
        obligation["preferred_scene_types"] = (
            *obligation["preferred_scene_types"],
            scene,
        )
    if narration_level_collective_actions:
        return obligations
    if _collective_shared_span_visual_only_allowed(beat, obligations):
        result = [dict(obligation) for obligation in obligations]
        for obligation in result:
            obligation["_text_alignment_mode"] = (
                "collective_shared_span_visual_only"
            )
        return result
    return _order_obligations_by_narration(beat.text, obligations)


def _entities_have_separate_clause_anchors(
    text: str,
    *,
    entities: Sequence[str],
    entity_anchors: Sequence[str],
) -> bool:
    """Recognize independently narrated entity clauses in contextual prose.

    A single-shot contract cannot honestly identify two institutions when each
    is introduced in its own sentence.  Exact Sol anchors make that structure
    auditable, so project it to one visual obligation per entity without
    changing the narration or weakening any identity/evidence gate.
    """

    if len(entities) < 2 or len(entity_anchors) != len(entities):
        return False
    spans = [
        _unique_declared_sol_anchor_span(text, anchor)
        for anchor in entity_anchors
    ]
    if any(span is None for span in spans):
        return False
    ordered = sorted(span for span in spans if span is not None)
    if len(set(ordered)) != len(ordered):
        return False
    return all(
        re.search(r"[.!?。！？;；]", text[left[1] : right[0]]) is not None
        for left, right in zip(ordered, ordered[1:])
    )


def _single_shot_action_governs_coordinated_entities(
    beat: NarrativeBeat,
    *,
    entity_anchors: Sequence[str],
    action_anchors: Sequence[str],
) -> bool:
    """Recognize one anchored action applied to a coordinated entity list."""

    if (
        beat.visual_support_mode != "single_shot"
        or len(beat.visual_requirements.required_actions) != 1
        or len(beat.visual_requirements.required_entities) < 2
        or len(action_anchors) != 1
        or len(entity_anchors)
        != len(beat.visual_requirements.required_entities)
    ):
        return False
    text = beat.text
    action_anchor = action_anchors[0]
    action_span = _unique_declared_sol_anchor_span(text, action_anchor)
    if action_span is None:
        return False
    action_start, action_end = action_span
    entity_spans: list[tuple[int, int]] = []
    for anchor in entity_anchors:
        span = _unique_declared_sol_anchor_span(text, anchor)
        if span is None:
            return False
        entity_spans.append(span)
    if entity_spans != sorted(entity_spans):
        return False
    if entity_spans[0][0] < action_end:
        return False
    if text[action_end : entity_spans[0][0]].strip():
        return False
    coordinator = re.compile(
        r"^\s*(?:(?:,|、|，)?\s*(?:and|or|&|和|及|与|或)\s*)$",
        re.I,
    )
    for previous, current in zip(entity_spans, entity_spans[1:]):
        if not coordinator.fullmatch(text[previous[1] : current[0]]):
            return False
    return re.fullmatch(r"[\s.!?。！？,，;；:：]*", text[entity_spans[-1][1] :]) is not None


def _validate_declared_sol_narration_anchors(beat: NarrativeBeat) -> None:
    for anchor in (
        *beat.visual_requirements.required_entity_anchors,
        *beat.visual_requirements.required_action_anchors,
    ):
        if _unique_declared_sol_anchor_span(beat.text, anchor) is None:
            raise ValueError(
                "Sol narration anchor must be a unique verbatim substring; "
                f"anchor={anchor!r}; occurrence_count={beat.text.count(anchor)}"
            )


def _unique_declared_sol_anchor_span(
    text: str,
    anchor: str,
) -> tuple[int, int] | None:
    """Resolve one declared quote, canonicalizing only letter case.

    Structured providers occasionally preserve the right narration quote but
    capitalize it as though it began a sentence.  When the exact spelling is
    absent and exactly one case-insensitive occurrence exists, bind to the
    actual source-text span.  Ambiguous, missing, or otherwise rewritten
    anchors still fail closed.
    """

    value = str(anchor or "")
    if not value:
        return None
    exact_count = text.count(value)
    if exact_count == 1:
        start = text.find(value)
        return start, start + len(value)
    if exact_count != 0:
        return None
    matches = tuple(re.finditer(re.escape(value), text, flags=re.IGNORECASE))
    if len(matches) != 1:
        return None
    match = matches[0]
    return match.start(), match.end()


def _declared_sol_anchors_overlap(
    text: str,
    first: str,
    second: str,
) -> bool:
    return _overlapping_declared_sol_anchor_span(text, first, second) is not None


def _overlapping_declared_sol_anchor_span(
    text: str,
    first: str,
    second: str,
) -> tuple[int, int] | None:
    """Return the union of two co-located, unique Sol quote anchors."""

    left = str(first or "").strip()
    right = str(second or "").strip()
    if not left or not right:
        return None
    left_span = _unique_declared_sol_anchor_span(text, left)
    right_span = _unique_declared_sol_anchor_span(text, right)
    if left_span is None or right_span is None:
        return None
    if left_span[0] >= right_span[1] or right_span[0] >= left_span[1]:
        return None
    return min(left_span[0], right_span[0]), max(left_span[1], right_span[1])


def _action_spans_multiple_entities(
    action: str,
    entities: Sequence[str],
) -> bool:
    """Treat a relation between entities as montage structure, not shot proof."""

    normalized_action = _normalized_identity(action)
    if not normalized_action:
        return False
    anchored = {
        normalized
        for entity in entities
        if (normalized := _normalized_identity(entity))
        and normalized in normalized_action
    }
    return len(anchored) >= 2


def _actions_describe_collective_montage_result(
    text: str,
    entities: Sequence[str],
    actions: Sequence[str],
) -> bool:
    """Recognize an unbound result clause without positional action pairing.

    This is a structural rule rather than a travel-domain vocabulary rule.  It
    applies only when every entity and action has an exact narration anchor,
    every entity is introduced before every action, and the actions therefore
    describe the already named collection instead of one uniquely identifiable
    member.  Interleaved clauses such as ``shop, then eat`` remain ordinary
    atomic action contracts.
    """

    if len(entities) < 2 or not actions:
        return False
    entity_anchors = [
        _best_ordered_text_anchor(text, (entity,), start=0)
        for entity in entities
    ]
    action_anchors = [
        _best_ordered_text_anchor(text, (action,), start=0)
        for action in actions
    ]
    if any(anchor is None for anchor in (*entity_anchors, *action_anchors)):
        return False
    resolved_entities = [anchor for anchor in entity_anchors if anchor is not None]
    resolved_actions = [anchor for anchor in action_anchors if anchor is not None]
    if len(set(resolved_entities)) != len(resolved_entities):
        return False
    if len(set(resolved_actions)) != len(resolved_actions):
        return False
    last_entity_end = max(anchor[1] for anchor in resolved_entities)
    first_action_start = min(anchor[0] for anchor in resolved_actions)
    if first_action_start < last_entity_end:
        return False
    # Ordering alone is not enough: ``Alice and Bob lift the table`` is one
    # concrete group action.  Require an explicit result/combination cue around
    # the clause boundary before treating actions as a montage-level summary.
    clause_context = text[last_entity_end:]
    return _COLLECTIVE_RESULT_CLAUSE.search(clause_context) is not None


def _collective_shared_span_visual_only_allowed(
    beat: NarrativeBeat,
    obligations: Sequence[Mapping[str, Sequence[str]]],
) -> bool:
    """Allow unnamed collective montage members without inventing text spans.

    This is deliberately a narrow fallback, not a positional partition.  The
    narration must explicitly refer to a collection, the planner must explicitly
    request montage/intercut/contrast semantics, and the evidence class must be
    contextual or neutral.  Zero or one semantic anchor proves the prose is
    generic; two or more anchors remain governed by the ordinary lossless-order
    contract so contradictory or missing named members still fail closed.
    """

    if len(obligations) < 2:
        return False
    if beat.visual_support_requirement not in {
        "contextual_support_allowed",
        "neutral_bridge_allowed",
    }:
        return False
    if _COLLECTIVE_OR_DEICTIC_NARRATION.search(beat.text) is None:
        return False
    visual = beat.visual_requirements
    montage_semantics = (
        beat.visual_support_mode == "montage_sequence"
        or any(_MONTAGE_LEVEL_ACTION.search(value) for value in visual.required_actions)
        or any(_MONTAGE_SCENE.search(value) for value in visual.preferred_scene_types)
    )
    if not montage_semantics:
        return False
    anchors = [
        _obligation_text_anchor(beat.text, obligation)
        for obligation in obligations
    ]
    anchored_count = sum(anchor is not None for anchor in anchors)
    return anchored_count < len(obligations) and anchored_count <= 1


def _route_slices(route: BeatSourceRoute, count: int) -> list[tuple[str, ...]]:
    allowed = tuple(route.allowed_source_ids)
    # BeatSourceRoute normalizes allowed_source_ids into lexical source-ID order.
    # That order carries identity determinism, not a semantic entity/source
    # pairing.  Positional slicing could therefore route (for example) a Kyoto
    # obligation exclusively to a Tokyo source.  Preserve the exact bounded
    # parent domain on every child and let evidence validation establish which
    # allowed source actually supports the atomic obligation.  This neither
    # admits a parent-forbidden source nor fabricates a semantic pairing.
    return [allowed] * count


def _shared_parent_location_context(
    beat: NarrativeBeat,
    entities: Sequence[str],
) -> tuple[tuple[str, ...], list[str], list[int]]:
    """Carry one parent location as shared context for every atomic child.

    A sentence such as ``urban culture, traditional streets ... Tokyo`` has two
    observable obligations in one shared Tokyo context.  Treating ``Tokyo`` as
    a third shot obligation creates a redundant child and, worse, shifts the
    other contracts onto the wrong narration fragments.  The location remains
    shared context even when the planner did not repeat it in required entities.
    Multiple parent locations remain independent montage obligations.
    """

    parent_locations = tuple(beat.entities.locations)
    if len(parent_locations) != 1 or len(entities) < 2:
        return (), list(entities), list(range(len(entities)))
    parent_location = parent_locations[0]
    normalized_location = _normalized_identity(parent_location)
    matching = [
        index
        for index, entity in enumerate(entities)
        if _normalized_identity(entity) == normalized_location
    ]
    if len(matching) == 1:
        observable = [
            entity
            for index, entity in enumerate(entities)
            if index != matching[0]
        ]
        if len(observable) >= 2:
            return (
                (parent_location,),
                _strip_repeated_parent_location_prefixes(
                    parent_location,
                    observable,
                ),
                [
                    index
                    for index in range(len(entities))
                    if index != matching[0]
                ],
            )
    # The planner need not repeat its one parent location inside every visual
    # entity label. It is still identity-bearing context for every atomic child
    # (for example all three coast/ocean/culture obligations in Okinawa).
    return (
        (parent_location,),
        _strip_repeated_parent_location_prefixes(parent_location, entities),
        list(range(len(entities))),
    )


def _strip_repeated_parent_location_prefixes(
    parent_location: str,
    entities: Sequence[str],
) -> list[str]:
    """Remove a repeated shared location prefix from atomic display labels.

    A planner can emit labels such as ``Okinawa coast``, ``Okinawa ocean`` and
    ``Okinawa local culture`` even though Okinawa is already the sole parent
    location.  Keeping the repeated prefix in every atomic label makes all
    semantic anchors compete for the same location mention.  Strip it only
    when at least two labels contain that prefix and retain the parent location
    separately in every child ``entity_scope``.

    Exact location-only labels have no semantic suffix and are therefore never
    stripped.  The returned list also preserves order and cardinality; this is
    label normalization, not entity merging.
    """

    location = str(parent_location).strip()
    if not location:
        return list(entities)
    stripped: dict[int, str] = {}
    for index, entity in enumerate(entities):
        label = str(entity)
        candidate = label.lstrip()
        if not candidate.casefold().startswith(location.casefold()):
            continue
        remainder = candidate[len(location) :]
        if not remainder:
            # The parent location by itself remains an identity-bearing atomic
            # label when the existing shared-context rule cannot remove it.
            continue
        # Do not treat an ASCII word that merely begins with a location token
        # as a shared prefix (for example York -> Yorkshire).  CJK location
        # labels can naturally join their observable noun without a separator.
        if (
            location[-1].isascii()
            and location[-1].isalnum()
            and remainder[0].isascii()
            and remainder[0].isalnum()
        ):
            continue
        suffix = remainder.lstrip()
        suffix = re.sub(r"^(?:的|之|の)\s*", "", suffix, count=1)
        suffix = re.sub(r"^(?:['’]s)\s*", "", suffix, count=1, flags=re.I)
        suffix = suffix.lstrip("-\u2013\u2014_/:\uff1a ")
        if suffix:
            stripped[index] = suffix
    if len(stripped) < 2:
        return list(entities)
    return [stripped.get(index, str(entity)) for index, entity in enumerate(entities)]


def _normalized_identity(value: str) -> str:
    return "".join(
        re.findall(r"[\w\u3400-\u9fff]", str(value).casefold())
    )


def _order_obligations_by_narration(
    text: str,
    obligations: Sequence[dict[str, Any]],
    *,
    fail_on_incomplete: bool = True,
) -> list[dict[str, Any]]:
    """Bind atomic obligations to narration mention order, never planner order.

    Complete semantic anchoring is deterministically reordered. Incomplete
    anchoring may be retained only during the internal action-ownership pass,
    where a later action can supply the missing anchor. A final partial or
    unanchored contract fails closed rather than claiming evenly divided,
    unrelated narration fragments.
    """

    rows = [dict(obligation) for obligation in obligations]
    if len(rows) <= 1:
        if rows:
            rows[0]["_text_alignment_mode"] = "single_obligation"
        return rows
    anchors = [_obligation_text_anchor(text, obligation) for obligation in rows]
    anchored = [
        (index, anchor)
        for index, anchor in enumerate(anchors)
        if anchor is not None
    ]
    if len(anchored) == len(rows):
        ordered = sorted(
            zip(rows, anchors),
            key=lambda value: (value[1][0], value[1][1]),  # type: ignore[index]
        )
        ordered_anchors = [value[1] for value in ordered]
        overlapping = any(
            current[0] < previous[1]  # type: ignore[index]
            for previous, current in zip(ordered_anchors, ordered_anchors[1:])
        )
        if overlapping:
            resolved = (
                None
                if any(row.get("_sol_narration_anchor") for row in rows)
                else _legacy_nonoverlapping_anchors(text, rows)
            )
            if resolved is None:
                raise ValueError(
                    "atomic visual obligations have overlapping narration anchors; "
                    "refusing positional text binding"
                )
            ordered = sorted(zip(rows, resolved), key=lambda value: value[1])
            alignment_mode = "legacy_nonoverlapping_semantic_order"
        else:
            alignment_mode = "semantic_mention_order"
        result = [value[0] for value in ordered]
        for obligation, anchor in ordered:
            obligation["_resolved_text_anchor"] = anchor
            obligation["_text_alignment_mode"] = alignment_mode
        return result

    if len(anchored) >= 2:
        planner_anchor_starts = [anchor[0] for _, anchor in anchored]
        if planner_anchor_starts != sorted(planner_anchor_starts):
            raise ValueError(
                "atomic visual obligation narration alignment is partially "
                "resolved but contradicts planner list order; refusing "
                "positional text binding"
            )
    incomplete_mode = (
        "partial_semantic_order_uncontradicted"
        if anchored
        else "unanchored_lossless_order"
    )
    if fail_on_incomplete:
        raise ValueError(
            "atomic visual obligation narration alignment is "
            f"{incomplete_mode}; all montage obligations require "
            "non-overlapping semantic anchors; refusing positional text binding"
        )
    for obligation in rows:
        obligation["_text_alignment_mode"] = incomplete_mode
    return rows


def _obligation_text_anchor(
    text: str,
    obligation: Mapping[str, Any],
) -> tuple[int, int] | None:
    resolved = obligation.get("_resolved_text_anchor")
    if isinstance(resolved, tuple) and len(resolved) == 2:
        return int(resolved[0]), int(resolved[1])
    sol_anchor = str(obligation.get("_sol_narration_anchor") or "").strip()
    if sol_anchor:
        span = _unique_declared_sol_anchor_span(text, sol_anchor)
        if span is None:
            raise ValueError(
                "Sol narration anchor must be a unique verbatim substring; "
                f"anchor={sol_anchor!r}; occurrence_count={text.count(sol_anchor)}"
            )
        return span
    # Entity mention owns the obligation when available; actions and scene
    # labels are progressively weaker fallbacks and must not displace it merely
    # because their planner strings are longer.
    for field in (
        "required_entities",
        "required_actions",
        "preferred_scene_types",
    ):
        terms = tuple(
            str(value).strip()
            for value in obligation.get(field, ())
            if str(value).strip()
        )
        anchor = _best_ordered_text_anchor(text, terms, start=0)
        if anchor is not None:
            return anchor
    return None


def _legacy_nonoverlapping_anchors(
    text: str,
    obligations: Sequence[Mapping[str, Any]],
) -> list[tuple[int, int]] | None:
    """Narrow compatibility resolver for plans created before Sol anchors."""

    candidate_rows = [
        _legacy_anchor_candidates(text, obligation)
        for obligation in obligations
    ]
    owners: dict[tuple[int, int], set[int]] = {}
    for row_index, candidates in enumerate(candidate_rows):
        for candidate in candidates:
            owners.setdefault(candidate, set()).add(row_index)
    candidate_rows = [
        [candidate for candidate in candidates if len(owners[candidate]) == 1]
        for candidates in candidate_rows
    ]
    if any(not candidates for candidates in candidate_rows):
        return None

    selected: dict[int, tuple[int, int]] = {}
    row_order = sorted(range(len(candidate_rows)), key=lambda i: len(candidate_rows[i]))

    def search(position: int) -> bool:
        if position == len(row_order):
            return True
        row_index = row_order[position]
        for candidate in candidate_rows[row_index]:
            if any(
                candidate[0] < other[1] and other[0] < candidate[1]
                for other in selected.values()
            ):
                continue
            selected[row_index] = candidate
            if search(position + 1):
                return True
            del selected[row_index]
        return False

    if not search(0):
        return None
    return [selected[index] for index in range(len(obligations))]


def _legacy_anchor_candidates(
    text: str,
    obligation: Mapping[str, Any],
) -> list[tuple[int, int]]:
    for field in ("required_entities", "required_actions", "preferred_scene_types"):
        candidates: set[tuple[int, int]] = set()
        for raw in obligation.get(field, ()):
            term = "".join(re.findall(r"[\w\u3400-\u9fff]", str(raw)))
            minimum = 2 if any("\u3400" <= char <= "\u9fff" for char in term) else 4
            for width in range(len(term), minimum - 1, -1):
                for offset in range(len(term) - width + 1):
                    fragment = term[offset : offset + width]
                    cursor = 0
                    while (found := text.casefold().find(fragment.casefold(), cursor)) >= 0:
                        candidates.add((found, found + len(fragment)))
                        cursor = found + 1
        if candidates:
            maximal = [
                candidate
                for candidate in candidates
                if not any(
                    other[0] <= candidate[0]
                    and candidate[1] <= other[1]
                    and other != candidate
                    for other in candidates
                )
            ]
            return sorted(maximal, key=lambda value: (value[0] - value[1], value))
    return []


def _declared_span_has_separate_entity_clauses(
    text: str, entities: Sequence[str], anchors: Mapping[str, str],
) -> bool:
    """Do not cut an object's name out of its Planner-owned relational clause."""
    positions = []
    for entity in entities:
        anchor = anchors.get(entity)
        if not anchor or text.count(anchor) != 1:
            # Preserve the existing strict montage-anchor validation below.
            return True
        start = text.index(anchor)
        positions.append((start, start + len(anchor)))
    positions.sort()
    return all(
        re.search(r"[。！？.!?;；、，,]|\b(?:and|or|versus|while)\b|(?:以及|分别|和|与|及)",
                  text[left_end:right_start], re.I)
        for (_, left_end), (right_start, _) in zip(positions, positions[1:])
    )


def _declared_spoken_span_contracts(
    parent: NarrativeBeat, route: BeatSourceRoute,
) -> tuple[list[dict[str, Any]], list[tuple[int, int]]]:
    """Execute complete semantic spans supplied by the EXISTING Planner call.

    No second model, text rewriting, noun-position inference or footage-based
    boundary shifting occurs. Source subsets belong to the complete spoken
    span, not to whichever named entity happened to occur nearest its end.
    """
    obligations = []
    spans = []
    cursor = 0
    declared = parent.visual_requirements.spoken_spans
    for index, spec in enumerate(declared):
        anchor = _unique_declared_sol_anchor_span(parent.text, spec.end_anchor)
        if anchor is None or anchor[1] <= cursor or anchor[0] < cursor:
            raise ValueError("spoken span end anchor must be unique, verbatim and ordered")
        end = anchor[1]
        while end < len(parent.text) and parent.text[end].isspace():
            end += 1
        if index == len(declared) - 1 and end != len(parent.text):
            raise ValueError("model-owned spoken spans do not cover the entire narration unit")
        if not parent.text[cursor:end].strip():
            raise ValueError("model-owned spoken span contains no narration")
        if not set(spec.allowed_source_ids).issubset(route.allowed_source_ids):
            raise ValueError("spoken span route is outside the parent allowed-source contract")
        if set(spec.allowed_source_ids).intersection(route.forbidden_source_ids):
            raise ValueError("spoken span route contains a forbidden source")
        if parent.visual_support_requirement == "direct_evidence_required" and (
            spec.visual_support_requirement != "direct_evidence_required"
        ):
            raise ValueError("spoken span cannot weaken its parent's direct-evidence requirement")
        obligation = {
            "entity_scope": spec.required_entities,
            "required_entities": spec.required_entities,
            "required_actions": spec.required_actions,
            "preferred_scene_types": spec.preferred_scene_types,
            "negative_constraints": tuple(dict.fromkeys([
                *parent.visual_requirements.negative_constraints, *spec.negative_constraints,
            ])),
            "_allowed_source_ids": spec.allowed_source_ids,
            "_span_type": spec.type, "_span_evidence": spec.visual_support_requirement,
            "_text_alignment_mode": "planner_owned_complete_spoken_span",
        }
        if (parent.visual_support_mode == "montage_sequence" and len(spec.required_entities) > 1
                and not spec.required_actions
                and spec.visual_support_requirement == "contextual_support_allowed"
                and _declared_span_has_separate_entity_clauses(
                    parent.text[cursor:end], spec.required_entities,
                    dict(zip(parent.visual_requirements.required_entities,
                             parent.visual_requirements.required_entity_anchors)),
                )):
            anchors = dict(zip(parent.visual_requirements.required_entities,
                               parent.visual_requirements.required_entity_anchors))
            entities = spec.required_entities
            text = parent.text[cursor:end]
            if any(entity not in anchors or text.count(anchors[entity]) != 1 for entity in entities):
                raise ValueError("authorized subspan montage requires frozen unique entity anchors")
            atomic = [{**obligation, "entity_scope": (entity,), "required_entities": (entity,),
                       "required_entity_anchors": (anchors[entity],)} for entity in entities]
            partitions = _partition_text(text, atomic)
            spans.extend((cursor + start, cursor + stop) for start, stop in partitions)
            obligations.extend(atomic)
        else:
            spans.append((cursor, end))
            obligations.append(obligation)
        cursor = end
    return obligations, spans


def _partition_text(
    text: str,
    obligations: Sequence[Mapping[str, Sequence[str]]],
) -> list[tuple[int, int]]:
    count = len(obligations)
    if count <= 1:
        return [(0, len(text))]
    semantic = _semantic_obligation_spans(text, obligations)
    if semantic is not None:
        return semantic
    raise ValueError(
        "atomic visual obligation anchors cannot produce lossless ordered "
        "spans; refusing positional text partition"
    )


def _semantic_obligation_spans(
    text: str,
    obligations: Sequence[Mapping[str, Sequence[str]]],
) -> list[tuple[int, int]] | None:
    """Align ordered visual obligations to their narration phrases.

    Planner labels are often slightly more specific than the spoken wording
    (for example ``subtropical coast`` versus ``subtropical island scenery``).
    Longest shared substrings provide a deterministic, domain-neutral anchor.
    Missing, contradictory, or overlapping anchors fail closed instead of
    receiving positional spans.
    """

    anchors: list[tuple[int, int]] = []
    for obligation in obligations:
        anchor = _obligation_text_anchor(text, obligation)
        if anchor is None:
            return None
        anchors.append(anchor)
    if len(anchors) != len(obligations):
        return None
    if any(
        current[0] < previous[1]
        for previous, current in zip(anchors, anchors[1:])
    ):
        raise ValueError(
            "atomic visual obligation anchors contradict narration order; "
            "refusing positional text partition"
        )

    boundaries = [0]
    for index in range(1, len(anchors)):
        previous_end = anchors[index - 1][1]
        next_start = anchors[index][0]
        if next_start <= boundaries[-1] or next_start < previous_end:
            return None
        bridge = text[previous_end:next_start]
        separators = list(
            re.finditer(
                r"[\u3001\uFF0C,\uFF1B;]|(?:\u4ee5\u53ca|\u540c\u65f6|"
                r"\u5e76\u4e14|\u548c|\u4e0e|\u53ca|\u6216(?:\u8005)?)",
                bridge,
            )
        )
        boundary = (
            previous_end + separators[-1].end()
            if separators
            else next_start
        )
        while boundary < next_start and text[boundary].isspace():
            boundary += 1
        if boundary <= boundaries[-1] or boundary >= len(text):
            return None
        boundaries.append(boundary)
    boundaries.append(len(text))
    spans = list(zip(boundaries, boundaries[1:]))
    if any(start >= end for start, end in spans):
        return None
    return spans


def _best_ordered_text_anchor(
    text: str,
    terms: Sequence[str],
    *,
    start: int,
) -> tuple[int, int] | None:
    candidates: list[tuple[int, int, int]] = []
    suffix = text[start:]
    for term in terms:
        exact = suffix.find(term)
        if exact >= 0:
            absolute = start + exact
            candidates.append((len(term), absolute, absolute + len(term)))
        normalized = "".join(re.findall(r"[\w\u3400-\u9fff]", term))
        minimum = 2 if any("\u3400" <= value <= "\u9fff" for value in normalized) else 4
        for width in range(len(normalized) - 1, minimum - 1, -1):
            found_for_width = False
            for offset in range(0, len(normalized) - width + 1):
                fragment = normalized[offset : offset + width]
                relative = suffix.casefold().find(fragment.casefold())
                if relative < 0:
                    continue
                absolute = start + relative
                candidates.append((width, absolute, absolute + len(fragment)))
                found_for_width = True
            if found_for_width:
                break
    if not candidates:
        return None
    _, anchor_start, anchor_end = min(
        candidates,
        key=lambda value: (-value[0], value[1], value[2]),
    )
    return anchor_start, anchor_end


def _atomic_scene_label(value: str) -> str:
    """Keep the observable scene while discarding sequence-level wording."""

    normalized = _MONTAGE_SCENE.sub("", value).strip(" -_/：:，,；;")
    return normalized or value


def _semantic_overlap(left: str, right: str) -> int:
    def shingles(value: str) -> set[str]:
        normalized = "".join(re.findall(r"[\w\u3400-\u9fff]", value.casefold()))
        return {
            normalized[index : index + 2]
            for index in range(max(0, len(normalized) - 1))
        }

    return 2 * len(shingles(left) & shingles(right))


_GENERIC_ALIGNMENT_HAN_STOP_CHARACTERS = frozenset(
    "的一是在有和与及或并把将从向为于个种类这那它们每各更最"
    "可会能让进行展示表现画面镜头场景活动体验环境方向地方城市"
    "日常选择"
)
_GENERIC_ALIGNMENT_WORD_STOPWORDS = frozenset(
    {
        "and", "or", "the", "this", "that", "these", "those", "with",
        "show", "shows", "scene", "visual", "activity", "experience",
    }
)


def _semantic_alignment_atoms(value: str) -> set[str]:
    """Return conservative lexical atoms for a unique synonym bridge.

    Bigram overlap remains the primary association rule.  Single Han content
    characters are admitted only by the guarded scene-to-obligation fallback:
    the scene label must also anchor a multi-character phrase in narration and
    must identify exactly one obligation.  Generic production/grammar atoms do
    not participate.
    """

    text = str(value).casefold()
    han = {
        character
        for character in text
        if "\u3400" <= character <= "\u9fff"
        and character not in _GENERIC_ALIGNMENT_HAN_STOP_CHARACTERS
    }
    words = {
        word
        for word in re.findall(r"[a-z0-9]+", text)
        if len(word) >= 3 and word not in _GENERIC_ALIGNMENT_WORD_STOPWORDS
    }
    return han | words


def _best_scene_obligation_target(
    scene: str,
    obligations: Sequence[Mapping[str, Sequence[str]]],
    *,
    narration_text: str,
) -> int | None:
    """Associate a scene preference without positional list pairing.

    Ordinary bigram matching is authoritative.  When everyday narration uses
    a shorter synonym (for example a scene label contains the spoken phrase but
    an action label does not), allow a fallback only if the scene itself has a
    real multi-character narration anchor and its content atoms select one and
    only one obligation.  A missing spoken obligation or an unrelated entity
    therefore remains unanchored and fails closed later.
    """

    labels = [
        " ".join(
            (
                *obligation.get("required_entities", ()),
                *obligation.get("required_actions", ()),
            )
        )
        for obligation in obligations
    ]
    primary = _best_entity_target(scene, labels)
    if primary is not None:
        return primary
    if _best_ordered_text_anchor(narration_text, (scene,), start=0) is None:
        return None
    scene_atoms = _semantic_alignment_atoms(scene)
    if not scene_atoms:
        return None
    scores = [
        len(scene_atoms & _semantic_alignment_atoms(label))
        for label in labels
    ]
    best = max(scores, default=0)
    if best <= 0 or scores.count(best) != 1:
        return None
    return scores.index(best)


def _best_entity_target(action: str, entities: Sequence[str]) -> int | None:
    scores = [_semantic_overlap(action, entity) if entity else 0 for entity in entities]
    if not scores or max(scores) < 2:
        return None
    return scores.index(max(scores))


def _action_entity_target(
    action: str,
    entities: Sequence[str],
    *,
    beat: NarrativeBeat,
) -> int | None:
    target = _best_entity_target(action, entities)
    if target is not None:
        return target

    # A short, naturally spoken action can name the observable entity with
    # different wording (for example ``逛街`` versus ``商业街区``).  Admit that
    # bridge only when the complete action is genuinely present in narration
    # and exactly one entity shares a non-generic content atom with it.  This
    # remains deliberately narrower than synonym inference: unrelated or
    # ambiguous one-character overlap fails closed.
    normalized_action = _normalized_identity(action)
    if (
        len(normalized_action) >= 2
        and _best_ordered_text_anchor(beat.text, (action,), start=0) is not None
    ):
        action_atoms = _semantic_alignment_atoms(action)
        atom_targets: list[int] = []
        for index, entity in enumerate(entities):
            shared_atoms = action_atoms & _semantic_alignment_atoms(entity)
            if not shared_atoms:
                continue
            normalized_entity = _normalized_identity(entity)
            sole_atom = next(iter(shared_atoms)) if len(shared_atoms) == 1 else ""
            if (
                len(shared_atoms) == 1
                and len(sole_atom) == 1
                and "\u3400" <= sole_atom <= "\u9fff"
                and len(normalized_entity) > 1
                and normalized_entity.startswith(sole_atom)
            ):
                # A lone initial Han character is too weak to establish word
                # sense (for example ``看海`` versus ``海鲜市场``).  Interior
                # atoms may still bridge compact Chinese action/object wording,
                # while ambiguity across multiple entities remains rejected.
                continue
            atom_targets.append(index)
        if len(atom_targets) == 1:
            return atom_targets[0]

    if not beat.entities.people:
        return None
    scores = [
        max(
            (_semantic_overlap(entity, person) for person in beat.entities.people),
            default=0,
        )
        for entity in entities
    ]
    if not scores or max(scores) < 2:
        return None
    return scores.index(max(scores))
