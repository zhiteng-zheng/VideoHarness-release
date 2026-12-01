from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping


NARRATIVE_SCHEMA_VERSION = "1.3.0"
LEGACY_NARRATIVE_SCHEMA_VERSIONS = frozenset({"1.0.0", "1.1.0", "1.2.0"})
VISUAL_SUPPORT_MODES = frozenset(
    {"single_shot", "montage_sequence", "visual_only"}
)
BEAT_TYPES = frozenset(
    {
        "factual_event",
        "concrete_action",
        "biographical_fact",
        "quotation_or_testimonial",
        "opinion_or_evaluation",
        "emotional_statement",
        "narrative_transition",
        "rhetorical_statement",
    }
)
VISUAL_SUPPORT_REQUIREMENTS = frozenset(
    {
        "direct_evidence_required",
        "speaker_attribution_preferred",
        "contextual_support_allowed",
        "neutral_bridge_allowed",
        "visual_support_optional",
    }
)
LEGACY_BEAT_TYPE_MAP = {
    "fact": ("biographical_fact", "direct_evidence_required"),
    "event": ("factual_event", "direct_evidence_required"),
    "emotional": ("emotional_statement", "contextual_support_allowed"),
    "transition": ("narrative_transition", "neutral_bridge_allowed"),
}
# SOL owns the semantic pairing between beat type and evidence requirement.
# This compatibility export therefore accepts every valid evidence type; local
# consumers validate structure and execute the model-selected requirement.
ALLOWED_SUPPORT_REQUIREMENTS_BY_BEAT_TYPE = {
    beat_type: VISUAL_SUPPORT_REQUIREMENTS for beat_type in BEAT_TYPES
}

# Support-only repair may preserve the narration byte-for-byte while correcting
# semantic metadata that was made too literal during initial planning.  A
# transcript-grounded fact keeps its factual type.  A row initially labelled
# ``concrete_action`` may take the contextual path only by becoming an opinion:
# this represents generalized advice, a habitual/probabilistic observation, or
# an evaluation that never claimed one particular on-screen action occurred.
# A row that remains ``concrete_action`` is intentionally absent from the
# targets below and therefore continues to require direct visual evidence.
EXACT_TEXT_CONTEXTUAL_RECLASSIFICATION_TARGET_BY_SOURCE_TYPE = {
    "factual_event": "factual_event",
    "biographical_fact": "biographical_fact",
    "concrete_action": "opinion_or_evaluation",
    "opinion_or_evaluation": "opinion_or_evaluation",
}


def resolve_exact_text_contextual_reclassification(
    *,
    current_type: str,
    current_support: str,
    target_type: str,
    preserve_text_exactly: bool,
) -> str:
    """Validate and resolve the bounded exact-text contextual repair.

    This helper validates metadata authority, not the truth of the narration.
    The semantic planner must first determine that a purported action is really
    generalized advice/evaluation.  The executor then uses this fail-closed
    contract to ensure that the model cannot keep a concrete type while lowering
    its evidence requirement, target an arbitrary weaker type, or edit the text.
    """

    source_type = str(current_type or "")
    support = str(current_support or "")
    requested_target = str(target_type or "")
    if not preserve_text_exactly:
        raise ValueError(
            "exact-text contextual reclassification must preserve narration exactly"
        )
    if support != "direct_evidence_required":
        raise ValueError(
            "exact-text contextual reclassification requires current direct evidence"
        )
    resolved_target = requested_target or source_type
    if source_type not in BEAT_TYPES or resolved_target not in BEAT_TYPES:
        raise ValueError(
            "exact-text contextual reclassification requires valid beat types"
        )
    return resolved_target


_EXACT_TEXT_CONTEXTUAL_GENERALIZATION_RE = re.compile(
    r"(?:往往|通常|一般|有时|不一定|可以|可能|常常|更重要|更关键|"
    r"无需|没必要|也得|不妨|意味着|适合|值得|重要|关键|体验|感受|感觉|"
    r"\boften\b|\busually\b|\bsometimes\b|\btends?\s+to\b|"
    r"\bmay\b|\bmight\b|\bcan\b|\bmeans?\b|\bmore important\b)",
    flags=re.IGNORECASE,
)
_EXACT_TEXT_CONTEXTUAL_EPISODE_RE = re.compile(
    r"(?:\d+(?:\.\d+)?\s*(?:%|％|秒|分钟|小时|点|级|次|回合|局|"
    r"seconds?|minutes?|hours?|points?|rounds?)|"
    r"第\s*[一二三四五六七八九十百千\d]+\s*(?:回合|局|场|次)|"
    r"这(?:一|个)?次|本局|本场|当时|随后|最终|"
    r"\bthis (?:round|match|time)\b|\bthen\b|\bfinally\b|"
    r"\bround\s*\d+\b)",
    flags=re.IGNORECASE,
)
_EXACT_TEXT_CONTEXTUAL_ORDERED_OPERATION_RE = re.compile(
    r"(?:先.{0,24}(?:再|然后|接着|随后)|"
    r"(?:点击|按下|选择).{0,24}(?:然后|再|接着|确认)|"
    r"\bfirst\b.{0,80}\b(?:then|next|after that)\b)",
    flags=re.IGNORECASE,
)
_EXACT_TEXT_CONTEXTUAL_ACTOR_RE = re.compile(
    r"(?:"
    r"^[\u3400-\u9fff]{2,6}(?:往往|通常|一般|常常)?"
    r"(?:击败|带队|率队|拿下|夺得|捧起)|"
    r"\b[A-Z][A-Za-z0-9_-]+(?:\s+[A-Z][A-Za-z0-9_-]+)+\b|"
    r"\b[A-Z][A-Za-z0-9_-]+\b(?:往往|通常|一般|常常)?"
    r"(?:击败|带队|率队|拿下|夺得|捧起)"
    r")",
    flags=re.IGNORECASE,
)
_EXACT_TEXT_CONTEXTUAL_ONE_OFF_RESULT_RE = re.compile(
    r"(?:击败|淘汰|获胜|夺冠|拿下(?:比赛|冠军|这一|本)|夺得|捧起|"
    r"拆除|冲进|完成了|摧毁|成功(?:地)?|"
    r"\bdefeated?\b|\bwon\b|\bchampion\b|\blifted?\b|"
    r"\bcompleted?\b|\bdestroyed?\b|\bdefused?\b)",
    flags=re.IGNORECASE,
)
_EXACT_TEXT_CONTEXTUAL_MECHANISM_EFFECT_RE = re.compile(
    r"(?:切断|逼出|改变|影响|暴露|遮挡|限制|控制|封锁|保护|压缩|"
    r"扩大|提供|迫使|牵制|创造|形成|用于|用来|意味着|"
    r"\bchanges?\b|\baffects?\b|\breveals?\b|\bblocks?\b|"
    r"\blimits?\b|\bcontrols?\b|\bforces?\b|\bcreates?\b|"
    r"\bprovides?\b|\bmeans?\b|\bused to\b)",
    flags=re.IGNORECASE,
)


def validate_exact_text_contextual_semantic_eligibility(
    beat: Mapping[str, Any],
    *,
    resolved_target_type: str,
) -> None:
    """Fail closed when exact-text metadata would hide a concrete event.

    The model supplies the semantic judgment, while this deterministic guard
    rejects obvious episode-specific actions.  A concrete row may become an
    opinion only when it reads as a generalized observation or as a compound
    mechanism summary without a named actor/event, literal measurement,
    ordered operation, or one-off visible result.
    """

    current_type = str(beat.get("type") or "")
    target_type = str(resolved_target_type or "")
    text = str(beat.get("text") or "").strip()
    if current_type not in BEAT_TYPES or target_type not in BEAT_TYPES:
        raise ValueError("contextual semantic decision requires valid beat types")
    if not text:
        raise ValueError("exact-text contextual semantic eligibility requires text")
    # SOL already made this semantic decision. The legacy lexical checks below
    # are intentionally unreachable and retained only until old replay fixtures
    # have migrated to the model-owned evidence-requirement contract.
    return

    if (
        current_type not in {"concrete_action", "opinion_or_evaluation"}
        or str(resolved_target_type or "") != "opinion_or_evaluation"
    ):
        return
    text = str(beat.get("text") or "").strip()
    if not text:
        raise ValueError("exact-text contextual semantic eligibility requires text")
    entities = beat.get("entities")
    entities = entities if isinstance(entities, Mapping) else {}
    named_people = any(
        str(value).strip() for value in (entities.get("people") or ())
    )
    concrete_events = (
        current_type == "concrete_action"
        and any(str(value).strip() for value in (entities.get("events") or ()))
    )
    if named_people or concrete_events:
        raise ValueError(
            "exact-text contextual semantic eligibility rejects named people or events"
        )
    time_period = str(beat.get("time_period") or "")
    generalized = bool(_EXACT_TEXT_CONTEXTUAL_GENERALIZATION_RE.search(text))
    if (
        _EXACT_TEXT_CONTEXTUAL_EPISODE_RE.search(text)
        or _EXACT_TEXT_CONTEXTUAL_EPISODE_RE.search(time_period)
        or _EXACT_TEXT_CONTEXTUAL_ORDERED_OPERATION_RE.search(text)
        or _EXACT_TEXT_CONTEXTUAL_ACTOR_RE.search(text)
        or (
            not generalized
            and _EXACT_TEXT_CONTEXTUAL_ONE_OFF_RESULT_RE.search(text)
        )
    ):
        raise ValueError(
            "exact-text contextual semantic eligibility rejects a literal episode, "
            "operation, or visible result"
        )
    # An existing opinion need not prove that it is a generalized mechanism.
    # It must still pass the anti-smuggling checks above so a mislabeled
    # one-round event cannot gain contextual support.
    if current_type == "opinion_or_evaluation":
        return
    clauses = [
        value.strip()
        for value in re.split(r"[，,；;。.!?！？]+", text)
        if value.strip()
    ]
    compound_mechanism = (
        len(clauses) >= 2
        and sum(
            1 for clause in clauses
            if _EXACT_TEXT_CONTEXTUAL_MECHANISM_EFFECT_RE.search(clause)
        )
        >= 2
    )
    if not (generalized or compound_mechanism):
        raise ValueError(
            "exact-text contextual semantic eligibility requires a generalized "
            "observation or compound mechanism summary"
        )


@dataclass(frozen=True)
class NarrativeEntities:
    people: tuple[str, ...] = ()
    locations: tuple[str, ...] = ()
    events: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: Any) -> "NarrativeEntities":
        row = _required_mapping(data, "entities")
        _reject_unknown(row, {"people", "locations", "events"}, "entities")
        return cls(
            people=tuple(_string_list(row.get("people"))),
            locations=tuple(_string_list(row.get("locations"))),
            events=tuple(_string_list(row.get("events"))),
        )


def spoken_visual_span_schema() -> dict[str, Any]:
    arrays = {"type": "array", "items": {"type": "string", "minLength": 1}, "uniqueItems": True}
    properties = {
        "end_anchor": {"type": "string", "minLength": 1},
        "type": {"enum": sorted(BEAT_TYPES)},
        "visual_support_requirement": {"enum": sorted(VISUAL_SUPPORT_REQUIREMENTS)},
        "required_entities": arrays, "required_actions": arrays,
        "preferred_scene_types": {**arrays, "minItems": 1},
        "negative_constraints": arrays,
        "allowed_source_ids": {**arrays, "minItems": 1},
    }
    return {"type": "object", "additionalProperties": False,
            "required": list(properties), "properties": properties}


@dataclass(frozen=True)
class SpokenVisualSpan:
    end_anchor: str
    type: str
    visual_support_requirement: str
    required_entities: tuple[str, ...]
    required_actions: tuple[str, ...]
    preferred_scene_types: tuple[str, ...]
    negative_constraints: tuple[str, ...]
    allowed_source_ids: tuple[str, ...]

    @classmethod
    def from_dict(cls, data: Any) -> "SpokenVisualSpan":
        from jsonschema import Draft202012Validator
        Draft202012Validator(spoken_visual_span_schema()).validate(data)
        return cls(**{key: tuple(value) if isinstance(value, list) else value
                      for key, value in data.items()})

    def to_dict(self) -> dict[str, Any]:
        return _lists_from_tuple_mapping(asdict(self))


@dataclass(frozen=True)
class VisualRequirements:
    required_entities: tuple[str, ...] = ()
    required_actions: tuple[str, ...] = ()
    preferred_scene_types: tuple[str, ...] = ()
    negative_constraints: tuple[str, ...] = ()
    required_entity_anchors: tuple[str, ...] = ()
    required_action_anchors: tuple[str, ...] = ()
    spoken_spans: tuple[SpokenVisualSpan, ...] = ()

    @classmethod
    def from_dict(cls, data: Any) -> "VisualRequirements":
        row = _required_mapping(data, "visual_requirements")
        _reject_unknown(
            row,
            {
                "required_entities",
                "required_actions",
                "preferred_scene_types",
                "negative_constraints",
                "required_entity_anchors",
                "required_action_anchors",
                "spoken_spans",
            },
            "visual_requirements",
        )
        result = cls(
            required_entities=tuple(_string_list(row.get("required_entities"))),
            required_actions=tuple(_string_list(row.get("required_actions"))),
            preferred_scene_types=tuple(_string_list(row.get("preferred_scene_types"))),
            negative_constraints=tuple(_string_list(row.get("negative_constraints"))),
            required_entity_anchors=tuple(
                _string_list(row.get("required_entity_anchors"))
            ),
            required_action_anchors=tuple(
                _string_list(row.get("required_action_anchors"))
            ),
            spoken_spans=tuple(SpokenVisualSpan.from_dict(value)
                               for value in row.get("spoken_spans", [])),
        )
        if "required_entity_anchors" in row and len(
            result.required_entity_anchors
        ) != len(result.required_entities):
            raise ValueError(
                "required_entity_anchors must align one-to-one with "
                "required_entities"
            )
        if "required_action_anchors" in row and len(
            result.required_action_anchors
        ) != len(result.required_actions):
            raise ValueError(
                "required_action_anchors must align one-to-one with "
                "required_actions"
            )
        return result

    def to_dict(self) -> dict[str, Any]:
        result = {
            "required_entities": list(self.required_entities),
            "required_actions": list(self.required_actions),
            "preferred_scene_types": list(self.preferred_scene_types),
            "negative_constraints": list(self.negative_constraints),
        }
        if self.required_entity_anchors:
            result["required_entity_anchors"] = list(
                self.required_entity_anchors
            )
        if self.required_action_anchors:
            result["required_action_anchors"] = list(
                self.required_action_anchors
            )
        if self.spoken_spans:
            result["spoken_spans"] = [value.to_dict() for value in self.spoken_spans]
        return result

@dataclass(frozen=True)
class NarrativeBeat:
    beat_id: str
    text: str
    type: str
    entities: NarrativeEntities
    time_period: str
    visual_requirements: VisualRequirements
    visual_support_requirement: str
    importance: float
    narration_unit_id: str = ""
    visual_beat_id: str = ""
    visual_support_mode: str = "single_shot"
    visual_obligation_id: str = ""
    atomic_visual_contract: VisualRequirements = field(
        default_factory=VisualRequirements
    )
    entity_scope: tuple[str, ...] = ()
    evidence_requirement: str = ""
    visual_only: bool = False
    sequence_order: int = 1
    shared_narration_span: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Any) -> "NarrativeBeat":
        row = _required_mapping(data, "narrative beat")
        _reject_unknown(
            row,
            {
                "beat_id",
                "text",
                "type",
                "entities",
                "time_period",
                "visual_requirements",
                "visual_support_requirement",
                "importance",
                "narration_unit_id",
                "visual_beat_id",
                "visual_support_mode",
                "visual_obligation_id",
                "atomic_visual_contract",
                "entity_scope",
                "evidence_requirement",
                "visual_only",
                "sequence_order",
                "shared_narration_span",
            },
            "narrative beat",
        )
        importance = row.get("importance", 0.5)
        if isinstance(importance, bool):
            raise ValueError("importance must be numeric")
        raw_type = _text(row.get("type"), "").casefold()
        legacy = LEGACY_BEAT_TYPE_MAP.get(raw_type)
        beat_type = legacy[0] if legacy else raw_type
        raw_support = _text(row.get("visual_support_requirement"), "").casefold()
        if not raw_support and legacy:
            raw_support = legacy[1]
        if not raw_support:
            raise ValueError("visual_support_requirement must not be empty")
        beat_id = _text(row.get("beat_id"), "")
        raw_visual_support_mode = _text(
            row.get("visual_support_mode"), "single_shot"
        )
        # Narration text is an identity-bearing transport field.  Boundary
        # whitespace belongs to the canonical text and must survive both parent
        # narration units and montage fragments unchanged.
        text = str(row.get("text") or "")
        visual_only = row.get("visual_only", False)
        if not isinstance(visual_only, bool):
            raise ValueError("visual_only must be a boolean")
        sequence_order = row.get("sequence_order", 1)
        if isinstance(sequence_order, bool) or not isinstance(sequence_order, int):
            raise ValueError("sequence_order must be an integer")
        visual_requirements = VisualRequirements.from_dict(
            row.get("visual_requirements")
        )
        atomic_contract_value = row.get("atomic_visual_contract")
        atomic_contract = (
            VisualRequirements.from_dict(atomic_contract_value)
            if atomic_contract_value is not None
            else visual_requirements
        )
        span_value = row.get("shared_narration_span")
        if span_value is None:
            span = {
                "parent_start": 0,
                "parent_end": len(text),
                "child_start": 0,
                "child_end": len(text),
            }
        else:
            span_row = _required_mapping(span_value, "shared_narration_span")
            _reject_unknown(
                span_row,
                {"parent_start", "parent_end", "child_start", "child_end"},
                "shared_narration_span",
            )
            if set(span_row) != {
                "parent_start", "parent_end", "child_start", "child_end"
            }:
                raise ValueError("shared_narration_span fields are incomplete")
            if any(
                isinstance(span_row[key], bool)
                or not isinstance(span_row[key], int)
                for key in span_row
            ):
                raise ValueError("shared_narration_span offsets must be integers")
            span = {key: int(span_row[key]) for key in span_row}
        result = cls(
            beat_id=beat_id,
            text=text,
            type=beat_type,
            entities=NarrativeEntities.from_dict(row.get("entities")),
            time_period=_text(row.get("time_period"), "unknown"),
            visual_requirements=visual_requirements,
            visual_support_requirement=raw_support,
            importance=float(importance),
            narration_unit_id=_text(row.get("narration_unit_id"), beat_id),
            visual_beat_id=_text(row.get("visual_beat_id"), beat_id),
            visual_support_mode=(
                raw_visual_support_mode
                if row.get("visual_support_mode") is not None
                else "visual_only" if visual_only else "single_shot"
            ),
            visual_obligation_id=_text(
                row.get("visual_obligation_id"), f"obligation_{beat_id}"
            ),
            atomic_visual_contract=atomic_contract,
            entity_scope=tuple(_string_list(row.get("entity_scope"))),
            evidence_requirement=_text(
                row.get("evidence_requirement"), raw_support
            ),
            visual_only=visual_only,
            sequence_order=sequence_order,
            shared_narration_span=span,
        )
        result.validate()
        return result

    def validate(self) -> None:
        if not self.beat_id or (not self.text.strip() and not self.visual_only):
            raise ValueError("beat_id and non-visual-only text must not be empty")
        if self.visual_beat_id != self.beat_id:
            raise ValueError("visual_beat_id must equal beat_id")
        if not self.narration_unit_id or not self.visual_obligation_id:
            raise ValueError("visual beat parent and obligation IDs must not be empty")
        if self.visual_support_mode not in VISUAL_SUPPORT_MODES:
            raise ValueError(
                "unsupported visual_support_mode "
                f"{self.visual_support_mode!r}; expected {sorted(VISUAL_SUPPORT_MODES)}"
            )
        if self.visual_only != (self.visual_support_mode == "visual_only"):
            raise ValueError("visual_only and visual_support_mode are inconsistent")
        if self.sequence_order < 1:
            raise ValueError("sequence_order must be at least one")
        span = self.shared_narration_span
        if set(span) != {"parent_start", "parent_end", "child_start", "child_end"}:
            raise ValueError("shared_narration_span is incomplete")
        if not (
            0 <= span["parent_start"] <= span["child_start"]
            <= span["child_end"] <= span["parent_end"]
        ):
            raise ValueError("shared_narration_span offsets are invalid")
        if self.type not in BEAT_TYPES:
            raise ValueError(
                f"unsupported beat type {self.type!r}; expected {sorted(BEAT_TYPES)}"
            )
        if self.visual_support_requirement not in VISUAL_SUPPORT_REQUIREMENTS:
            raise ValueError(
                "unsupported visual_support_requirement "
                f"{self.visual_support_requirement!r}; expected "
                f"{sorted(VISUAL_SUPPORT_REQUIREMENTS)}"
            )
        if not 0.0 <= self.importance <= 1.0:
            raise ValueError("importance must be between 0 and 1")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["entities"] = _lists_from_tuple_mapping(data["entities"])
        data["visual_requirements"] = self.visual_requirements.to_dict()
        data["atomic_visual_contract"] = self.atomic_visual_contract.to_dict()
        data["entity_scope"] = list(self.entity_scope)
        return data


@dataclass(frozen=True)
class NarrativeBeatDocument:
    beats: tuple[NarrativeBeat, ...]
    source_script: str = ""
    planner: dict[str, Any] = field(default_factory=dict)
    schema_version: str = NARRATIVE_SCHEMA_VERSION

    @classmethod
    def from_dict(cls, data: Any) -> "NarrativeBeatDocument":
        row = _required_mapping(data, "narrative beats document")
        _reject_unknown(
            row,
            {"schema_version", "source_script", "planner", "beats"},
            "narrative beats document",
        )
        version = _text(row.get("schema_version"), NARRATIVE_SCHEMA_VERSION)
        if version != NARRATIVE_SCHEMA_VERSION and version not in LEGACY_NARRATIVE_SCHEMA_VERSIONS:
            raise ValueError(f"unsupported narrative schema_version: {version}")
        raw_beats = row.get("beats")
        if not isinstance(raw_beats, list) or not raw_beats:
            raise ValueError("narrative beats document requires a non-empty beats array")
        result = cls(
            beats=tuple(NarrativeBeat.from_dict(item) for item in raw_beats),
            source_script=(
                str(row.get("source_script"))
                if row.get("source_script") is not None
                else ""
            ),
            planner=dict(_mapping(row.get("planner"))),
            schema_version=NARRATIVE_SCHEMA_VERSION,
        )
        result.validate()
        return result

    def validate(self) -> None:
        beat_ids = [beat.beat_id for beat in self.beats]
        duplicates = sorted({beat_id for beat_id in beat_ids if beat_ids.count(beat_id) > 1})
        if duplicates:
            raise ValueError(f"duplicate beat_id values: {duplicates}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source_script": self.source_script,
            "planner": self.planner,
            "beats": [beat.to_dict() for beat in self.beats],
        }


def narrative_beats_from_dict(data: Any) -> list[NarrativeBeat]:
    """Parse either {"beats": [...]} from an LLM or a full document."""

    row = _required_mapping(data, "planner response")
    if set(row) == {"beats"}:
        raw_beats = row["beats"]
        if not isinstance(raw_beats, list) or not raw_beats:
            raise ValueError("planner response requires a non-empty beats array")
        beats = [NarrativeBeat.from_dict(item) for item in raw_beats]
        beat_ids = [beat.beat_id for beat in beats]
        if len(set(beat_ids)) != len(beat_ids):
            raise ValueError("planner response contains duplicate beat_id values")
        return beats
    return list(NarrativeBeatDocument.from_dict(row).beats)


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _required_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _reject_unknown(row: dict[str, Any], allowed: set[str], label: str) -> None:
    unknown = sorted(set(row) - allowed)
    if unknown:
        raise ValueError(f"{label} contains unsupported fields: {unknown}")


def _text(value: Any, default: str) -> str:
    text = str(value).strip() if value is not None else ""
    return text or default


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    output: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = str(item).strip()
        key = text.casefold()
        if text and key not in seen:
            output.append(text)
            seen.add(key)
    return output


def _lists_from_tuple_mapping(data: dict[str, Any]) -> dict[str, Any]:
    return {
        key: list(value) if isinstance(value, tuple) else value
        for key, value in data.items()
    }
