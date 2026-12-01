from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import Any, Mapping, Sequence

from auto_video.pipeline.pipeline_state import fingerprint


AUTHORITY_SCHEMA_VERSION = "1.8.0-defensive-scope-family-gate"
NARRATION_DURATION_TOLERANCE_RATIO = 0.30
PLANNING_REVISION_SCHEMA_VERSION = "narration-revision-request-v1"
WRITER_PATCH_SCHEMA_VERSION = "narration-writer-patchset-v2-stable-unit-scope"
FINALIZER_PATCH_SCHEMA_VERSION = "naturalness-finalizer-patchset-v2-stable-unit-scope"
ALLOWED_SCOPES = frozenset({"span", "unit", "chapter", "full_document"})
ALLOWED_PATCH_OPERATIONS = frozenset(
    {"replace_span", "insert_after", "delete_span", "merge_spans", "split_span"}
)
AUTHORITATIVE_WRITERS = frozenset({"Narration Writer", "Naturalness Finalizer"})
PLANNING_FORBIDDEN_FIELDS = frozenset(
    {
        "full_text", "script", "narration", "rewritten_script",
        "revised_full_text", "text", "complete_script", "final_text",
        "canonical_narration", "voiceover", "voice_over",
    }
)
PRODUCTION_META_RULES = (
    (
        "programme_duration_instruction",
        r"(?:接下来|下面|本片|本视频|这段(?:视频|成片|旁白)).{0,16}"
        r"(?:约|大约|大概)?(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百千万]+)"
        r"(?:秒|分钟)",
    ),
    ("requested_distribution_style", r"(?:主流|热门|常见).{0,8}短视频(?:风格|节奏|形式)?"),
    ("production_object_reference", r"这段(?:视频|成片|旁白|配音稿|稿子)"),
    (
        "shot_direction",
        r"(?:镜头|画面)(?:里|中|可以|应当|需要|展示|显示|切到|切换|安排|选择)",
    ),
    (
        "editorial_instruction",
        r"(?:剪辑|后期|选景|配音|字幕|渲染|制作)(?:时|中|前|后|阶段|人员)?"
        r".{0,28}(?:调整|安排|控制|分配|核验|素材密度|篇幅|时长|节奏|镜头)",
    ),
    (
        "deferred_visual_selection_instruction",
        r"(?:后续|稍后|正式(?:成稿|制作)?前)?(?:制作|选景)"
        r"(?:时|中|前|后)?[，,：:]?.{0,20}(?:需要|仍需|还要|继续|明确)"
        r".{0,20}(?:选景|落点|镜头|素材|地点|范围)",
    ),
    (
        "deferred_visual_selection_instruction",
        r"(?:需要|仍需|还要|继续).{0,20}(?:明确|决定|选择).{0,12}"
        r"(?:具体)?(?:选景|落点|镜头|素材|地点|范围)",
    ),
    (
        "writer_verification_instruction",
        r"(?:正式成稿|正式旁白|正式稿|写稿|成稿|选景)"
        r"(?:和|及|或)?(?:选景|制作)?前"
        r".{0,36}(?:逐项)?(?:核验|查证|确认)(?:来源|信息|数据|事实)?",
    ),
    (
        "evidence_ledger_instruction",
        r"(?:游客数量|排名|面积|年代|票价|开放时间|交通时长|最佳季节|遗产身份)"
        r"(?:、|，|和|及|或|与|等|\s){1,24}.*(?:属于|都是|均为)?"
        r"(?:需要|仍需|尚需|必须|应当)(?:逐项)?(?:核验|查证|确认)",
    ),
    (
        "unresolved_evidence_instruction",
        r"(?:这些|上述|相关|具体|事实|信息|数据|数字|说法|来源|细节)"
        r".{0,12}(?:仍需|尚需|需要|必须|应当)(?:逐项)?(?:核验|查证|确认)",
    ),
    (
        "evidence_qualification_instruction",
        r"(?:仍要|还要|需要|必须|应当).{0,10}(?:依据|通过|具备|有)"
        r".{0,20}(?:可靠|足够新|最新|权威).{0,12}(?:信息|资料|来源|证据)"
        r".{0,16}(?:判断|支持|核验|确认|结论)",
    ),
    (
        "unverified_content_policy",
        r"(?:而不是|避免|不要|不得).{0,12}(?:堆砌|罗列|列出|加入|讲述)"
        r".{0,16}(?:尚未|未经|仍未)(?:核验|查证|确认)",
    ),
    (
        "narration_outline_instruction",
        r"(?:重点在于|还要|需要|应当|这一部分要)(?:先)?(?:说明|介绍|呈现)"
        r".{0,36}(?:为何|能够|内容|体验|适合|偏好|代表性)",
    ),
    (
        "authoring_role_instruction",
        r"(?:这一段|本段|这部分|此处)(?:应当|应该|需要|必须|要|可以|可)"
        r".{0,28}(?:写|说明|呈现|控制|保持|删除|合并|调整|核验|查证|成稿|"
        r"旁白|镜头|素材|时长|语言|节奏|篇幅)",
    ),
    (
        "workflow_instruction",
        r"(?:制作流程|工作流|提示词|prompt|语言要求|时长要求|素材密度)"
        r".{0,24}(?:输入|输出|执行|遵循|限制|要求|调整|安排|控制|分配)",
    ),
    (
        "deferred_evidence_verification",
        r"(?:仍需|尚需|须|需要|有待|尚待)(?:另行|逐项)?"
        r"(?:核验|查证|确认)",
    ),
    (
        "defensive_scope_disclaimer",
        r"(?:不是|并非|不代表|不等于|而非).{0,28}"
        r"(?:权威)?(?:排名|榜单|前[一二三四五六七八九十\d]+)",
    ),
    (
        "defensive_scope_disclaimer",
        r"(?:这(?:不是|并非|不代表|不等于|远非)|"
        r"(?:这些|以上|所选|所述|这一站|这一段|"
        r"这个地点|这个城市|这个目的地|本片|本期|本视频).{0,6}"
        r"(?:不是|并非|不代表|不等于|远非)).{0,24}"
        r"(?:[^\s。！？]{0,16}的)?(?:全部|全貌|全景|完整图景|完整答案)",
    ),
    (
        "defensive_scope_disclaimer",
        r"(?:这|这些|以上|所选|所述|本片|本期|本视频)?.{0,16}"
        r"(?:只是|仅是|仅仅是|只能算|不过是).{0,18}"
        r"(?:一部分|一个侧面|一个切面|一个入口|一个样本|一个例子)",
    ),
    (
        "evidence_source_recitation",
        r"(?:核验|查证|确认).{0,16}(?:来源|机构|路径)|"
        r"(?:查询|核对|核验|查证|确认|来源|官网|官方网站).{0,56}"
        r"\b[A-Z]{2,}\b.{0,36}\b[A-Z]{2,}\b",
    ),
    ("internal_visual_contract", r"visual\s*beat|beat[_\s-]?\d+"),
    ("explicit_production_note", r"制作说明|配音时长|素材密度|提示词|prompt"),
)
# Kept as a public compatibility projection for callers that imported the old
# constant.  Validation below reports categorized matched excerpts, not regexes.
PRODUCTION_META_PATTERNS = tuple(pattern for _kind, pattern in PRODUCTION_META_RULES)
NARRATION_CLAIM_ROLES = frozenset({"spoken_claim", "production_constraint"})
_PRODUCTION_CONSTRAINT_EVIDENCE_REFS = frozenset(
    {"language", "style", "target_duration_seconds"}
)
_EDITORIAL_SCOPE_CONSTRAINT_PATTERNS = (
    r"(?:本片|本期|本视频|这些|所选|选取|选择).{0,64}"
    r"(?:不是|并非|不代表|不等于|而非).{0,40}"
    r"(?:排名|榜单|前[一二三四五六七八九十\d]+|完整|全部|唯一|权威)",
    r"(?:代表性|典型|切面|入口|示例).{0,48}"
    r"(?:不是|并非|不代表|不等于|而非).{0,40}"
    r"(?:排名|榜单|前[一二三四五六七八九十\d]+|完整|全部|唯一|权威)",
    r"(?:不是|并非|不代表|不等于|而非).{0,28}"
    r"(?:权威)?(?:排名|榜单|前[一二三四五六七八九十\d]+)",
    r"(?:this (?:episode|video)|the selected|these examples).{0,80}"
    r"(?:is not|are not|does not represent|rather than).{0,50}"
    r"(?:ranking|top\s*\d+|complete|comprehensive|authoritative)",
)
_EXPLICIT_SPOKEN_SCOPE_DISCLAIMER_PATTERNS = (
    r"(?:旁白|配音|口播|视频中|片中|向观众).{0,32}"
    r"(?:明确|专门)?(?:说明|声明|强调|提醒).{0,48}"
    r"(?:不是|并非|不代表|而非).{0,40}(?:排名|榜单|前[一二三四五六七八九十\d]+)",
    r"(?:voiceover|narration|in the video|to the audience).{0,50}"
    r"(?:state|say|explain|emphasize|disclose).{0,60}"
    r"(?:not a ranking|not the top\s*\d+|not authoritative)",
)
_GENERATED_PRODUCTION_ROLE_MISMATCH_PATTERNS = (
    # A content-contract model may accidentally label an instruction to the
    # director/editor as spoken prose.  These shapes describe production work,
    # not a fact the audience is required to hear.
    r"(?:章节|段落|本段|开场|结尾|脚本|旁白).{0,32}"
    r"(?:应|应该|须|需要|不得|避免|可).{0,40}"
    r"(?:视觉锚点|候选镜头|镜头|素材|呈现|区分|提示|核验|查证|表达|简化|混为一谈)",
    r"(?:可作为|用作|适合作为).{0,28}(?:章节|段落).{0,28}"
    r"(?:候选)?(?:视觉)?(?:锚点|镜头|素材)",
    r"(?:候选)?视觉锚点.{0,64}(?:另行|逐项|仍需|需要|须|必须)?"
    r"(?:核验|查证|确认)",
    r"(?:涉及|提到|写到).{0,40}(?:时|内容).{0,12}"
    r"(?:应|应该|须|需要|不得|避免).{0,64}"
    r"(?:表达|简化|娱乐化|符号化|核验|查证)",
    r"(?:chapter|section|paragraph|opening|ending|script|voiceover).{0,60}"
    r"(?:should|must|needs? to|do not|avoid).{0,70}"
    r"(?:visual anchor|shot|footage|edit|verify|fact[- ]check|wording|distinguish)",
    r"(?:candidate )?visual anchor.{0,80}(?:verify|fact[- ]check|confirm)",
)
_EXPLICIT_SPOKEN_META_INSTRUCTION_PATTERNS = (
    r"(?:旁白|配音|口播|视频中|片中|向观众).{0,40}"
    r"(?:明确)?(?:说明|提醒|强调|讲清|告诉|表达)",
    r"(?:voiceover|narration|in the video|to the audience).{0,60}"
    r"(?:state|say|explain|remind|emphasize|tell|disclose)",
)
_LEGACY_PRODUCTION_CONSTRAINT_PATTERNS = (
    "(?:\u6210\u7247|\u89c6\u9891|\u65c1\u767d|\u914d\u97f3\u7a3f).{0,24}"
    "(?:\u4e3b\u9898|\u65f6\u957f|\u8bed\u8a00|\u98ce\u683c|\u8282\u594f|\u7ed3\u6784|\u8981\u6c42)",
    "(?:\u6b63\u5f0f\u6210\u7a3f|\u6b63\u5f0f\u65c1\u767d|\u9009\u666f|\u526a\u8f91|\u7d20\u6750).{0,32}"
    "(?:\u524d|\u9636\u6bb5|\u65f6|\u8c03\u6574|\u5bc6\u5ea6|\u5206\u914d|\u6838\u9a8c)",
    "(?:\u5e94|\u5fc5\u987b|\u9700\u8981|\u4e0d\u5f97|\u907f\u514d).{0,40}"
    "(?:\u6765\u6e90|\u6838\u9a8c|\u672a\u7ecf\u6838\u9a8c|\u666f\u70b9\u6e05\u5355|\u526a\u8f91|\u9009\u666f)",
    "(?:\u4e3b\u6d41\u77ed\u89c6\u9891|\u7b80\u4f53\u4e2d\u6587\u914d\u97f3\u7a3f|\u76ee\u6807\u89c6\u9891\u65f6\u957f)",
)


class NarrationAuthorityError(ValueError):
    pass


def text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def requires_writer_owned_full_document_rewrite(value: str) -> bool:
    """Return whether UnifiedScript normalization requires Writer authority."""

    text = str(value)
    return bool(
        text != text.strip()
        or "\n" in text
        or "\r" in text
        or "  " in text
    )


def split_narration_contract_claims(
    rows: Sequence[Mapping[str, Any]],
    *,
    project_brief: str = "",
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
    """Separate audience-facing facts from production constraints.

    New contracts carry an explicit ``narration_role``. Historical and
    model-authored contracts can still contain role mistakes, so a narrow
    deterministic migration recognizes production-language requirements and
    metadiscourse even when they were mislabeled ``spoken_claim``. Those
    requirements remain Writer constraints; they are never counted as lines
    the audience must hear.
    """

    spoken: list[dict[str, Any]] = []
    constraints: list[dict[str, Any]] = []
    for value in rows:
        row = dict(value)
        role = str(row.get("narration_role") or "").strip()
        if role and role not in NARRATION_CLAIM_ROLES:
            raise NarrationAuthorityError(
                f"unsupported narration claim role: {role}"
            )
        if not role:
            refs = {
                str(ref).strip()
                for ref in row.get("evidence_refs", ())
                if str(ref).strip()
            }
            text = str(row.get("text") or "")
            is_constraint = bool(
                refs.intersection(_PRODUCTION_CONSTRAINT_EVIDENCE_REFS)
                or any(
                    re.search(pattern, text, re.I)
                    for pattern in _LEGACY_PRODUCTION_CONSTRAINT_PATTERNS
                )
            )
            role = "production_constraint" if is_constraint else "spoken_claim"
        if role == "spoken_claim":
            refs = tuple(
                str(ref).strip()
                for ref in row.get("evidence_refs", ())
                if str(ref).strip()
            )
            generated_scope_disclaimer = bool(
                row.get("evidence_status") == "authoring_model_unverified"
                and refs
                and all(ref.startswith("authoring_contract::") for ref in refs)
                and any(
                    re.search(pattern, str(row.get("text") or ""), re.I)
                    for pattern in _EDITORIAL_SCOPE_CONSTRAINT_PATTERNS
                )
            )
            explicitly_requested_as_spoken = any(
                re.search(pattern, str(project_brief or ""), re.I)
                for pattern in _EXPLICIT_SPOKEN_SCOPE_DISCLAIMER_PATTERNS
            )
            if generated_scope_disclaimer and not explicitly_requested_as_spoken:
                # The contract may forbid an unsupported ranking without making
                # the audience listen to a defensive selection disclaimer.
                role = "production_constraint"
            generated_production_instruction = bool(
                row.get("evidence_status") == "authoring_model_unverified"
                and any(
                    re.search(pattern, str(row.get("text") or ""), re.I)
                    for pattern in _GENERATED_PRODUCTION_ROLE_MISMATCH_PATTERNS
                )
            )
            explicitly_requested_meta_as_spoken = any(
                re.search(pattern, str(project_brief or ""), re.I)
                for pattern in _EXPLICIT_SPOKEN_META_INSTRUCTION_PATTERNS
            )
            if (
                generated_production_instruction
                and not explicitly_requested_meta_as_spoken
            ):
                # Do not force the Writer to recite chapter design, visual
                # anchors, evidence uncertainty, or wording instructions.  The
                # entire row remains available as a silent constraint, so no
                # production guidance is discarded or rewritten by this gate.
                role = "production_constraint"
        row["narration_role"] = role
        (constraints if role == "production_constraint" else spoken).append(row)
    return tuple(spoken), tuple(constraints)


def project_spoken_chapter_structure(
    chapters: Sequence[Mapping[str, Any]],
    spoken_claims: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], ...]:
    """Remove silent constraints from the Writer-facing chapter projection.

    Old authoring artifacts duplicated contract rows inside both ``fact_ids``
    and ``facts`` and sometimes paraphrased them again in ``continuity_role``.
    Merely fixing ``must_preserve_facts`` therefore left a second path by which
    production instructions could leak back into the voiceover.  This exact-ID
    projection keeps chapter order/title and audience facts, while replacing a
    continuity note that referenced any removed constraint with a neutral
    internal role.  It never rewrites narration prose.
    """

    spoken_by_id = {
        str(row.get("fact_id") or ""): str(row.get("text") or "")
        for row in spoken_claims
        if str(row.get("fact_id") or "")
    }
    projected: list[dict[str, Any]] = []
    for value in chapters:
        row = dict(value)
        raw_ids = [
            str(fact_id)
            for fact_id in row.get("fact_ids", ())
            if str(fact_id)
        ]
        if not raw_ids:
            projected.append(row)
            continue
        kept_ids = [fact_id for fact_id in raw_ids if fact_id in spoken_by_id]
        removed_constraint = len(kept_ids) != len(raw_ids)
        row["fact_ids"] = kept_ids
        row["facts"] = [spoken_by_id[fact_id] for fact_id in kept_ids]
        continuity_role = str(row.get("continuity_role") or "")
        continuity_repeats_scope_constraint = any(
            re.search(pattern, continuity_role, re.I)
            for pattern in _EDITORIAL_SCOPE_CONSTRAINT_PATTERNS
        )
        if removed_constraint or continuity_repeats_scope_constraint:
            # Historical continuity prose may repeat the removed instruction;
            # retaining it would defeat the role migration.  "development" is
            # an internal structural label, not audience-facing prose.
            row["continuity_role"] = "development"
        projected.append(row)
    return tuple(projected)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _strict_keys(row: Mapping[str, Any], expected: set[str], label: str) -> None:
    actual = set(row)
    if actual != expected:
        raise NarrationAuthorityError(
            f"{label} fields mismatch: missing={sorted(expected-actual)}, "
            f"unknown={sorted(actual-expected)}"
        )


def _strings(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise NarrationAuthorityError(f"{label} must be an array of strings")
    return tuple(value)


def narration_revision_request_schema() -> dict[str, Any]:
    fact_constraint = {
        "type": "object",
        "additionalProperties": False,
        "required": ["claim_id", "claim", "evidence_ids"],
        "properties": {
            "claim_id": {"type": "string", "minLength": 1},
            "claim": {"type": "string", "minLength": 1},
            "evidence_ids": {
                "type": "array", "items": {"type": "string", "minLength": 1},
                "uniqueItems": True,
            },
        },
    }
    properties: dict[str, Any] = {
        "request_id": {"type": "string", "minLength": 1},
        "parent_narration_id": {"type": "string", "minLength": 1},
        "parent_full_text_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
        "reason_kind": {"type": "string", "minLength": 1},
        "severity": {"enum": ["low", "medium", "high", "blocking"]},
        "scope": {"enum": sorted(ALLOWED_SCOPES)},
        "target_chapter_ids": {"type": "array", "items": {"type": "string"}, "uniqueItems": True},
        "target_unit_ids": {"type": "array", "items": {"type": "string"}, "uniqueItems": True},
        "target_claim_ids": {"type": "array", "items": {"type": "string"}, "uniqueItems": True},
        "evidence_ids": {"type": "array", "items": {"type": "string"}, "uniqueItems": True},
        "hard_constraints": {"type": "array", "items": {"type": "string"}},
        "duration_delta_required": {"type": "number"},
        "visual_capacity_issue": {
            "type": ["object", "null"],
            "additionalProperties": False,
            "required": [
                "issue_kind", "target_unit_ids", "shortage_seconds",
                "required_visual_properties", "diagnostic_ids",
            ],
            "properties": {
                "issue_kind": {"type": "string", "minLength": 1},
                "target_unit_ids": {
                    "type": "array", "items": {"type": "string"},
                    "uniqueItems": True,
                },
                "shortage_seconds": {"type": "number", "minimum": 0},
                "required_visual_properties": {
                    "type": "array", "items": {"type": "string"},
                },
                "diagnostic_ids": {
                    "type": "array", "items": {"type": "string"},
                    "uniqueItems": True,
                },
            },
        },
        "facts_to_preserve": {"type": "array", "items": fact_constraint},
        "facts_to_correct": {"type": "array", "items": fact_constraint},
        "facts_to_add": {"type": "array", "items": fact_constraint},
        "facts_to_remove": {"type": "array", "items": fact_constraint},
        "full_rewrite_requested": {"type": "boolean"},
        "failed_local_repair_attempts": {"type": "integer", "minimum": 0},
        "provenance": {
            "type": "object", "additionalProperties": False,
            "required": [
                "planning_component", "prompt_version", "input_fingerprint",
                "diagnostic_ids",
            ],
            "properties": {
                "planning_component": {"type": "string", "minLength": 1},
                "prompt_version": {"type": "string", "minLength": 1},
                "input_fingerprint": {"type": "string", "minLength": 1},
                "diagnostic_ids": {
                    "type": "array", "items": {"type": "string"},
                    "uniqueItems": True,
                },
            },
        },
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": PLANNING_REVISION_SCHEMA_VERSION,
        "type": "object",
        "additionalProperties": False,
        "properties": properties,
        "required": list(properties),
    }


@dataclass(frozen=True)
class NarrationRevisionRequest:
    request_id: str
    parent_narration_id: str
    parent_full_text_sha256: str
    reason_kind: str
    severity: str
    scope: str
    target_chapter_ids: tuple[str, ...]
    target_unit_ids: tuple[str, ...]
    target_claim_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    hard_constraints: tuple[str, ...]
    duration_delta_required: float
    visual_capacity_issue: Mapping[str, Any] | None
    facts_to_preserve: tuple[Mapping[str, Any], ...]
    facts_to_correct: tuple[Mapping[str, Any], ...]
    facts_to_add: tuple[Mapping[str, Any], ...]
    facts_to_remove: tuple[Mapping[str, Any], ...]
    full_rewrite_requested: bool
    failed_local_repair_attempts: int
    provenance: Mapping[str, Any]

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "NarrationRevisionRequest":
        assert_planning_response_has_no_narration(value)
        expected = set(narration_revision_request_schema()["required"])
        _strict_keys(value, expected, "NarrationRevisionRequest")
        scope = str(value["scope"])
        if scope not in ALLOWED_SCOPES:
            raise NarrationAuthorityError(f"invalid narration revision scope: {scope}")
        parent_hash = str(value["parent_full_text_sha256"])
        if not re.fullmatch(r"[0-9a-f]{64}", parent_hash):
            raise NarrationAuthorityError("parent_full_text_sha256 must be lowercase SHA-256")
        severity = str(value["severity"])
        if severity not in {"low", "medium", "high", "blocking"}:
            raise NarrationAuthorityError("invalid narration revision severity")
        attempts = value["failed_local_repair_attempts"]
        if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 0:
            raise NarrationAuthorityError("failed_local_repair_attempts must be non-negative")
        visual_issue = value["visual_capacity_issue"]
        if visual_issue is not None and not isinstance(visual_issue, Mapping):
            raise NarrationAuthorityError("visual_capacity_issue must be object or null")
        collections: dict[str, tuple[Mapping[str, Any], ...]] = {}
        for name in ("facts_to_preserve", "facts_to_correct", "facts_to_add", "facts_to_remove"):
            raw = value[name]
            if not isinstance(raw, list) or not all(isinstance(item, Mapping) for item in raw):
                raise NarrationAuthorityError(f"{name} must be an array of objects")
            collections[name] = tuple(dict(item) for item in raw)
        result = cls(
            request_id=str(value["request_id"]),
            parent_narration_id=str(value["parent_narration_id"]),
            parent_full_text_sha256=parent_hash,
            reason_kind=str(value["reason_kind"]), severity=severity, scope=scope,
            target_chapter_ids=_strings(value["target_chapter_ids"], "target_chapter_ids"),
            target_unit_ids=_strings(value["target_unit_ids"], "target_unit_ids"),
            target_claim_ids=_strings(value["target_claim_ids"], "target_claim_ids"),
            evidence_ids=_strings(value["evidence_ids"], "evidence_ids"),
            hard_constraints=_strings(value["hard_constraints"], "hard_constraints"),
            duration_delta_required=float(value["duration_delta_required"]),
            visual_capacity_issue=dict(visual_issue) if visual_issue is not None else None,
            facts_to_preserve=collections["facts_to_preserve"],
            facts_to_correct=collections["facts_to_correct"],
            facts_to_add=collections["facts_to_add"],
            facts_to_remove=collections["facts_to_remove"],
            full_rewrite_requested=bool(value["full_rewrite_requested"]),
            failed_local_repair_attempts=attempts,
            provenance=dict(value["provenance"]),
        )
        if not result.request_id or not result.parent_narration_id or not result.reason_kind:
            raise NarrationAuthorityError("revision request identity and reason are required")
        if result.full_rewrite_requested and result.scope != "full_document":
            raise NarrationAuthorityError("full rewrite requires full_document scope")
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id, "parent_narration_id": self.parent_narration_id,
            "parent_full_text_sha256": self.parent_full_text_sha256,
            "reason_kind": self.reason_kind, "severity": self.severity, "scope": self.scope,
            "target_chapter_ids": list(self.target_chapter_ids),
            "target_unit_ids": list(self.target_unit_ids), "target_claim_ids": list(self.target_claim_ids),
            "evidence_ids": list(self.evidence_ids), "hard_constraints": list(self.hard_constraints),
            "duration_delta_required": self.duration_delta_required,
            "visual_capacity_issue": dict(self.visual_capacity_issue) if self.visual_capacity_issue is not None else None,
            "facts_to_preserve": [dict(v) for v in self.facts_to_preserve],
            "facts_to_correct": [dict(v) for v in self.facts_to_correct],
            "facts_to_add": [dict(v) for v in self.facts_to_add],
            "facts_to_remove": [dict(v) for v in self.facts_to_remove],
            "full_rewrite_requested": self.full_rewrite_requested,
            "failed_local_repair_attempts": self.failed_local_repair_attempts,
            "provenance": dict(self.provenance),
        }


def assert_planning_response_has_no_narration(
    value: Any,
    path: str = "$planning",
    *,
    forbidden_full_text: str | None = None,
) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = re.sub(r"[^a-z0-9]+", "_", str(key).casefold()).strip("_")
            if normalized in PLANNING_FORBIDDEN_FIELDS:
                raise NarrationAuthorityError(
                    f"Planning response contains forbidden narration field at {path}.{key}"
                )
            assert_planning_response_has_no_narration(
                item,
                f"{path}.{key}",
                forbidden_full_text=forbidden_full_text,
            )
    elif isinstance(value, list):
        for index, item in enumerate(value):
            assert_planning_response_has_no_narration(
                item,
                f"{path}[{index}]",
                forbidden_full_text=forbidden_full_text,
            )
    elif isinstance(value, str):
        compact = re.sub(r"\s+", "", value)
        forbidden = re.sub(r"\s+", "", forbidden_full_text or "")
        looks_like_document = (
            len(compact) >= 240
            and len(re.findall(r"[。！？!?]", value)) >= 3
        )
        repeats_parent = bool(
            forbidden
            and len(compact) >= max(120, len(forbidden) // 2)
            and (compact in forbidden or forbidden in compact)
        )
        if looks_like_document or repeats_parent:
            raise NarrationAuthorityError(
                f"Planning response contains narration-like prose at {path}"
            )


@dataclass(frozen=True)
class CanonicalNarration:
    narration_id: str
    full_text: str
    style_profile: str
    chapter_structure: tuple[Mapping[str, Any], ...]
    narration_units: tuple[Mapping[str, Any], ...]
    required_claims: tuple[Mapping[str, Any], ...]
    required_entities: tuple[str, ...]
    estimated_duration_seconds: float
    audience_ready: bool
    parent_artifact: Mapping[str, Any]
    generation_provenance: Mapping[str, Any]

    @property
    def full_text_sha256(self) -> str:
        return text_sha256(self.full_text)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": AUTHORITY_SCHEMA_VERSION, "narration_id": self.narration_id,
            "full_text": self.full_text, "full_text_sha256": self.full_text_sha256,
            "style_profile": self.style_profile,
            "chapter_structure": [dict(v) for v in self.chapter_structure],
            "narration_units": [dict(v) for v in self.narration_units],
            "required_claims": [dict(v) for v in self.required_claims],
            "required_entities": list(self.required_entities),
            "estimated_duration_seconds": self.estimated_duration_seconds,
            "audience_ready": self.audience_ready, "parent_artifact": dict(self.parent_artifact),
            "generation_provenance": dict(self.generation_provenance),
        }


@dataclass(frozen=True)
class NarrationPatch:
    patch_id: str
    operation: str
    parent_sha256: str
    start: int
    end: int
    text: str
    target_span_ids: tuple[str, ...] = ()
    target_unit_ids: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()
    fact_changes: tuple[Mapping[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "patch_id": self.patch_id, "operation": self.operation,
            "parent_sha256": self.parent_sha256, "start": self.start, "end": self.end,
            "text": self.text, "target_span_ids": list(self.target_span_ids),
            "target_unit_ids": list(self.target_unit_ids), "evidence_ids": list(self.evidence_ids),
            "fact_changes": [dict(v) for v in self.fact_changes],
        }


@dataclass(frozen=True)
class NarrationPatchSet:
    patchset_id: str
    parent_narration_id: str
    parent_full_text_sha256: str
    authoritative_writer: str
    triggered_by_request_id: str | None
    revision_scope: str
    patches: tuple[NarrationPatch, ...]
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.authoritative_writer not in AUTHORITATIVE_WRITERS:
            raise NarrationAuthorityError("only Narration Writer/Naturalness Finalizer may author patches")
        if self.revision_scope not in ALLOWED_SCOPES:
            raise NarrationAuthorityError("invalid patchset revision scope")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": AUTHORITY_SCHEMA_VERSION, "patchset_id": self.patchset_id,
            "parent_narration_id": self.parent_narration_id,
            "parent_full_text_sha256": self.parent_full_text_sha256,
            "authoritative_writer": self.authoritative_writer,
            "triggered_by_request_id": self.triggered_by_request_id,
            "revision_scope": self.revision_scope,
            "patches": [p.to_dict() for p in self.patches], "provenance": dict(self.provenance),
        }


def apply_patchset(parent: CanonicalNarration, patchset: NarrationPatchSet, *, valid_evidence_ids: Sequence[str]) -> str:
    if patchset.parent_narration_id != parent.narration_id or patchset.parent_full_text_sha256 != parent.full_text_sha256:
        raise NarrationAuthorityError("patchset parent narration identity/hash mismatch")
    valid = set(valid_evidence_ids)
    text = parent.full_text
    if patchset.revision_scope != "full_document" and not patchset.patches:
        raise NarrationAuthorityError("local narration revision requires at least one patch")
    previous_end = -1
    for patch in sorted(patchset.patches, key=lambda value: (value.start, value.end)):
        if patch.operation not in ALLOWED_PATCH_OPERATIONS:
            raise NarrationAuthorityError(f"invalid narration patch operation: {patch.operation}")
        if patch.parent_sha256 != parent.full_text_sha256:
            raise NarrationAuthorityError("narration patch parent hash mismatch")
        if not (0 <= patch.start <= patch.end <= len(text)) or patch.start < previous_end:
            raise NarrationAuthorityError("narration patches overlap or have invalid spans")
        if patch.fact_changes and (not patch.evidence_ids or not set(patch.evidence_ids).issubset(valid)):
            raise NarrationAuthorityError("Writer fact additions require valid evidence IDs")
        for fact_change in patch.fact_changes:
            cited = set(fact_change.get("evidence_ids", ()))
            if not cited or not cited.issubset(set(patch.evidence_ids)):
                raise NarrationAuthorityError(
                    "Writer fact change evidence must be declared by its patch"
                )
        previous_end = patch.end
    for patch in sorted(patchset.patches, key=lambda value: (value.start, value.end), reverse=True):
        if patch.operation == "insert_after":
            if patch.start != patch.end:
                raise NarrationAuthorityError("insert_after requires an empty insertion span")
            text = text[: patch.end] + patch.text + text[patch.end :]
        elif patch.operation == "delete_span":
            if patch.text:
                raise NarrationAuthorityError("delete_span replacement text must be empty")
            text = text[: patch.start] + text[patch.end :]
        else:
            text = text[: patch.start] + patch.text + text[patch.end :]
    if not text.strip():
        raise NarrationAuthorityError("patchset produced empty narration")
    return text


def validate_bound_narration_units(
    text: str,
    units: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], ...]:
    """Validate caller-supplied unit identities and exact character boundaries.

    Stable local revisions must retain the accepted parent unit identity even
    when Writer adds sentence punctuation inside that unit.  This validator
    accepts only an explicit, contiguous binding that round-trips the complete
    text; it never guesses boundaries or evenly splits a replacement body.
    """

    if not text or not units:
        raise NarrationAuthorityError("bound narration units require non-empty text and units")
    copied: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    cursor = 0
    for raw in units:
        if not isinstance(raw, Mapping):
            raise NarrationAuthorityError("bound narration unit must be an object")
        row = dict(raw)
        unit_id = str(row.get("unit_id") or "")
        start = row.get("start")
        end = row.get("end")
        unit_text = str(row.get("text") or "")
        if (
            not unit_id
            or unit_id in seen_ids
            or isinstance(start, bool)
            or not isinstance(start, int)
            or isinstance(end, bool)
            or not isinstance(end, int)
            or start != cursor
            or end <= start
            or end > len(text)
            or text[start:end] != unit_text
        ):
            raise NarrationAuthorityError(
                "bound narration units do not match exact parent character spans"
            )
        row.update({"unit_id": unit_id, "start": start, "end": end, "text": unit_text})
        copied.append(row)
        seen_ids.add(unit_id)
        cursor = end
    if cursor != len(text) or "".join(row["text"] for row in copied) != text:
        raise NarrationAuthorityError("bound narration units failed character round-trip")
    return tuple(copied)


def bind_v1_authoring_narration_units(
    text: str,
    units: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], ...]:
    """Translate narration-lab unit fields at the canonical authority boundary.

    ``full_continuous_v1`` authoring exposes audit units as
    ``narration_unit_id/start_char/end_char``. Canonical narration deliberately
    uses the stricter ``unit_id/start/end`` contract. Convert only that known
    producer schema, discard its audit-only aliases, and then require the same
    exact contiguous character round-trip as every native authority unit.
    """

    canonical_units: list[dict[str, Any]] = []
    for index, raw in enumerate(units, start=1):
        if not isinstance(raw, Mapping):
            raise NarrationAuthorityError("v1 authoring narration unit must be an object")
        row = dict(raw)
        expected_id = f"narration_{index:04d}"
        unit_text = row.get("text")
        if (
            row.get("narration_unit_id") != expected_id
            or "start_char" not in row
            or "end_char" not in row
            or not isinstance(unit_text, str)
            or (
                row.get("text_sha256") is not None
                and row.get("text_sha256")
                != hashlib.sha256(unit_text.encode("utf-8")).hexdigest()
            )
        ):
            raise NarrationAuthorityError(
                "v1 authoring narration unit identity/hash mismatch"
            )
        canonical_units.append(
            {
                "unit_id": f"unit_{index:04d}",
                "start": row.get("start_char"),
                "end": row.get("end_char"),
                "text": unit_text,
            }
        )
    return validate_bound_narration_units(text, canonical_units)


def apply_local_patchset_with_rebased_units(
    parent: CanonicalNarration,
    patchset: NarrationPatchSet,
    *,
    allowed_target_unit_ids: Sequence[str],
    valid_evidence_ids: Sequence[str],
) -> tuple[str, tuple[dict[str, Any], ...]]:
    """Apply a local patch set while preserving the parent's unit identities.

    Each patch is owned by exactly one explicitly authorized parent unit and
    must fit wholly inside that unit's original span.  Replacement punctuation
    is content, not authority to create new units.  Untargeted unit bytes are
    copied verbatim and only later offsets move by the preceding length delta.
    """

    if patchset.revision_scope == "full_document":
        raise NarrationAuthorityError("stable unit rebasing forbids full-document patch scope")
    parent_units = validate_bound_narration_units(
        parent.full_text, parent.narration_units
    )
    allowed = tuple(dict.fromkeys(str(value) for value in allowed_target_unit_ids if str(value)))
    if not allowed:
        raise NarrationAuthorityError("stable unit rebasing requires authorized target units")
    unit_by_id = {str(row["unit_id"]): row for row in parent_units}
    unknown = [value for value in allowed if value not in unit_by_id]
    if unknown:
        raise NarrationAuthorityError(
            "stable unit rebasing contains unknown target units: " + ",".join(unknown)
        )
    patches_by_unit: dict[str, list[NarrationPatch]] = {
        value: [] for value in unit_by_id
    }
    for patch in patchset.patches:
        if len(patch.target_unit_ids) != 1:
            raise NarrationAuthorityError(
                "local narration patch must target exactly one parent unit"
            )
        unit_id = str(patch.target_unit_ids[0])
        if unit_id not in allowed:
            raise NarrationAuthorityError(
                "local narration patch escaped authorized target units: " + unit_id
            )
        unit = unit_by_id[unit_id]
        if not (
            int(unit["start"]) <= patch.start <= patch.end <= int(unit["end"])
        ):
            raise NarrationAuthorityError(
                "local narration patch span escaped its rebound target unit: " + unit_id
            )
        patches_by_unit[unit_id].append(patch)

    revised_text = apply_patchset(
        parent, patchset, valid_evidence_ids=valid_evidence_ids
    )
    rebound: list[dict[str, Any]] = []
    cursor = 0
    for unit in parent_units:
        unit_id = str(unit["unit_id"])
        unit_text = str(unit["text"])
        unit_start = int(unit["start"])
        for patch in sorted(
            patches_by_unit[unit_id],
            key=lambda value: (value.start, value.end),
            reverse=True,
        ):
            local_start = patch.start - unit_start
            local_end = patch.end - unit_start
            if patch.operation == "insert_after":
                if local_start != local_end:
                    raise NarrationAuthorityError(
                        "insert_after requires an empty insertion span"
                    )
                unit_text = unit_text[:local_end] + patch.text + unit_text[local_end:]
            elif patch.operation == "delete_span":
                if patch.text:
                    raise NarrationAuthorityError(
                        "delete_span replacement text must be empty"
                    )
                unit_text = unit_text[:local_start] + unit_text[local_end:]
            else:
                unit_text = unit_text[:local_start] + patch.text + unit_text[local_end:]
        if not unit_text:
            raise NarrationAuthorityError(
                "local narration revision removed an entire parent unit: " + unit_id
            )
        if unit_id not in allowed and unit_text != str(unit["text"]):
            raise NarrationAuthorityError(
                "local narration revision changed an unauthorized parent unit: " + unit_id
            )
        row = {
            **unit,
            "start": cursor,
            "end": cursor + len(unit_text),
            "text": unit_text,
        }
        rebound.append(row)
        cursor += len(unit_text)
    if "".join(str(row["text"]) for row in rebound) != revised_text:
        raise NarrationAuthorityError(
            "stable unit rebasing disagrees with applied local patch set"
        )
    return revised_text, validate_bound_narration_units(revised_text, rebound)


@dataclass(frozen=True)
class NarrationVersion:
    version_id: str
    parent_version_id: str | None
    parent_sha256: str | None
    full_text_sha256: str
    authoritative_writer: str
    triggered_by_request_id: str | None
    revision_scope: str
    patchset: Mapping[str, Any] | None
    evidence_ids: tuple[str, ...]
    validation_results: Mapping[str, Any]
    created_at: str

    def __post_init__(self) -> None:
        if self.authoritative_writer not in AUTHORITATIVE_WRITERS:
            raise NarrationAuthorityError("Planning cannot create a canonical narration version")

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id, "parent_version_id": self.parent_version_id,
            "parent_sha256": self.parent_sha256, "full_text_sha256": self.full_text_sha256,
            "authoritative_writer": self.authoritative_writer,
            "triggered_by_request_id": self.triggered_by_request_id,
            "revision_scope": self.revision_scope,
            "patchset": dict(self.patchset) if self.patchset is not None else None,
            "evidence_ids": list(self.evidence_ids), "validation_results": dict(self.validation_results),
            "created_at": self.created_at,
        }


@dataclass
class NarrationLineage:
    base_narration_id: str
    versions: list[NarrationVersion] = field(default_factory=list)
    final_narration_id: str | None = None

    def append(self, version: NarrationVersion) -> None:
        if self.versions:
            parent = self.versions[-1]
            if version.parent_version_id != parent.version_id or version.parent_sha256 != parent.full_text_sha256:
                raise NarrationAuthorityError("narration lineage parent mismatch")
        self.versions.append(version)

    def finalize(self, narration_id: str) -> None:
        if not self.versions or self.versions[-1].version_id != narration_id:
            raise NarrationAuthorityError("canonical final must be the lineage head")
        self.final_narration_id = narration_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": AUTHORITY_SCHEMA_VERSION,
            "base_narration_id": self.base_narration_id,
            "final_narration_id": self.final_narration_id,
            "versions": [v.to_dict() for v in self.versions],
        }


def validate_narration_lineage(
    payload: Mapping[str, Any], *, expected_final_id: str,
    expected_final_sha256: str,
) -> bool:
    versions = payload.get("versions")
    if not isinstance(versions, list) or not versions:
        raise NarrationAuthorityError("narration lineage is empty")
    previous: Mapping[str, Any] | None = None
    for row in versions:
        if not isinstance(row, Mapping):
            raise NarrationAuthorityError("narration lineage version must be an object")
        if row.get("authoritative_writer") not in AUTHORITATIVE_WRITERS:
            raise NarrationAuthorityError("Planning cannot author narration lineage")
        if previous is not None and (
            row.get("parent_version_id") != previous.get("version_id")
            or row.get("parent_sha256") != previous.get("full_text_sha256")
        ):
            raise NarrationAuthorityError("narration lineage checkpoint parent mismatch")
        previous = row
    assert previous is not None
    if (
        payload.get("final_narration_id") != expected_final_id
        or previous.get("version_id") != expected_final_id
        or previous.get("full_text_sha256") != expected_final_sha256
    ):
        raise NarrationAuthorityError("narration lineage head mismatch")
    return True


def build_canonical_binding(
    *, canonical_narration_id: str, canonical_full_text_sha256: str,
    unified_script_fingerprint: str, narrative_beats_fingerprint: str,
) -> dict[str, Any]:
    binding = {
        "schema_version": AUTHORITY_SCHEMA_VERSION,
        "canonical_narration_id": canonical_narration_id,
        "canonical_full_text_sha256": canonical_full_text_sha256,
        "unified_script_fingerprint": unified_script_fingerprint,
        "narrative_beats_fingerprint": narrative_beats_fingerprint,
        "tts_narration_id": canonical_narration_id,
        "subtitle_narration_id": canonical_narration_id,
        "shot_retrieval_narration_id": canonical_narration_id,
        "planning_may_overwrite": False,
    }
    binding["fingerprint"] = fingerprint(binding)
    return binding


def validate_canonical_binding(
    binding: Mapping[str, Any], *, canonical: Mapping[str, Any],
    unified_script_fingerprint: str, narrative_beats_fingerprint: str,
) -> bool:
    expected_fingerprint = fingerprint(
        {key: value for key, value in binding.items() if key != "fingerprint"}
    )
    narration_id = str(canonical.get("narration_id") or "")
    full_text = str(canonical.get("full_text") or "")
    full_text_hash = text_sha256(full_text)
    if (
        not narration_id
        or canonical.get("full_text_sha256") != full_text_hash
        or binding.get("fingerprint") != expected_fingerprint
        or binding.get("canonical_narration_id") != narration_id
        or binding.get("canonical_full_text_sha256") != full_text_hash
        or binding.get("unified_script_fingerprint") != unified_script_fingerprint
        or binding.get("narrative_beats_fingerprint") != narrative_beats_fingerprint
        or binding.get("planning_may_overwrite") is not False
        or any(
            binding.get(name) != narration_id
            for name in (
                "tts_narration_id", "subtitle_narration_id",
                "shot_retrieval_narration_id",
            )
        )
    ):
        raise NarrationAuthorityError("canonical narration binding mismatch")
    return True


def build_revision_request(**values: Any) -> NarrationRevisionRequest:
    return NarrationRevisionRequest.from_dict(values)


def segment_losslessly(text: str, *, language: str | None = None) -> tuple[dict[str, Any], ...]:
    from auto_video.language import english_sentence_spans, narration_language

    if not text:
        return ()
    boundaries = [match.end() for match in re.finditer(r"[^。！？!?\n]+[。！？!?]*(?:\n+|\s*)", text)]
    if narration_language(language, text).casefold().startswith("en"):
        boundaries = []
        offset = 0
        for sentence in english_sentence_spans(text):
            offset += len(sentence)
            boundaries.append(offset)
    boundaries = [value for value in boundaries if value > 0]
    if not boundaries or boundaries[-1] != len(text):
        boundaries.append(len(text))
    units: list[dict[str, Any]] = []
    start = 0
    for end in boundaries:
        if end <= start:
            continue
        units.append({"unit_id": f"unit_{len(units)+1:04d}", "start": start, "end": end, "text": text[start:end]})
        start = end
    if "".join(str(v["text"]) for v in units) != text:
        raise NarrationAuthorityError("segmentation round-trip failed")
    return tuple(units)


def _entities_numbers(text: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    numbers = tuple(re.findall(r"\d+(?:\.\d+)?%?", text))
    latin = tuple(re.findall(r"[A-Z][A-Za-z0-9&.'-]{1,}", text))
    return tuple(dict.fromkeys(latin)), numbers


def validate_audience_ready(text: str) -> dict[str, Any]:
    meta_hits: list[str] = []
    meta_diagnostics: list[dict[str, Any]] = []
    for kind, pattern in PRODUCTION_META_RULES:
        for match in re.finditer(pattern, text, re.I):
            excerpt = match.group(0).strip()
            hit = f"{kind}: {excerpt}"
            if hit in meta_hits:
                continue
            meta_hits.append(hit)
            meta_diagnostics.append(
                {
                    "kind": kind,
                    "start": match.start(),
                    "end": match.end(),
                    "excerpt": excerpt,
                }
            )
    sentences = [v.strip() for v in re.split(r"(?<=[。！？!?])\s*", text) if v.strip()]
    short_runs = 0
    run = 0
    for sentence in sentences:
        length = len(re.sub(r"\s", "", sentence))
        run = run + 1 if length <= 12 else 0
        if run >= 3:
            short_runs += 1
    report = {
        "schema_version": AUTHORITY_SCHEMA_VERSION,
        "production_metadiscourse_hits": meta_hits,
        "production_metadiscourse_diagnostics": meta_diagnostics,
        "continuous_short_sentence_runs": short_runs,
        "sentence_count": len(sentences),
        "gate_passed": not meta_hits and short_runs == 0 and bool(text.strip()),
    }
    return report


def preservation_metrics(
    base: str,
    candidate: str,
    *,
    visual_beat_count: int = 0,
    narration_units: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    clean_base = re.sub(r"\s", "", base)
    clean_candidate = re.sub(r"\s", "", candidate)
    matcher = SequenceMatcher(a=clean_base, b=clean_candidate, autojunk=False)
    matching = sum(block.size for block in matcher.get_matching_blocks())
    base_sentences = [v for v in re.split(r"(?<=[。！？!?])", base) if v.strip()]
    candidate_sentences = [v for v in re.split(r"(?<=[。！？!?])", candidate) if v.strip()]
    unchanged = sum(1 for value in base_sentences if value in candidate_sentences)
    lengths = [len(re.sub(r"\s", "", value)) for value in candidate_sentences]
    avg = sum(lengths) / len(lengths) if lengths else 0.0
    variance = sum((value - avg) ** 2 for value in lengths) / len(lengths) if lengths else 0.0
    base_entities, base_numbers = _entities_numbers(base)
    candidate_entities, candidate_numbers = _entities_numbers(candidate)
    mechanical = [word for word in ("这里", "这一站", "观察", "可以", "适合", "来到", "转向", "最后") if candidate.count(word) >= 3]
    paragraphs_base = [v for v in base.split("\n\n") if v]
    paragraphs_candidate = [v for v in candidate.split("\n\n") if v]
    bound_units = (
        validate_bound_narration_units(candidate, narration_units)
        if narration_units is not None
        else segment_losslessly(candidate)
    )
    return {
        "schema_version": AUTHORITY_SCHEMA_VERSION,
        "non_whitespace_lcs_retention": round(matching / max(1, len(clean_base)), 6),
        "unchanged_span_ratio": round(unchanged / max(1, len(base_sentences)), 6),
        "changed_sentence_ratio": round(1 - unchanged / max(1, len(base_sentences)), 6),
        "paragraph_order_preserved": _relative_order_preserved(paragraphs_base, paragraphs_candidate),
        "chapter_order_preserved": True,
        "entity_retention": sorted(set(base_entities) & set(candidate_entities)),
        "entity_deletions": sorted(set(base_entities) - set(candidate_entities)),
        "number_consistency": list(base_numbers) == list(candidate_numbers),
        "claim_additions": [], "claim_deletions": [],
        "narration_unit_count": len(bound_units),
        "visual_beat_count": int(visual_beat_count),
        "narration_unit_visual_beat_one_to_one": len(bound_units) == int(visual_beat_count),
        "average_sentence_length": round(avg, 3), "sentence_length_variance": round(variance, 3),
        "continuous_short_sentence_count": validate_audience_ready(candidate)["continuous_short_sentence_runs"],
        "mechanical_transition_diagnostics": mechanical,
        "production_metadiscourse_diagnostics": validate_audience_ready(candidate)["production_metadiscourse_hits"],
        "diagnostic_warning": "auxiliary_metrics_are_not_human_naturalness_scores",
    }


def _relative_order_preserved(before: Sequence[str], after: Sequence[str]) -> bool:
    positions = []
    for value in before:
        token = re.sub(r"\s+", "", value)[:24]
        found = next((index for index, candidate in enumerate(after) if token and token in re.sub(r"\s+", "", candidate)), None)
        if found is not None:
            positions.append(found)
    return positions == sorted(positions)


def finalize_candidate(
    *, base: CanonicalNarration, candidate_text: str, writer_patchset: NarrationPatchSet,
    finalizer_patchset: NarrationPatchSet, final_text: str, revision_request: NarrationRevisionRequest,
    evidence_ids: Sequence[str], target_duration_seconds: float, visual_beat_count: int,
    factuality_report: Mapping[str, Any] | None = None,
    revision_parent: CanonicalNarration | None = None,
    existing_lineage: Mapping[str, Any] | None = None,
    narration_units: Sequence[Mapping[str, Any]] | None = None,
    language: str | None = None,
) -> tuple[CanonicalNarration, NarrationLineage, dict[str, Any]]:
    from auto_video.language import narration_language, spoken_units, spoken_units_per_second

    language = narration_language(language, final_text)
    parent = revision_parent or base
    if writer_patchset.authoritative_writer != "Narration Writer" or finalizer_patchset.authoritative_writer != "Naturalness Finalizer":
        raise NarrationAuthorityError("canonical promotion requires Writer then Naturalness Finalizer")
    if (
        writer_patchset.parent_narration_id != parent.narration_id
        or writer_patchset.parent_full_text_sha256 != parent.full_text_sha256
        or revision_request.parent_narration_id != parent.narration_id
        or revision_request.parent_full_text_sha256 != parent.full_text_sha256
        or writer_patchset.triggered_by_request_id != revision_request.request_id
        or finalizer_patchset.triggered_by_request_id != revision_request.request_id
    ):
        raise NarrationAuthorityError(
            "Writer/Finalizer request provenance or canonical parent mismatch"
        )
    if text_sha256(candidate_text) != finalizer_patchset.parent_full_text_sha256:
        raise NarrationAuthorityError("Naturalness Finalizer did not consume Writer output")
    audience = validate_audience_ready(final_text)
    if not audience["gate_passed"]:
        raise NarrationAuthorityError("canonical candidate is not audience-ready")
    units = (
        validate_bound_narration_units(final_text, narration_units)
        if narration_units is not None
        else segment_losslessly(final_text, language=language)
    )
    estimated = spoken_units(final_text, language) / spoken_units_per_second(language)
    duration = {
        "language": language,
        "estimated_duration_seconds": round(estimated, 3),
        "target_duration_seconds": float(target_duration_seconds),
        "tolerance_ratio": NARRATION_DURATION_TOLERANCE_RATIO,
        "allowed_delta_seconds": max(
            3.0,
            float(target_duration_seconds) * NARRATION_DURATION_TOLERANCE_RATIO,
        ),
    }
    duration["gate_passed"] = abs(estimated - target_duration_seconds) <= duration["allowed_delta_seconds"]
    metrics = preservation_metrics(
        base.full_text,
        final_text,
        visual_beat_count=visual_beat_count,
        narration_units=units,
    )
    factuality = dict(factuality_report or {})
    validation = {
        "audience_ready": audience,
        "factuality": factuality,
        "unsupported_claim_check": {
            "unsupported_claim_count": int(factuality.get("unsupported_claim_count", 0)),
            "gate_passed": int(factuality.get("unsupported_claim_count", 0)) == 0,
        },
        "required_claim_coverage": {
            "omitted_required_claim_count": int(
                factuality.get("omitted_required_claim_count", 0)
            ),
            "gate_passed": int(
                factuality.get("omitted_required_claim_count", 0)
            ) == 0,
        },
        "entity_number_consistency": dict(
            factuality.get("entity_number_consistency") or {"gate_passed": True}
        ),
        "editorial_readiness": dict(
            factuality.get("editorial_readiness") or {"gate_passed": True}
        ),
        "duration": duration,
        "segmentation_roundtrip": "".join(v["text"] for v in units) == final_text,
        "preservation": metrics,
    }
    failed = []
    if factuality and factuality.get("gate_passed") is not True:
        failed.append("factuality")
    if not validation["unsupported_claim_check"]["gate_passed"]:
        failed.append("unsupported_claim_check")
    if not validation["required_claim_coverage"]["gate_passed"]:
        failed.append("required_claim_coverage")
    if validation["entity_number_consistency"].get("gate_passed") is not True:
        failed.append("entity_number_consistency")
    if validation["editorial_readiness"].get("gate_passed") is not True:
        failed.append("editorial_readiness")
    if not duration["gate_passed"]:
        failed.append("duration")
    if not validation["segmentation_roundtrip"]:
        failed.append("segmentation_roundtrip")
    if failed:
        unsupported_rows = sorted(
            (
                {
                    "claim_id": str(value.get("claim_id") or ""),
                    "statement": str(value.get("statement") or ""),
                    "status": str(value.get("status") or ""),
                }
                for value in factuality.get("claims", ())
                if isinstance(value, Mapping)
                and value.get("status") != "supported"
                and str(value.get("claim_id") or "")
            ),
            key=lambda value: value["claim_id"],
        )
        coverage_by_id = {
            str(value.get("claim_id") or ""): str(value.get("status") or "")
            for value in factuality.get("required_claim_coverage", ())
            if isinstance(value, Mapping) and str(value.get("claim_id") or "")
        }
        required_ids = {
            str(value.get("fact_id") or value.get("claim_id") or "")
            for value in base.required_claims
            if isinstance(value, Mapping)
            and str(value.get("fact_id") or value.get("claim_id") or "")
        }
        omitted_ids = sorted(
            claim_id
            for claim_id in required_ids
            if coverage_by_id.get(claim_id)
            not in {"preserved", "satisfied_out_of_band"}
        )
        required_claim_by_id = {
            str(value.get("fact_id") or value.get("claim_id") or ""): str(
                value.get("text") or value.get("statement") or ""
            )
            for value in base.required_claims
            if isinstance(value, Mapping)
            and str(value.get("fact_id") or value.get("claim_id") or "")
        }
        details = []
        if unsupported_rows:
            details.append(
                "unsupported_claims="
                + json.dumps(
                    unsupported_rows, ensure_ascii=False, separators=(",", ":")
                )
            )
        if omitted_ids:
            details.append(
                "omitted_required_claims="
                + json.dumps(
                    [
                        {
                            "claim_id": claim_id,
                            "statement": required_claim_by_id.get(claim_id, ""),
                        }
                        for claim_id in omitted_ids
                    ],
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
        if not validation["editorial_readiness"].get("gate_passed"):
            details.append(
                "editorial_readiness="
                + json.dumps(
                    {
                        key: validation["editorial_readiness"].get(key)
                        for key in (
                            "core_judgment_expressed",
                            "meaningful_selection_or_contrast",
                            "audience_payoff_clear",
                            "neutral_catalogue_detected",
                            "defensive_scope_disclaimer_detected",
                            "reason",
                        )
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
        if not duration["gate_passed"]:
            details.append(
                "duration="
                + json.dumps(
                    {
                        "estimated_seconds": duration["estimated_duration_seconds"],
                        "target_seconds": duration["target_duration_seconds"],
                        "allowed_delta_seconds": duration["allowed_delta_seconds"],
                        "duration_delta_required": round(
                            duration["target_duration_seconds"]
                            - duration["estimated_duration_seconds"],
                            3,
                        ),
                    },
                    separators=(",", ":"),
                )
            )
        raise NarrationAuthorityError(
            "canonical narration validation failed: "
            + ", ".join(failed)
            + ("; " + "; ".join(details) if details else "")
        )
    if existing_lineage is not None:
        validate_narration_lineage(
            existing_lineage,
            expected_final_id=parent.narration_id,
            expected_final_sha256=parent.full_text_sha256,
        )
        existing_versions = existing_lineage.get("versions")
        assert isinstance(existing_versions, list)
        revision_number = 1 + sum(
            str(value.get("version_id") or "").startswith("writer_revision_")
            for value in existing_versions
            if isinstance(value, Mapping)
        )
    else:
        existing_versions = []
        revision_number = 1
    writer_version_id = f"writer_revision_{revision_number:03d}"
    if finalizer_patchset.parent_narration_id != writer_version_id:
        raise NarrationAuthorityError(
            "Naturalness Finalizer parent does not match the next Writer version"
        )
    finalizer_version_id = f"naturalness_finalization_{revision_number:03d}"
    candidate_version_id = (
        "canonical_narration_candidate"
        if revision_number == 1
        else f"canonical_narration_candidate_{revision_number:03d}"
    )
    final_version_id = (
        "canonical_narration_final"
        if revision_number == 1
        else f"canonical_narration_final_{revision_number:03d}"
    )
    writer_version = NarrationVersion(
        version_id=writer_version_id, parent_version_id=parent.narration_id,
        parent_sha256=parent.full_text_sha256, full_text_sha256=text_sha256(candidate_text),
        authoritative_writer="Narration Writer", triggered_by_request_id=revision_request.request_id,
        revision_scope=revision_request.scope, patchset=writer_patchset.to_dict(), evidence_ids=tuple(evidence_ids),
        validation_results={}, created_at=_now(),
    )
    finalizer_version = NarrationVersion(
        version_id=finalizer_version_id, parent_version_id=writer_version.version_id,
        parent_sha256=writer_version.full_text_sha256, full_text_sha256=text_sha256(final_text),
        authoritative_writer="Naturalness Finalizer", triggered_by_request_id=revision_request.request_id,
        revision_scope=revision_request.scope, patchset=finalizer_patchset.to_dict(), evidence_ids=tuple(evidence_ids),
        validation_results=validation, created_at=_now(),
    )
    candidate_version = NarrationVersion(
        version_id=candidate_version_id, parent_version_id=finalizer_version.version_id,
        parent_sha256=finalizer_version.full_text_sha256, full_text_sha256=text_sha256(final_text),
        authoritative_writer="Naturalness Finalizer", triggered_by_request_id=revision_request.request_id,
        revision_scope=revision_request.scope, patchset={"promotion_only": True}, evidence_ids=tuple(evidence_ids),
        validation_results=validation, created_at=_now(),
    )
    final_version = NarrationVersion(
        version_id=final_version_id, parent_version_id=candidate_version.version_id,
        parent_sha256=candidate_version.full_text_sha256, full_text_sha256=text_sha256(final_text),
        authoritative_writer="Naturalness Finalizer", triggered_by_request_id=revision_request.request_id,
        revision_scope=revision_request.scope, patchset={"promotion_only": True}, evidence_ids=tuple(evidence_ids),
        validation_results=validation, created_at=_now(),
    )
    raw_hash = str(base.parent_artifact.get("raw_continuous_draft_sha256") or "")
    global_hash = str(base.parent_artifact.get("full_text_sha256") or "")
    if existing_lineage is not None:
        lineage = NarrationLineage(str(existing_lineage["base_narration_id"]))
        for row in existing_versions:
            assert isinstance(row, Mapping)
            lineage.append(NarrationVersion(
                version_id=str(row["version_id"]),
                parent_version_id=(
                    str(row["parent_version_id"])
                    if row.get("parent_version_id") is not None
                    else None
                ),
                parent_sha256=(
                    str(row["parent_sha256"])
                    if row.get("parent_sha256") is not None
                    else None
                ),
                full_text_sha256=str(row["full_text_sha256"]),
                authoritative_writer=str(row["authoritative_writer"]),
                triggered_by_request_id=(
                    str(row["triggered_by_request_id"])
                    if row.get("triggered_by_request_id") is not None
                    else None
                ),
                revision_scope=str(row["revision_scope"]),
                patchset=(
                    dict(row["patchset"])
                    if isinstance(row.get("patchset"), Mapping)
                    else None
                ),
                evidence_ids=tuple(str(value) for value in row.get("evidence_ids", ())),
                validation_results=dict(row.get("validation_results") or {}),
                created_at=str(row["created_at"]),
            ))
    else:
        lineage = NarrationLineage(
            "raw_continuous_draft" if raw_hash else base.narration_id
        )
    if existing_lineage is None and raw_hash:
        lineage.append(NarrationVersion(
            version_id="raw_continuous_draft", parent_version_id=None,
            parent_sha256=None, full_text_sha256=raw_hash,
            authoritative_writer="Narration Writer", triggered_by_request_id=None,
            revision_scope="full_document", patchset=None, evidence_ids=(),
            validation_results={"stage": "initial_continuous_authoring"},
            created_at=_now(),
        ))
        lineage.append(NarrationVersion(
            version_id="global_naturalness_edit",
            parent_version_id="raw_continuous_draft", parent_sha256=raw_hash,
            full_text_sha256=global_hash or base.full_text_sha256,
            authoritative_writer="Naturalness Finalizer",
            triggered_by_request_id=None, revision_scope="full_document",
            patchset={"historical_global_edit": True}, evidence_ids=(),
            validation_results={"stage": "global_naturalness_edit"},
            created_at=_now(),
        ))
    if existing_lineage is None:
        lineage.append(NarrationVersion(
            version_id="canonical_narration_base", parent_version_id=None, parent_sha256=None,
            full_text_sha256=base.full_text_sha256, authoritative_writer="Naturalness Finalizer",
            triggered_by_request_id=None, revision_scope="full_document", patchset=None,
            evidence_ids=(), validation_results={"audience_ready": base.audience_ready}, created_at=_now(),
        ) if not raw_hash else NarrationVersion(
            version_id="canonical_narration_base",
            parent_version_id="global_naturalness_edit",
            parent_sha256=global_hash or base.full_text_sha256,
            full_text_sha256=base.full_text_sha256,
            authoritative_writer="Naturalness Finalizer", triggered_by_request_id=None,
            revision_scope="full_document", patchset={"promotion_only": True},
            evidence_ids=(), validation_results={"audience_ready": base.audience_ready},
            created_at=_now(),
        ))
    for version in (writer_version, finalizer_version, candidate_version, final_version):
        lineage.append(version)
    lineage.finalize(final_version.version_id)
    final = CanonicalNarration(
        narration_id=final_version.version_id, full_text=final_text, style_profile=base.style_profile,
        chapter_structure=base.chapter_structure, narration_units=units,
        required_claims=base.required_claims, required_entities=base.required_entities,
        estimated_duration_seconds=round(estimated, 3), audience_ready=True,
        parent_artifact={
            "narration_id": finalizer_version.version_id,
            "full_text_sha256": finalizer_version.full_text_sha256,
        },
        generation_provenance={
            "lineage_head": final_version.version_id,
            "authoritative_writer": "Naturalness Finalizer",
            "triggered_by_request_id": revision_request.request_id,
            "planning_authored_text": False,
        },
    )
    return final, lineage, validation
