from __future__ import annotations

import re
from collections import Counter
from typing import Mapping, Sequence


SPOKEN_STYLE_POLICY_VERSION = (
    "zh-spoken-style-v7-no-pause-span-advisory"
)

BLOCKING_SPOKEN_STYLE_ISSUE_CODES = frozenset(
    {
        "spoken_terminal_punctuation_coverage_low",
        "spoken_dangling_connector_at_beat_end",
    }
)

MAX_NO_PAUSE_EFFECTIVE_UNITS = 22
MAX_BEAT_EFFECTIVE_UNITS = 42
MAX_COMMAS_PER_SENTENCE = 3
MIN_TERMINAL_COVERAGE_BEATS = 3
MIN_TERMINAL_PUNCTUATION_COVERAGE = 0.80
MIN_WRITTEN_REGISTER_EFFECTIVE_UNITS = 80
MIN_WRITTEN_REGISTER_MATCHES = 4
MAX_WRITTEN_REGISTER_DENSITY = 0.06
MIN_CONNECTORS_FOR_DIVERSITY = 5
MAX_DOMINANT_CONNECTOR_RATIO = 0.75
MIN_UNIFORM_CADENCE_BEATS = 8
MAX_NEAR_MEDIAN_BEAT_RATIO = 0.72
UNIFORM_CADENCE_MEDIAN_WINDOW = 3
OPENING_EDITORIAL_WINDOW_BEATS = 4


_PAUSE_FREE_SPAN = re.compile(r"[^，,、。！？!?；;：:\n\r…—]+")
_SENTENCE = re.compile(r"[^。！？!?；;\n\r]+")
_TERMINAL_PUNCTUATION = frozenset("。！？!?….")
_TRAILING_CLOSERS = frozenset("\"'”’」』）》】）)]〉")
_LEADING_DECORATION = re.compile(r"^[\s\"'“”‘’「」『』《》（）()\[\]【】〈〉]+")


# These patterns identify editorial scaffolding, not ordinary subject matter.
# A single setup line can be natural.  The gate below activates only when
# several opening lines form a recognizable cluster (for example an abstract
# frame followed by a ranking disclaimer and a programme roadmap).  Keeping
# the families separate makes the activation rule conservative across topics:
# a logistics sentence such as "接下来，包裹进入分拣中心" is not rejected merely
# because it begins with 接下来.
_OPENING_EDITORIAL_SCAFFOLDING = {
    "editorial_disclaimer": (
        re.compile(
            r"(?:不(?:是|做|算|分|按)?|并非|没有|无关).{0,10}"
            r"(?:权威)?(?:排名|排行|高下|先后|唯一答案)"
        ),
        re.compile(r"(?:哪|谁|什么).{0,4}(?:最好|最强|第一)"),
    ),
    "program_roadmap": (
        re.compile(r"^(?:接下来|下面|以下|本期|这期|这一期)(?:[，,:：\s]|这|我们|将|会|要|先|从|用)"),
        re.compile(
            r"^(?:今天|这次)(?:我们)?(?:要|来|会|先)?"
            r"(?:介绍|盘点|聊(?:聊|一聊)?|讲(?:讲|一讲)?|看(?:看|一看)?|认识|了解)"
        ),
        re.compile(
            r"^我们(?:只|先|会|要|来)"
            r"(?:看|聊|讲|介绍|盘点|认识|了解)"
        ),
    ),
    "selection_criteria": (
        re.compile(r"(?:不能|不要|不该|别)(?:只|急着)?(?:看|按|用|把)"),
        re.compile(r"(?:选择|筛选|判断)(?:标准|依据|方法)"),
    ),
    "abstract_frame": (
        re.compile(r"(?:提出|回答|回应).{0,8}(?:同一|一个|这个)?(?:问题|答案)"),
        re.compile(
            r"如果把.{1,24}(?:看作|视为).{1,18}"
            r"(?:窗口|坐标|入口|答案|样本)"
        ),
        re.compile(
            r"(?:构成|形成).{0,12}(?:观察|理解|分析).{0,8}"
            r"(?:样本|框架|入口|坐标)"
        ),
        re.compile(r"(?:问题|答案).{0,6}(?:不是|不在).{0,18}(?:而是|在于)"),
        re.compile(r"^(?:如果要|想要)(?:认识|了解|看懂|理解|讨论|介绍|观察)"),
    ),
    "generic_choice_question": (
        re.compile(
            r"(?:为什么|为何|怎么|如何|哪(?:个|款|家|座|条|种)|谁|什么|"
            r"还是|要不要|该不该|能不能).{0,24}[？?]$"
        ),
    ),
}


# These are deliberately phrase-level or unusually high-signal terms.  Common
# review vocabulary such as "体验", "机制", "设计", and "优化" is not enough to
# count as written-register prose on its own.
_WRITTEN_REGISTER_TERMS = (
    "进一步提升",
    "不断提升",
    "全面提升",
    "有效提升",
    "持续推进",
    "深入推进",
    "全面推进",
    "有序推进",
    "切实加强",
    "持续加强",
    "积极构建",
    "着力打造",
    "充分发挥",
    "顶层设计",
    "底层逻辑",
    "战略布局",
    "生态体系",
    "协同效应",
    "发展路径",
    "价值维度",
    "多个维度",
    "各个层面",
    "重要意义",
    "多措并举",
    "组合拳",
    "方法论",
    "颗粒度",
    "赋能",
    "抓手",
    "闭环",
)


# Exact phrases only.  Broad patterns such as "首先/其次/最后" are intentionally
# absent: they can be perfectly natural in an instructional voice-over.
_CANNED_PHRASES = (
    "值得一提的是",
    "需要指出的是",
    "不可否认的是",
    "毋庸置疑",
    "不言而喻",
    "众所周知",
    "综上所述",
    "总而言之",
    "由此可见",
    "让我们拭目以待",
    "时间会给出答案",
    "接下来让我们",
    "那么问题来了",
    "话不多说",
    "废话不多说",
)


# Longer surfaces precede their prefixes so detection cannot depend on regex or
# mapping iteration accidents.  Families measure rhetorical variety; surfaces
# remain available in the evidence for precise repair feedback.
_LEADING_CONNECTORS = (
    ("更重要的是", "progression"),
    ("与此同时", "addition"),
    ("相比之下", "contrast"),
    ("反过来说", "contrast"),
    ("归根结底", "summary"),
    ("换句话说", "reframe"),
    ("也就是说", "reframe"),
    ("这意味着", "result"),
    ("之所以", "cause"),
    ("原因是", "cause"),
    ("接下来", "progression"),
    ("反过来", "contrast"),
    ("说到底", "summary"),
    ("因为", "cause"),
    ("所以", "result"),
    ("因此", "result"),
    ("因而", "result"),
    ("于是", "result"),
    ("但是", "contrast"),
    ("不过", "contrast"),
    ("然而", "contrast"),
    ("另外", "addition"),
    ("此外", "addition"),
    ("同时", "addition"),
    ("而且", "addition"),
    ("比如", "example"),
    ("例如", "example"),
    ("最终", "summary"),
    ("最后", "summary"),
    ("但", "contrast"),
)
_DANGLING_CONNECTOR_AT_BEAT_END = re.compile(
    r"(?:^|[。！？!?；;\n\r])\s*(?P<surface>"
    + "|".join(re.escape(surface) for surface, _ in _LEADING_CONNECTORS)
    + r")[，,:：、]?\s*$"
)


def effective_spoken_units(value: str, language: str) -> int:
    """Return the duration-oriented unit count used by autonomous narration.

    Chinese-family narration counts alphanumeric code points, matching the
    pipeline's existing duration budget.  Other languages retain the existing
    whitespace-token convention, although their prose is not style-gated by
    this module.
    """

    text = str(value)
    if str(language).casefold().startswith("zh"):
        return sum(character.isalnum() for character in text)
    return len(text.split())


def opening_editorial_scaffolding_families(value: str) -> tuple[str, ...]:
    """Return stable editorial-scaffolding families found in one zh utterance.

    This helper intentionally classifies a line without deciding whether the
    complete opening is bad.  A single roadmap, caveat, or selection criterion
    can be useful spoken prose; :func:`audit_spoken_style` applies the
    conservative cross-line cluster rule.  Initial-draft validation also uses
    the family labels to keep pure programme roadmaps and ranking disclaimers
    out of protected script anchors.
    """

    text = str(value).strip()
    if not text:
        return ()
    return tuple(
        family
        for family, patterns in _OPENING_EDITORIAL_SCAFFOLDING.items()
        if any(pattern.search(text) for pattern in patterns)
    )


def _opening_editorial_scaffolding_audit(
    rows: Sequence[tuple[str, str]],
) -> dict[str, object]:
    opening_rows = tuple(
        (beat_id, text)
        for beat_id, text in rows
        if str(text).strip()
    )[:OPENING_EDITORIAL_WINDOW_BEATS]
    matches: list[dict[str, object]] = []
    family_rows: dict[str, set[str]] = {
        family: set() for family in _OPENING_EDITORIAL_SCAFFOLDING
    }
    matched_ids: set[str] = set()
    first_non_scaffolding_index = 0
    for opening_index, (beat_id, text) in enumerate(opening_rows, start=1):
        families = opening_editorial_scaffolding_families(text)
        if not families and first_non_scaffolding_index == 0:
            first_non_scaffolding_index = opening_index
        if not families:
            continue
        matched_ids.add(beat_id)
        for family in families:
            family_rows[family].add(beat_id)
        matches.append(
            {
                "beat_id": beat_id,
                "opening_index": opening_index,
                "families": families,
                "text": text,
            }
        )

    disclaimer_ids = family_rows["editorial_disclaimer"]
    roadmap_ids = family_rows["program_roadmap"]
    selection_ids = family_rows["selection_criteria"]
    abstract_ids = family_rows["abstract_frame"]
    generic_question_ids = family_rows["generic_choice_question"]
    other_ids = set().union(
        family_rows["program_roadmap"],
        family_rows["selection_criteria"],
        family_rows["abstract_frame"],
    )
    repeated_disclaimer = len(disclaimer_ids) >= 2
    disclaimer_cluster = any(
        left != right for left in disclaimer_ids for right in other_ids
    )
    abstract_roadmap_cluster = any(
        left != right for left in abstract_ids for right in roadmap_ids
    )
    # A viewer-facing question can be a perfectly natural hook, and a short
    # roadmap can be useful.  Reject this shape only when the opening spends
    # three separate beats on the full editorial sequence: first explain how
    # to choose, then ask a generic choice question, then announce the show.
    choice_outline_cluster = any(
        len({selection_id, question_id, roadmap_id}) == 3
        for selection_id in selection_ids
        for question_id in generic_question_ids
        for roadmap_id in roadmap_ids
    )
    cluster_detected = bool(
        len(matched_ids) >= 2
        and (
            repeated_disclaimer
            or disclaimer_cluster
            or abstract_roadmap_cluster
            or choice_outline_cluster
        )
    )
    if first_non_scaffolding_index == 0 and opening_rows:
        first_non_scaffolding_index = len(opening_rows) + 1
    return {
        "opening_beat_ids": tuple(beat_id for beat_id, _ in opening_rows),
        "matches": tuple(matches),
        "matched_beat_count": len(matched_ids),
        "families": tuple(
            family for family, ids in family_rows.items() if ids
        ),
        "first_non_scaffolding_beat_index": first_non_scaffolding_index,
        "cluster_detected": cluster_detected,
    }


def spoken_style_rows_from_script(
    text: str,
    language: str,
) -> tuple[tuple[str, str], ...]:
    """Split a draft into stable sentence rows before it has NarrativeBeat IDs.

    The terminal mark and any immediately following closing quote stay attached
    to their sentence, which lets terminal-punctuation coverage remain useful.
    Newlines are also boundaries.  A full stop inside a numeric value such as
    ``3.0`` is not treated as a boundary.  ``language`` is accepted alongside
    the audit API so providers do not need a separate code path; this splitter
    is deterministic and language-neutral.
    """

    del language
    value = str(text).replace("\r\n", "\n").replace("\r", "\n")
    sentences: list[str] = []
    buffer: list[str] = []

    def flush() -> None:
        sentence = "".join(buffer).strip()
        buffer.clear()
        if sentence and any(character.isalnum() for character in sentence):
            sentences.append(sentence)

    index = 0
    while index < len(value):
        character = value[index]
        if character == "\n":
            flush()
            index += 1
            continue
        buffer.append(character)
        terminal = character in "。！？!?…"
        if character == ".":
            previous = value[index - 1] if index else ""
            following = value[index + 1] if index + 1 < len(value) else ""
            terminal = not (previous.isdigit() and following.isdigit())
        if not terminal:
            index += 1
            continue

        # Keep terminal clusters ("？！", "……") and closing quotation marks
        # with the utterance that owns them.
        index += 1
        while index < len(value) and value[index] in "。！？!?….":
            buffer.append(value[index])
            index += 1
        while index < len(value) and value[index] in _TRAILING_CLOSERS:
            buffer.append(value[index])
            index += 1
        flush()
    flush()
    return tuple(
        (f"script_sentence_{index + 1:04d}", sentence)
        for index, sentence in enumerate(sentences)
    )


def audit_spoken_style(
    beat_rows: Sequence[tuple[str, str]],
    *,
    language: str,
    domain_allowlist: Sequence[str] = (),
    pronunciation_aliases: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Deterministically audit whether Chinese narration is speakable prose.

    This is a narrow style critic, not a factual or semantic judge.  Blocking
    limits catch breathless spans, oversized clip beats, incomplete terminal
    punctuation, and connectors stranded at a cut.  Lexical, opening-shape,
    connector-variety, comma-density, and cadence signals remain visible as
    advisory diagnostics; they never reject otherwise valid narration.
    """

    rows = tuple(
        (str(beat_id).strip() or f"beat_{index + 1:04d}", str(text).strip())
        for index, (beat_id, text) in enumerate(beat_rows)
    )
    applicable = str(language).casefold().startswith("zh")
    nonempty_rows = tuple((beat_id, text) for beat_id, text in rows if text)
    total_units = sum(effective_spoken_units(text, language) for _, text in rows)
    base_metrics: dict[str, object] = {
        "beat_count": len(rows),
        "nonempty_beat_count": len(nonempty_rows),
        "total_effective_units": total_units,
    }
    thresholds = {
        "maximum_no_pause_effective_units": MAX_NO_PAUSE_EFFECTIVE_UNITS,
        "maximum_beat_effective_units": MAX_BEAT_EFFECTIVE_UNITS,
        "maximum_commas_per_sentence": MAX_COMMAS_PER_SENTENCE,
        "minimum_terminal_coverage_beats": MIN_TERMINAL_COVERAGE_BEATS,
        "minimum_terminal_punctuation_coverage": (
            MIN_TERMINAL_PUNCTUATION_COVERAGE
        ),
        "minimum_written_register_effective_units": (
            MIN_WRITTEN_REGISTER_EFFECTIVE_UNITS
        ),
        "minimum_written_register_matches": MIN_WRITTEN_REGISTER_MATCHES,
        "maximum_written_register_density": MAX_WRITTEN_REGISTER_DENSITY,
        "minimum_connectors_for_diversity": MIN_CONNECTORS_FOR_DIVERSITY,
        "maximum_dominant_connector_ratio": MAX_DOMINANT_CONNECTOR_RATIO,
        "minimum_uniform_cadence_beats": MIN_UNIFORM_CADENCE_BEATS,
        "maximum_near_median_beat_ratio": MAX_NEAR_MEDIAN_BEAT_RATIO,
        "uniform_cadence_median_window": UNIFORM_CADENCE_MEDIAN_WINDOW,
        "opening_editorial_window_beats": OPENING_EDITORIAL_WINDOW_BEATS,
        "maximum_dangling_connector_beat_count": 0,
    }
    if not applicable:
        metrics = {
            **base_metrics,
            "max_beat_effective_units": 0,
            "max_no_pause_effective_units": 0,
            "long_beat_count": 0,
            "long_no_pause_span_count": 0,
            "max_commas_in_sentence": 0,
            "comma_chain_count": 0,
            "terminal_punctuation_count": 0,
            "terminal_punctuation_coverage": 1.0,
            "written_register_match_count": 0,
            "written_register_matched_units": 0,
            "written_register_density": 0.0,
            "canned_phrase_match_count": 0,
            "connector_leading_beat_count": 0,
            "connector_unique_family_count": 0,
            "connector_dominant_family": "",
            "connector_dominant_ratio": 0.0,
            "connector_repeat_run_count": 0,
            "dangling_connector_beat_count": 0,
            "median_beat_effective_units": 0.0,
            "near_median_beat_count": 0,
            "near_median_beat_ratio": 0.0,
            "opening_editorial_scaffolding_beat_count": 0,
            "opening_editorial_scaffolding_families": (),
            "opening_first_non_scaffolding_beat_index": 0,
            "opening_editorial_scaffolding_cluster": False,
        }
        return {
            "policy_version": SPOKEN_STYLE_POLICY_VERSION,
            "language": str(language),
            "applicable": False,
            "gate_passed": True,
            "issue_codes": (),
            "blocking_issue_codes": (),
            "advisory_issue_codes": (),
            "hard_issue_codes": (),
            "issues": (),
            "metrics": metrics,
            "thresholds": thresholds,
            "details": _empty_details(),
        }

    allowlist = _normalized_allowlist(
        domain_allowlist,
        pronunciation_aliases=pronunciation_aliases,
    )
    opening_audit = _opening_editorial_scaffolding_audit(rows)
    beat_units: list[dict[str, object]] = []
    long_beats: list[dict[str, object]] = []
    no_pause_spans: list[dict[str, object]] = []
    long_no_pause_spans: list[dict[str, object]] = []
    comma_chains: list[dict[str, object]] = []
    terminal_beat_ids: list[str] = []
    missing_terminal_rows: list[dict[str, object]] = []
    written_matches: list[dict[str, object]] = []
    canned_matches: list[dict[str, object]] = []
    leading_connectors: list[dict[str, object]] = []
    dangling_connectors: list[dict[str, object]] = []

    max_commas = 0
    for beat_index, (beat_id, text) in enumerate(rows):
        units = effective_spoken_units(text, language)
        beat_row = {"beat_id": beat_id, "effective_units": units}
        beat_units.append(beat_row)
        if units > MAX_BEAT_EFFECTIVE_UNITS:
            long_beats.append(dict(beat_row))

        for span_index, match in enumerate(_PAUSE_FREE_SPAN.finditer(text)):
            span_text = match.group(0).strip()
            span_units = effective_spoken_units(span_text, language)
            if span_units <= 0:
                continue
            span = {
                "beat_id": beat_id,
                "span_index": span_index,
                "effective_units": span_units,
                "text": span_text,
            }
            no_pause_spans.append(span)
            if span_units > MAX_NO_PAUSE_EFFECTIVE_UNITS:
                long_no_pause_spans.append(dict(span))

        for sentence_index, match in enumerate(_SENTENCE.finditer(text)):
            sentence_text = match.group(0).strip()
            if not sentence_text:
                continue
            comma_count = sentence_text.count("，") + sentence_text.count(",")
            max_commas = max(max_commas, comma_count)
            if (
                comma_count > MAX_COMMAS_PER_SENTENCE
                and effective_spoken_units(sentence_text, language)
                > MAX_NO_PAUSE_EFFECTIVE_UNITS
            ):
                comma_chains.append(
                    {
                        "beat_id": beat_id,
                        "sentence_index": sentence_index,
                        "comma_count": comma_count,
                        "effective_units": effective_spoken_units(
                            sentence_text, language
                        ),
                        "text": sentence_text,
                    }
                )

        if text:
            if _has_terminal_punctuation(text):
                terminal_beat_ids.append(beat_id)
            else:
                missing_terminal_rows.append(
                    {"beat_id": beat_id, "text": text}
                )
        written_matches.extend(
            _lexical_matches(
                beat_id,
                text,
                terms=_WRITTEN_REGISTER_TERMS,
                allowlist=allowlist,
            )
        )
        canned_matches.extend(
            _lexical_matches(
                beat_id,
                text,
                terms=_CANNED_PHRASES,
                allowlist=allowlist,
            )
        )
        connector = _leading_connector(text, allowlist=allowlist)
        if connector is not None:
            surface, family = connector
            leading_connectors.append(
                {
                    "beat_id": beat_id,
                    "beat_index": beat_index,
                    "surface": surface,
                    "family": family,
                }
            )
        dangling = _DANGLING_CONNECTOR_AT_BEAT_END.search(text)
        if dangling is not None:
            dangling_connectors.append(
                {
                    "beat_id": beat_id,
                    "beat_index": beat_index,
                    "surface": dangling.group("surface"),
                    "text": text,
                }
            )

    terminal_coverage = (
        len(terminal_beat_ids) / len(nonempty_rows) if nonempty_rows else 1.0
    )
    written_matched_units = sum(
        effective_spoken_units(str(row["term"]), language)
        for row in written_matches
    )
    written_density = written_matched_units / total_units if total_units else 0.0
    repeat_runs = _connector_repeat_runs(leading_connectors)
    connector_counts = Counter(
        str(row["family"]) for row in leading_connectors
    )
    dominant_family = ""
    dominant_count = 0
    if connector_counts:
        dominant_family, dominant_count = sorted(
            connector_counts.items(), key=lambda item: (-item[1], item[0])
        )[0]
    dominant_ratio = (
        dominant_count / len(leading_connectors) if leading_connectors else 0.0
    )
    ordered_beat_units = sorted(
        int(value["effective_units"])
        for value in beat_units
        if int(value["effective_units"]) > 0
    )
    if ordered_beat_units:
        midpoint = len(ordered_beat_units) // 2
        median_beat_units = (
            float(ordered_beat_units[midpoint])
            if len(ordered_beat_units) % 2
            else (
                ordered_beat_units[midpoint - 1] + ordered_beat_units[midpoint]
            ) / 2.0
        )
    else:
        median_beat_units = 0.0
    near_median_beats = tuple(
        dict(value)
        for value in beat_units
        if int(value["effective_units"]) > 0
        and abs(float(value["effective_units"]) - median_beat_units)
        <= UNIFORM_CADENCE_MEDIAN_WINDOW
    )
    near_median_ratio = (
        len(near_median_beats) / len(ordered_beat_units)
        if ordered_beat_units
        else 0.0
    )

    issue_records: list[dict[str, object]] = []
    if long_no_pause_spans:
        issue_records.append(
            _issue(
                "spoken_no_pause_span_too_long",
                "advisory",
                f"{len(long_no_pause_spans)} span(s) exceed "
                f"{MAX_NO_PAUSE_EFFECTIVE_UNITS} effective units without a pause",
                tuple(dict(value) for value in long_no_pause_spans),
            )
        )
    if long_beats:
        issue_records.append(
            _issue(
                "spoken_beat_too_long",
                "advisory",
                f"{len(long_beats)} narration unit(s) exceed the pacing target of "
                f"{MAX_BEAT_EFFECTIVE_UNITS} effective units; visual decomposition "
                "may map one unit to multiple atomic visual beats",
                tuple(dict(value) for value in long_beats),
            )
        )
    if comma_chains:
        issue_records.append(
            _issue(
                "spoken_comma_chain",
                "advisory",
                f"{len(comma_chains)} sentence(s) use more than "
                f"{MAX_COMMAS_PER_SENTENCE} commas instead of spoken sentence breaks",
                tuple(dict(value) for value in comma_chains),
            )
        )
    if (
        len(nonempty_rows) >= MIN_TERMINAL_COVERAGE_BEATS
        and terminal_coverage < MIN_TERMINAL_PUNCTUATION_COVERAGE
    ):
        issue_records.append(
            _issue(
                "spoken_terminal_punctuation_coverage_low",
                "error",
                f"terminal punctuation covers {terminal_coverage:.3f} of non-empty "
                f"beats, below {MIN_TERMINAL_PUNCTUATION_COVERAGE:.2f}",
                tuple(dict(value) for value in missing_terminal_rows),
            )
        )
    if (
        total_units >= MIN_WRITTEN_REGISTER_EFFECTIVE_UNITS
        and len(written_matches) >= MIN_WRITTEN_REGISTER_MATCHES
        and written_density > MAX_WRITTEN_REGISTER_DENSITY
    ):
        issue_records.append(
            _issue(
                "spoken_written_register_density_high",
                "advisory",
                f"written-register terms occupy {written_density:.3f} of narration "
                f"units across {len(written_matches)} matches",
                tuple(dict(value) for value in written_matches),
            )
        )
    if canned_matches:
        issue_records.append(
            _issue(
                "spoken_canned_phrase",
                "advisory",
                f"found {len(canned_matches)} banned canned phrase occurrence(s)",
                tuple(dict(value) for value in canned_matches),
            )
        )
    if dangling_connectors:
        issue_records.append(
            _issue(
                "spoken_dangling_connector_at_beat_end",
                "error",
                f"found {len(dangling_connectors)} beat(s) ending with a "
                "connector whose clause starts in the next beat; keep each "
                "connector with the clause it governs",
                tuple(dict(value) for value in dangling_connectors),
            )
        )
    if bool(opening_audit["cluster_detected"]):
        families = ",".join(
            str(value) for value in opening_audit["families"]
        )
        issue_records.append(
            _issue(
                "spoken_opening_editorial_scaffolding_cluster",
                "advisory",
                "opening stacks editorial setup across "
                f"{opening_audit['matched_beat_count']} of the first "
                f"{OPENING_EDITORIAL_WINDOW_BEATS} spoken beats "
                f"(families={families}); use at most one brief setup line, "
                "start from a concrete subject, action, scene, decision, result, "
                "or direct conclusion, and keep ranking caveats and programme "
                "roadmaps out of the cold open",
                tuple(
                    dict(value) for value in opening_audit["matches"]
                ),
            )
        )
    if repeat_runs:
        issue_records.append(
            _issue(
                "spoken_connector_consecutive_repeat",
                "advisory",
                f"found {len(repeat_runs)} consecutive repeated connector family run(s)",
                tuple(dict(value) for value in repeat_runs),
            )
        )
    if (
        len(leading_connectors) >= MIN_CONNECTORS_FOR_DIVERSITY
        and dominant_count >= 4
        and dominant_ratio > MAX_DOMINANT_CONNECTOR_RATIO
    ):
        issue_records.append(
            _issue(
                "spoken_connector_diversity_low",
                "advisory",
                f"connector family {dominant_family!r} accounts for "
                f"{dominant_ratio:.3f} of {len(leading_connectors)} connector-led beats",
                tuple(dict(value) for value in leading_connectors),
            )
        )
    if (
        len(ordered_beat_units) >= MIN_UNIFORM_CADENCE_BEATS
        and near_median_ratio > MAX_NEAR_MEDIAN_BEAT_RATIO
    ):
        issue_records.append(
            _issue(
                "spoken_cadence_too_uniform",
                "advisory",
                f"{near_median_ratio:.3f} of narration beats sit within "
                f"{UNIFORM_CADENCE_MEDIAN_WINDOW} units of the {median_beat_units:g}-unit "
                "median; vary short transitions and medium explanations",
                near_median_beats,
            )
        )

    metrics = {
        **base_metrics,
        "max_beat_effective_units": max(
            (int(value["effective_units"]) for value in beat_units), default=0
        ),
        "max_no_pause_effective_units": max(
            (int(value["effective_units"]) for value in no_pause_spans), default=0
        ),
        "long_beat_count": len(long_beats),
        "long_no_pause_span_count": len(long_no_pause_spans),
        "max_commas_in_sentence": max_commas,
        "comma_chain_count": len(comma_chains),
        "terminal_punctuation_count": len(terminal_beat_ids),
        "terminal_punctuation_coverage": round(terminal_coverage, 6),
        "written_register_match_count": len(written_matches),
        "written_register_matched_units": written_matched_units,
        "written_register_density": round(written_density, 6),
        "canned_phrase_match_count": len(canned_matches),
        "connector_leading_beat_count": len(leading_connectors),
        "connector_unique_family_count": len(connector_counts),
        "connector_dominant_family": dominant_family,
        "connector_dominant_ratio": round(dominant_ratio, 6),
        "connector_repeat_run_count": len(repeat_runs),
        "dangling_connector_beat_count": len(dangling_connectors),
        "median_beat_effective_units": median_beat_units,
        "near_median_beat_count": len(near_median_beats),
        "near_median_beat_ratio": round(near_median_ratio, 6),
        "opening_editorial_scaffolding_beat_count": opening_audit[
            "matched_beat_count"
        ],
        "opening_editorial_scaffolding_families": opening_audit["families"],
        "opening_first_non_scaffolding_beat_index": opening_audit[
            "first_non_scaffolding_beat_index"
        ],
        "opening_editorial_scaffolding_cluster": opening_audit[
            "cluster_detected"
        ],
    }
    issue_codes = tuple(str(value["code"]) for value in issue_records)
    blocking_issue_codes = tuple(
        str(value["code"])
        for value in issue_records
        if str(value["code"]) in BLOCKING_SPOKEN_STYLE_ISSUE_CODES
    )
    advisory_issue_codes = tuple(
        str(value["code"])
        for value in issue_records
        if str(value["code"]) not in BLOCKING_SPOKEN_STYLE_ISSUE_CODES
    )
    hard_issue_codes = tuple(
        str(value["code"])
        for value in issue_records
        if value["severity"] == "hard"
    )
    return {
        "policy_version": SPOKEN_STYLE_POLICY_VERSION,
        "language": str(language),
        "applicable": True,
        "gate_passed": not blocking_issue_codes,
        "issue_codes": issue_codes,
        "blocking_issue_codes": blocking_issue_codes,
        "advisory_issue_codes": advisory_issue_codes,
        "hard_issue_codes": hard_issue_codes,
        "issues": tuple(issue_records),
        "metrics": metrics,
        "thresholds": thresholds,
        "details": {
            "beat_units": tuple(beat_units),
            "long_beats": tuple(long_beats),
            "long_no_pause_spans": tuple(long_no_pause_spans),
            "comma_chains": tuple(comma_chains),
            "terminal_punctuation_beat_ids": tuple(terminal_beat_ids),
            "missing_terminal_rows": tuple(missing_terminal_rows),
            "written_register_matches": tuple(written_matches),
            "canned_phrase_matches": tuple(canned_matches),
            "leading_connectors": tuple(leading_connectors),
            "connector_repeat_runs": tuple(repeat_runs),
            "dangling_connectors": tuple(dangling_connectors),
            "near_median_beats": tuple(near_median_beats),
            "opening_editorial_scaffolding_matches": opening_audit["matches"],
            "opening_beat_ids": opening_audit["opening_beat_ids"],
        },
    }


def spoken_style_issues(audit: Mapping[str, object]) -> tuple[str, ...]:
    """Project blocking audit failures into bounded Planning Critic feedback."""

    raw_issues = audit.get("issues")
    if not isinstance(raw_issues, (list, tuple)):
        return ()
    projected: list[str] = []
    for value in raw_issues:
        if not isinstance(value, Mapping):
            continue
        code = str(value.get("code") or "").strip()
        message = str(value.get("message") or "").strip()
        if code in BLOCKING_SPOKEN_STYLE_ISSUE_CODES:
            location = _bounded_issue_beat_ids(value.get("evidence"), limit=8)
            suffix = f"; beat_ids={','.join(location)}" if location else ""
            projected.append(
                f"{code}:{message}{suffix}" if message else f"{code}{suffix}"
            )
    return tuple(projected)


def _normalized_allowlist(
    values: Sequence[str],
    *,
    pronunciation_aliases: Mapping[str, str] | None,
) -> tuple[str, ...]:
    alias_terms: tuple[str, ...] = ()
    if pronunciation_aliases:
        alias_terms = tuple(
            str(value)
            for item in pronunciation_aliases.items()
            for value in item
        )
    return tuple(
        sorted(
            {
                term
                for term in (
                    str(value).strip().casefold()
                    for value in (*values, *alias_terms)
                )
                if term
            },
            key=lambda value: (-len(value), value),
        )
    )


def _allowlisted_intervals(text: str, allowlist: Sequence[str]) -> tuple[tuple[int, int], ...]:
    intervals: list[tuple[int, int]] = []
    for term in allowlist:
        start = 0
        while True:
            index = text.find(term, start)
            if index < 0:
                break
            intervals.append((index, index + len(term)))
            start = index + max(1, len(term))
    return tuple(sorted(intervals))


def _is_allowlisted(
    start: int,
    end: int,
    intervals: Sequence[tuple[int, int]],
) -> bool:
    return any(start >= left and end <= right for left, right in intervals)


def _lexical_matches(
    beat_id: str,
    text: str,
    *,
    terms: Sequence[str],
    allowlist: Sequence[str],
) -> tuple[dict[str, object], ...]:
    normalized = text.casefold()
    allowed = _allowlisted_intervals(normalized, allowlist)
    candidates: list[tuple[int, int, str]] = []
    for term in sorted(terms, key=lambda value: (-len(value), value)):
        normalized_term = term.casefold()
        start = 0
        while True:
            index = normalized.find(normalized_term, start)
            if index < 0:
                break
            end = index + len(normalized_term)
            if not _is_allowlisted(index, end, allowed):
                candidates.append((index, end, term))
            start = index + max(1, len(normalized_term))

    # Prefer the longest phrase at one position and avoid nested double-counting.
    selected: list[tuple[int, int, str]] = []
    for candidate in sorted(
        candidates, key=lambda value: (value[0], -(value[1] - value[0]), value[2])
    ):
        start, end, _ = candidate
        if any(start < prior_end and end > prior_start for prior_start, prior_end, _ in selected):
            continue
        selected.append(candidate)
    return tuple(
        {
            "beat_id": beat_id,
            "term": term,
            "start": start,
            "end": end,
        }
        for start, end, term in selected
    )


def _has_terminal_punctuation(text: str) -> bool:
    normalized = text.rstrip()
    while normalized and normalized[-1] in _TRAILING_CLOSERS:
        normalized = normalized[:-1].rstrip()
    return bool(normalized and normalized[-1] in _TERMINAL_PUNCTUATION)


def _leading_connector(
    text: str,
    *,
    allowlist: Sequence[str],
) -> tuple[str, str] | None:
    normalized = _LEADING_DECORATION.sub("", text.casefold())
    allowed = _allowlisted_intervals(normalized, allowlist)
    for surface, family in _LEADING_CONNECTORS:
        value = surface.casefold()
        if normalized.startswith(value) and not _is_allowlisted(0, len(value), allowed):
            return surface, family
    return None


def _connector_repeat_runs(
    connectors: Sequence[Mapping[str, object]],
) -> tuple[dict[str, object], ...]:
    if not connectors:
        return ()
    runs: list[dict[str, object]] = []
    start = 0
    while start < len(connectors):
        first = connectors[start]
        family = str(first["family"])
        surface = str(first["surface"]).casefold()
        end = start + 1
        while end < len(connectors):
            previous = connectors[end - 1]
            current = connectors[end]
            if (
                str(current["surface"]).casefold() != surface
                or int(current["beat_index"]) != int(previous["beat_index"]) + 1
            ):
                break
            end += 1
        if end - start >= 2:
            members = connectors[start:end]
            runs.append(
                {
                    "family": family,
                    "surface": str(first["surface"]),
                    "beat_ids": tuple(str(value["beat_id"]) for value in members),
                    "surfaces": tuple(str(value["surface"]) for value in members),
                    "length": len(members),
                }
            )
        start = end
    return tuple(runs)


def _issue(
    code: str,
    severity: str,
    message: str,
    evidence: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    return {
        "code": code,
        "severity": severity,
        "message": message,
        "evidence": tuple(dict(value) for value in evidence),
    }


def _bounded_issue_beat_ids(
    evidence: object,
    *,
    limit: int,
) -> tuple[str, ...]:
    if limit < 1 or not isinstance(evidence, (list, tuple)):
        return ()
    selected: list[str] = []
    seen: set[str] = set()
    for row in evidence:
        if not isinstance(row, Mapping):
            continue
        raw_values: list[object] = []
        if row.get("beat_id") is not None:
            raw_values.append(row["beat_id"])
        beat_ids = row.get("beat_ids")
        if isinstance(beat_ids, (list, tuple)):
            raw_values.extend(beat_ids)
        for raw_value in raw_values:
            beat_id = str(raw_value).strip()
            if not beat_id or beat_id in seen:
                continue
            selected.append(beat_id)
            seen.add(beat_id)
            if len(selected) >= limit:
                return tuple(selected)
    return tuple(selected)


def _empty_details() -> dict[str, tuple[object, ...]]:
    return {
        "beat_units": (),
        "long_beats": (),
        "long_no_pause_spans": (),
        "comma_chains": (),
        "terminal_punctuation_beat_ids": (),
        "missing_terminal_rows": (),
        "written_register_matches": (),
        "canned_phrase_matches": (),
        "leading_connectors": (),
        "connector_repeat_runs": (),
        "dangling_connectors": (),
        "near_median_beats": (),
        "opening_editorial_scaffolding_matches": (),
        "opening_beat_ids": (),
    }


__all__ = [
    "BLOCKING_SPOKEN_STYLE_ISSUE_CODES",
    "MAX_BEAT_EFFECTIVE_UNITS",
    "MAX_NO_PAUSE_EFFECTIVE_UNITS",
    "SPOKEN_STYLE_POLICY_VERSION",
    "audit_spoken_style",
    "effective_spoken_units",
    "opening_editorial_scaffolding_families",
    "spoken_style_rows_from_script",
    "spoken_style_issues",
]
