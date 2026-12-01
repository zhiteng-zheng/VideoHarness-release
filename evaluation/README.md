# Evaluation

This package contains the task prompts, contracts, and judging protocols
for independent evaluation. All joins use the stable `VH` sample identifiers
in [topics_114.json](topics_114.json).

| File | Contents |
|---|---|
| `topics_114.json` | Original prompts, titles, subject categories and the seven task-structure categories |
| `task_contracts_114.json` | Required content, explanatory functions and relations for each task |
| `study_cohorts.json` | The 40 Search ON/OFF pairs and the fixed 40-topic component subset |
| `search_scores.csv` | Paired search scores on the 100-point scale |
| `visual_match_counts.csv` | Component-ablation visual match counts and matched-pair membership |
| `paired_component_scores.csv` | Quality ratings for completed component-ablation pairs |
| `judge_prompts.json` | Judge instructions, rubrics and rating anchors with input placeholders |

## Summarize your scores

Save your scoring CSVs under `results/scores/`. Use one row per
`(sample_id, method)` and set `status` to `evaluated` or `missing_video`.
Use these headers for the metrics you evaluate:

```text
quality_five.csv
sample_id,method,status,theme_alignment,content_richness,narrative_coherence,editing_smoothness,visual_quality

quality_eight.csv
sample_id,method,status,narration_content_quality,audio_production_quality,visual_presentation_quality,av_semantic_alignment,av_temporal_alignment,local_editorial_continuity,global_narrative_coherence,D4_supported,D4_contradicted,D4_unknown

task_scores.csv
sample_id,method,status,S1,S2,S3,S4,S6,S7
```

For visual–narration matching, supply `visual_match_counts.csv` with
the header shown in the component-ablation CSV above. Set `comparison`
to `main` and `condition` to the system name for the main comparison.

Run from the checkout root:

```sh
python evaluation/summarize.py --scores-dir results/scores --output-dir results/tables
```

The script writes tables for the supplied scoring files and the paired-study
data. Empty scores are excluded
from the corresponding denominator. A score of zero remains a valid score.
Missing videos contribute to task counts, but have no quality scores.
Manual-assistance flags identify videos included in the study.

## Evaluation rules

- **Five-axis quality.** Theme alignment, content richness, narrative
  coherence, editing smoothness and visual quality are rated from 1 to 5.
  Average the five scores per video, then report the mean and sample
  standard deviation across evaluated videos. The judge receives independent
  ASR of the final soundtrack and observations from chronological sampled
  frames, including frames around cuts.
- **Dimension-specific quality.** D1, D2, D3, D5, D6, D7 and D8 use 1–5
  ratings. Average available ratings for each dimension first, then give the
  seven dimension means equal weight. D4 separately pools supported,
  contradicted and unknown counts. For unified D6, an AV observer receives
  actual video and audio excerpts, and the judge rates timing against
  matched events with independent acoustic anchors. A clip without an
  assessable timing relation has a blank D6.
- **Task-contract metrics.** S1 measures the importance-weighted share of
  required content with the specified supporting evidence. S2 measures
  required function coverage. S3 measures satisfied narrative relations.
  S4 compares the actual and target duration shares, including the
  unassigned duration, using one minus half their absolute deviations.
  S6 is the supported claim share. S7 is the legally matched visual
  duration share. Convert shares to 0–100. The overall mean gives the six
  dimension means equal weight. The script reports both all available
  videos and the common-topic cohort.
- **Search ON/OFF.** Each pair uses a shared brief and evidence cutoff.
  The eight weights are task completion 10, factual accuracy 10,
  traceability 20, data adequacy 15, freshness 15, narrative 5, visual
  support 17 and media quality 8. The published scores use these weights
  on the paired judge assessments. A gap of at most 0.5 points in either
  direction is a tie. Report the total, 2026-news and other-topic groups.
- **Visual–narration matching.** Direct matches depict the central visible
  content. Contextual matches illustrate the narration without depicting
  every detail. Insufficient matches include unrelated or conflicting
  visuals. Pool statement counts per system. For ablations, count completed
  outputs across the 40 frozen topics and pool statements only on the
  matched completed pairs. This matching measure is separate from D4's
  evidence validity.
- **Component comparisons.** Global assignment replaces joint assignment
  with sequential greedy selection. Visual verification omits the
  candidate-specific representative-frame review while retaining the source
  catalog. Gap-aware feedback removes the structured gap details from
  supplemental query planning. Compare each variant with the full system
  on the same fixed topic set, and report completion separately from
  quality on completed pairs.

## Generate and score new outputs

1. Select rows from `topics_114.json`. Use the recorded prompt and one fixed
   configuration for the compared runs. The
   [production CLI](../README.md#produce-a-video) writes each final MP4 to
   its own output directory. For a new Search comparison, use
   `--realtime-research off` for OFF and verify that the research branch
   actually runs under `--realtime-research auto` for ON.
2. Extract the final soundtrack and obtain an independent transcript.
   Prepare chronological video evidence appropriate to the selected metric.
   Use actual audio for D2 and actual audiovisual excerpts for unified D6.
   For task-contract evaluation, provide the matching contract and ordered
   frame observations. Blind the condition and randomize order for paired
   study inputs.
3. Apply the judge templates to your own input evidence. The study uses
   GPT-6.1 Sol for text and visual judgments and Gemini 3.8 Flash for
   D2 audio and D6 audiovisual observation. Record each assessment using
   the released CSV schema. A new model or newly sampled evidence changes
   the scoring conditions.
4. Save your scores using the input headers above and run the table
   summarizer.
