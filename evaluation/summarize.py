"""Build evaluation tables from per-topic scores."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import fmean, stdev

HERE = Path(__file__).resolve().parent
FIVE = ("theme_alignment", "content_richness", "narrative_coherence", "editing_smoothness", "visual_quality")
SEVEN = ("narration_content_quality", "audio_production_quality", "visual_presentation_quality",
         "av_semantic_alignment", "av_temporal_alignment", "local_editorial_continuity",
         "global_narrative_coherence")
D4 = ("D4_supported", "D4_contradicted", "D4_unknown")
TASK = ("S1", "S2", "S3", "S4", "S6", "S7")
SEARCH = ("task_completion", "fact_accuracy", "traceable_anchors", "adequate_data",
          "freshness", "narrative", "visual_support", "av_quality", "total_100")


def read(name, directory=HERE):
    with (directory / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_local(directory, name):
    return read(name, directory) if (directory / name).is_file() else []


def group(rows, *keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[key] for key in keys)].append(row)
    return result


def observed(rows, key):
    return [float(row[key]) for row in rows if row[key] != ""]


def dimension_means(rows, metrics):
    values = {metric: observed(rows, metric) for metric in metrics}
    means = {metric: fmean(data) if data else None for metric, data in values.items()}
    return {
        **means,
        **{metric + "_n": len(data) for metric, data in values.items()},
        "mean": fmean(means.values()) if all(value is not None for value in means.values()) else None,
    }


def quality_tables(scores_dir):
    five_table, eight_table = [], []
    for (method,), rows in group(read_local(scores_dir, "quality_five.csv"), "method").items():
        scored = [row for row in rows if row["status"] == "evaluated"]
        totals = [fmean(float(row[key]) for key in FIVE) for row in scored]
        five_table.append({"method": method, "slots": len(rows), "available": len(scored),
                           **dimension_means(scored, FIVE), "sample_std": stdev(totals) if len(totals) > 1 else None})
    for (method,), rows in group(read_local(scores_dir, "quality_eight.csv"), "method").items():
        scored = [row for row in rows if row["status"] == "evaluated"]
        counts = {key: sum(observed(scored, key)) for key in D4}
        total = sum(counts.values())
        eight_table.append({
            "method": method, "slots": len(rows), "available": len(scored),
            **dimension_means(scored, SEVEN),
            **counts,
            **{key + "_percent": (100 * count / total if total else None) for key, count in counts.items()},
        })
    return five_table, eight_table


def task_table(scores_dir):
    categories = {
        row["sample_id"]: row["task_category_id"]
        for row in json.loads((HERE / "topics_114.json").read_text(encoding="utf-8"))
    }
    valid = [r for r in read_local(scores_dir, "task_scores.csv") if r["status"] == "evaluated"]
    cohorts = {"available_videos": valid}
    if len({r["method"] for r in valid}) == 5:
        common = {
            key for (key,), rows in group(valid, "sample_id").items()
            if len({r["method"] for r in rows}) == 5
        }
        cohorts["matched_all_five"] = [r for r in valid if r["sample_id"] in common]
    table = []
    for cohort, rows in cohorts.items():
        for (method,), selected in group(rows, "method").items():
            tagged = [{**r, "category": categories[r["sample_id"]]} for r in selected]
            by_scope = {("ALL",): selected, **group(tagged, "category")}
            visual_types = {"G5B", "G5C"}
            by_scope["narrative_five",] = [r for r in tagged if r["category"] not in visual_types]
            by_scope["visual_two",] = [r for r in tagged if r["category"] in visual_types]
            for (scope,), subset in by_scope.items():
                table.append({"cohort": cohort, "scope": scope, "method": method, "topics": len(subset),
                              **dimension_means(subset, TASK)})
    return table


def search_table():
    rows = read("search_scores.csv")
    table = []
    for (scope,), subset in {("ALL",): rows, **group(rows, "group")}.items():
        for metric in SEARCH:
            on = observed(subset, metric + "_on")
            off = observed(subset, metric + "_off")
            assert len(on) == len(off) == len(subset)
            differences = [a - b for a, b in zip(on, off)]
            table.append({
                "scope": scope, "metric": metric, "pairs": len(differences),
                "on": fmean(on), "off": fmean(off), "on_minus_off": fmean(differences),
                "on_wins": sum(delta > 0.5 for delta in differences),
                "ties": sum(abs(delta) <= 0.5 for delta in differences),
                "off_wins": sum(delta < -0.5 for delta in differences),
            })
    return table


def visual_table(scores_dir):
    metrics = ("direct", "contextual", "insufficient")
    table = []
    filename = "visual_match_counts.csv"
    source = read(filename, scores_dir) if (scores_dir / filename).is_file() else read(filename)
    for (comparison, condition), rows in group(source, "comparison", "condition").items():
        counts = {metric: sum(int(row[metric]) for row in rows) for metric in metrics}
        total = sum(counts.values())
        table.append({
            "comparison": comparison, "condition": condition,
            "total_prompts": len(rows),
            "completed": sum(row["completed"] == "True" for row in rows),
            "matched_prompts": sum(row["matched_for_visual"] == "True" for row in rows),
            "contributing_prompts": sum(any(int(row[m]) for m in metrics) for row in rows),
            "statements": total,
            **{metric + "_percent": 100 * count / total if total else None for metric, count in counts.items()},
        })
    return table


def component_table():
    table = []
    for (comparison, condition), rows in group(read("paired_component_scores.csv"), "comparison", "condition").items():
        table.append({"comparison": comparison, "condition": condition, "pairs": len(rows),
                      **dimension_means(rows, SEVEN)})
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--scores-dir", type=Path, default=Path("results/scores"),
        help="Directory containing your evaluation CSV inputs.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    five, eight = quality_tables(args.scores_dir)
    tables = {
        "quality_five": five,
        "quality_eight": eight,
        "task_quality": task_table(args.scores_dir),
        "search_on_off": search_table(),
        "visual_matching": visual_table(args.scores_dir),
        "component_quality": component_table(),
    }
    populated = {name: records for name, records in tables.items() if records}
    for name, records in populated.items():
        with (args.output_dir / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print(f"Wrote {len(populated)} tables to {args.output_dir}")


if __name__ == "__main__":
    main()
