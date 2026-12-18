"""Offline retrieval calibration and trace analysis for the thesis comparisons."""
import argparse
import gzip
import json
import math
import sys
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from study_matcher.io import sha256_file, write_json, write_jsonl
from study_matcher.failure_analysis import normalize_trace

CACHE = ROOT / ".cache/study_matcher"
DEV = CACHE / "samples/alessandro-seed-sweep-2k-pdfs-v1"
AUDIT = CACHE / "runs/alessandro-seed-sweep-2k-v1/retrieval_audit.jsonl"


def records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        for line in handle:
            yield json.loads(line)


def indexed(rows):
    result = {}
    for row in rows:
        key = row["query_id"]
        if key in result:
            raise ValueError(f"Duplicate query {key}")
        result[key] = row
    return result


def dense_top(row):
    if not row["query_publication_excluded"]:
        raise ValueError("Unmasked audit")
    candidates = [c for c in row["ranked_candidates"] if c["route_ranks"].get("dense") == 1]
    if len(candidates) != 1:
        raise ValueError("Expected one top semantic study")
    c = candidates[0]
    score = c["route_scores"]["dense"]
    if not math.isfinite(score):
        raise ValueError("Invalid semantic similarity")
    return c["study_id"], score


def calibration_curve(rows):
    ranked = sorted(rows, key=lambda r: r["score"], reverse=True)
    correct = sum(r["expected_study_id"] is None for r in ranked)
    false_links = 0
    curve = []
    def add(threshold):
        curve.append(dict(threshold=threshold, correct=correct, false_links=false_links))
    add(math.nextafter(ranked[0]["score"], math.inf))
    for score, group in groupby(ranked, key=lambda r: r["score"]):
        for r in group:
            hit = r["study_id"] == r["expected_study_id"]
            correct += int(hit) - int(r["expected_study_id"] is None)
            false_links += int(not hit)
        add(score)
    return curve


def calibrate(args):
    query_path = DEV / "benchmark_queries.jsonl"
    queries = indexed(records(query_path))
    audit_manifest = json.loads((AUDIT.parent / "failure_analysis_manifest.json").read_text())
    index = json.loads((DEV / "index_manifest.json").read_text())
    if audit_manifest["qdrant_collection"] != index["collection_name"] or sha256_file(AUDIT) != audit_manifest["output_sha256"][AUDIT.name]:
        raise ValueError("Calibration audit differs from its source manifest")
    rows = []
    for row in records(AUDIT):
        query = queries[row["query_id"]]
        if row["query_publication_id"] != query["query_publication_id"]:
            raise ValueError("Publication identity mismatch")
        study, score = dense_top(row)
        rows.append(dict(query_id=query["query_id"], study_id=study, score=score,
                         expected_study_id=query["expected_study_id"]))
    if indexed(rows).keys() != queries.keys() or len(rows) != 2000:
        raise ValueError("Incomplete calibration cohort")
    curve = calibration_curve(rows)
    best = max(curve, key=lambda r: (r["correct"], -r["false_links"], r["threshold"]))
    args.output.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output / "scores.jsonl", rows)
    write_jsonl(args.output / "curve.jsonl", curve)
    receipt = dict(**best, query_count=len(rows), accuracy=best["correct"]/len(rows),
                   hashes={p.name:sha256_file(p) for p in (AUDIT, query_path, DEV/"index_manifest.json",
                           args.output/"scores.jsonl", args.output/"curve.jsonl")})
    write_json(args.output / "threshold.json", receipt)
    print(json.dumps(receipt))


def extract(args):
    queries = indexed(records(args.queries))
    rows = []
    for trace in records(args.traces):
        q = queries[trace["query_id"]]
        if trace.get("query_publication_id") != q.get("query_publication_id"):
            raise ValueError("Trace publication mismatch")
        target = q["expected_study_id"]
        normalized = normalize_trace(trace, expected_study_id=target)
        ordered = {}
        dense = {}
        exhausted = None
        events = trace["provenance"]["events"]
        for event in sorted(events, key=lambda e: e["sequence"]):
            details = event.get("details") or {}
            tool = details.get("tool", "")
            if event["event_type"] != "tool_execution" or not tool.startswith("search_"):
                continue
            if (details.get("diagnostics") or {}).get("error"):
                continue
            diag = details.get("diagnostics") or {}
            if tool == "search_semantic_candidates" and diag.get("has_more") is False:
                exhausted = diag.get("rank_end") or 0
            for hit in sorted(details["result"], key=lambda c: c["rank"]):
                ordered.setdefault(hit["study_id"], len(ordered)+1)
                if tool == "search_semantic_candidates" and hit["rank"] <= 10:
                    pair = (hit["study_id"], hit["score"])
                    if dense.setdefault(hit["rank"], pair) != pair:
                        raise ValueError("Conflicting semantic ranking")
        rows.append(dict(query_id=q["query_id"], query_publication_id=q.get("query_publication_id"),
                         disclosed_count=len(ordered), dense=dense, dense_exhausted_at=exhausted,
                         target_disclosure_position=ordered.get(target),
                         target_inspected=normalized["target_inspected"],
                         target_compared=normalized["target_compared"], status=trace["status"]))
    if indexed(rows).keys() != queries.keys():
        raise ValueError("Trace and query IDs differ")
    write_jsonl(args.output, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    cal = commands.add_parser("calibrate")
    cal.add_argument("--output", type=Path, default=CACHE/"thesis_comparisons/calibration")
    cal.set_defaults(run=calibrate)
    trace = commands.add_parser("extract-retrieval")
    for field in ("queries", "traces", "output"):
        trace.add_argument("--"+field, type=Path, required=True)
    trace.set_defaults(run=extract)
    from thesis_baseline import baseline
    base = commands.add_parser("baseline")
    for field in ("queries", "extracted", "output"):
        base.add_argument("--"+field, type=Path, required=True)
    base.add_argument("--threshold", type=Path, default=ROOT/"thesis/evidence/rq1_frozen_semantic_threshold.json")
    base.add_argument("--index-manifest", type=Path, required=True)
    base.add_argument("--audit", type=Path, action="append", default=[])
    base.add_argument("--execute", action="store_true")
    base.set_defaults(run=baseline)
    from thesis_ablation import launch, launch_suite
    arm = commands.add_parser("ablate")
    arm.add_argument("--arm", choices=list("ABCDEFGH"), required=True)
    arm.add_argument("--execute", action="store_true")
    arm.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    arm.set_defaults(run=launch)
    commands.add_parser("ablate-suite").set_defaults(run=launch_suite)
    followup = commands.add_parser("ablate-followup")
    followup.set_defaults(run=launch_suite)
    followup.add_argument("--arms", nargs="+", choices=list("FGH"), default=list("FGH"))
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
