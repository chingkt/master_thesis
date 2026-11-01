"""Offline reconstruction of reserved historical comparison calls; no training split."""
from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
import re
from typing import Any

from .comparison_dataset import PACKET_QUESTION, load_comparison_dataset, validate_packet
from .io import canonical_json, read_json, read_jsonl, sha256_file, sha256_text, write_json, write_jsonl, write_text

RECIPE = "reserved-historical-comparison-v1"


def alias_packet(packet: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """Preserve order, evidence and question; replace IDs even within rationale prose."""
    studies = packet["candidate_studies"]
    aliases = {s["study_id"]: f"S{i + 1}" for i, s in enumerate(studies)}
    pubs = list(dict.fromkeys([packet["query_publication"]["publication_id"]] +
                             [p["publication_id"] for s in studies for p in s["publications"]] +
                             list(packet.get("targeted_full_text_evidence", {}))))
    aliases.update({pid: f"P{i + 1}" for i, pid in enumerate(pubs)})
    ordered = sorted(aliases, key=len, reverse=True)

    def replace(value):
        if isinstance(value, str):
            for original in ordered:
                value = value.replace(original, aliases[original])
            return value
        if isinstance(value, list):
            return [replace(v) for v in value]
        if isinstance(value, dict):
            return {replace(k): replace(v) for k, v in value.items()}
        return value

    return replace(packet), aliases


def review_flags(packet: dict[str, Any], target: str | None) -> list[str]:
    """Screen for missing evidence/possible label ambiguity, without adjudicating identity."""
    query = packet["query_publication"]
    normalize = lambda x: " ".join(re.findall(r"\w+", str(x).casefold()))
    title = normalize(query.get("title", ""))
    flags = []
    if not query.get("abstract"):
        flags.append("query_has_no_abstract")
    for study in packet["candidate_studies"]:
        sid = study["study_id"]
        if all(not p.get("abstract") for p in study["publications"]):
            flags.append(f"{sid}:no_candidate_abstract")
        if study.get("missing_publication_ids"):
            flags.append(f"{sid}:missing_linked_publications")
        for pub in study["publications"]:
            other = normalize(pub.get("title", ""))
            if title and other and SequenceMatcher(None, title, other).ratio() >= .85:
                flags.append(f"{sid}:high_title_similarity" + (":nonreference" if sid != target else ""))
            if set(query.get("registration_ids", [])) & set(pub.get("registration_ids", [])):
                flags.append(f"{sid}:shared_registration_id" + (":nonreference" if sid != target else ""))
    return sorted(set(flags))


def prepare_reserved_benchmark(dataset: Path, output: Path, *, expected_studies: int = 76) -> dict[str, Any]:
    """Use the final historical call per study; retain every call as a secondary archive.

    Select by event order before evaluating any new prompt. Never add a reference
    candidate or refresh old evidence; this measures the historical supplied task.
    """
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Benchmark already exists: {output}")
    manifest, development = load_comparison_dataset(dataset)
    withheld_path = dataset / "withheld_cases.json"
    if sha256_file(withheld_path) != manifest["withheld_benchmark"]["exclusion_sha256"]:
        raise ValueError("Withheld manifest hash mismatch")
    withheld = read_json(withheld_path)
    for name, digest in withheld["source_files"].items():
        if sha256_file(Path(name)) != digest:
            raise ValueError(f"Historical source hash mismatch: {name}")
    sources = [Path(p) for p in withheld["source_files"]]
    query_path = next(p for p in sources if p.name == "benchmark_queries.jsonl")
    diagnostics_path = next(p for p in sources if p.name == "diagnostic_cases.jsonl")
    trace_path = diagnostics_path.parent / "traces.jsonl"
    queries = {r["query_id"]: r for r in read_jsonl(query_path)}
    diagnostics = {r["query_id"]: r for r in read_jsonl(diagnostics_path)}
    wanted = set(withheld["excluded_query_ids"])
    reserved = set(withheld["excluded_study_ids"])
    if len(wanted) != expected_studies or len(reserved) != expected_studies:
        raise ValueError("Unexpected number of reserved studies")
    # Check all linked reserved publications, not just each masked query.
    all_aliases = {k for rows in development.values() for r in rows for k in r["provenance"]["aliases"]}
    reserved_pubs = {queries[q]["query_publication_id"] for q in wanted}
    profile_paths = []
    if manifest.get("source_dataset"):
        for split in ("train", "validation"):
            path = Path(manifest["source_dataset"]) / split / "study_profiles.jsonl"
            profile_paths.append(path)
            for study in read_jsonl(path):
                if study["study_id"] in reserved:
                    reserved_pubs.update(study.get("publication_ids", []))
    if all_aliases & (reserved | reserved_pubs):
        raise ValueError("Reserved source or query publication leaked into development packets")
    traces = {}
    for trace in read_jsonl(trace_path):
        qid = trace.get("query_id")
        if qid in wanted:
            if qid in traces:
                raise ValueError(f"Duplicate historical trace: {qid}")
            traces[qid] = trace
    if set(traces) != wanted:
        raise ValueError("Missing historical traces")
    primary, calls, archive, reviews, excluded = [], [], [], [], []
    for qid in sorted(wanted):
        query, trace = queries[qid], traces[qid]
        if query["source_study_id"] not in reserved or diagnostics[qid]["primary_cause"] != "comparison_failure":
            raise ValueError("Reserved query/source/diagnosis mismatch")
        events = trace["provenance"]["events"]
        starts = [e for e in events if e["event_type"] == "comparison_started"]
        if not starts:
            excluded.append({"query_id": qid, "reason": "no_recorded_comparison_input"})
            continue
        for ordinal, event in enumerate(starts, 1):
            details = event["details"]
            packet, aliases = alias_packet(details["input"])
            # The older sweep predates this field. Add only the standard neutral
            # question required by the current packet contract, never the answer.
            question_added = "identity_question" not in packet
            packet.setdefault("identity_question", PACKET_QUESTION)
            target = query.get("expected_study_id")
            if (target is None) != (query["expected_decision"] == "create_new"):
                raise ValueError("Inconsistent historical decision label")
            reasons = []
            if details.get("model_input_compaction"):
                reasons.append("historical_model_input_was_compacted")
            if target is not None and target not in aliases:
                reasons.append("reference_not_supplied")
            row = {"example_id": f"reserved:{qid}:call:{ordinal}", "split": "reserved",
                   "query_id": qid, "source_study_id": query["source_study_id"], "input": packet,
                   "expected_study_id": aliases.get(target), "packet_sha256": sha256_text(canonical_json(packet)),
                   "eligible": not reasons, "exclusion_reasons": reasons,
                   "provenance": {"aliases": aliases, "trace_sequence": event["sequence"],
                                  "call_ordinal": ordinal, "historical_call_count": len(starts),
                                  "neutral_question_added": question_added,
                                  "is_final_call": ordinal == len(starts), "historical_expected_study_id": target,
                                  "historical_outcome": diagnostics[qid]["outcome"],
                                  "historical_subtype": diagnostics[qid].get("subtype"),
                                  "manual_review_status": "unreviewed", "reference_status": "source_membership_not_clinically_adjudicated"}}
            if not reasons:
                validate_packet(row)
            row["review_flags"] = review_flags(packet, row["expected_study_id"])
            # Archive includes complete original inputs and the related attempt/output events.
            end = starts[ordinal]["sequence"] if ordinal < len(starts) else float("inf")
            archive.append({"example_id": row["example_id"], "original_input": details["input"],
                            "events": [e for e in events if event["sequence"] <= e["sequence"] < end],
                            "historical_final_decision": trace.get("decision"), "diagnostic": diagnostics[qid]})
            calls.append(row)
            if ordinal == len(starts):
                if reasons:
                    excluded.append({"query_id": qid, "reason": reasons})
                else:
                    primary.append(row)
                reviews.append({"example_id": row["example_id"], "query_id": qid,
                                "source_study_id": query["source_study_id"], "eligible": not reasons,
                                "expected_study_id": row["expected_study_id"], "review_flags": row["review_flags"],
                                "review_status": "unreviewed", "label_supported_by_visible_evidence": None,
                                "proposed_expected_study_id": None, "reviewer": None, "notes": None})
    if {queries[q]["source_study_id"] for q in wanted} != reserved:
        raise ValueError("Reserved studies do not match query sources")
    write_jsonl(output / "benchmark.jsonl", primary)
    write_jsonl(output / "all_calls.jsonl", calls)
    write_jsonl(output / "historical_archive.jsonl", archive)
    write_jsonl(output / "review_template.jsonl", reviews)
    write_json(output / "excluded_cases.json", excluded)
    for row in primary:
        write_json(output / "cases" / f"{row['query_id'].rsplit(':', 1)[-1]}.json", row)
    summary = {"reserved_studies": len(wanted), "eligible_primary_studies": len(primary),
               "all_recorded_calls": len(calls), "excluded_primary_studies": len(excluded),
               "target_present": sum(r["expected_study_id"] is not None for r in primary),
               "no_supplied_match": sum(r["expected_study_id"] is None for r in primary),
               "candidate_counts": dict(Counter(len(r["input"]["candidate_studies"]) for r in primary)),
               "studies_with_review_flags": sum(bool(r["review_flags"]) for r in primary),
               "review_flag_counts": dict(Counter(f.split(':', 1)[-1] if f.startswith('S') else f
                                                   for r in primary for f in r["review_flags"]))}
    files = [p for p in output.rglob("*") if p.is_file()]
    result = {"schema_version": RECIPE, "summary": summary,
              "development_exclusion_audit": {"reserved_studies": len(reserved),
                                               "reserved_linked_publications": len(reserved_pubs),
                                               "overlap_with_development_packets": 0},
              "selection_rule": "Final comparison_started event per source study, regardless of historical output or new model scores",
              "input_policy": "Historical evidence and candidate order preserved; packet-local IDs substituted in values and prose; standard neutral question added only when absent; no reference injection",
              "source_hashes": {str(p.resolve()): sha256_file(p) for p in [dataset / 'manifest.json', withheld_path, query_path, diagnostics_path, trace_path, *profile_paths]},
              "builder_sha256": sha256_file(Path(__file__)),
              "files": {str(p.relative_to(output)): sha256_file(p) for p in files},
              "new_model_calls": 0, "new_embedding_calls": 0, "training_allowed": False,
              "independent_generalization_test": False,
              "limitations": ["Previously inspected, failure-selected regression cohort; not population accuracy.",
                              "Source membership labels and automated structural eligibility are not clinical adjudication.",
                              "An identity question is preserved if originally present; otherwise the standard neutral task question is added. Original inputs are archived.",
                              "Primary cases are one final call per study; all-call secondary results must cluster by study.",
                              "Reference labels, historical outputs and review notes must not enter task model input.",
                              "Do not use this benchmark or its analyst feedback for subsequent prompt optimization."]}
    write_json(output / "manifest.json", result)
    lines = ["# Reserved comparison benchmark: preparation audit", "", canonical_json(summary, pretty=True),
             "All clinical reviews are pending. Flags are screening signals, not label corrections.", "",
             "Primary: final historical call per study. All calls and original evidence/outputs are archived.", "",
             "| Query | Candidates | Reference | Review flags | Full packet |", "|---|---:|---|---|---|"]
    for row in primary:
        pid = row['query_id'].rsplit(':', 1)[-1]
        lines.append(f"| {pid} | {len(row['input']['candidate_studies'])} | {row['expected_study_id'] or 'none'} | {', '.join(row['review_flags']) or 'none detected'} | [JSON](cases/{pid}.json) |")
    write_text(output / "review.md", "\n".join(lines) + "\n")
    return result


def load_reserved_benchmark(directory: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = read_json(directory / "manifest.json")
    if manifest["schema_version"] != RECIPE or manifest.get("training_allowed") is not False:
        raise ValueError("Unknown reserved benchmark contract")
    for name, digest in manifest["files"].items():
        if sha256_file(directory / name) != digest:
            raise ValueError(f"Benchmark hash mismatch: {name}")
    rows = list(read_jsonl(directory / "benchmark.jsonl"))
    seen = set()
    for row in rows:
        if row["split"] != "reserved" or not row["eligible"] or row["source_study_id"] in seen:
            raise ValueError("Invalid reserved study row")
        seen.add(row["source_study_id"])
        validate_packet(row)
        if sha256_text(canonical_json(row["input"])) != row["packet_sha256"]:
            raise ValueError("Benchmark packet hash mismatch")
    if len(rows) != manifest["summary"]["eligible_primary_studies"]:
        raise ValueError("Benchmark count mismatch")
    return manifest, rows
