"""Frozen, study-disjoint evidence packets for isolated study-identity learning."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import random
from typing import Any

from .agent import agent_publication, agent_study
from .io import canonical_json, read_json, read_jsonl, sha256_file, sha256_text, write_json, write_jsonl

PACKET_QUESTION = "Which, if any, of these candidates describes the same underlying study as the incoming publication?"
RECIPE = "target-plus-retrieved-distractors-v1"


def validate_packet(row: dict[str, Any]) -> None:
    packet = row["input"]
    if set(packet) != {"identity_question", "query_publication", "candidate_studies", "targeted_full_text_evidence"}:
        raise ValueError("Unexpected fields in comparison input")
    query_id = packet["query_publication"]["publication_id"]
    studies = packet["candidate_studies"]
    ids = [s["study_id"] for s in studies]
    if not 1 <= len(ids) <= 5 or len(set(ids)) != len(ids):
        raise ValueError("Expected one to five distinct candidates")
    target = row["expected_study_id"]
    if target is not None and target not in ids:
        raise ValueError("Positive packet is missing its reference candidate")
    for study in studies:
        if not study.get("publications"):
            raise ValueError("Candidate lacks publication evidence")
        if any(p["publication_id"] == query_id for p in study["publications"]):
            raise ValueError("Masked query leaked into candidate publications")


def prepare_comparison_dataset(source_dir: Path, output_dir: Path, *, seed: str = "comparison-packets-v1",
                               candidates: int = 5, diagnostic_path: Path | None = None,
                               excluded_study_ids: set[str] | None = None) -> dict[str, Any]:
    """Reuse the existing split and audited neighbors; perform no retrieval or embedding.

    Existing-study packets deliberately include their source companion. This is
    conditional comparison evaluation, not a new estimate of retrieval quality.
    """
    if not 2 <= candidates <= 5:
        raise ValueError("Use two to five candidates per packet")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Comparison dataset already exists: {output_dir}")
    diagnostics = {r["query_id"]: r for r in read_jsonl(diagnostic_path)} if diagnostic_path else {}
    excluded = set(excluded_study_ids or ())
    outputs, source_hashes, seen_studies, seen_queries = {}, {}, set(), set()
    summary = {}
    for split in ("train", "validation"):
        directory = source_dir / split
        paths = {n: directory / n for n in ("benchmark_queries.jsonl", "publication_profiles.jsonl",
                                            "study_profiles.jsonl", "retrieval_audit.jsonl")}
        source_hashes.update({str(p.resolve()): sha256_file(p) for p in paths.values()})
        pubs = {p["publication_id"]: p for p in read_jsonl(paths["publication_profiles.jsonl"])}
        studies = {s["study_id"]: s for s in read_jsonl(paths["study_profiles.jsonl"])}
        audits = {a["query_id"]: a for a in read_jsonl(paths["retrieval_audit.jsonl"])}
        rows = []
        for query in read_jsonl(paths["benchmark_queries.jsonl"]):
            source_id, qid = query["source_study_id"], query["query_id"]
            if source_id in excluded:
                raise ValueError("Excluded study remains in source queries")
            if source_id in seen_studies or qid in seen_queries:
                raise ValueError("Source study/query overlaps across packets or splits")
            seen_studies.add(source_id); seen_queries.add(qid)
            pid = query["query_publication_id"]
            target = query.get("expected_study_id")
            if (target is None) != (query["expected_decision"] == "create_new"):
                raise ValueError("Inconsistent source label")
            if target is not None and target != source_id:
                raise ValueError("Reference does not match source study")
            audit = audits[qid]
            if not audit.get("query_publication_excluded"):
                raise ValueError("Source retrieval audit did not mask the query")
            ranked = [r["study_id"] for r in audit["ranked_candidates"]]
            def visible(sid):
                return [agent_publication(pubs[p]) for p in studies[sid].get("publication_ids", [])
                        if p != pid and p in pubs]
            # Real retrieved near-neighbors; never random easy negative studies.
            negatives = list(dict.fromkeys(s for s in ranked if s != source_id and s not in excluded and s in studies and visible(s)))
            ids = ([target] if target is not None else []) + negatives[:candidates - int(target is not None)]
            if len(ids) != candidates:
                raise ValueError(f"Insufficient audited distractors for {qid}")
            random.Random(f"{seed}:{qid}").shuffle(ids)
            payloads = []
            for sid in ids:
                publications = visible(sid)
                payloads.append({**agent_study(studies[sid]), "study_id": sid, "publications": publications,
                                 "publication_count_available": len(publications),
                                 "missing_publication_ids": [p for p in studies[sid].get("publication_ids", []) if p != pid and p not in pubs],
                                 "evidence_note": "All available linked publication metadata; missing fields are unknown. The incoming publication is excluded."})
            packet = {"identity_question": PACKET_QUESTION, "query_publication": agent_publication(pubs[pid]),
                      "candidate_studies": payloads, "targeted_full_text_evidence": {}}
            # Use packet-local neutral handles: output labels cannot be memorized across cases.
            aliases = {sid: f"S{i + 1}" for i, sid in enumerate(ids)}
            pub_ids = list(dict.fromkeys([pid] + [p["publication_id"] for s in payloads for p in s["publications"]]))
            aliases.update({p: f"P{i + 1}" for i, p in enumerate(pub_ids)})
            def rekey(value):
                if isinstance(value, str):
                    return aliases.get(value, value)
                if isinstance(value, list):
                    return [rekey(v) for v in value]
                if isinstance(value, dict):
                    return {k: rekey(v) for k, v in value.items()}
                return value
            row = {"example_id": f"{split}:{qid}", "split": split, "source_study_id": source_id,
                   "query_id": qid, "input": rekey(packet), "expected_study_id": aliases.get(target),
                   "packet_sha256": sha256_text(canonical_json(rekey(packet))),
                   "provenance": {"aliases": aliases, "target_in_original_top_k": target in ranked[:candidates] if target else None,
                                  "source_outcome": diagnostics.get(qid, {}).get("outcome"),
                                  "source_failure_cause": diagnostics.get(qid, {}).get("primary_cause")}}
            validate_packet(row)
            rows.append(row)
        outputs[split] = rows
        summary[split] = {"studies": len(rows), "target_present": sum(r["expected_study_id"] is not None for r in rows),
                          "no_supplied_match": sum(r["expected_study_id"] is None for r in rows),
                          "target_added_beyond_original_top_k": sum(r["provenance"]["target_in_original_top_k"] is False for r in rows),
                          "source_outcomes": dict(Counter(r["provenance"]["source_outcome"] or "unknown" for r in rows)),
                          "target_positions": dict(Counter(r["expected_study_id"] for r in rows if r["expected_study_id"]))}
    if diagnostic_path:
        source_hashes[str(diagnostic_path.resolve())] = sha256_file(diagnostic_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in outputs.items():
        write_jsonl(output_dir / f"{split}.jsonl", rows)
    manifest = {"schema_version": RECIPE, "seed": seed, "candidate_count": candidates,
                "excluded_study_ids": sorted(excluded),
                "source_dataset": str(source_dir.resolve()), "source_hashes": source_hashes,
                "source_builder_sha256": sha256_file(Path(__file__)), "splits": summary,
                "files": {f"{s}.jsonl": sha256_file(output_dir / f"{s}.jsonl") for s in outputs},
                "limitations": ["Conditional evidence comparison, not retrieval or full matcher accuracy.",
                                "Existing development cohorts retain prior exposure; validation is for selection, not an independent test.",
                                "Source membership labels do not adjudicate evidence sufficiency or individual clinical dimensions.",
                                "Study-disjoint query splits share background candidates; not a corpus-disjoint generalization test.",
                                "One packet per study; no target-absent counterfactuals of multi-publication studies in this first dataset."],
                "new_embedding_calls": 0}
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def load_comparison_dataset(directory: Path) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    manifest = read_json(directory / "manifest.json")
    if manifest.get("schema_version") == "binary-study-pairs-v1":
        from .pairwise_dataset import load_pairwise_dataset
        return load_pairwise_dataset(directory)
    if manifest.get("schema_version") != RECIPE:
        raise ValueError("Unknown comparison dataset recipe")
    rows, studies, queries = {}, set(), set()
    excluded = set(manifest.get("excluded_study_ids", []))
    for split in ("train", "validation"):
        path = directory / f"{split}.jsonl"
        if sha256_file(path) != manifest["files"][path.name]:
            raise ValueError("Comparison dataset content hash mismatch")
        rows[split] = list(read_jsonl(path))
        if not rows[split]:
            raise ValueError("Empty comparison split")
        for row in rows[split]:
            if row["source_study_id"] in excluded or excluded & set(row["provenance"]["aliases"]):
                raise ValueError("Withheld study appears as query or candidate")
            if row["split"] != split or row["example_id"] != f"{split}:{row['query_id']}":
                raise ValueError("Invalid split-prefixed example ID")
            if row["source_study_id"] in studies or row["query_id"] in queries:
                raise ValueError("Overlapping source study/query")
            studies.add(row["source_study_id"]); queries.add(row["query_id"])
            validate_packet(row)
            if sha256_text(canonical_json(row["input"])) != row["packet_sha256"]:
                raise ValueError("Packet hash mismatch")
    return manifest, rows


def select_replacements(original: dict[str, list[dict[str, Any]]], pool: list[dict[str, Any]],
                        excluded: set[str], *, seed: str) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Replace removed query studies within their original split and decision class."""
    original_studies = [r["source_study_id"] for rows in original.values() for r in rows]
    if len(set(original_studies)) != len(original_studies):
        raise ValueError("Original source studies are not disjoint")
    used = set(original_studies) | excluded
    result, changes = {}, {}
    for split, rows in original.items():
        removed = [r for r in rows if r["source_study_id"] in excluded]
        kept = [r for r in rows if r["source_study_id"] not in excluded]
        added = []
        for decision, count in sorted(Counter(r["expected_decision"] for r in removed).items()):
            eligible = sorted((r for r in pool if r["expected_decision"] == decision and r["source_study_id"] not in used),
                              key=lambda r: sha256_text(f"{seed}:{split}:{r['query_id']}"))
            unique = {}
            for row in eligible:
                unique.setdefault(row["source_study_id"], row)
            selected = list(unique.values())[:count]
            if len(selected) != count:
                raise ValueError(f"Insufficient replacement studies for {split}/{decision}")
            added.extend(selected)
            used.update(r["source_study_id"] for r in selected)
        result[split] = sorted(kept + added, key=lambda r: r["query_id"])
        changes[split] = {"removed_query_ids": sorted(r["query_id"] for r in removed),
                          "replacement_query_ids": sorted(r["query_id"] for r in added),
                          "removed_by_class": dict(Counter(r["expected_decision"] for r in removed)),
                          "replacement_by_class": dict(Counter(r["expected_decision"] for r in added))}
    return result, changes


def prepare_withheld_comparison_dataset(source_dir: Path, sweep_sample: Path, sweep_run: Path,
                                        output_dir: Path, *, seed: str = "comparison-withheld-76-v1") -> dict[str, Any]:
    """Withhold original comparison-labelled failure studies from queries and distractors.

    Replacements use unused sweep studies and existing audited neighbors. The
    retained studies keep their split. No model, retrieval or embedding calls.
    """
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Comparison dataset already exists: {output_dir}")
    diagnostic_path = sweep_run / "diagnostic_cases.jsonl"
    diagnoses = list(read_jsonl(diagnostic_path))
    failures = [r for r in diagnoses if r.get("primary_cause") == "comparison_failure"]
    pool = list(read_jsonl(sweep_sample / "benchmark_queries.jsonl"))
    by_query = {r["query_id"]: r for r in pool}
    excluded = {by_query[r["query_id"]]["source_study_id"] for r in failures}
    if not failures or len(excluded) != len(failures):
        raise ValueError("Need one unique source study per withheld comparison failure")
    original = {s: list(read_jsonl(source_dir / s / "benchmark_queries.jsonl")) for s in ("train", "validation")}
    if not excluded <= {r["source_study_id"] for rows in original.values() for r in rows}:
        raise ValueError("Withheld failure studies are missing from the original cohort")
    selected, changes = select_replacements(original, pool, excluded, seed=seed)
    # Persist a reproducible source cohort; the immutable original remains intact.
    prepared_source = output_dir.parent / f"{output_dir.name}-source"
    if prepared_source.exists() and any(prepared_source.iterdir()):
        raise ValueError(f"Replacement source already exists: {prepared_source}")
    audits = {r["query_id"]: r for r in read_jsonl(sweep_run / "retrieval_audit.jsonl")}
    for split, queries in selected.items():
        prior = {r["query_id"]: r for r in read_jsonl(source_dir / split / "retrieval_audit.jsonl")}
        chosen_audits = [prior.get(r["query_id"]) or audits[r["query_id"]] for r in queries]
        write_jsonl(prepared_source / split / "benchmark_queries.jsonl", queries)
        write_jsonl(prepared_source / split / "retrieval_audit.jsonl", chosen_audits)
        for name in ("publication_profiles.jsonl", "study_profiles.jsonl"):
            # Keep repaired metadata; candidate filtering below excludes all withheld studies.
            from shutil import copyfile
            copyfile(source_dir / split / name, prepared_source / split / name)
    manifest = prepare_comparison_dataset(prepared_source, output_dir, seed=seed,
                                          diagnostic_path=diagnostic_path, excluded_study_ids=excluded)
    report = {"excluded_study_ids": sorted(excluded), "excluded_query_ids": sorted(r["query_id"] for r in failures),
              "selection_rule": "Original sweep primary_cause == comparison_failure; exclude entire source study from optimization queries AND candidate evidence",
              "changes": changes, "replacement_seed": seed,
              "source_files": {str(p.resolve()): sha256_file(p) for p in [diagnostic_path, sweep_sample / "benchmark_queries.jsonl", sweep_run / "retrieval_audit.jsonl"]},
              "limitations": ["Previously inspected development failures; not a pristine generalization test.",
                              "Automatic failure categories require review before replay scoring.",
                              "Historical comparison input packets are not reconstructed by this exclusion step."]}
    write_json(output_dir / "withheld_cases.json", report)
    write_jsonl(output_dir / "withheld_diagnostics.jsonl", failures)
    manifest["withheld_benchmark"] = {"studies": len(excluded), "exclusion_file": "withheld_cases.json",
                                     "exclusion_sha256": sha256_file(output_dir / "withheld_cases.json"),
                                     "original_source_dataset": str(source_dir.resolve()), "changes": changes}
    write_json(output_dir / "manifest.json", manifest)
    load_comparison_dataset(output_dir)
    return manifest
