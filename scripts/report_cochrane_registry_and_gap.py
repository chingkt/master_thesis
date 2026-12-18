"""Measure frozen linkage outcomes by registry-ID overlap and companion publication gap."""
import json
import math
from collections import Counter, defaultdict

from report_cochrane_companion_retrieval import AUDIT, RETRIEVAL
from report_cochrane_subgroups import AGENT, BASELINE, OUTPUT, STAGE, normalize_pubmed_year
from run_thesis_comparisons import indexed, records
from study_matcher.retrieval import normalize_registration_id
from study_matcher.who import registration_ids_in_text


PUBLICATION_GAP_BANDS = ((5, "0–5 years"), (10, "6–10 years"),
                         (15, "11–15 years"), (20, "16–20 years"),
                         (math.inf, "21+ years"))


def publication_metadata(ids):
    metadata = {}
    for row in records(STAGE / "publications.jsonl"):
        pid = row["publication_id"]
        if pid not in ids:
            continue
        if row["publication_type"] == "pubmed_article":
            text = "\n".join(value for value in (row.get("title"), row.get("abstract"),
                                                 *(row.get("authors") or [])) if value)
            raw_ids = registration_ids_in_text(text)
            year = normalize_pubmed_year(row).get("year")
        else:
            raw_ids = [row.get("trial_registration_id")]
            year = None
        normalized = {normalize_registration_id(value) for value in raw_ids} - {None}
        if pid in metadata:
            raise ValueError(f"Duplicate publication {pid}")
        metadata[pid] = (normalized, year)
    if metadata.keys() != ids:
        raise ValueError("Missing frozen metadata")
    return metadata


def analyze(cases, predictions, diagnostics, retrieval, metadata):
    groups = defaultdict(lambda: defaultdict(Counter))
    if not cases.keys() == predictions.keys() == diagnostics.keys() == retrieval.keys():
        raise ValueError("Frozen cohort inputs differ")
    for qid, case in cases.items():
        incoming = case["query_publication_id"]
        query_ids, query_year = metadata[incoming]
        target = case["expected_study_id"]
        prediction = predictions[qid]
        baseline = prediction.get("decision") or {}
        diagnosis = diagnostics[qid]
        if diagnosis["expected_study_id"] != target or diagnosis["query_publication_id"] != incoming:
            raise ValueError(f"Diagnostic identity mismatch for {qid}")
        companions = set(diagnosis["evidence"]["target_indexed_companion_ids"])
        if incoming in companions:
            raise ValueError(f"Unmasked companion for {qid}")
        if not target:
            groups["New study by incoming registry ID"]["Present" if query_ids else "Absent"].update(
                queries=1, agent_false_link=diagnosis["observed_decision"] == "match_existing",
                baseline_false_link=baseline.get("decision") == "match_existing")
            continue
        if not companions:
            raise ValueError(f"Missing visible companions for {qid}")
        companion_ids = set().union(*(metadata[pid][0] for pid in companions))
        if query_ids & companion_ids:
            overlap = "Shared ID"
        elif query_ids and companion_ids:
            overlap = "IDs on both sides, no overlap"
        elif query_ids:
            overlap = "Incoming ID only"
        elif companion_ids:
            overlap = "Companion ID only"
        else:
            overlap = "Neither side has an ID"
        outcomes = dict(
            queries=1, agent_disclosure=retrieval[qid]["target_disclosure_position"] is not None,
            baseline_top_ten=any(hit[0] == target for hit in prediction["ranks"].values()),
            agent_exact=case["outcome"] == "correct",
            baseline_exact=baseline.get("matched_study_id") == target and baseline.get("decision") == "match_existing",
        )
        groups["Existing study by registry ID overlap"][overlap].update(outcomes)
        pubmed = {pid for pid in companions if pid.startswith("pmid:")}
        years = [metadata[pid][1] for pid in pubmed if metadata[pid][1] is not None]
        if not pubmed:
            gap = "Registry only"
        elif query_year is None or not years:
            gap = "Missing publication dates"
        else:
            nearest = min(abs(year - query_year) for year in years)
            gap = next(label for upper, label in PUBLICATION_GAP_BANDS if nearest <= upper)
        groups["Existing study by nearest dated PubMed companion"][gap].update(outcomes)
        if pubmed:
            subgroup = "One PubMed companion" if len(pubmed) == 1 else "Multiple PubMed companions"
            groups[subgroup][gap].update(outcomes)
    return groups


def estimate(success, total):
    proportion = success / total
    z = 1.959964
    center = proportion + z ** 2 / (2 * total)
    half = z * math.sqrt(proportion * (1 - proportion) / total + z ** 2 / (4 * total ** 2))
    denominator = 1 + z ** 2 / total
    return f"{success:,} ({proportion:.2%}, {max(0, (center-half)/denominator):.2%}–{min(1, (center+half)/denominator):.2%})"


def main():
    cases, predictions, diagnostics, retrieval = [indexed(records(path)) for path in (AGENT, BASELINE, AUDIT, RETRIEVAL)]
    publication_ids = {row["query_publication_id"] for row in cases.values()}
    for row in diagnostics.values():
        publication_ids.update(row["evidence"]["target_indexed_companion_ids"])
    groups = analyze(cases, predictions, diagnostics, retrieval, publication_metadata(publication_ids))
    expected = {"Existing study by registry ID overlap": 7771, "New study by incoming registry ID": 24632,
                "Existing study by nearest dated PubMed companion": 7771}
    if any(sum(row["queries"] for row in groups[dimension].values()) != count
           for dimension, count in expected.items()):
        raise ValueError("Subgroups do not cover the frozen cohort")
    lines = [
        "# Linkage by registry-ID overlap and companion publication gap", "",
        "These descriptive splits use publication metadata visible after masking. PubMed IDs come from title, "
        "abstract and author fields using the matcher’s registry-ID extraction and normalization. "
        "Registry records contribute their own registration ID. The year gap is the minimum absolute "
        "difference between the incoming year and any dated PubMed companion. Registry-only cases and cases "
        "without a usable date pair are shown separately.", "",
        "Cells show counts, rates and individual 95% Wilson intervals. Agent disclosure counts a correct "
        "study appearing at any rank during search. Baseline retrieval uses up to ten saved ranked candidates. "
        "Exact linkage requires the correct study ID. The analysis uses archived outcomes.", "",
    ]
    for dimension, rows in groups.items():
        columns = list(next(iter(rows.values())).keys())[1:]
        labels = {"agent_disclosure": "Agent disclosed", "baseline_top_ten": "Baseline top ten",
                  "agent_exact": "Agent exact", "baseline_exact": "Baseline exact",
                  "agent_false_link": "Agent false link", "baseline_false_link": "Baseline false link"}
        lines.extend([f"## {dimension}", "",
                      "| Group | Queries | " + " | ".join(labels[key] for key in columns) + " |",
                      "| " + " | ".join(["---", "---:", *(["---:"] * len(columns))]) + " |"])
        gap_order = [label for _, label in PUBLICATION_GAP_BANDS]
        if any(label in rows for label in gap_order):
            order = gap_order + ["Registry only", "Missing publication dates"]
            labels_in_order = [label for label in order if label in rows]
        else:
            labels_in_order = sorted(rows)
        for label in labels_in_order:
            row = rows[label]
            n = row["queries"]
            cells = [estimate(row[key], n) for key in columns]
            lines.append("| " + " | ".join([label, f"{n:,}", *cells]) + " |")
        lines.append("")
    lines.append("Reproduce with `.venv/bin/python scripts/report_cochrane_registry_and_gap.py`.")
    (OUTPUT / "registry-id-and-publication-gap.md").write_text("\n".join(lines) + "\n")
    (OUTPUT / "registry-id-and-publication-gap.json").write_text(json.dumps(groups, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
