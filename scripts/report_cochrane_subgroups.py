"""Summarize paired exact linkage across attributes of the frozen Cochrane cohort."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from bs4 import BeautifulSoup

from prepare_cochrane_full_evaluation import normalize_pubmed_year, retained_ids
from run_thesis_comparisons import indexed, records

ROOT = Path(__file__).resolve().parents[1]
AGENT = ROOT / "thesis/cochrane-mesh-full-c2-c7-v1-combined/case_metrics.jsonl.gz"
BASELINE = ROOT / "thesis/evidence/cochrane-rq2-ablation-v1/rq1/predictions.jsonl.gz"
STAGE = ROOT / ".cache/reproducible_pipeline/07_final"
OUTPUT = ROOT / "thesis/evidence/cochrane-subgroups"
DOMAINS = {
    "cancer": "Cancer",
    "cardiovascular_diseases": "Cardiovascular diseases",
    "infections": "Infections",
    "mental_disorders_f03": "Mental disorders",
}


def stage_metadata(stage, cases):
    study_ids = {row["source_study_id"] for row in cases.values()}
    query_ids = {row["query_publication_id"] for row in cases.values()}
    studies = {row["study_id"]: row for row in records(stage / "selected_evaluation_dataset.jsonl")}
    if studies.keys() != study_ids:
        raise ValueError("Selected stage-07 study IDs differ from the frozen cohort")
    entity_ids = {entity for study in studies.values() for entity in study["study_entity_ids"]}
    entities_by_file = defaultdict(list)
    for row in records(stage / "study_entities.jsonl"):
        if row["study_entity_id"] in entity_ids:
            entities_by_file[row["source_file"]].append(row)
    countries = {}
    reviews = stage.parent / "02_included/reviews"
    for filename, rows in sorted(entities_by_file.items()):
        review = json.loads((reviews / filename).read_text())["studies"]
        for row in rows:
            source = review[int(row["study_index"])]
            if source["short_name"] != row["study_short_name"]:
                raise ValueError(f"Source study mismatch for {row['study_entity_id']}")
            countries[row["study_entity_id"]] = bool(source["countries"])
    if countries.keys() != entity_ids:
        raise ValueError("Missing linked review entities")
    registry_ids = {pid for study in studies.values() for pid in study["publication_ids"]
                    if pid.startswith("who_trialsearch:")}
    registry_countries = {}
    publications = {}
    for row in records(stage / "publications.jsonl"):
        pid = row["publication_id"]
        if pid in query_ids:
            if pid in publications or row["publication_type"] != "pubmed_article":
                raise ValueError(f"Invalid incoming PubMed record for {pid}")
            publications[pid] = normalize_pubmed_year(row)
        if pid in registry_ids:
            path = stage.parent.parent.parent / row["html_path"]
            soup = BeautifulSoup(path.read_bytes(), "html.parser")
            labels = soup.select('table#DataList2 span[id$="_Country_Label"]')
            registry_countries[pid] = {label.get_text(" ", strip=True) for label in labels} - {""}
    if publications.keys() != query_ids:
        raise ValueError("Missing frozen incoming publications")
    if registry_countries.keys() != registry_ids:
        raise ValueError("Missing linked WHO records")
    study_countries = {
        sid: set().union(*(registry_countries.get(pid, set()) for pid in study["publication_ids"]))
        for sid, study in studies.items()
    }
    registry_coverage = {
        "linked_registrations": len(registry_countries),
        "registrations_with_recruitment_country_field": sum(map(bool, registry_countries.values())),
        "source_studies_with_registry_evidence": sum(
            any(pid in registry_ids for pid in study["publication_ids"]) for study in studies.values()
        ),
        "source_studies_with_registry_recruitment_country_field": sum(map(bool, study_countries.values())),
        "source_studies_with_multiple_registry_recruitment_countries": sum(
            len(labels) > 1 for labels in study_countries.values()
        ),
    }
    return studies, publications, countries, study_countries, registry_coverage


def year_band(year):
    if year is None:
        return "Unknown"
    if year < 1960:
        return "Before 1960"
    if year < 1980:
        return "1960–1979"
    if year >= 2020:
        return "2020 onward"
    decade = year // 10 * 10
    return f"{decade}–{decade + 9}"


def calculate(cases, predictions, studies, publications, countries, study_countries):
    if cases.keys() != predictions.keys():
        raise ValueError("Agent and baseline query IDs differ")
    counts = defaultdict(lambda: defaultdict(int))
    for key, case in cases.items():
        pid = case["query_publication_id"]
        publication = publications[pid]
        study = studies[case["source_study_id"]]
        companions = set(retained_ids(study, {"pmid:27885969"})) - {pid}
        registry = any(p.startswith("who_trialsearch:") for p in companions)
        pubmed = any(p.startswith("pmid:") for p in companions)
        if pid not in study["publication_ids"] or bool(companions) != (case["expected_decision"] == "match_existing"):
            raise ValueError(f"Stage-07 study and frozen labels disagree for {key}")
        label = "Existing study" if companions else "New study"
        companion_type = {
            (False, False): "None",
            (True, False): "PubMed only",
            (False, True): "Registry only",
            (True, True): "PubMed and registry",
        }[pubmed, registry]
        groups = {
            "Overall": "All",
            "Reference class": label,
            "Query publication period": year_band(publication.get("year")),
            "Query publication year": str(publication.get("year") or "Unknown"),
            "Indexed companion type": companion_type,
            "Indexed companions": "3+" if len(companions) >= 3 else str(len(companions)),
            "Incoming abstract": "Present" if (publication.get("abstract") or "").strip() else "Absent",
            "Incoming DOI": "Present" if publication.get("doi") else "Absent",
            "Incoming local PDF": "Available" if case["incoming_pdf_available"] else "Unavailable",
            "Previously prepared source study": "Yes" if case["prior_prepared_source"] else "No",
            "Structured recruitment country in review": "Present" if any(
                countries[entity] for entity in study["study_entity_ids"]
            ) else "Absent",
        }
        memberships = list(groups.items()) + [("MeSH domain", DOMAINS[c]) for c in case["category_ids"]]
        if registry:
            recruitment_countries = study_countries[case["source_study_id"]]
            memberships.append(("Recruitment country coverage, linked registry",
                                "Present" if recruitment_countries else "Absent"))
            memberships.extend(("Recruitment country, linked registry", c) for c in recruitment_countries)
        baseline = predictions[key]
        decision = baseline.get("decision") or {}
        baseline_correct = (baseline["status"] == "completed"
                            and decision.get("decision") == case["expected_decision"]
                            and decision.get("matched_study_id") == case["expected_study_id"])
        agent_correct = case["outcome"] == "correct"
        for dimension, group in memberships:
            for reference_class in ("All", label):
                row = counts[(dimension, group, reference_class)]
                row["queries"] += 1
                row["agent_correct"] += agent_correct
                row["baseline_correct"] += baseline_correct
                row["fixed"] += agent_correct and not baseline_correct
                row["regressed"] += baseline_correct and not agent_correct
    rows = []
    for (dimension, group, label), count in sorted(counts.items()):
        n = count["queries"]
        rows.append(dict(dimension=dimension, group=group, reference_class=label, **count,
                         agent_accuracy=count["agent_correct"] / n,
                         baseline_accuracy=count["baseline_correct"] / n,
                         difference=(count["fixed"] - count["regressed"]) / n))
    return rows


def make_report(rows, registry_coverage):
    lines = [
        "# Paired Cochrane subgroup analysis",
        "",
        "Both systems were scored for exact assignment on the same frozen queries. Failures remain in the denominator. "
        "The semantic baseline uses the frozen cosine threshold of 0.8741434.",
        "",
        "Publication periods describe the year of the incoming PubMed article. Overall rates within periods and medical "
        "domains depend on the share of existing-study queries. MeSH domains may overlap. The accompanying data include "
        "annual results and separate rates by reference class for every subgroup.",
        "",
    ]
    for dimension in ("Reference class", "Query publication period", "MeSH domain", "Incoming abstract",
                      "Incoming local PDF", "Indexed companion type",
                      "Previously prepared source study", "Structured recruitment country in review"):
        lines += [f"## {dimension}", "",
                  "| Subgroup | Queries | Agent correct | Baseline correct | Difference |",
                  "|---|---:|---:|---:|---:|"]
        selected = [r for r in rows if r["dimension"] == dimension and r["reference_class"] == "All"]
        if dimension == "Query publication period":
            selected.sort(key=lambda r: {"Before 1960": "", "Unknown": "z"}.get(r["group"], r["group"]))
        for r in selected:
            lines.append(f"| {r['group']} | {r['queries']:,} | {r['agent_correct']:,} "
                         f"({r['agent_accuracy']:.2%}) | {r['baseline_correct']:,} ({r['baseline_accuracy']:.2%}) "
                         f"| {100*r['difference']:+.2f} pp |")
        lines.append("")
    lines += [
        "## Results by reference class",
        "",
        "| Attribute | Subgroup | Reference class | Queries | Agent correct | Baseline correct |",
        "|---|---|---|---:|---:|---:|",
    ]
    for dimension in ("Query publication period", "Incoming abstract"):
        selected = [r for r in rows if r["dimension"] == dimension and r["reference_class"] != "All"]
        selected.sort(key=lambda r: ({"Before 1960": "", "Unknown": "z"}.get(r["group"], r["group"]),
                                     r["reference_class"]))
        for r in selected:
            lines.append(f"| {dimension} | {r['group']} | {r['reference_class']} | {r['queries']:,} "
                         f"| {r['agent_correct']:,} ({r['agent_accuracy']:.2%}) "
                         f"| {r['baseline_correct']:,} ({r['baseline_accuracy']:.2%}) |")
    lines.append("")
    lines.extend([
        "Country coverage in the table uses the explicit countries field in linked Cochrane study records. "
        "The WHO snapshots contained structured Countries of recruitment entries for "
        f"{registry_coverage['source_studies_with_registry_recruitment_country_field']:,} source studies "
        f"with linked registry evidence, out of {registry_coverage['source_studies_with_registry_evidence']:,} "
        "source studies with registry evidence. Coverage excludes free-text descriptions, journal locations, "
        "and author affiliations.",
        "",
        "## Recruitment country among studies with linked registry evidence",
        "",
    ])
    known = next(row for row in rows
                 if row["dimension"] == "Recruitment country coverage, linked registry"
                 and row["group"] == "Present" and row["reference_class"] == "All")
    total = registry_coverage["source_studies_with_registry_evidence"]
    multicountry = registry_coverage["source_studies_with_multiple_registry_recruitment_countries"]
    lines.extend([
        f"Recruitment country was present for {known['queries']:,} of {total:,} queries with linked WHO evidence. "
        f"The agent correctly linked {known['agent_correct']:,} ({known['agent_accuracy']:.2%}) "
        f"and the semantic baseline correctly linked {known['baseline_correct']:,} ({known['baseline_accuracy']:.2%}). "
        f"All were existing-study cases, and {multicountry:,} studies listed more than one recruitment country. "
        "Each study contributes once to every country listed in its structured WHO records. "
        "The table gives descriptive results for labels represented by at least 50 studies. "
        "The data preserve the original registry labels and include all available groups.",
        "",
        "| Recruitment country | Queries | Agent correct | Baseline correct |",
        "|---|---:|---:|---:|",
    ])
    selected = [r for r in rows if r["dimension"] == "Recruitment country, linked registry"
                and r["reference_class"] == "All" and r["queries"] >= 50]
    for r in sorted(selected, key=lambda row: (-row["queries"], row["group"])):
        lines.append(f"| {r['group']} | {r['queries']:,} | {r['agent_correct']:,} "
                     f"({r['agent_accuracy']:.2%}) | {r['baseline_correct']:,} ({r['baseline_accuracy']:.2%}) |")
    lines.extend([
        "",
        "Reproduce from the repository root with .venv/bin/python scripts/report_cochrane_subgroups.py. "
        "The script uses the frozen agent and baseline case artifacts plus the local stage-07 snapshot "
        "and its included-review sources. It makes no model calls.",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=STAGE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    cases = indexed(records(AGENT))
    baseline = indexed(records(BASELINE))
    studies, publications, countries, study_countries, registry_coverage = stage_metadata(args.stage.resolve(), cases)
    rows = calculate(cases, baseline, studies, publications, countries, study_countries)
    overall = next(row for row in rows if row["dimension"] == "Overall" and row["reference_class"] == "All")
    fields = ("queries", "agent_correct", "baseline_correct", "fixed", "regressed")
    if tuple(overall[field] for field in fields) != (32403, 29344, 20641, 9671, 968):
        raise ValueError("Full-cohort counts differ from the frozen paired report")
    result = {
        "agent_cases_sha256": hashlib.sha256(AGENT.read_bytes()).hexdigest(),
        "baseline_predictions_sha256": hashlib.sha256(BASELINE.read_bytes()).hexdigest(),
        "registry_country_field_coverage": registry_coverage,
        "groups": rows,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    (args.output / "report.md").write_text(make_report(rows, registry_coverage))


if __name__ == "__main__":
    main()
