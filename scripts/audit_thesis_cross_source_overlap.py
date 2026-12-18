"""Screen incoming Cochrane queries against the historical Alessandro seed sweep."""
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SWEEP = ROOT / ".cache/study_matcher/samples/alessandro-seed-sweep-2k-v1"
CASES = ROOT / "thesis/cochrane-mesh-full-c2-c7-v1-combined/case_metrics.jsonl.gz"
PUBLICATIONS = ROOT / ".cache/reproducible_pipeline/07_final/publications.jsonl"


def records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as source:
        yield from map(json.loads, source)


def title_year(row):
    words = re.findall(r"\w+", (row["title"] or "").casefold())
    if len(words) >= 8 and row["year"]:
        return (" ".join(words), str(row["year"]))


def author_names(row):
    names = (" ".join(re.findall(r"\w+", name.casefold())) for name in row.get("authors") or [])
    return {name for name in names if name}


def score(cases):
    return {"studies": len(cases), "correct": sum(c["outcome"] == "correct" for c in cases)}


def main():
    ids = {q["query_publication_id"] for q in records(SWEEP / "benchmark_queries.jsonl")}
    authors = {}
    titles = defaultdict(list)
    for row in records(SWEEP / "publication_profiles.jsonl"):
        key = title_year(row)
        if key and row["publication_id"] in ids:
            titles[key].append(row["publication_id"])
            authors[row["publication_id"]] = author_names(row)
    cases = list(records(CASES))
    by_publication = {c["query_publication_id"]: c for c in cases}
    matched = {}
    corroborated = {}
    for row in records(PUBLICATIONS):
        pid = row["publication_id"]
        key = title_year(row)
        if pid in by_publication and key in titles:
            matched[pid] = sorted(titles[key])
            agreeing = [a for a in titles[key] if authors[a] & author_names(row)]
            if agreeing:
                corroborated[pid] = sorted(agreeing)
    assert len(ids) == 2000 and len(by_publication) == len(cases) == 32403
    retained = [c for c in cases if c["query_publication_id"] not in matched]
    flagged = [by_publication[pid] for pid in matched]
    remaining = [c for c in cases if c["query_publication_id"] not in corroborated]
    domains = sorted({d for c in cases for d in c["category_ids"]})
    print(json.dumps({
        "method": "Exploratory exact normalized title and year; minimum eight word tokens.",
        "historical_query_count": len(ids),
        "flagged": score(flagged),
        "flagged_outside_prior_prepared": sum(not c["prior_prepared_source"] for c in flagged),
        "after_exclusion": score(retained),
        "domains_after_exclusion": {d: score([c for c in retained if d in c["category_ids"]]) for d in domains},
        "author_corroborated": corroborated,
        "author_corroborated_outside_prior_prepared": sum(not by_publication[k]["prior_prepared_source"] for k in corroborated),
        "after_author_corroborated_exclusion": score(remaining),
        "f03_after_author_corroborated_exclusion": score([c for c in remaining if "mental_disorders_f03" in c["category_ids"]]),
        "potential_publication_matches": matched
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
