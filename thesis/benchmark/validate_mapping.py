"""Check the released benchmark with Python's standard library."""
import csv
import hashlib
import re
from collections import Counter
from pathlib import Path

PATH = Path(__file__).with_name("study_mapping.csv")
SHA256 = "b84e7755aef0edaa473bf0a6745d8d8861a62896288dd5b1d0a1a682a8b0644d"


def main():
    if hashlib.sha256(PATH.read_bytes()).hexdigest() != SHA256:
        raise SystemExit("File differs from the evaluated CSV. Check the download and line endings.")
    sizes = Counter()
    records = set()
    queries = set()
    with PATH.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            study = row["study_id"]
            pmid, trial = row["pmid"], row["trial_page_url"]
            if bool(pmid) == bool(trial) or (pmid or trial) in records:
                raise ValueError(f"Missing, ambiguous or duplicate identifier at line {len(records)+2}")
            if not re.fullmatch(r"study:[a-f0-9]{20}", study) or row["is_query"] not in {"0", "1"}:
                raise ValueError(f"Invalid study or query flag at line {len(records)+2}")
            records.add(pmid or trial)
            sizes[study] += 1
            if row["is_query"] == "1":
                if not pmid or study in queries:
                    raise ValueError(f"Invalid query for {study}")
                queries.add(study)
    existing = sum(sizes[s] > 1 for s in queries)
    new = len(queries) - existing
    if (len(records), len(sizes), existing, new) != (100892, 72545, 7771, 24632):
        raise ValueError("Unexpected benchmark counts")
    print(f"{len(records):,} records in {len(sizes):,} studies")
    print(f"{len(queries):,} queries ({existing:,} existing, {new:,} new)")


if __name__ == "__main__":
    main()
