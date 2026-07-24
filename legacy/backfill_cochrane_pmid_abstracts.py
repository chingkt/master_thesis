from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Iterator


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def load_pubmed_abstracts(path: Path) -> tuple[dict[str, str | None], dict[str, int]]:
    abstracts: dict[str, str | None] = {}
    stats = {
        "pubmed_abstract_records_seen": 0,
        "pubmed_records_with_abstract": 0,
        "pubmed_records_without_abstract": 0,
        "pubmed_fetch_errors": 0,
    }
    for record in read_jsonl(path):
        stats["pubmed_abstract_records_seen"] += 1
        pmid = str(record.get("pmid") or "").strip()
        if not pmid:
            continue
        abstract_text = record.get("abstract_text")
        if isinstance(abstract_text, str) and abstract_text.strip():
            abstracts[pmid] = abstract_text.strip()
            stats["pubmed_records_with_abstract"] += 1
        else:
            abstracts[pmid] = None
            if record.get("fetch_error"):
                stats["pubmed_fetch_errors"] += 1
            else:
                stats["pubmed_records_without_abstract"] += 1
    return abstracts, stats


def rewrite_jsonl_atomically(path: Path, rows: Iterator[dict[str, Any]]) -> int:
    temp_path = path.with_suffix(f"{path.suffix}.tmp")
    rows_written = 0
    with temp_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")
            rows_written += 1
    temp_path.replace(path)
    return rows_written


def backfilled_abstract(abstracts_by_pmid: dict[str, str | None], pmid: str) -> str | None:
    return abstracts_by_pmid.get(pmid)


def occurrence_rows_with_abstracts(
    path: Path,
    abstracts_by_pmid: dict[str, str | None],
    stats: dict[str, int],
) -> Iterator[dict[str, Any]]:
    for row in read_jsonl(path):
        stats["occurrence_rows_seen"] += 1
        pmid = str(row.get("pmid") or "").strip()
        publication = row.get("publication")
        if not isinstance(publication, dict):
            stats["occurrence_rows_missing_publication_object"] += 1
            yield row
            continue

        if pmid not in abstracts_by_pmid:
            stats["occurrence_rows_missing_pubmed_abstract_record"] += 1
            publication["abstract"] = None
        else:
            abstract_text = backfilled_abstract(abstracts_by_pmid, pmid)
            publication["abstract"] = abstract_text
            if abstract_text:
                stats["occurrence_rows_backfilled_with_abstract"] += 1
            else:
                stats["occurrence_rows_backfilled_without_abstract"] += 1
        yield row


def by_pmid_rows_with_abstracts(
    path: Path,
    abstracts_by_pmid: dict[str, str | None],
    stats: dict[str, int],
) -> Iterator[dict[str, Any]]:
    for row in read_jsonl(path):
        stats["by_pmid_rows_seen"] += 1
        pmid = str(row.get("pmid") or "").strip()
        publication = row.get("representative_publication")
        if not isinstance(publication, dict):
            stats["by_pmid_rows_missing_representative_publication_object"] += 1
            yield row
            continue

        if pmid not in abstracts_by_pmid:
            stats["by_pmid_rows_missing_pubmed_abstract_record"] += 1
            publication["abstract"] = None
        else:
            abstract_text = backfilled_abstract(abstracts_by_pmid, pmid)
            publication["abstract"] = abstract_text
            if abstract_text:
                stats["by_pmid_rows_backfilled_with_abstract"] += 1
            else:
                stats["by_pmid_rows_backfilled_without_abstract"] += 1
        yield row


def update_summary(
    summary_path: Path,
    abstract_path: Path,
    occurrence_path: Path,
    by_pmid_path: Path,
    stats: dict[str, int],
    elapsed_seconds: float,
) -> None:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["abstract_backfill"] = {
        "created_at_epoch": int(time.time()),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "paths": {
            "pubmed_abstracts": str(abstract_path),
            "occurrence_jsonl": str(occurrence_path),
            "by_pmid_jsonl": str(by_pmid_path),
        },
        "counts": stats,
        "notes": {
            "occurrence_jsonl": (
                "Backfilled publication.abstract from PubMed abstract_text by PMID."
            ),
            "by_pmid_jsonl": (
                "Backfilled representative_publication.abstract from PubMed "
                "abstract_text by PMID."
            ),
            "missing_pubmed_abstracts": (
                "Rows without PubMed abstract_text keep abstract as null."
            ),
        },
    }
    write_json(summary_path, summary)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Backfill PubMed abstract text into the Cochrane PMID dataset JSONL files."
        ),
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(".cache/cochrane_pmid_dataset"),
    )
    parser.add_argument(
        "--pubmed-abstracts",
        type=Path,
        default=Path(".cache/pubmed_abstracts/abstracts_by_pmid.jsonl"),
    )
    parser.add_argument(
        "--occurrences",
        type=Path,
        default=None,
        help="Override occurrence JSONL path.",
    )
    parser.add_argument(
        "--by-pmid",
        type=Path,
        default=None,
        help="Override unique-PMID JSONL path.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="Override dataset summary path.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    started_at = time.monotonic()
    occurrence_path = (
        args.occurrences
        or args.dataset_dir / "pmid_publication_occurrences.jsonl"
    )
    by_pmid_path = args.by_pmid or args.dataset_dir / "pmid_records_by_pmid.jsonl"
    summary_path = args.summary or args.dataset_dir / "summary.json"

    abstracts_by_pmid, stats = load_pubmed_abstracts(args.pubmed_abstracts)
    stats.update(
        {
            "occurrence_rows_seen": 0,
            "occurrence_rows_written": 0,
            "occurrence_rows_backfilled_with_abstract": 0,
            "occurrence_rows_backfilled_without_abstract": 0,
            "occurrence_rows_missing_pubmed_abstract_record": 0,
            "occurrence_rows_missing_publication_object": 0,
            "by_pmid_rows_seen": 0,
            "by_pmid_rows_written": 0,
            "by_pmid_rows_backfilled_with_abstract": 0,
            "by_pmid_rows_backfilled_without_abstract": 0,
            "by_pmid_rows_missing_pubmed_abstract_record": 0,
            "by_pmid_rows_missing_representative_publication_object": 0,
        }
    )

    stats["occurrence_rows_written"] = rewrite_jsonl_atomically(
        occurrence_path,
        occurrence_rows_with_abstracts(occurrence_path, abstracts_by_pmid, stats),
    )
    stats["by_pmid_rows_written"] = rewrite_jsonl_atomically(
        by_pmid_path,
        by_pmid_rows_with_abstracts(by_pmid_path, abstracts_by_pmid, stats),
    )
    update_summary(
        summary_path,
        args.pubmed_abstracts,
        occurrence_path,
        by_pmid_path,
        stats,
        time.monotonic() - started_at,
    )

    print(f"updated={occurrence_path}")
    print(f"updated={by_pmid_path}")
    print(f"updated_summary={summary_path}")
    for key, value in stats.items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
