from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic
from typing import Any

from cochrane_study_parser import parse_cochrane_html_file, write_review_studies_json


def count_json_payload(payload: dict[str, Any]) -> tuple[int, int]:
    studies = payload.get("studies", [])
    publication_count = sum(len(study.get("publications", [])) for study in studies)
    return len(studies), publication_count


def load_existing_counts(path: Path) -> tuple[int | None, int | None]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None, None
    return count_json_payload(payload)


def parse_html_batch(
    input_dir: Path,
    output_dir: Path,
    force: bool = False,
    progress_every: int = 100,
) -> dict[str, Any]:
    html_files = sorted(input_dir.glob("*.html"))
    output_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "total_html_files": len(html_files),
        "processed": 0,
        "succeeded": 0,
        "skipped_existing": 0,
        "failed": 0,
        "total_studies": 0,
        "total_publications": 0,
        "files": [],
    }

    started = monotonic()
    for index, input_path in enumerate(html_files, start=1):
        output_path = output_dir / f"{input_path.stem}.json"
        item: dict[str, Any] = {
            "input": input_path.name,
            "output": output_path.name,
            "status": None,
            "studies": None,
            "publications": None,
            "error": None,
        }

        if output_path.exists() and not force:
            studies, publications = load_existing_counts(output_path)
            item.update(
                {
                    "status": "skipped_existing",
                    "studies": studies,
                    "publications": publications,
                }
            )
            summary["skipped_existing"] += 1
            if studies is not None:
                summary["total_studies"] += studies
            if publications is not None:
                summary["total_publications"] += publications
            summary["files"].append(item)
        else:
            try:
                parsed = parse_cochrane_html_file(input_path)
                write_review_studies_json(parsed, output_path)
                payload = parsed.to_dict()
                studies, publications = count_json_payload(payload)
                item.update(
                    {
                        "status": "ok",
                        "studies": studies,
                        "publications": publications,
                    }
                )
                summary["succeeded"] += 1
                summary["total_studies"] += studies
                summary["total_publications"] += publications
                summary["files"].append(item)
            except Exception as exc:
                item.update(
                    {
                        "status": "failed",
                        "error": f"{exc.__class__.__name__}: {exc}",
                    }
                )
                summary["failed"] += 1
                summary["files"].append(item)

        summary["processed"] = index
        if progress_every and (index % progress_every == 0 or index == len(html_files)):
            elapsed = monotonic() - started
            print(
                "progress "
                f"{index}/{len(html_files)} "
                f"ok={summary['succeeded']} "
                f"skipped={summary['skipped_existing']} "
                f"failed={summary['failed']} "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )

    summary["elapsed_seconds"] = round(monotonic() - started, 3)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Parse cached Cochrane HTML files into study/publication JSON files."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(".cache/html"),
        help="Directory containing cached Cochrane HTML files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".cache/cochrane_study_json_data"),
        help="Directory to write parsed JSON files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-parse and overwrite JSON files that already exist.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="Print progress every N files. Use 0 to disable progress output.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    summary = parse_html_batch(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        force=args.force,
        progress_every=args.progress_every,
    )
    summary_path = args.output_dir / "_batch_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote_summary={summary_path}")
    print(
        "done "
        f"total={summary['total_html_files']} "
        f"ok={summary['succeeded']} "
        f"skipped={summary['skipped_existing']} "
        f"failed={summary['failed']} "
        f"studies={summary['total_studies']} "
        f"publications={summary['total_publications']}"
    )


if __name__ == "__main__":
    main()
