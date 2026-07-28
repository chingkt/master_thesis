from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import PipelineConfig, load_config, load_environment_file
from .models import StageContext
from .pdf_store import (
    download_public_pdfs,
    initialize_pdf_store,
    plan_public_pdf_download,
    verify_publication_file_manifest,
)
from .runner import (
    Stage,
    execute_stage,
    verify_manifests,
    verify_recorded_manifests,
)
from .snapshot import create_snapshot_manifest
from .stage_visualizations import render_pipeline_stage_visualizations
from .stages import (
    export_stage,
    included_stage,
    normalized_stage,
    parse_stage,
    pdf_download_stage,
    pdf_verify_stage,
    select_stage,
    who_stage,
)
from .validation import preflight, validate_final_outputs, validate_pdf_store_outputs
from .visualization import (
    render_final_dataset_comparison,
    render_selected_evaluation_comparison,
)


STAGES = [
    Stage("01-parse", "Parse Cochrane HTML", parse_stage),
    Stage("02-included", "Remove excluded studies", included_stage),
    Stage("03-normalize", "Normalize publications and deduplicate studies", normalized_stage),
    Stage(
        "04-pdf-verify",
        "Enrich publication metadata and audit PDF availability",
        pdf_verify_stage,
    ),
    Stage(
        "04b-pdf-download",
        "Attach fully downloaded and verified public PDFs",
        pdf_download_stage,
    ),
    Stage(
        "05-who",
        "Collect WHO TrialSearch publications from unique study-ID associations",
        who_stage,
    ),
    Stage(
        "06-select",
        "Build full retrieval and MeSH evaluation corpora",
        select_stage,
    ),
    Stage("07-export", "Export datasets and statistics", export_stage),
]
ALIASES = {
    "parse": "01-parse",
    "included": "02-included",
    "normalize": "03-normalize",
    "pdf-availability": "04-pdf-verify",
    "pdf-verify": "04-pdf-verify",
    "pdf-download": "04b-pdf-download",
    "who": "05-who",
    "select": "06-select",
    "export": "07-export",
}
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _stage_id(value: str | None) -> str | None:
    if value is None:
        return None
    resolved = ALIASES.get(value, value)
    if resolved not in {stage.stage_id for stage in STAGES}:
        raise ValueError(f"Unknown stage: {value}")
    return resolved


def _selected_stages(start: str | None, end: str | None) -> list[Stage]:
    start_id = _stage_id(start) or STAGES[0].stage_id
    end_id = _stage_id(end) or STAGES[-1].stage_id
    ids = [stage.stage_id for stage in STAGES]
    start_index = ids.index(start_id)
    end_index = ids.index(end_id)
    if start_index > end_index:
        raise ValueError("--from must not occur after --to")
    return STAGES[start_index : end_index + 1]


def _print_errors(errors: list[str]) -> None:
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)


def run_command(args: argparse.Namespace, config: PipelineConfig) -> int:
    errors = preflight(config, args.mode)
    if errors:
        _print_errors(errors)
        return 2
    selected = _selected_stages(args.from_stage, args.to_stage)
    first_selected_index = STAGES.index(selected[0])
    upstream_errors = verify_recorded_manifests(
        config, STAGES[:first_selected_index]
    )
    if upstream_errors:
        _print_errors(
            [f"Upstream checkpoint is not reusable: {error}" for error in upstream_errors]
        )
        return 2
    force_ids = {_stage_id(value) for value in args.force_stage}
    root = PROJECT_ROOT
    for stage in selected:
        context = StageContext(
            config=config,
            mode=args.mode,
            resume=args.resume,
            force=stage.stage_id in force_ids,
            project_root=root,
        )
        execute_stage(stage, context)
    if STAGES[-1] in selected:
        final_errors = validate_final_outputs(config)
        if final_errors:
            _print_errors(final_errors)
            return 2
    final_summary = config.paths.work_dir / "07_final" / "run_summary.json"
    if final_summary.exists():
        payload = json.loads(final_summary.read_text(encoding="utf-8"))
        print(json.dumps(payload.get("final") or {}, indent=2, sort_keys=True))
    return 0


def verify_command(args: argparse.Namespace, config: PipelineConfig) -> int:
    errors = preflight(config, args.mode)
    manifest_errors = verify_manifests(config, STAGES, args.mode)
    if not manifest_errors:
        errors.extend(validate_final_outputs(config))
        errors.extend(validate_pdf_store_outputs(config, full=True))
    else:
        errors.extend(manifest_errors)
    if errors:
        _print_errors(errors)
        return 1
    print("verification=ok")
    return 0


def stats_command(args: argparse.Namespace, config: PipelineConfig) -> int:
    errors = preflight(config, args.mode)
    errors.extend(verify_recorded_manifests(config, STAGES[:-1]))
    if errors:
        _print_errors(errors)
        return 2
    context = StageContext(
        config=config,
        mode=args.mode,
        resume=False,
        force=True,
        project_root=PROJECT_ROOT,
    )
    manifest = execute_stage(STAGES[-1], context)
    print(json.dumps(manifest["statistics"], indent=2, sort_keys=True))
    return 0


def visualize_command(args: argparse.Namespace, config: PipelineConfig) -> int:
    summary_path = config.paths.work_dir / "07_final" / "run_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"Final summary does not exist; run stage 07 first: {summary_path}"
        )
    output_path = args.output or summary_path.parent / "final_dataset_comparison.svg"
    selected_output_path = (
        args.selected_output
        or summary_path.parent / "selected_evaluation_comparison.svg"
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    render_final_dataset_comparison(summary, output_path)
    render_selected_evaluation_comparison(summary, selected_output_path)
    stage_output_paths = render_pipeline_stage_visualizations(
        summary, summary_path.parent / "visualizations"
    )
    print(f"wrote={output_path}")
    print(f"wrote={selected_output_path}")
    for stage_output_path in stage_output_paths:
        print(f"wrote={stage_output_path}")
    return 0


def snapshot_command(args: argparse.Namespace, config: PipelineConfig) -> int:
    kind = "legacy-cache-import" if args.snapshot_action == "import-legacy" else "local"
    payload = create_snapshot_manifest(config, kind=kind)
    print(f"wrote={config.paths.snapshot_dir / 'manifest.json'}")
    if payload["missing_required_sources"]:
        _print_errors(
            [f"Missing snapshot source: {name}" for name in payload["missing_required_sources"]]
        )
        return 1
    return 0


def pdf_command(args: argparse.Namespace, config: PipelineConfig) -> int:
    if args.pdf_action == "init":
        payload = initialize_pdf_store(config)
    elif args.pdf_action == "plan":
        payload = plan_public_pdf_download(
            config,
            limit=args.limit,
            sample_seed=args.sample_seed,
        )
    elif args.pdf_action == "download":
        payload = download_public_pdfs(
            config,
            limit=args.limit,
            sample_seed=args.sample_seed,
            resume=args.resume,
        )
    else:
        payload = verify_publication_file_manifest(config, full=args.full)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reproducible Cochrane study/publication data pipeline"
    )
    parser.add_argument("--config", type=Path, default=Path("pipeline.toml"))
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="Run one or more pipeline stages")
    run.add_argument("--config", type=Path, dest="sub_config")
    run.add_argument("--mode", choices=["snapshot", "live"], default="snapshot")
    run.add_argument("--from", dest="from_stage")
    run.add_argument("--to", dest="to_stage")
    run.add_argument(
        "--resume", action=argparse.BooleanOptionalAction, default=True
    )
    run.add_argument("--force-stage", action="append", default=[])

    verify = subparsers.add_parser("verify", help="Verify inputs, manifests, and final outputs")
    verify.add_argument("--config", type=Path, dest="sub_config")
    verify.add_argument("--mode", choices=["snapshot", "live"], default="snapshot")

    stats = subparsers.add_parser("stats", help="Regenerate reports from canonical outputs")
    stats.add_argument("--config", type=Path, dest="sub_config")
    stats.add_argument("--mode", choices=["snapshot", "live"], default="snapshot")

    visualize = subparsers.add_parser(
        "visualize", help="Regenerate the final dataset comparison SVG"
    )
    visualize.add_argument("--config", type=Path, dest="sub_config")
    visualize.add_argument("--output", type=Path)
    visualize.add_argument("--selected-output", type=Path)

    snapshot = subparsers.add_parser("snapshot", help="Create a local snapshot manifest")
    snapshot.add_argument("--config", type=Path, dest="sub_config")
    snapshot.add_argument(
        "snapshot_action", choices=["create", "import-legacy"]
    )

    pdf = subparsers.add_parser(
        "pdf", help="Initialize, plan, download, or verify the public PDF store"
    )
    pdf.add_argument("pdf_action", choices=["init", "plan", "download", "verify"])
    pdf.add_argument("--config", type=Path, dest="sub_config")
    pdf.add_argument("--limit", type=int, default=0)
    pdf.add_argument("--sample-seed", default="thesis-v1")
    pdf.add_argument(
        "--resume", action=argparse.BooleanOptionalAction, default=True
    )
    pdf.add_argument(
        "--full", action=argparse.BooleanOptionalAction, default=True
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config_path = args.sub_config or args.config
    try:
        load_environment_file(Path(config_path).resolve().parent / ".env")
        config = load_config(config_path)
        if args.command == "run":
            status = run_command(args, config)
        elif args.command == "verify":
            status = verify_command(args, config)
        elif args.command == "stats":
            status = stats_command(args, config)
        elif args.command == "visualize":
            status = visualize_command(args, config)
        elif args.command == "pdf":
            status = pdf_command(args, config)
        else:
            status = snapshot_command(args, config)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        status = 2
    raise SystemExit(status)
