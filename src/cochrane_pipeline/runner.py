from __future__ import annotations

import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .config import PipelineConfig
from .io import git_revision, package_versions, path_fingerprint, read_json, utc_now, write_json
from .models import StageContext, StageResult


StageFunction = Callable[[StageContext], StageResult]


@dataclass(frozen=True)
class Stage:
    stage_id: str
    name: str
    run: StageFunction


def manifest_path(config: PipelineConfig, stage_id: str) -> Path:
    return config.paths.work_dir / "manifests" / f"{stage_id}.json"


def _fingerprints(paths: list[Path]) -> list[dict[str, object]]:
    unique = sorted({path.resolve() for path in paths}, key=str)
    return [path_fingerprint(path) for path in unique]


def _code_fingerprints(config: PipelineConfig) -> list[dict[str, object]]:
    root = Path(__file__).resolve().parents[2]
    package_dir = root / "src" / "cochrane_pipeline"
    return _fingerprints(
        [
            root / "main.py",
            *sorted(package_dir.rglob("*.py")),
        ]
    )


def valid_manifest(config: PipelineConfig, stage_id: str, mode: str) -> tuple[bool, str]:
    path = manifest_path(config, stage_id)
    if not path.exists():
        return False, "manifest missing"
    try:
        manifest = read_json(path)
    except (OSError, ValueError):
        return False, "manifest unreadable"
    if manifest.get("status") != "complete":
        return False, "stage not complete"
    if manifest.get("config_hash") != config.config_hash:
        return False, "configuration changed"
    if manifest.get("mode") != mode:
        return False, "execution mode changed"
    if manifest.get("code") != _code_fingerprints(config):
        return False, "pipeline code changed"
    environment = manifest.get("environment") or {}
    if environment.get("python") != sys.version.split()[0]:
        return False, "Python version changed"
    if environment.get("packages") != package_versions():
        return False, "runtime dependency versions changed"
    expected_inputs = manifest.get("inputs") or []
    for fingerprint in expected_inputs:
        path_value = Path(str(fingerprint["path"]))
        current = path_fingerprint(path_value)
        if current.get("exists") != fingerprint.get("exists"):
            return False, f"input existence changed: {path_value}"
        if current.get("sha256") != fingerprint.get("sha256"):
            return False, f"input hash changed: {path_value}"
    expected_outputs = manifest.get("outputs") or []
    if not expected_outputs:
        return False, "manifest has no output fingerprints"
    for fingerprint in expected_outputs:
        path_value = Path(str(fingerprint["path"]))
        current = path_fingerprint(path_value)
        if not current.get("exists"):
            return False, f"output missing: {path_value}"
        if current.get("sha256") != fingerprint.get("sha256"):
            return False, f"output hash changed: {path_value}"
    return True, "verified"


def execute_stage(stage: Stage, context: StageContext) -> dict[str, object]:
    config = context.config
    manifest = manifest_path(config, stage.stage_id)
    if context.resume and not context.force:
        valid, reason = valid_manifest(config, stage.stage_id, context.mode)
        if valid:
            print(f"skip stage={stage.stage_id} reason=verified-checkpoint")
            return read_json(manifest)
        print(f"run stage={stage.stage_id} checkpoint={reason}")
    else:
        print(f"run stage={stage.stage_id}")

    started = time.monotonic()
    started_at = utc_now()
    try:
        result = stage.run(context)
        output_fingerprints = _fingerprints(result.outputs)
        missing = [row["path"] for row in output_fingerprints if not row.get("exists")]
        if missing:
            raise RuntimeError(f"Stage did not create required outputs: {missing}")
        payload: dict[str, object] = {
            "stage_id": stage.stage_id,
            "stage_name": stage.name,
            "status": "complete",
            "mode": context.mode,
            "config_hash": config.config_hash,
            "code": _code_fingerprints(config),
            "started_at": started_at,
            "finished_at": utc_now(),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "inputs": _fingerprints(result.inputs),
            "outputs": output_fingerprints,
            "statistics": result.statistics,
            "external_requests": result.external_requests,
            "warnings": result.warnings,
            "environment": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "packages": package_versions(),
                "git": git_revision(context.project_root),
            },
        }
        write_json(manifest, payload)
        print(f"complete stage={stage.stage_id} elapsed={payload['elapsed_seconds']}s")
        return payload
    except Exception as exc:
        write_json(
            manifest,
            {
                "stage_id": stage.stage_id,
                "stage_name": stage.name,
                "status": "failed",
                "mode": context.mode,
                "config_hash": config.config_hash,
                "started_at": started_at,
                "finished_at": utc_now(),
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "error": f"{type(exc).__name__}: {exc}",
            },
        )
        raise


def verify_manifests(config: PipelineConfig, stages: list[Stage], mode: str) -> list[str]:
    errors: list[str] = []
    for stage in stages:
        valid, reason = valid_manifest(config, stage.stage_id, mode)
        if not valid:
            errors.append(f"{stage.stage_id}: {reason}")
    return errors


def verify_recorded_manifests(config: PipelineConfig, stages: list[Stage]) -> list[str]:
    errors: list[str] = []
    for stage in stages:
        path = manifest_path(config, stage.stage_id)
        if not path.exists():
            errors.append(f"{stage.stage_id}: manifest missing")
            continue
        try:
            recorded_mode = str(read_json(path).get("mode") or "")
        except (OSError, ValueError):
            errors.append(f"{stage.stage_id}: manifest unreadable")
            continue
        if recorded_mode not in {"snapshot", "live"}:
            errors.append(f"{stage.stage_id}: invalid recorded mode")
            continue
        valid, reason = valid_manifest(config, stage.stage_id, recorded_mode)
        if not valid:
            errors.append(f"{stage.stage_id}: {reason}")
    return errors
