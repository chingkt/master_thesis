from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Iterator


def canonical_json(value: Any, *, pretty: bool = False) -> str:
    if pretty:
        return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            yield row


def sync_directory(path: Path) -> None:
    """Persist directory entries after a durable file is installed."""
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def is_request_timeout(error: BaseException) -> bool:
    """Recognize HTTP timeouts, including Qdrant's wrapped transport error."""
    from httpx import TimeoutException
    from openai import APIStatusError, APITimeoutError
    from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
    from requests.exceptions import HTTPError, Timeout

    while isinstance(error, ResponseHandlingException):
        error = error.source
    if isinstance(error, (APIStatusError, UnexpectedResponse)):
        return error.status_code in (408, 504)
    if isinstance(error, HTTPError) and error.response is not None:
        return error.response.status_code in (408, 504)
    return isinstance(error, (TimeoutError, TimeoutException, Timeout, APITimeoutError))


def read_append_log(path: Path) -> Iterator[dict[str, Any]]:
    """Read newline-committed entries, allowing a torn final append."""
    with path.open('rb') as handle:
        for line in handle:
            if not line.endswith(b'\n'):
                break
            if line.strip():
                yield json.loads(line)


def repair_append_log(path: Path) -> None:
    """Archive and remove a torn final entry before appending to the log."""
    if not path.is_file():
        return
    with path.open('r+b') as handle:
        handle.seek(0, os.SEEK_END)
        end = handle.tell()
        if not end:
            return
        start = end
        while start:
            size = min(start, 8192)
            start -= size
            handle.seek(start)
            chunk = handle.read(size)
            newline = chunk.rfind(b'\n')
            if newline != -1:
                start += newline + 1
                break
        if start == end:
            return
        handle.seek(start)
        tail = handle.read()
        archive = path.with_name(f'{path.name}.torn-{start}-{hashlib.sha256(tail).hexdigest()[:16]}')
        with archive.open('wb') as saved:
            saved.write(tail)
            saved.flush()
            os.fsync(saved.fileno())
        sync_directory(path.parent)
        handle.truncate(start)
        os.fsync(handle.fileno())


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, value: Any) -> None:
    _atomic_write(path, canonical_json(value, pretty=True))


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    _atomic_write(path, "".join(f"{canonical_json(row)}\n" for row in rows))


def write_text(path: Path, value: str) -> None:
    _atomic_write(path, value)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
