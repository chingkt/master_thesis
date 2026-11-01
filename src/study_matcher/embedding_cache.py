from __future__ import annotations

import fcntl
import math
import sqlite3
import struct
from pathlib import Path
from typing import Sequence

from .io import sha256_text


class EmbeddingCache:
    """Durable, process-serialized cache of exact embedding inputs."""

    def __init__(self, path: Path, *, provider: str, model: str, dimensions: int) -> None:
        self.path = path
        self.provider = provider
        self.model = model
        self.dimensions = dimensions
        self.connection: sqlite3.Connection | None = None
        self._lock_handle = None

    def __enter__(self) -> EmbeddingCache:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_handle = self.path.with_suffix(self.path.suffix + ".lock").open("a+b")
        fcntl.flock(self._lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            self.connection = sqlite3.connect(self.path)
            self.connection.execute("PRAGMA synchronous=FULL")
            self.connection.execute(
                """CREATE TABLE IF NOT EXISTS embeddings (
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    dimensions INTEGER NOT NULL,
                    vector_name TEXT NOT NULL,
                    text_sha256 TEXT NOT NULL,
                    vector BLOB NOT NULL,
                    PRIMARY KEY (provider, model, dimensions, vector_name, text_sha256)
                )"""
            )
            self.connection.commit()
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_: object) -> None:
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        if self._lock_handle is not None:
            fcntl.flock(self._lock_handle.fileno(), fcntl.LOCK_UN)
            self._lock_handle.close()
            self._lock_handle = None

    def _key(self, vector_name: str, text: str) -> tuple[str, str, int, str, str]:
        return (
            self.provider,
            self.model,
            self.dimensions,
            vector_name,
            sha256_text(text),
        )

    def get(self, vector_name: str, text: str) -> list[float] | None:
        assert self.connection is not None
        row = self.connection.execute(
            """SELECT vector FROM embeddings WHERE provider=? AND model=?
               AND dimensions=? AND vector_name=? AND text_sha256=?""",
            self._key(vector_name, text),
        ).fetchone()
        if row is None:
            return None
        blob = row[0]
        if len(blob) != self.dimensions * 4:
            raise ValueError("Stored embedding has an invalid byte length")
        vector = list(struct.unpack(f"<{self.dimensions}f", blob))
        if not all(math.isfinite(value) for value in vector):
            raise ValueError("Stored embedding contains a non-finite value")
        return vector

    def put(self, vector_name: str, text: str, vector: Sequence[float]) -> None:
        assert self.connection is not None
        if len(vector) != self.dimensions or not all(
            math.isfinite(value) for value in vector
        ):
            raise ValueError("Embedding has the wrong dimensions or a non-finite value")
        blob = struct.pack(f"<{self.dimensions}f", *vector)
        self.connection.execute(
            """INSERT OR IGNORE INTO embeddings
               (provider, model, dimensions, vector_name, text_sha256, vector)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (*self._key(vector_name, text), blob),
        )

    def commit(self) -> None:
        assert self.connection is not None
        self.connection.commit()
