from __future__ import annotations

import json
import math
import re
import threading
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Protocol, Sequence

from qdrant_client import QdrantClient, models

from .aspects import (
    ASPECTS,
    ASPECT_EMBEDDING_SCHEMA_VERSION,
    ASPECT_VECTOR_NAMES,
    GENERAL_VECTOR_NAME,
    aspect_embedding_text,
)
from .config import MatcherConfig
from .dataset import PROFILE_SCHEMA_VERSION
from .io import read_jsonl, sha256_text, write_json
from .retrieval import (
    PublicationEvidenceIndex,
    RETRIEVAL_SCHEMA_VERSION,
    group_lexical_hits,
    merge_independent_rankings,
    rank_study_results,
)


POINT_NAMESPACE = uuid.UUID("a8938e35-5633-40ef-9278-89c9d826fdfc")
INDEX_SCHEMA_VERSION = "study-matcher-qdrant-index-v2"


class Embeddings(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def point_id(publication_id: str) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, publication_id))


def collection_name(config: MatcherConfig, namespace: str | None = None) -> str:
    model = re.sub(r"[^a-z0-9]+", "_", config.embedding.model.casefold()).strip("_")
    schema_hash = sha256_text(
        f"{PROFILE_SCHEMA_VERSION}\0{config.embedding.provider}\0"
        f"{config.embedding.model}\0{config.embedding.dimensions}\0"
        f"{INDEX_SCHEMA_VERSION}\0{ASPECT_EMBEDDING_SCHEMA_VERSION}"
    )[:12]
    base = f"{config.qdrant.collection_prefix}_{model}_{schema_hash}"
    if namespace is None:
        return base
    normalized = re.sub(r"[^a-z0-9]+", "_", namespace.casefold()).strip("_")[:32]
    namespace_hash = sha256_text(namespace)[:8]
    return f"{base}_{normalized}_{namespace_hash}"


def create_embedding_client(config: MatcherConfig) -> Embeddings:
    if config.embedding.provider != "openai":
        raise ValueError(
            f"MVP supports embedding provider 'openai', got {config.embedding.provider!r}"
        )
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=config.embedding.model,
        dimensions=config.embedding.dimensions,
    )


def create_qdrant_client(config: MatcherConfig) -> QdrantClient:
    return QdrantClient(url=config.qdrant.url, timeout=config.qdrant.timeout_seconds)


def _load_sample(
    config: MatcherConfig, sample_dir: Path | None = None
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    source_dir = sample_dir or config.sample_dir
    publications = list(read_jsonl(source_dir / "publication_profiles.jsonl"))
    publication_to_study: dict[str, str] = {}
    for study in read_jsonl(source_dir / "study_profiles.jsonl"):
        for publication_id in study.get("publication_ids") or []:
            prior = publication_to_study.setdefault(str(publication_id), str(study["study_id"]))
            if prior != str(study["study_id"]):
                raise ValueError(f"Publication {publication_id} belongs to multiple sampled studies")
    return publications, publication_to_study


def _embedding_token_estimate(texts: Sequence[str], model: str) -> tuple[int, str]:
    import tiktoken

    try:
        try:
            encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            encoding = tiktoken.get_encoding("cl100k_base")
        return sum(len(encoding.encode(text)) for text in texts), "tiktoken"
    except Exception:
        # Tiktoken downloads its vocabulary on first use. Keep offline tests and
        # cost reporting operational when that optional cache is unavailable.
        return (
            sum(max(1, math.ceil(len(text.encode("utf-8")) / 4)) for text in texts),
            "utf8_bytes_div_4_approximation",
        )


def estimate_embedding_tokens(texts: Sequence[str], model: str) -> int:
    return _embedding_token_estimate(texts, model)[0]


def build_index(
    config: MatcherConfig,
    *,
    embedding_client: Embeddings | None = None,
    qdrant_client: QdrantClient | None = None,
    batch_size: int = 64,
    sample_dir: Path | None = None,
    collection_namespace: str | None = None,
) -> dict[str, Any]:
    embedder = embedding_client or create_embedding_client(config)
    client = qdrant_client or create_qdrant_client(config)
    source_dir = sample_dir or config.sample_dir
    publications, publication_to_study = _load_sample(config, source_dir)
    eligible = [row for row in publications if row.get("embedding_eligible")]
    if not eligible:
        raise ValueError("Sample has no embedding-eligible publications")
    name = collection_name(config, collection_namespace)
    embedding_texts = [str(row["embedding_text"]) for row in eligible]
    texts_by_vector = {
        GENERAL_VECTOR_NAME: embedding_texts,
        **{
            aspect: [aspect_embedding_text(row, aspect) for row in eligible]
            for aspect in ASPECTS
        },
    }
    token_estimates_by_vector = {
        vector_name: _embedding_token_estimate(texts, config.embedding.model)[0]
        for vector_name, texts in texts_by_vector.items()
    }
    estimated_embedding_input_tokens, embedding_token_estimation_method = _embedding_token_estimate(
        [text for texts in texts_by_vector.values() for text in texts],
        config.embedding.model,
    )
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        collection_name=name,
        vectors_config={
            vector_name: models.VectorParams(
                size=config.embedding.dimensions,
                distance=models.Distance.COSINE,
            )
            for vector_name in ASPECT_VECTOR_NAMES
        },
        metadata={
            "index_schema_version": INDEX_SCHEMA_VERSION,
            "profile_schema_version": PROFILE_SCHEMA_VERSION,
            "aspect_embedding_schema_version": ASPECT_EMBEDDING_SCHEMA_VERSION,
            "embedding_provider": config.embedding.provider,
            "embedding_model": config.embedding.model,
        },
    )
    try:
        client.create_payload_index(
            collection_name=name,
            field_name="study_id",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
        client.create_payload_index(
            collection_name=name,
            field_name="publication_id",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
    except (NotImplementedError, ValueError):
        # Qdrant's in-memory test backend does not implement payload indexes.
        pass
    indexed = 0
    for start in range(0, len(eligible), batch_size):
        rows = eligible[start : start + batch_size]
        vectors_by_name = {
            GENERAL_VECTOR_NAME: embedder.embed_documents(
                [str(row["embedding_text"]) for row in rows]
            ),
            **{
                aspect: embedder.embed_documents(
                    [aspect_embedding_text(row, aspect) for row in rows]
                )
                for aspect in ASPECTS
            },
        }
        if any(len(vectors) != len(rows) for vectors in vectors_by_name.values()):
            raise ValueError("Embedding provider returned the wrong number of vectors")
        points = []
        for row_index, row in enumerate(rows):
            publication_vectors = {
                vector_name: vectors[row_index]
                for vector_name, vectors in vectors_by_name.items()
            }
            for vector_name, vector in publication_vectors.items():
                if len(vector) != config.embedding.dimensions:
                    raise ValueError(
                        f"Embedding dimension mismatch for {row['publication_id']} "
                        f"vector {vector_name}: expected {config.embedding.dimensions}, "
                        f"got {len(vector)}"
                    )
            publication_id = str(row["publication_id"])
            points.append(
                models.PointStruct(
                    id=point_id(publication_id),
                    vector=publication_vectors,
                    payload={
                        "publication_id": publication_id,
                        "publication_type": row["publication_type"],
                        "study_id": publication_to_study[publication_id],
                        "year": row.get("year"),
                        "embedding_text_sha256": row["embedding_text_sha256"],
                        "aspect_embedding_text_sha256": {
                            aspect: sha256_text(aspect_embedding_text(row, aspect))
                            for aspect in ASPECTS
                        },
                    },
                )
            )
        client.upsert(collection_name=name, points=points, wait=True)
        indexed += len(points)
    info = client.get_collection(name)
    summary = {
        "collection_name": name,
        "embedding_provider": config.embedding.provider,
        "embedding_model": config.embedding.model,
        "embedding_dimensions": config.embedding.dimensions,
        "index_schema_version": INDEX_SCHEMA_VERSION,
        "aspect_embedding_schema_version": ASPECT_EMBEDDING_SCHEMA_VERSION,
        "vector_names": list(ASPECT_VECTOR_NAMES),
        "indexed_publication_count": indexed,
        "indexed_vector_count": indexed * len(ASPECT_VECTOR_NAMES),
        "skipped_textless_publication_count": len(publications) - indexed,
        "qdrant_points_count": int(info.points_count or 0),
        "estimated_embedding_input_tokens": estimated_embedding_input_tokens,
        "estimated_embedding_input_tokens_by_vector": token_estimates_by_vector,
        "embedding_token_estimation_method": embedding_token_estimation_method,
        "sample_dir": str(source_dir),
        "collection_namespace": collection_namespace,
        "retrieval_schema_version": RETRIEVAL_SCHEMA_VERSION,
    }
    write_json(source_dir / "index_manifest.json", summary)
    return summary


class StudyVectorStore:
    def __init__(
        self,
        config: MatcherConfig,
        *,
        qdrant_client: QdrantClient | None = None,
        embedding_client: Embeddings | None = None,
        collection_namespace: str | None = None,
    ) -> None:
        self.config = config
        self.client = qdrant_client or create_qdrant_client(config)
        self.embedder = embedding_client
        self.collection_name = collection_name(config, collection_namespace)
        self._evidence_index: PublicationEvidenceIndex | None = None
        self._evidence_index_key: tuple[tuple[str, ...], tuple[str, ...]] | None = None
        self._evidence_index_lock = threading.Lock()

    def configure_profiles(
        self,
        publication_by_id: dict[str, dict[str, Any]],
        study_by_id: dict[str, dict[str, Any]],
    ) -> None:
        key = (
            tuple(sorted(str(value) for value in publication_by_id)),
            tuple(sorted(str(value) for value in study_by_id)),
        )
        if self._evidence_index is not None and self._evidence_index_key == key:
            return
        with self._evidence_index_lock:
            if self._evidence_index is not None and self._evidence_index_key == key:
                return
            self._evidence_index = PublicationEvidenceIndex(
                publication_by_id,
                study_by_id,
            )
            self._evidence_index_key = key

    def publication_payloads(
        self, publication_ids: Sequence[str], *, batch_size: int = 256
    ) -> dict[str, dict[str, Any]]:
        payloads: dict[str, dict[str, Any]] = {}
        ordered_ids = sorted({str(value) for value in publication_ids})
        for start in range(0, len(ordered_ids), batch_size):
            batch = ordered_ids[start : start + batch_size]
            records = self.client.retrieve(
                collection_name=self.collection_name,
                ids=[point_id(value) for value in batch],
                with_payload=True,
                with_vectors=False,
            )
            for record in records:
                payload = dict(record.payload or {})
                publication_id = payload.get("publication_id")
                if publication_id is not None:
                    payloads[str(publication_id)] = payload
        return payloads

    def search(
        self,
        query_publication: dict[str, Any],
        *,
        top_k: int,
        use_stored_query_vector: bool = True,
    ) -> list[dict[str, Any]]:
        return self._search_vector(
            query_publication,
            top_k=top_k,
            vector_name=GENERAL_VECTOR_NAME,
            use_stored_query_vector=use_stored_query_vector,
        )

    def search_aspect(
        self,
        query_publication: dict[str, Any],
        *,
        aspect: str,
        top_k: int,
        use_stored_query_vector: bool = True,
    ) -> list[dict[str, Any]]:
        if aspect not in ASPECTS:
            raise ValueError(f"Unsupported retrieval aspect: {aspect!r}")
        return self._search_vector(
            query_publication,
            top_k=top_k,
            vector_name=aspect,
            use_stored_query_vector=use_stored_query_vector,
        )

    def _search_vector(
        self,
        query_publication: dict[str, Any],
        *,
        top_k: int,
        vector_name: str,
        use_stored_query_vector: bool,
    ) -> list[dict[str, Any]]:
        publication_id = str(query_publication["publication_id"])
        query: str | list[float]
        if use_stored_query_vector:
            query = point_id(publication_id)
        else:
            if self.embedder is None:
                self.embedder = create_embedding_client(self.config)
            text = (
                str(query_publication["embedding_text"])
                if vector_name == GENERAL_VECTOR_NAME
                else aspect_embedding_text(query_publication, vector_name)
            )
            query = self.embedder.embed_query(text)
        result = self.client.query_points_groups(
            collection_name=self.collection_name,
            query=query,
            using=vector_name,
            group_by="study_id",
            limit=top_k,
            group_size=3,
            query_filter=models.Filter(
                must_not=[
                    models.FieldCondition(
                        key="publication_id",
                        match=models.MatchValue(value=publication_id),
                    )
                ]
            ),
            with_payload=True,
            with_vectors=False,
        )
        candidates: list[dict[str, Any]] = []
        for rank, group in enumerate(result.groups, start=1):
            hits = [
                {
                    "publication_id": str(hit.payload["publication_id"]),
                    "publication_type": hit.payload.get("publication_type"),
                    "score": float(hit.score),
                }
                for hit in group.hits
            ]
            candidates.append(
                {
                    "rank": rank,
                    "study_id": str(group.id),
                    "score": hits[0]["score"] if hits else 0.0,
                    "publication_hits": hits,
                }
            )
        return candidates

    def search_lexical(
        self,
        query_publication: dict[str, Any],
        *,
        top_k: int,
    ) -> list[dict[str, Any]]:
        if self._evidence_index is None:
            raise ValueError("Publication profiles must be configured before lexical search")
        publication_limit = max(
            top_k,
            top_k * self.config.retrieval.lexical_candidate_multiplier,
        )
        hits = self._evidence_index.lexical_search(
            query_publication,
            publication_limit=publication_limit,
        )
        return rank_study_results(group_lexical_hits(hits), top_k=top_k)

    def search_identifiers(
        self,
        query_publication: dict[str, Any],
        *,
        top_k: int,
    ) -> list[dict[str, Any]]:
        if self._evidence_index is None:
            raise ValueError(
                "Publication profiles must be configured before identifier search"
            )
        return rank_study_results(
            self._evidence_index.identifier_search(query_publication),
            top_k=top_k,
        )

    def search_enabled_routes(
        self,
        query_publication: dict[str, Any],
        *,
        top_k: int,
    ) -> dict[str, list[dict[str, Any]]]:
        results: dict[str, list[dict[str, Any]]] = {}
        if self.config.retrieval.dense_enabled:
            results["dense"] = self.search(query_publication, top_k=top_k)
        if self.config.retrieval.lexical_enabled:
            results["lexical"] = self.search_lexical(
                query_publication, top_k=top_k
            )
        if self.config.retrieval.identifier_enabled:
            results["identifier"] = self.search_identifiers(
                query_publication, top_k=top_k
            )
        aspect_flags = {
            "participants": self.config.retrieval.participants_enabled,
            "intervention": self.config.retrieval.intervention_enabled,
            "condition": self.config.retrieval.condition_enabled,
            "outcome": self.config.retrieval.outcome_enabled,
        }
        for aspect, enabled in aspect_flags.items():
            if enabled:
                results[f"aspect_{aspect}"] = self.search_aspect(
                    query_publication,
                    aspect=aspect,
                    top_k=top_k,
                )
        return results


def retrieval_audit(
    config: MatcherConfig,
    vector_store: StudyVectorStore,
    *,
    cutoffs: Sequence[int] = (1, 5, 10),
    queries: Sequence[dict[str, Any]] | None = None,
    sample_dir: Path | None = None,
) -> dict[str, Any]:
    source_dir = sample_dir or config.sample_dir
    publication_by_id = {
        str(row["publication_id"]): row
        for row in read_jsonl(source_dir / "publication_profiles.jsonl")
    }
    audit_queries = (
        list(queries)
        if queries is not None
        else list(read_jsonl(source_dir / "benchmark_queries.jsonl"))
    )
    existing = [
        row for row in audit_queries if row["expected_decision"] == "match_existing"
    ]
    recalls = defaultdict(int)
    ranks: list[int] = []
    for query in existing:
        profile = publication_by_id[str(query["query_publication_id"])]
        route_method = getattr(vector_store, "search_enabled_routes", None)
        if callable(route_method):
            candidates = merge_independent_rankings(
                route_method(profile, top_k=max(cutoffs))
            )
        else:
            candidates = vector_store.search(profile, top_k=max(cutoffs))
        rank = next(
            (
                int(row["rank"])
                for row in candidates
                if row["study_id"] == query["expected_study_id"]
            ),
            None,
        )
        if rank is not None:
            ranks.append(rank)
            for cutoff in cutoffs:
                recalls[cutoff] += rank <= cutoff
    total = len(existing)
    return {
        "existing_study_query_count": total,
        "candidate_recall": {
            str(cutoff): recalls[cutoff] / total if total else 0.0 for cutoff in cutoffs
        },
        "mean_reciprocal_rank": (
            sum(1 / rank for rank in ranks) / total if total else 0.0
        ),
        "correct_study_retrieved_at_10": len(ranks),
    }
