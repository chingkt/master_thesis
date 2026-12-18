"""Fixed BM25 and frozen biomedical-encoder baselines on a masked corpus."""

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from itertools import groupby, islice
import fcntl
import hashlib
import json
import math
import multiprocessing
import resource
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np

from run_thesis_comparisons import ROOT, indexed, records
from study_matcher import disk_backed_corpus, retrieval
from study_matcher.disk_backed_corpus import Connections, DiskEvidenceIndex, ProfileMapping
from study_matcher.io import read_json, sha256_file, write_json
from study_matcher.metrics import evaluate_predictions
from study_matcher.retrieval import group_lexical_hits

CACHE = ROOT / ".cache/study_matcher"
MODEL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"


def read_queries(path, limit, seed):
    queries = list(indexed(records(path)).values())
    if not queries or (limit and limit > len(queries)):
        raise ValueError("Invalid query cohort or smoke limit")
    if limit:
        def key(row):
            return hashlib.sha256(f"{seed}:{row['query_id']}".encode()).digest()
        queries = sorted(queries, key=key)[:limit]
    return queries


def record_text(profile):
    fields = [profile.get("title"), profile.get("abstract")]
    if profile.get("publication_type") == "who_trial_registration":
        registry = profile.get("who_fields") or {}
        fields.extend(f"{field}: {registry[field]}" for field in sorted(registry) if registry[field])
    return "\n".join(str(value) for value in fields if value)


class FrozenEncoder:
    def __init__(self, path, *, batch_size, max_length, threads):
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        self.torch = torch
        self.batch_size = batch_size
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True).eval()

    def encode(self, texts):
        torch = self.torch
        with torch.inference_mode():
            inputs = self.tokenizer(
                texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt",
            )
            hidden = self.model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            vectors = torch.nn.functional.normalize(pooled, p=2, dim=1).numpy()
        if not np.isfinite(vectors).all():
            raise ValueError("Encoder returned non-finite vectors")
        return vectors, int(mask.sum().item()), int(mask.numel())


def profile_vectors(connection, profiles, encoder, ids, timing, work):
    vectors = {}
    chunks = [ids[start:start + 800] for start in range(0, len(ids), 800)]
    for chunk in chunks:
        placeholders = ",".join("?" for _ in chunk)
        for key, raw in connection.execute(
            f"SELECT publication_id, vector FROM embeddings WHERE publication_id IN ({placeholders})", chunk,
        ):
            vectors[key] = np.frombuffer(raw, dtype="<f4")
    missing = [key for key in ids if key not in vectors]
    work["embedding_hits"] += len(ids) - len(missing)
    for start in range(0, len(missing), encoder.batch_size):
        batch = missing[start:start + encoder.batch_size]
        began = time.perf_counter()
        values, tokens, padded_tokens = encoder.encode([record_text(profiles[key]) for key in batch])
        timing["encoding_s"] += time.perf_counter() - began
        work.update(encoded_records=len(batch), encoded_tokens=tokens, encoded_padded_tokens=padded_tokens)
        connection.executemany("INSERT INTO embeddings VALUES (?, ?)", (
            (key, vector.astype("<f4", copy=False).tobytes()) for key, vector in zip(batch, values, strict=True)
        ))
        vectors.update(zip(batch, values, strict=True))
        if work["encoded_records"] % 256 == 0:
            print(f"encoded {work['encoded_records']} distinct records this session", flush=True)
    return vectors


def rank(hits, expected):
    ranked = group_lexical_hits(hits)
    top = ranked[0] if ranked else {}
    target_rank = next((idx for idx, row in enumerate(ranked, 1) if row["study_id"] == expected), None)
    return dict(top_study_id=top.get("study_id"), top_score=top.get("score"),
                target_rank=target_rank, ranked_study_count=len(ranked))


def score_query(query, hits, vectors, depths):
    target = query["expected_study_id"]
    if vectors is None:
        return {f"bm25:{depth}": rank(hits[:depth], target) for depth in depths}
    reranked = []
    if hits:
        query_vector = vectors[query["query_publication_id"]]
        candidates = np.stack([vectors[hit["publication_id"]] for hit in hits])
        scores = np.einsum("ij,j->i", candidates, query_vector)
        reranked = [dict(hit, score=float(score)) for hit, score in zip(hits, scores, strict=True)]
    return {f"pubmedbert:{depth}": rank(reranked[:depth], target) for depth in depths}


def timed_hits(index, profiles, publication_id, depth):
    started = time.perf_counter()
    hits = index.lexical_search(profiles[publication_id], publication_limit=depth)
    return hits, time.perf_counter() - started


def initialize_bm25_worker(database):
    global worker_index, worker_profiles
    connections = Connections(database)
    worker_index = DiskEvidenceIndex(connections)
    worker_profiles = ProfileMapping(connections, "publications", cache_size=32)


def worker_hits(publication_id, depth):
    return timed_hits(worker_index, worker_profiles, publication_id, depth)


def retrieve_queries(queries, *, database, index, profiles, depth, workers):
    if workers == 1:
        for query in queries:
            yield query, *timed_hits(index, profiles, query["query_publication_id"], depth)
        return
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize_bm25_worker, initargs=(database,),
    ) as executor:
        remaining = iter(queries)
        pending = deque(
            (query, executor.submit(worker_hits, query["query_publication_id"], depth))
            for query in islice(remaining, 2 * workers)
        )
        while pending:
            query, future = pending.popleft()
            hits, duration = future.result()
            next_query = next(remaining, None)
            if next_query is not None:
                pending.append((next_query, executor.submit(worker_hits, next_query["query_publication_id"], depth)))
            yield query, hits, duration


def calibrate(queries, rows):
    """Maximize exact accuracy, favoring fewer false links and then a higher cutoff."""
    ordered = sorted(
        ((result["top_score"], query["expected_study_id"], result["top_study_id"])
         for query, result in zip(queries, rows, strict=True) if result["top_score"] is not None),
        key=lambda row: row[0], reverse=True,
    )
    if not ordered:
        raise ValueError("Calibration needs at least one retrieved candidate")
    correct = sum(query["expected_study_id"] is None for query in queries)
    false_links = 0
    best = correct, -false_links, math.nextafter(ordered[0][0], math.inf)
    for score, tied in groupby(ordered, key=lambda row: row[0]):
        for _, expected, candidate in tied:
            hit = candidate == expected
            correct += int(hit) - int(expected is None)
            false_links += int(not hit)
        best = max(best, (correct, -false_links, score))
    return best[2]


def evaluate(queries, rows, threshold):
    predictions = []
    for query, result in zip(queries, rows, strict=True):
        score = result["top_score"]
        study_id = result["top_study_id"] if score is not None and score >= threshold else None
        predictions.append(dict(query_id=query["query_id"], status="completed", decision={
            "decision": "match_existing" if study_id else "create_new", "matched_study_id": study_id,
        }))
    return evaluate_predictions(queries, predictions)


def checkpoint_identity(path):
    if not path.is_dir():
        raise ValueError("Provide a downloaded local model snapshot directory")
    files = {file.name: sha256_file(file) for file in sorted(path.iterdir()) if file.is_file()}
    if not files:
        raise ValueError("Empty model snapshot")
    return files


def run(args, connection):
    wall_start = time.perf_counter()
    timing = Counter()
    work = Counter()
    started = time.perf_counter()
    queries = read_queries(args.queries, args.limit, args.seed)
    depths = sorted(set(args.depth))
    config = dict(depths=depths, encoder_files=checkpoint_identity(args.checkpoint) if args.checkpoint else None,
                  max_length=args.max_length, pooling="attention-mask-mean-l2-v1",
                  lexical_sha256=sha256_file(Path(retrieval.__file__)),
                  runner_sha256=sha256_file(Path(__file__)))
    plan = dict(configuration=config, batch_size=args.batch_size, threads=args.threads,
                calibration=args.calibrate, threshold_sha256=sha256_file(args.thresholds) if args.thresholds else None,
                query_sha256=sha256_file(args.queries),
                corpus_sha256=sha256_file(args.corpus), query_count=len(queries), seed=args.seed, limit=args.limit)
    plan_path = args.output / "plan.json"
    if plan_path.exists() and read_json(plan_path) != plan:
        raise ValueError("Run directory belongs to a different configuration or input")
    write_json(plan_path, plan)

    method = "pubmedbert" if args.checkpoint else "bm25"
    keys = [f"{method}:{depth}" for depth in depths]
    thresholds = None
    if args.thresholds:
        receipt = read_json(args.thresholds)
        if receipt["configuration"] != config or set(receipt["thresholds"]) != set(keys):
            raise ValueError("Threshold receipt does not match the baseline configuration")
        publication_ids = {row["query_publication_id"] for row in queries}
        if (receipt["query_sha256"] == plan["query_sha256"]
                or publication_ids.intersection(receipt["calibration_publication_ids"])):
            raise ValueError("Evaluation and calibration populations must have distinct publications")
        thresholds = receipt["thresholds"]
    if args.calibrate and len({row["expected_decision"] for row in queries}) != 2:
        raise ValueError("Calibration requires a development cohort spanning both reference classes")

    connections = Connections(args.corpus)
    metadata = json.loads(connections.get().execute("SELECT value FROM metadata").fetchone()[0])
    if (metadata["identity"]["retrieval_sha256"] != config["lexical_sha256"]
            or metadata["identity"]["implementation_sha256"] != sha256_file(Path(disk_backed_corpus.__file__))):
        raise ValueError("Corpus tokenization or storage implementation differs from the frozen build")
    profiles = ProfileMapping(connections, "publications", cache_size=512)
    index = DiskEvidenceIndex(connections) if args.workers == 1 else None
    encoder = FrozenEncoder(args.checkpoint, batch_size=args.batch_size, max_length=args.max_length,
                            threads=args.threads) if args.checkpoint else None
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS embeddings (publication_id TEXT PRIMARY KEY, vector BLOB NOT NULL);
        CREATE TABLE IF NOT EXISTS outcomes (query_id TEXT PRIMARY KEY, row TEXT NOT NULL);
    """)
    results = {query_id: json.loads(row) for query_id, row in connection.execute("SELECT * FROM outcomes")}
    timing["setup_s"] = time.perf_counter() - started
    initial_queries = len(results)
    remaining = [query for query in queries if query["query_id"] not in results]
    batches = retrieve_queries(remaining, database=args.corpus, index=index, profiles=profiles,
                               depth=max(depths), workers=args.workers)
    waiting = time.perf_counter()
    with closing(batches):
        for query, hits, retrieval_seconds in batches:
            timing["retrieval_wait_s"] += time.perf_counter() - waiting
            timing["bm25_s"] += retrieval_seconds
            query_id = query["query_id"]
            pid = query["query_publication_id"]
            if any(hit["publication_id"] == pid for hit in hits):
                raise ValueError(f"Unmasked result for {query_id}")
            started = time.perf_counter()
            vectors = None
            if encoder:
                vectors = profile_vectors(connection, profiles, encoder, [pid, *(hit["publication_id"] for hit in hits)],
                                          timing, work)
            timing["embedding_and_cache_s"] += time.perf_counter() - started
            started = time.perf_counter()
            scores = score_query(query, hits, vectors, depths)
            with connection:
                connection.execute("INSERT INTO outcomes VALUES (?, ?)", (query_id, json.dumps(scores)))
            timing["ranking_and_commit_s"] += time.perf_counter() - started
            results[query_id] = scores
            work["candidate_records"] += len(hits)
            if args.limit or len(results) % 100 == 0:
                print(f"{len(results)}/{len(queries)} queries, {work['encoded_records']} new encoded records", flush=True)
            waiting = time.perf_counter()

    scores_by_key = {key: [results[q["query_id"]][key] for q in queries] for key in keys}
    if args.calibrate:
        thresholds = {key: calibrate(queries, rows) for key, rows in scores_by_key.items()}
        write_json(args.output / "thresholds.json", dict(configuration=config, query_sha256=plan["query_sha256"],
                                                         thresholds=thresholds, calibration_publication_ids=sorted({
                                                             row["query_publication_id"] for row in queries})))
    existing = sum(q["expected_study_id"] is not None for q in queries)
    retrieval_metrics = {
        key: dict(existing_queries=existing, hits_at={str(k): sum(
            row["target_rank"] is not None and row["target_rank"] <= k for row in rows
        ) for k in (1, 5, 10)}, candidate_pool_hits=sum(row["target_rank"] is not None for row in rows))
        for key, rows in scores_by_key.items()
    }
    write_json(args.output / "metrics.json", dict(
        query_count=len(queries), new_completed_queries=len(results)-initial_queries,
        thresholds=thresholds, retrieval=retrieval_metrics,
        assignment={key: evaluate(queries, rows, thresholds[key]) for key, rows in scores_by_key.items()}
        if thresholds else None,
        wall_seconds=time.perf_counter() - wall_start, timing=dict(timing), work=dict(work),
        cached_embeddings=connection.execute("SELECT count(*) FROM embeddings").fetchone()[0],
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 if sys.platform != "darwin" else 1024**2),
        retrieval_workers=args.workers,
        generative_model_calls=0,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CACHE / "cochrane_runtime_preflight/corpus.sqlite3")
    parser.add_argument("--queries", type=Path, default=CACHE / "samples/cochrane-mesh-full-v1/benchmark_queries.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help=f"Local snapshot of {MODEL}")
    parser.add_argument("--depth", nargs="+", type=int, default=[100, 500])
    parser.add_argument("--limit", type=int, default=0, help="Deterministically sample queries for a smoke test")
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--threads", type=int, default=2, help="CPU threads for the single encoder")
    parser.add_argument("--workers", type=int, choices=range(1, 11), default=1, help="Parallel BM25 processes")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="Exercise retrieval and reranking without calibrated decisions")
    mode.add_argument("--calibrate", action="store_true", help="Fit acceptance thresholds on development queries")
    mode.add_argument("--thresholds", type=Path, help="Score evaluation queries with frozen development thresholds")
    args = parser.parse_args()
    if (min(args.depth) < 1 or args.limit < 0 or min(args.batch_size, args.max_length, args.threads) < 1
            or (args.smoke and not args.limit) or (args.calibrate and args.limit)):
        parser.error("Use positive limits and batch settings, and specify a limit for smoke mode only")
    if not args.smoke and args.checkpoint is None:
        parser.error("Formal calibration and evaluation require the frozen PubMedBERT checkpoint")
    for path in (args.corpus, args.queries):
        if not path.is_file():
            parser.error(f"Missing input: {path}")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with closing(sqlite3.connect(args.output / "results.sqlite3")) as connection:
            run(args, connection)


if __name__ == "__main__":
    main()
