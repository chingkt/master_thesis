"""Reuse saved semantic rankings and checkpoint missing Cochrane searches."""
import hashlib
import time
import fcntl
import json
import math
from contextlib import ExitStack
from study_matcher.io import read_json, sha256_file, write_json, write_jsonl
from study_matcher.metrics import evaluate_predictions


def ranking(candidates):
    ranks = {}
    for rank, study, score in candidates:
        if rank < 1 or not study or not math.isfinite(score):
            raise ValueError("Invalid ranked study")
        if rank <= 10 and ranks.setdefault(rank, (study, score)) != (study, score):
            raise ValueError("Conflicting rank")
    if len({study for study, _ in ranks.values()}) != len(ranks):
        raise ValueError("Duplicate ranked study")
    return ranks


def select_saved(trace, audit, needed):
    for rank in trace.keys() & audit.keys():
        if trace[rank] != audit[rank]:
            return None
    merged = {**audit, **trace}
    if all(i in merged for i in range(1, needed+1)):
        return merged
    return None


def baseline(args):
    from run_thesis_comparisons import indexed, records
    from thesis_ablation import CONFIG, load_config, open_store
    queries = indexed(records(args.queries))
    traces = indexed(records(args.extracted))
    if queries.keys() != traces.keys():
        raise ValueError("Query/trace coverage mismatch")
    audits = {}
    collection = read_json(args.index_manifest)["collection_name"]
    for path in args.audit:
        legacy = path.parent/"failure_analysis_manifest.json"
        if legacy.is_file():
            receipt = read_json(legacy)
            if receipt["qdrant_collection"] != collection or receipt["output_sha256"].get(path.name) != sha256_file(path):
                raise ValueError("Audit provenance mismatch")
        else:
            receipt = read_json(path.parent/"plan.json")
            if sha256_file(args.index_manifest) not in [digest for name,digest in receipt["source_hashes"].items() if name.endswith("/index_manifest.json")]:
                raise ValueError("Audit index mismatch")
        for r in records(path):
            if r["query_id"] not in queries or not r.get("query_publication_excluded"):
                continue
            if r["query_publication_id"] != queries[r["query_id"]]["query_publication_id"]:
                raise ValueError("Audit publication mismatch")
            ranks = ranking((c["route_ranks"]["dense"], c["study_id"], c["route_scores"]["dense"])
                            for c in r.get("ranked_candidates", []) if "dense" in c.get("route_ranks", {}))
            if ranks:
                audits.setdefault(r["query_id"], []).append(ranks)
    threshold = read_json(args.threshold)["threshold"]
    plan = {"threshold": threshold, "inputs":[sha256_file(p) for p in
            (args.queries,args.extracted,args.threshold,args.index_manifest,*args.audit)]}
    saved = {}
    for key,q in queries.items():
        if traces[key]["query_publication_id"] != q["query_publication_id"]:
            raise ValueError("Extracted publication mismatch")
        tr = ranking((int(i),*pair) for i,pair in traces[key]["dense"].items())
        required = 10 if q["expected_decision"] == "match_existing" else 1
        exhausted = traces[key].get("dense_exhausted_at")
        if exhausted is not None and exhausted == len(tr) and set(tr) == set(range(1, exhausted+1)):
            required = min(required, exhausted)
        options = audits.get(key, [])
        # Any disagreement between saved sources requires the fixed lookup.
        combined = {}
        conflict = any(any(rank > exhausted for rank in audit) for audit in options) if exhausted is not None else False
        for source in [tr,*options]:
            if any(combined[i] != source[i] for i in combined.keys() & source.keys()):
                conflict = True
            combined.update(source)
        saved[key] = None if conflict else select_saved(tr,combined,required)
    missing = sum(v is None for v in saved.values())
    print(f"{len(saved)-missing} reusable rankings, {missing} fixed lookups required")
    if missing and not args.execute:
        return
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((args.output/"execution.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        store = None
        if missing:
            config = load_config(CONFIG)
            if sha256_file(args.queries) != sha256_file(config.sample_dir/"benchmark_queries.jsonl"):
                raise ValueError("Live fallback requires the frozen full Cochrane queries")
            plan["index"] = sha256_file(config.sample_dir/"index_manifest.json")
            if plan["index"] != sha256_file(args.index_manifest):
                raise ValueError("Fallback index mismatch")
            store = open_store(config)
        manifest = args.output/"plan.json"
        if manifest.exists() and read_json(manifest) != plan:
            raise ValueError("Resume inputs changed")
        write_json(manifest, plan)
        outputs = []
        for key,q in queries.items():
            ranks = saved[key]
            source = "saved"
            if ranks is None:
                path = args.output/"lookups"/(hashlib.sha256(key.encode()).hexdigest()+".json")
                if not path.exists():
                    for attempt in range(3):
                        try:
                            hits = store.search(store.publications[q["query_publication_id"]], top_k=10)
                            break
                        except Exception as exc:
                            if attempt == 2:
                                write_json(path, {"query_id":key,"error":f"{type(exc).__name__} after three attempts"})
                                break
                            time.sleep(1+attempt)
                    if not path.exists():
                        write_json(path, {"query_id":key,"hits":[[h["rank"],h["study_id"],h["score"]] for h in hits]})
                cached = read_json(path)
                if cached["query_id"] != key:
                    raise ValueError("Lookup identity mismatch")
                if "error" in cached:
                    outputs.append(dict(query_id=key,status="run_failed", decision=None,
                                        source="fixed_lookup", error=cached["error"]))
                    continue
                ranks = ranking(cached["hits"])
                source = "fixed_lookup"
            top = ranks.get(1)
            study = top[0] if top and top[1] >= threshold else None
            outputs.append(dict(query_id=key,status="completed",source=source,ranks=ranks,
                decision={"decision":"match_existing" if study else "create_new","matched_study_id":study}))
        write_jsonl(args.output/"predictions.jsonl",outputs)
        write_json(args.output/"metrics.json",evaluate_predictions(queries.values(),outputs))
