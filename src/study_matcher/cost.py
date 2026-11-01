from __future__ import annotations

from collections import Counter
from typing import Any, Iterable

from .config import MatcherConfig
from .io import read_json, read_jsonl, write_json
from .runner import resolve_run_dir


def aggregate_token_usage(predictions: Iterable[dict[str, Any]]) -> dict[str, int]:
    totals: Counter[str] = Counter()
    for row in predictions:
        for key, value in (row.get("token_usage") or {}).items():
            totals[str(key)] += int(value or 0)
    return dict(sorted(totals.items()))


def _priced_units(tokens: int, usd_per_million: float) -> float:
    return tokens * usd_per_million / 1_000_000


def estimate_cost(
    config: MatcherConfig,
    *,
    token_usage: dict[str, int],
    embedding_input_tokens: int = 0,
    embedding_token_estimation_method: str = "unknown",
) -> dict[str, Any]:
    if config.cost.llm_provider != config.agent.provider:
        raise ValueError(
            "Cost configuration provider does not match MATCHER_LLM_PROVIDER: "
            f"{config.cost.llm_provider!r} != {config.agent.provider!r}"
        )
    if config.cost.llm_model != config.agent.model:
        raise ValueError(
            "Cost configuration model does not match MATCHER_LLM_MODEL: "
            f"{config.cost.llm_model!r} != {config.agent.model!r}"
        )
    if config.cost.embedding_provider != config.embedding.provider:
        raise ValueError("Cost configuration embedding provider does not match the index")
    if config.cost.embedding_model != config.embedding.model:
        raise ValueError("Cost configuration embedding model does not match the index")

    input_tokens = int(token_usage.get("input_tokens") or 0)
    cached_input_tokens = min(
        input_tokens, int(token_usage.get("cached_input_tokens") or 0)
    )
    uncached_input_tokens = input_tokens - cached_input_tokens
    output_tokens = int(token_usage.get("output_tokens") or 0)
    llm_uncached_input_cost = _priced_units(
        uncached_input_tokens, config.cost.llm_input_usd_per_million
    )
    llm_cached_input_cost = _priced_units(
        cached_input_tokens, config.cost.llm_cached_input_usd_per_million
    )
    llm_output_cost = _priced_units(
        output_tokens, config.cost.llm_output_usd_per_million
    )
    embedding_cost = _priced_units(
        embedding_input_tokens, config.cost.embedding_input_usd_per_million
    )
    llm_cost = llm_uncached_input_cost + llm_cached_input_cost + llm_output_cost
    return {
        "currency": config.cost.currency,
        "pricing_as_of": config.cost.pricing_as_of,
        "estimate_not_invoice": True,
        "llm": {
            "provider": config.agent.provider,
            "model": config.agent.model,
            "input_tokens": input_tokens,
            "cached_input_tokens": cached_input_tokens,
            "uncached_input_tokens": uncached_input_tokens,
            "output_tokens": output_tokens,
            "reasoning_output_tokens": int(
                token_usage.get("reasoning_output_tokens") or 0
            ),
            "rates_usd_per_million_tokens": {
                "uncached_input": config.cost.llm_input_usd_per_million,
                "cached_input": config.cost.llm_cached_input_usd_per_million,
                "output": config.cost.llm_output_usd_per_million,
            },
            "estimated_cost_usd": round(llm_cost, 8),
            "cost_breakdown_usd": {
                "uncached_input": round(llm_uncached_input_cost, 8),
                "cached_input": round(llm_cached_input_cost, 8),
                "output": round(llm_output_cost, 8),
            },
            "pricing_url": config.cost.llm_pricing_url,
        },
        "embedding": {
            "provider": config.embedding.provider,
            "model": config.embedding.model,
            "estimated_input_tokens": embedding_input_tokens,
            "token_estimation_method": embedding_token_estimation_method,
            "rate_usd_per_million_tokens": config.cost.embedding_input_usd_per_million,
            "estimated_cost_usd": round(embedding_cost, 8),
            "pricing_url": config.cost.embedding_pricing_url,
        },
        "estimated_total_cost_usd": round(llm_cost + embedding_cost, 8),
        "notes": [
            "LLM usage is aggregated from provider token metadata on manager and comparison-subagent messages.",
            "Embedding input tokens are estimated locally because the embedding client does not expose response usage.",
            "Provider billing, rounding, cache-write charges, taxes, credits, and future pricing changes can make the invoice differ.",
        ],
    }


def estimate_run_cost(config: MatcherConfig, run: str = "latest") -> dict[str, Any]:
    run_dir = resolve_run_dir(config, run)
    predictions_path = run_dir / "predictions.jsonl"
    if not predictions_path.is_file():
        raise FileNotFoundError(f"Matcher predictions not found: {predictions_path}")
    token_usage = aggregate_token_usage(read_jsonl(predictions_path))
    index_manifest_path = config.sample_dir / "index_manifest.json"
    embedding_input_tokens = 0
    embedding_token_estimation_method = "index_manifest_unavailable"
    if index_manifest_path.is_file():
        index_manifest = read_json(index_manifest_path)
        embedding_input_tokens = int(
            index_manifest.get("estimated_embedding_input_tokens") or 0
        )
        embedding_token_estimation_method = str(
            index_manifest.get("embedding_token_estimation_method") or "unknown"
        )
    index_build_embedding = None
    if index_manifest_path.is_file():
        index_build_embedding = {
            **estimate_cost(
                config,
                token_usage={},
                embedding_input_tokens=embedding_input_tokens,
                embedding_token_estimation_method=embedding_token_estimation_method,
            )["embedding"],
            "scope": "one_time_index_build_not_this_matcher_run",
        }
    report = {
        "run_id": run_dir.name,
        **estimate_cost(
            config,
            token_usage=token_usage,
            embedding_input_tokens=0,
            embedding_token_estimation_method="stored_query_vectors",
        ),
        "index_build_embedding": index_build_embedding,
    }
    write_json(run_dir / "cost_estimate.json", report)
    return report
