from __future__ import annotations

import hashlib
import json
import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def load_environment_file(path: Path) -> None:
    if not path.exists():
        return
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.removeprefix("export ").partition("=")
        key = key.strip()
        if not separator or not key.replace("_", "").isalnum() or key[0].isdigit():
            raise ValueError(f"Invalid environment entry at {path}:{line_number}")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ.setdefault(key, value)


def _expand(value: Any) -> str:
    return ENV_RE.sub(lambda match: os.environ.get(match.group(1), ""), str(value))


def _path(base: Path, value: Any) -> Path:
    expanded = Path(os.path.expanduser(_expand(value)))
    return expanded.resolve() if expanded.is_absolute() else (base / expanded).resolve()


@dataclass(frozen=True)
class MatcherPaths:
    final_dir: Path
    work_dir: Path
    pdf_store_dir: Path | None


@dataclass(frozen=True)
class SampleConfig:
    name: str
    seed: str
    multi_studies: int
    singleton_studies: int


@dataclass(frozen=True)
class EmbeddingConfig:
    provider: str
    model: str
    dimensions: int


@dataclass(frozen=True)
class QdrantConfig:
    url: str
    collection_prefix: str
    timeout_seconds: float


@dataclass(frozen=True)
class AgentConfig:
    provider: str
    model: str
    max_steps: int
    default_top_k: int
    max_top_k: int
    timeout_seconds: float
    max_retries: int
    evaluation_workers: int


@dataclass(frozen=True)
class FailureAnalysisConfig:
    audit_top_k: int
    manual_review_all_failures: bool


@dataclass(frozen=True)
class PromptOptimizationConfig:
    name: str
    seed: str
    train_studies: int
    validation_studies: int
    reflection_model: str
    max_metric_calls: int
    max_candidate_proposals: int
    max_workers: int
    reflection_minibatch_size: int
    skip_perfect_score: bool
    cache_evaluation: bool
    max_prompt_chars: int


@dataclass(frozen=True)
class CostConfig:
    currency: str
    pricing_as_of: str
    llm_provider: str
    llm_model: str
    llm_input_usd_per_million: float
    llm_cached_input_usd_per_million: float
    llm_output_usd_per_million: float
    embedding_provider: str
    embedding_model: str
    embedding_input_usd_per_million: float
    llm_pricing_url: str
    embedding_pricing_url: str


@dataclass(frozen=True)
class MatcherConfig:
    config_path: Path
    paths: MatcherPaths
    sample: SampleConfig
    embedding: EmbeddingConfig
    qdrant: QdrantConfig
    agent: AgentConfig
    failure_analysis: FailureAnalysisConfig
    prompt_optimization: PromptOptimizationConfig
    cost: CostConfig
    raw: dict[str, Any]

    @property
    def config_hash(self) -> str:
        payload = json.dumps(self.raw, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @property
    def sample_dir(self) -> Path:
        return self.paths.work_dir / "samples" / self.sample.name

    @property
    def runs_dir(self) -> Path:
        return self.paths.work_dir / "runs"

    @property
    def optimization_root(self) -> Path:
        return self.paths.work_dir / "prompt_optimization"

    @property
    def optimization_dataset_dir(self) -> Path:
        return self.optimization_root / "datasets" / self.prompt_optimization.name

    @property
    def optimization_runs_dir(self) -> Path:
        return self.optimization_root / "runs"


def load_config(path: str | Path) -> MatcherConfig:
    config_path = Path(path).resolve()
    load_environment_file(config_path.parent / ".env")
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)
    base = config_path.parent
    paths = raw.get("paths") or {}
    sample = raw.get("sample") or {}
    embedding = raw.get("embedding") or {}
    qdrant = raw.get("qdrant") or {}
    agent = raw.get("agent") or {}
    failure_analysis = raw.get("failure_analysis") or {}
    prompt_optimization = raw.get("prompt_optimization") or {}
    cost = raw.get("cost") or {}
    pdf_value = _expand(paths.get("pdf_store_dir", "")).strip()
    result = MatcherConfig(
        config_path=config_path,
        paths=MatcherPaths(
            final_dir=_path(base, paths.get("final_dir", ".cache/reproducible_pipeline/07_final")),
            work_dir=_path(base, paths.get("work_dir", ".cache/study_matcher")),
            pdf_store_dir=_path(base, pdf_value) if pdf_value else None,
        ),
        sample=SampleConfig(
            name=str(sample.get("name", "mvp")),
            seed=str(sample.get("seed", "study-matcher-mvp-v1")),
            multi_studies=int(sample.get("multi_studies", 80)),
            singleton_studies=int(sample.get("singleton_studies", 20)),
        ),
        embedding=EmbeddingConfig(
            provider=str(embedding.get("provider", "openai")),
            model=str(embedding.get("model", "text-embedding-3-small")),
            dimensions=int(embedding.get("dimensions", 1536)),
        ),
        qdrant=QdrantConfig(
            url=os.environ.get("QDRANT_URL") or str(qdrant.get("url", "http://localhost:6333")),
            collection_prefix=str(qdrant.get("collection_prefix", "cochrane_matcher")),
            timeout_seconds=float(qdrant.get("timeout_seconds", 30)),
        ),
        agent=AgentConfig(
            provider=_expand(agent.get("provider", "${MATCHER_LLM_PROVIDER}")),
            model=_expand(agent.get("model", "${MATCHER_LLM_MODEL}")),
            max_steps=int(agent.get("max_steps", 12)),
            default_top_k=int(agent.get("default_top_k", 10)),
            max_top_k=int(agent.get("max_top_k", 20)),
            timeout_seconds=float(agent.get("timeout_seconds", 120)),
            max_retries=int(agent.get("max_retries", 2)),
            evaluation_workers=int(agent.get("evaluation_workers", 1)),
        ),
        failure_analysis=FailureAnalysisConfig(
            audit_top_k=int(failure_analysis.get("audit_top_k", 100)),
            manual_review_all_failures=bool(
                failure_analysis.get("manual_review_all_failures", True)
            ),
        ),
        prompt_optimization=PromptOptimizationConfig(
            name=str(prompt_optimization.get("name", "manager-prompt-v1")),
            seed=str(
                prompt_optimization.get("seed", "study-matcher-prompt-opt-v1")
            ),
            train_studies=int(prompt_optimization.get("train_studies", 120)),
            validation_studies=int(
                prompt_optimization.get("validation_studies", 30)
            ),
            reflection_model=_expand(
                prompt_optimization.get(
                    "reflection_model", "${GEPA_REFLECTION_MODEL}"
                )
            ),
            max_metric_calls=int(
                prompt_optimization.get("max_metric_calls", 300)
            ),
            max_candidate_proposals=int(
                prompt_optimization.get("max_candidate_proposals", 8)
            ),
            max_workers=int(prompt_optimization.get("max_workers", 8)),
            reflection_minibatch_size=int(
                prompt_optimization.get("reflection_minibatch_size", 3)
            ),
            skip_perfect_score=bool(
                prompt_optimization.get("skip_perfect_score", True)
            ),
            cache_evaluation=bool(
                prompt_optimization.get("cache_evaluation", True)
            ),
            max_prompt_chars=int(
                prompt_optimization.get("max_prompt_chars", 16000)
            ),
        ),
        cost=CostConfig(
            currency=str(cost.get("currency", "USD")),
            pricing_as_of=str(cost.get("pricing_as_of", "")),
            llm_provider=str(cost.get("llm_provider", "")),
            llm_model=str(cost.get("llm_model", "")),
            llm_input_usd_per_million=float(cost.get("llm_input_usd_per_million", 0)),
            llm_cached_input_usd_per_million=float(
                cost.get("llm_cached_input_usd_per_million", 0)
            ),
            llm_output_usd_per_million=float(cost.get("llm_output_usd_per_million", 0)),
            embedding_provider=str(cost.get("embedding_provider", "")),
            embedding_model=str(cost.get("embedding_model", "")),
            embedding_input_usd_per_million=float(
                cost.get("embedding_input_usd_per_million", 0)
            ),
            llm_pricing_url=str(cost.get("llm_pricing_url", "")),
            embedding_pricing_url=str(cost.get("embedding_pricing_url", "")),
        ),
        raw=raw,
    )
    if result.sample.multi_studies <= 0 or result.sample.singleton_studies <= 0:
        raise ValueError("MVP sample counts must be positive")
    if result.agent.max_steps < 2 or result.agent.default_top_k <= 0:
        raise ValueError("Agent max_steps and default_top_k must be positive")
    if result.agent.max_top_k < result.agent.default_top_k:
        raise ValueError("Agent max_top_k must be at least default_top_k")
    if result.agent.evaluation_workers <= 0:
        raise ValueError("Agent evaluation_workers must be positive")
    if result.failure_analysis.audit_top_k < result.agent.max_top_k:
        raise ValueError("Failure-analysis audit_top_k must be at least agent max_top_k")
    optimization_counts = (
        result.prompt_optimization.train_studies,
        result.prompt_optimization.validation_studies,
    )
    if any(value <= 0 for value in optimization_counts):
        raise ValueError("Prompt-optimization split counts must be positive")
    if result.prompt_optimization.max_metric_calls <= 0:
        raise ValueError("Prompt-optimization max_metric_calls must be positive")
    if result.prompt_optimization.max_candidate_proposals <= 0:
        raise ValueError("Prompt-optimization max_candidate_proposals must be positive")
    if result.prompt_optimization.max_workers <= 0:
        raise ValueError("Prompt-optimization max_workers must be positive")
    if result.prompt_optimization.reflection_minibatch_size <= 0:
        raise ValueError("Prompt-optimization reflection_minibatch_size must be positive")
    if result.prompt_optimization.max_prompt_chars < 1000:
        raise ValueError("Prompt-optimization max_prompt_chars must be at least 1000")
    rates = (
        result.cost.llm_input_usd_per_million,
        result.cost.llm_cached_input_usd_per_million,
        result.cost.llm_output_usd_per_million,
        result.cost.embedding_input_usd_per_million,
    )
    if any(rate < 0 for rate in rates):
        raise ValueError("Cost rates cannot be negative")
    return result
