# Reusing the evaluation code

Use the [mapping and scoring instructions](README.md) to compare a new system on the same reference groups. The mapping check runs offline. Recreating the original agent also requires independently obtained publication and registry metadata, the study profiles, a search index and model access. The CSV alone cannot recreate these inputs.

## Agent configuration

The [full evaluation configuration](../../configs/matcher.cochrane-full.toml) sets the query selection, retrieval corpus, tool limits and prompt hashes. The [agent and comparison prompts](../../prompts/study_matcher/cochrane) are the exact texts specified by those hashes. In a fresh checkout, place copies at the original configuration paths from the repository root.

```sh
dest=.cache/study_matcher/comparison_reader_pipelines/comparison-reader-gemma-v4/frozen
mkdir -p "$dest"
cp -n prompts/study_matcher/cochrane/main.txt prompts/study_matcher/cochrane/comparison.txt prompts/study_matcher/cochrane/pair.json "$dest/"
```

Preparation verifies both files against the hashes. Existing files are left in place. Configure the model endpoint and keys locally using `.env.example`. Embedding and model calls may transmit publication data and incur charges. Use an endpoint authorized for your data.

## Implementation guide

| Step | Entry point |
| --- | --- |
| Select queries and prepare the full corpus offline | [Preparation](../../scripts/prepare_cochrane_full_evaluation.py) |
| Index the retained corpus | [Index builder](../../scripts/index_cochrane_full.py) |
| Run the agent | [Evaluation runner](../../scripts/run_cochrane_full_evaluation.py) |
| Compare retrieval methods | [Semantic baseline](../../scripts/thesis_baseline.py) and [BM25 replay](../../scripts/replay_rq1_bm25.py) |
| Examine subgroups | [Subgroup analysis](../../scripts/report_cochrane_subgroups.py) |
| Evaluate components and model choice | [Ablations](../../scripts/thesis_ablation.py) and [paired model comparison](../../scripts/report_luna_complete_pairs.py) |

The runners expect the original pipeline layout. The analysis scripts read run outputs and some use historical directory names. Reporting requires NumPy. The optional PubMedBERT experiment also needs its model dependencies. Run the synthetic tests with Python 3.12 and the project test dependencies before adapting the scripts.

For the offline test suite, use a fresh checkout without a local environment file. Some development tests require matching model names and an OpenAI-compatible provider. These settings require no keys.

```sh
export MATCHER_LLM_PROVIDER=openai_compatible MATCHER_LLM_MODEL=google/gemma-4-26B-A4B-it GEPA_REFLECTION_MODEL=openai/google/gemma-4-26B-A4B-it GEMMA_BASE_URL=http://localhost:8000/v1
python -m pytest -q -m 'not full'
```
