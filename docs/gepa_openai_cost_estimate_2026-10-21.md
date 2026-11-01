# Estimated OpenAI cost for GEPA analyst and reflection

Calculated 21 October 2026 using recorded usage from four completed GEPA runs. This is a hypothetical repricing of saved Gemma token counts, not an invoice or a measured OpenAI run. No model settings were changed and no paid calls were made.

## Models and rates

OpenAI currently identifies GPT-6 Astra as its most capable flagship, GPT-6.1 Sol as a balance of capability and cost, and GPT-6 Luna as its efficient high-volume option. Luna is included as a budget comparator, not as evidence that it is equally good at failure analysis. [Official model catalog](https://developers.openai.com/api/docs/models).

| API model ID | Standard input / 1M | Standard output / 1M |
|---|---:|---:|
| `gpt-6-luna` | $0.10 | $0.50 |
| `gpt-6.1-sol` | $2.00 | $10.00 |
| `gpt-6-astra` | $10.00 | $50.00 |

Rates verified against [official pricing](https://developers.openai.com/api/docs/pricing). Estimates assume standard processing, standard reasoning mode, short-context rates, no cache reads/writes or discounts, no regional uplift, and no taxes. High reasoning changes consumption rather than applying a separate high-reasoning per-token price. Reasoning tokens are billed as output; the saved output totals already include them. [Reasoning documentation](https://developers.openai.com/api/docs/guides/reasoning).

Formula: `USD = input_tokens / 1e6 * input_rate + output_tokens / 1e6 * output_rate`.

## Recorded runs repriced

Only analyst plus reflection are counted. The thousands of matcher task evaluations remain on Gemma and are excluded.

| Completed run | Input | Output incl. reasoning | Luna | Sol | Astra |
|---|---:|---:|---:|---:|---:|
| Old list-based comparison v4 | 8.436M | 0.649M | $1.17 | $23.36 | $116.79 |
| Pairwise comparison v2 | 5.919M | 0.621M | $0.90 | $18.05 | $90.27 |
| Pairwise all-failures v3 (C3) | 5.316M | 0.576M | $0.82 | $16.40 | $81.98 |
| Manager with old frozen C1 | 12.712M | 0.949M | $1.75 | $34.91 | $174.55 |

These are four recent complete role-metering records, not every historical run. Older character-based estimates and runs lacking reflection usage were not mixed into this table. Missing usage is not zero usage.

## Latest pairwise v3 role breakdown

| Role | Calls | Input | Output | Sol | Astra |
|---|---:|---:|---:|---:|---:|
| Analyst | 85 | 2,599,063 | 397,073 | $9.17 | $45.84 |
| Reflection | 48 | 2,717,200 | 179,227 | $7.23 | $36.13 |
| Total | 133 | 5,316,263 | 576,300 | **$16.40** | **$81.98** |

For this run, Sol analyst + Astra reflector would be about **$45.30**; Astra analyst + Sol reflector about **$53.07**. A mixed assignment is a possible experiment, not a configuration applied here. Better diagnoses may matter as much as stronger prompt writing; no evidence yet establishes which role benefits more from Astra.

## Closest historical proxy for the new manager experiment

The completed manager GEPA run with the old frozen C1 verifier used 12,711,527 optimizer-role input tokens and 948,725 output tokens. That reprices to **$34.91 using Sol for both roles** or **$174.55 using Astra for both**. Its analyst portion is $19.65/$98.23; reflection $15.26/$76.32. Sol analyst + Astra reflector would be $95.97; Astra analyst + Sol reflector $113.49.

This is a closer planning reference than supplied-pair GEPA because the analyst examines full-matcher traces. It is still a historical proxy, not a prediction of the new pairwise manager run. New trace lengths, case selection, analysis reads, accepted proposals, failures and loop termination can change consumption. A 1,000-study dataset does not imply only 1,000 evaluations or a fixed bill.

## Sensitivity and practical budget

If input and call counts stayed fixed but the OpenAI model produced **twice the recorded output tokens**, the latest pairwise run would cost **$22.16 Sol / $110.79 Astra**. The historical manager workload would cost **$44.40 Sol / $221.99 Astra**. This isolates output/reasoning sensitivity; it is not an upper bound. Input, call count, retries and number of proposals can also change.

As a planning reserve, twice the historical manager estimate is approximately **$70 for Sol** or **$350 for Astra**, before taxes. These are discretionary budget allowances, not confidence intervals or enforced application caps. Ten comparable manager runs at the nominal usage would be about $349 Sol or $1,746 Astra.

For a first paid-model experiment, use **Sol with high reasoning for both analyst and reflection**, leaving manager/verifier task calls on Gemma. Run a small saved-training-case pilot first to measure actual tokenization, output length, report completion and error rates. Consider Astra if the pilot or a controlled run shows valuable gains in diagnosis or proposals; model reputation alone does not establish improved matcher outcomes.

Existing output limits are 16,384 tokens. Different reasoning models may need a different allocation; checking truncation and completion in the pilot is necessary before treating the old token counts as a useful forecast. No configuration changes were made for this estimate.

## Caching, context and excluded charges

Caching can reduce repeated-input charges, but cache hit/write behavior is not established by Gemma usage, so no cache savings are assumed. Do not present the estimate as a ceiling. Explicit cache writes, if enabled, have their own rates.

Astra documents a price uplift for requests exceeding 272K input tokens: 2x input/cache and 1.5x output for the full request. The recent comparison-run recorded input maxima were under 90K; saved manager reflection input maxima were under 133K. Those observations do not guarantee identical OpenAI-tokenized prompt lengths or every future analyst request. [Astra pricing details](https://developers.openai.com/api/docs/models/gpt-6-astra).

Flex/Batch rates are lower, but the current GEPA loop is interactive and adaptive; no automatic Batch/Flex savings are included. The bounded artifact reader is local application logic, not OpenAI hosted web/file-search usage, so no hosted-tool fees are included.

Do not apply the optimizer-only budget to paid matcher evaluations. For example, the old manager GEPA run separately recorded **429,893,507 task input tokens and 7,244,708 task output tokens**. Moving those to paid models would dwarf the optimizer-only cost. The user's proposed change concerns analyst/reflection only.

## Reproducibility

[Machine-readable calculation](gepa_openai_cost_estimate_2026-10-21.json) preserves rates, run IDs, role counts and costs. Comparison runs use `analysis/*.json` → `result.per_call_model_usage` and `proposals/*.json` → `reflection_model_usage`; the historical manager uses its `cost_estimate.json` role aggregates, with reflection totals checked against per-call proposal records. Raw artifacts remain under `.cache/study_matcher/{comparison_optimization,prompt_optimization}/runs/`.
