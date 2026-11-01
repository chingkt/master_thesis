# Four-arm binary comparison pilot: frozen preparation and spending control

Prepared 21 October 2026. **Steps 1 and 2 are implemented.** No reasoning calibration, paid API check, Gemma evaluation, Qdrant request or embedding request was launched. The local ledger shows **$0.00 accounted against $20.00**.

## Experiment and dataset

Optimize only the standalone binary comparison prompt. No main agent or search executes in this component experiment. Task evaluations use the existing configured Gemma model; changing optimizer roles does not change the task model.

All arms reference exactly the same frozen **binary seed**, not optimized comparison C3. Seed SHA-256: `d7f344c9a627f6f57091e5949ec5df477241cfae9e6686871a4286aae12b3956`.

Source: `.cache/study_matcher/comparison_optimization/datasets/alessandro-pairwise-all-comparison-failures-1k-v3`.

Pilot: `.cache/study_matcher/comparison_optimization/datasets/alessandro-pairwise-paid-pilot-200-v1`.

| Split | Positive pairs | Negative pairs | Historical missed matches | Historical false support | Historical correct controls |
|---|---:|---:|---:|---:|---:|
| Training | 100 | 100 | 28 | 5 | 167 |
| Selection validation | 100 | 100 | 28 | 5 | 167 |

Training selects 200 from the original 800. Within each binary class, largest-remainder allocation preserves proportions of historical outcomes, followed by a stable hash ordering with seed `binary-four-arm-training-200-v1`. The 100 positives contain 28 failures/72 controls; the 100 negatives contain five failures/95 controls. All 600 unselected training IDs are recorded. Selection uses historical mining status, not new output scores or a new manual easy/hard selection.

The existing 200 validation packets are copied **byte-for-byte**. Their matching stratum counts happen to equal the selected training counts; their query/source studies are distinct. Evidence, labels and neutral aliases are unchanged. Source-study disjointness is validated; background candidate evidence may overlap. These are previously inspected development cases, not independent generalization data. None of the historical failure archives regains held-out status.

`selection.json` records strata and chosen/unchosen training IDs. Manifest receipts hash dataset files, original source files and seed text. Modifying an input or specification causes the validation command to fail.

## Independent optimizer roles

| Arm | Analyst | Reflector | Arm spending limit |
|---|---|---|---:|
| A | Gemma | Gemma | $0 paid |
| B | GPT-6.1 Sol | Gemma | $5 |
| C | Gemma | GPT-6.1 Sol | $5 |
| D | GPT-6.1 Sol | GPT-6.1 Sol | $10 |

Every role has its own provider, model, effort, output limit, timeout and key-environment reference. Default effort is provisionally **high** for both providers; reasoning calibration has not occurred. Every role uses a 16,384-token output ceiling and 300-second request timeout in the pilot. The ceiling includes reasoning and final text, so completion must be checked during calibration. SDK transport retries are disabled.

Paid roles use the official OpenAI endpoint explicitly, Responses API, standard processing and standard reasoning mode. They do not inherit a Gemma/proxy base URL. `OPENAI_API_KEY` is read only when creating a paid role; credentials are never written to the specification or ledger. There are no native hosted tool calls: the analyst's artifact-read protocol is local application logic. Explicit caching mode without breakpoints disables the implicit write breakpoint; reservation pricing nevertheless allows all input to be charged at the cache-write rate. Recorded cache reads are conservatively priced as ordinary input.

Paid role failures never silently switch to Gemma. Gemma roles use the existing endpoint/model and independent role-specific settings. The main agent, retrieval settings and task-model reasoning are unchanged.

The frozen specification is `.cache/study_matcher/four_arm_experiments/binary-comparison-v1/experiment.json`, with a SHA-256 receipt in `freeze.json`. A calibration-driven effort change should create a new frozen experiment version before comparing arms. Independent settings are provided without modifying the existing global model defaults.

## Equal optimization settings

The prepared specification has an engine ceiling of **10 iterations**, metric budget 4,000, minibatch 32 and replay 32 for every arm. The existing GEPA seed is 20261012. Reflection/analyst attempts can exceed engine iterations because of retries; perfect minibatches can skip proposals. Thus this is approximately ten proposals per arm, not a guarantee of ten successfully evaluated revisions. The shared dollar ledger limits paid attempts regardless of engine bookkeeping.

Validation remains available for GEPA selection but is excluded from analyst/reflection inputs. The same replay mechanism and unchanged utility are used: +1 correct, 0 false no, −1 false support/invalid output/execution failure. Compare output validity, accuracy, false support, missed matches, regression counts, usage and completion separately. No claim of an OpenAI benefit is made before the pilot runs.

## Spending admission and persistence

One SQLite ledger, `spending.sqlite3` in the frozen experiment directory, is shared by all paid roles and arms. Limits are **$20 total**, alert at **$10**, and the arm limits above. Calibration calls must use this same ledger and count toward the total; they do not receive another $20 allowance.

Before dispatch, the transport atomically reserves a conservative request estimate under both the arm and total limits. A UTF-8 payload-byte bound plus 4,096 tokens of wrapper allowance avoids relying on an unverified GPT-6 tokenizer mapping. Output is reserved to its configured maximum. The quote includes possible cache-write prices and long-context uplifts, and rejects requests exceeding the conservative context-admission bound. This can stop a request earlier than a tighter exact token count would; it does not silently truncate clinical evidence.

After a response, returned usage is recorded, reasoning is counted once within output, and unused reservation is released. SQLite immediate transactions and integer USD nanodollars serialize concurrent reservations. Actual usage exceeding a reservation is recorded and latches a stop. Both model and experiment receipts are retained for auditing; provider request IDs are recorded when available.

An exception/timeout or missing/unpriced usage **retains the reservation and halts further paid calls**. There is no automatic release or retry with a fresh allowance. A process crash leaves its pending reservation charged against the available budget. Restarting/checking uses the existing ledger; a missing ledger is refused rather than silently re-created. A corrupt ledger or changed budget settings fails closed. Unknown charges require manual reconciliation against provider records before continuation; no automatic reconciliation command is provided.

`BudgetStop` deliberately bypasses ordinary `Exception`-based analyst/model/GEPA retries. The optimizer writes `budget_stop.json` with incomplete status, ledger snapshot and recorded evaluation count; it does not write a success summary or turn the budget stop into a study failure. Existing traces and checkpoints remain available. There is no promise of automatic resume of a partially completed four-arm experiment.

These are **application-level admission limits**, not a provider-invoice guarantee. They cover this experiment's ledger, current recorded pricing assumptions and admitted requests—not other clients, taxes, regional premiums, provider accounting changes or hidden usage not returned. A dedicated project with a provider-enforced hard limit is still the recommended independent backup. No OpenAI account cap or alert was configured here.

Prices used: Sol standard input $2/M, output $10/M, cache writes $2.50/M. Above 272K actual input tokens, input/cache rates are doubled and output is 1.5x. Source: [official model pricing](https://developers.openai.com/api/docs/models/gpt-6.1-sol), checked 21 October 2026. Budget settlement deliberately does not claim cache-read savings.

## Code and entry points

- `src/study_matcher/four_arm_pilot.py`: deterministic selection, frozen specification validation, role creation and explicit future arm-launch boundary.
- `src/study_matcher/optimizer_roles.py`: independent role settings and guarded OpenAI Responses adapter.
- `src/study_matcher/optimizer_budget.py`: shared persistent reservation/settlement ledger and stop signal.
- `src/study_matcher/comparison_optimization.py`: separate analyst/reflection injection, role provenance and incomplete-budget-stop handling.
- `src/study_matcher/comparison_analyst_model.py`: configurable Gemma transport timeout; historical default remains unchanged.
- `scripts/prepare_gepa_four_arm.py`: local preparation/check only; no paid launch option.

Safe local verification:

```bash
cd /Users/kei/master_thesis && .venv/bin/python scripts/prepare_gepa_four_arm.py --check-only
```

The initial preparation command is `.venv/bin/python scripts/prepare_gepa_four_arm.py`; it refuses to overwrite an existing frozen pilot. Do not delete the experiment/ledger to retry or resume, as that would discard spending history.

`create_arm_roles` and `run_prepared_arm` provide the integration boundary for the later calibration/launch stages. Ordinary legacy CLI commands do not automatically gain this experiment's guard: paid pilot calls must use these guarded role objects and this shared ledger. Live calibration and a user-facing four-arm launch command are deliberately deferred to the next stages.

## Verification

Offline tests cover deterministic stratification, unchanged validation, input/spec tamper detection, separate providers, unchanged task settings, explicit endpoint/zero SDK retries, persisted reservations, concurrent admission, per-arm/global caps, timeout and missing-usage stops, output-truncation accounting, long-context/cache pricing, corrupt/missing ledger behavior and clean incomplete artifacts.

A real GEPA engine integration test with fake task/API clients confirms it cannot swallow/retry a paid budget stop. No external requests are needed for these tests. Local dataset checks show zero paid calls and zero accounted spend. **106 tests passed** in the final relevant regression run. The offline check command also passed with zero accounted spend. See [readiness evidence](gepa_four_arm_pilot_readiness_2026-10-21.json) for the recorded hashes and check results.
