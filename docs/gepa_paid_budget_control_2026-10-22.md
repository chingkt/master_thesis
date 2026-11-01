# Paid GEPA budget control — 22 October 2026

The binary comparison four-arm pilot now has a **shared $10 USD application budget**, replacing the previous $20 plan. This is not a provider/account-wide billing cap. No paid calls were made while implementing or checking the control.

| Arm | Analyst | Reflector | Maximum accounted USD |
|---|---|---|---:|
| A | Gemma | Gemma | 0 |
| B | GPT-6.1 Sol | Gemma | 2.50 |
| C | Gemma | GPT-6.1 Sol | 2.50 |
| D | GPT-6.1 Sol | GPT-6.1 Sol | 5.00 |

The warning threshold is $8 including pending reservations. Per-arm limits can stop an arm before the shared limit is reached. Calibration uses the same allowance. Reasoning effort remains high.

## Enforcement

Every paid request through `BudgetedOpenAILM` reserves a conservative maximum cost in SQLite **before network dispatch**. The estimate uses serialized UTF-8 input bytes plus a wrapper allowance, maximum output tokens, and conservative pricing including possible cache writes/long-context uplift. This is a deliberately loose bound, not an exact provider token count. The runner may stop with money still available when the next maximum reservation cannot fit.

Successful responses settle against reported token usage. Reasoning tokens are already included in output usage and are not charged a second time. Cached input is conservatively accounted at the normal input rate. The approved model is GPT-6.1 Sol, pinned to the official endpoint with standard/default processing, bounded output, and SDK retries disabled. Unknown models are rejected.

Atomic transactions coordinate concurrent analyst/reflection requests. Reservations and settled charges survive restarts. Timeouts, missing usage, and uncertain charges retain the reservation and halt further paid requests. Interrupted pending reservations remain counted. Never delete the database or release uncertain reservations merely to continue.

The ledger and frozen experiment must agree. Missing/corrupt ledgers fail closed. Lowering an existing budget preserves all request rows and halt flags; pending requests prevent migration, and stale processes cannot reserve after migration. A failure between migration writes leaves a mismatch that blocks new calls. BudgetLedger now rejects configurations above $10.

## Current artifacts and checks

- Frozen experiment: `.cache/study_matcher/four_arm_experiments/binary-comparison-v1/experiment.json`
- Shared ledger: `.cache/study_matcher/four_arm_experiments/binary-comparison-v1/spending.sqlite3`
- Status snapshot: same folder, `budget_status.json` (a snapshot, not live monitoring).
- Original pre-migration specification: same folder, `budget_before_10usd.json`.
- Accounting implementation: `src/study_matcher/optimizer_budget.py`.
- Paid transport: `src/study_matcher/optimizer_roles.py`.
- Experiment integration: `src/study_matcher/four_arm_pilot.py`.
- Tests: `tests/test_optimizer_budget.py`, `tests/test_four_arm_pilot.py`.

Local check, with no API requests:

```bash
cd /Users/kei/master_thesis && .venv/bin/python scripts/prepare_gepa_four_arm.py --check-only
```

This check also validates frozen task inputs; if later config changes invalidate them, it refuses rather than silently changing the experiment.

## Limits of this safeguard

The $10 ceiling applies to this pilot's guarded calls and recorded pricing assumptions. Other scripts, other clients using the same key, additional independently created ledgers, provider price changes, taxes and currency conversion are outside its control. A request is already billable once dispatched; polling spend afterward cannot reliably enforce a cap, hence pre-request reservations. This is not an absolute guarantee about the chair's invoice.

Pricing verified against https://developers.openai.com/api/docs/models/gpt-6.1-sol and https://developers.openai.com/api/docs/pricing on 22 October 2026. Reasoning/output accounting: https://developers.openai.com/api/docs/guides/reasoning.

The earlier `gepa_four_arm_budget_plan_2026-10-21.json` records the historical $20 proposal. This document and the migrated frozen experiment supersede that spending allowance. Existing full-text Gemma runs are separate and were not stopped or modified.
