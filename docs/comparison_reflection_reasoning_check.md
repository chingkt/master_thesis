# Controlled reflection reasoning check

Prepared and completed 14 October 2026. The user explicitly approved the saved training payload and Gemma destination after the initial approval-review block. All six reflection calls and 144 task evaluations completed.

## Design

The script `scripts/check_comparison_reflection.py` compares omitted/default reasoning with explicit high reasoning using the same direct SDK transport and 16,384 output-token allowance. It reuses the exact saved writer requests for proposals 006, 011 and 029 from `alessandro-comparison-v3-analyst-high-20261013-201227`. The topics are citation scope, conflicting identity rules and protocol/project relationships. Analyst feedback is frozen; the analyst is not rerun.

For each request, select 16 original minibatch training cases before generation, aiming for eight historical failures and eight successes, filling from the remaining minibatch if either group is smaller. Generate one prompt per effort setting. Apply the existing prompt/schema/identifier quality checks. Evaluate eligible prompts and a fresh seed on the same cases, interleaving their task calls with deterministic shuffling. Generation order alternates between blocks. No invalid proposal is silently replaced with the seed; rejected generation remains a recorded failure.

Maximum: six reflection calls, 144 task evaluations (up to three model attempts per task under the existing retry allowance), four concurrent task workers. No embeddings, retrieval, new analyst calls, validation evaluations or reserved test cases. Production model settings, replay gates and seed remain unchanged.

## Artifacts and interpretation

Each invocation creates a unique `comparison-reflection-*` directory under `.cache/study_matcher/development_checks/`:

- `frozen_inputs.json`: exact requests, request hashes and fixed training packets.
- `provenance.json`: source/config/script hashes, model/settings, selection and limits.
- `proposal-NNN-default.json` / `proposal-NNN-high.json`: raw writer output, parsed proposal, quality checks, usage and reasoning-token metadata.
- `evaluation-NNN/metric_evaluations.jsonl`: task outputs, traces and scores with arm labels.
- `summary.json`: completion flag, per-arm metrics and paired fixes/regressions/utility differences.
- `report.md`: compact metric table when complete.

Compare utility, valid correctness, false support, output validity, fixes/regressions and actual token use. Verify that high reasoning produces nonzero reasoning usage. Completion tokens already include reasoning tokens. The experiment has one generation per arm/input; stochastic variation is not isolated. Cases appeared in the reflection inputs, so this is a training diagnostic, not evidence of generalization or a confirmatory statistical test. Rejected proposals and model errors must be considered alongside scores of eligible prompts.

## Verification

Dry-run preparation validated the dataset hashes and training-only feedback/case selection. Four targeted tests passed, covering selection safety, aligned pair comparison and direct reasoning parameter/usage handling. The attempted live launch was rejected before execution by automatic approval review pending explicit authorization for this payload and destination.

## Commands

Prepare without network calls:

```sh
.venv/bin/python scripts/check_comparison_reflection.py --dry-run
```

Run the controlled comparison:

```sh
.venv/bin/python scripts/check_comparison_reflection.py
```

## Completed results

Artifacts: [comparison-reflection-20261014T194637844873Z](../.cache/study_matcher/development_checks/comparison-reflection-20261014T194637844873Z/). See [summary](../.cache/study_matcher/development_checks/comparison-reflection-20261014T194637844873Z/summary.json) for paired case IDs and [metric table](../.cache/study_matcher/development_checks/comparison-reflection-20261014T194637844873Z/report.md).

All six generated prompts passed the existing quality checks. Each arm had 48 evaluations across three 16-case blocks, representing **47 distinct studies** because one case occurred in two blocks. Pooled numbers describe these evaluation events, not 48 independent studies or performance of one universal optimized prompt.

| Feedback topic | Seed valid correct | Default valid correct | High valid correct | Default utility | High utility |
|---|---:|---:|---:|---:|---:|
| Citation scope (006) | 11/16 | 10/16 | 13/16 | 0.4375 | 0.6250 |
| Conflicting identity rules (011) | 11/16 | 11/16 | 12/16 | 0.3750 | 0.5000 |
| Protocol/project scope (029) | 13/16 | 14/16 | 11/16 | 0.8750 | 0.3750 |
| Combined evaluation events | 35/48 | 35/48 | 36/48 | 0.5625 | 0.5000 |

Seed aggregate utility was 0.5000. High versus default: six fixes and five regressions across the blocks; mean utility difference -0.0625. Default valid-output count 44/48, high 43/48, seed 41/48. Each arm had one false-support event. Default outcomes: 35 correct, four execution failures, three reference rejections, five missed matches, one false support. High outcomes: 36 correct, one execution failure, four invalid outputs, six reference rejections, one false support. Accuracy and utility disagree because a missed match scores zero whereas invalid output or rejection of the reference scores minus one.

For block 029, all three high-versus-default lost successes were invalid outputs: two cross-candidate citation errors and one uncited dimension claim. Two other default abstentions became reference-candidate rejections. These five worsened outcomes account for the block's eight-point utility-sum loss. The invalid outputs demonstrate continuing reliability problems; a single evaluation cannot establish whether the wording caused each failure.

### Prompt-content review

- Block 006: both strengthen candidate-specific citation isolation. High scored better on this block.
- Block 011: both harden the seed's qualified wording about differences not being contradictions *by themselves*. High says sample-size differences are not contradictions, then warns against support when a hard sample-size discrepancy exists. The operational threshold remains ambiguous.
- Block 029: high repeats the questionable statement: “A research protocol, proposal, or project description that includes a specific trial is the same underlying study as that trial”. A broader project can contain multiple studies; mentioning a trial is not sufficient proof of identity. Default is more conditional, referring to a phase of the same larger project or trial, but still requires careful scope interpretation. High reasoning did not reliably correct an overgeneralized analyst recommendation.

### Actual reflection usage

| Mode | Input tokens | Completion tokens | Included reasoning tokens | Total reflection latency |
|---|---:|---:|---:|---:|
| Default | 258,132 | 2,178 | 0 | 63.7 seconds |
| High | 258,141 | 9,712 | 7,746 | 140.9 seconds |

Reasoning is included in completion tokens, not additional. High used about 2.2 times the reflection latency. Total token counts were 260,310 versus 267,853; the large identical inputs dominate. These figures exclude task evaluation usage. Saved user request text is identical within each pair. The server reports three extra input tokens per high-effort call, consistent with additional reasoning-mode formatting; the exact internal serialization was not inspected.

### Decision

Do not conclude high reflection is better or worse generally from three generations per mode. It improved two local blocks but lost aggregate utility, and still propagated questionable advice. No production setting or selected prompt was changed. A stronger follow-up would repeat generation and task evaluation on these frozen inputs, then evaluate shortlisted prompts on training cases not shown in their reflection request. Address output reliability and analyst evidence quality alongside model effort. No confirmatory statistical significance or independent generalization claim is made.
