# Gemma analyst reasoning-effort probe — 13 October 2026

[Raw results](../.cache/study_matcher/development_checks/analyst-reasoning-20261013T175158854523Z/results.json), [generated table](../.cache/study_matcher/development_checks/analyst-reasoning-20261013T175158854523Z/report.md). Five requests, one per setting, identical synthetic task, direct HTTP, maximum output 4,096 tokens. No publication dataset sent and no analyst configuration changed.

| reasoning_effort | Seconds | Reported reasoning tokens | All completion tokens | Chosen candidate | Arithmetic |
|---|---:|---:|---:|---|---|
| Omitted/default | 0.517 | 0 | 77 | B (correct) | 11441 (incorrect) |
| none | 0.739 | 0 | 98 | B (correct) | 11131 (incorrect) |
| low | 11.479 | 1853 | 1933 | B (correct) | 9509 (correct) |
| medium | 5.553 | 869 | 950 | B (correct) | 9509 (correct) |
| high | 11.941 | 1929 | 2008 | B (correct) | 9509 (correct) |

All settings received HTTP 200. Default and none returned no reasoning content and reported zero reasoning tokens. Low/medium/high returned a populated reasoning field and nonzero reasoning-token usage. This is evidence that the deployed server responds to the parameter with a thinking/nonthinking distinction, beyond simply accepting it. It does not establish a monotonic or distinct computation budget for low, medium and high; the low request used more reasoning tokens than medium. One trial per level cannot measure stable quality or latency differences.

All five selected the correct study. The probe's aggregate `synthetic_answer_correct` is false for default/none because their arithmetic was wrong; it is not a clinical identity failure. The response explanations were not independently scored for nuanced evidence interpretation.

The analyst currently omits reasoning_effort. On this endpoint, the observed default was nonthinking in this probe. This strongly suggests thinking is not enabled for current default analyst requests, but does not retrospectively prove every historical request's mode or unchanged server configuration.

Recommended next experiment: expose analyst-specific reasoning configuration, leave task and writer settings fixed, and repeat frozen training-only analyst cases with none versus medium (optionally high). Record reported reasoning tokens, latency, total completion usage and manually checked diagnoses. Medium was a reasonable initial test setting here but is not proven superior by a single synthetic request. Reasoning tokens are included in the reported completion-token total; do not add them again. Allocate enough completion allowance to leave room for the final structured response.
