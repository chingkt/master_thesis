from pathlib import Path
import runpy

import numpy as np
import pytest


reporter = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/report_cochrane_ablation.py")
)


def test_weighted_effect_preserves_pairing_and_sign():
    correct = {"outcome": "correct"}
    failure = {"outcome": "execution_failure"}
    groups = [
        (("match_existing", True), [(failure, correct)] * 500),
        (("create_new", False), [(correct, failure)] * 500),
    ]
    effect = reporter["effects"](groups, np.random.default_rng(42))
    population = 22662 + 926
    expected = 100 * (22662 - 926) / population
    assert effect["population"] == population
    assert effect["reference_accuracy"] == pytest.approx(22662 / population)
    assert effect["arm_accuracy"] == pytest.approx(926 / population)
    assert effect["reference_minus_arm_percentage_points"] == pytest.approx(expected)
    assert effect["interval_95_percentage_points"] == pytest.approx([expected, expected])
    assert effect["fixes"] == effect["regressions"] == 500


def test_identical_assignments_have_zero_width_paired_interval():
    correct = {"outcome": "correct"}
    failure = {"outcome": "execution_failure"}
    groups = [(("match_existing", True), [(correct, correct), (failure, failure)] * 250)]
    effect = reporter["effects"](groups, np.random.default_rng(42))
    assert effect["reference_accuracy"] == effect["arm_accuracy"] == pytest.approx(0.5)
    assert effect["interval_95_percentage_points"] == [0, 0]
    assert effect["fixes"] == effect["regressions"] == 0


def test_linkage_metrics_weight_confusion_counts_and_penalize_incomplete_cases():
    correct = {"outcome": "correct"}
    wrong = {"outcome": "wrong_study_assignment"}
    failure = {"outcome": "execution_failure"}
    groups = [
        (("match_existing", True), [(correct, wrong), (wrong, failure)]),
        (("create_new", True), [(failure, correct), (correct, correct)]),
    ]
    metrics = reporter["linkage_metrics"](groups, 0)
    assert metrics["weighted_linkage_confusion"] == {
        "true_positive": 463, "false_positive": 1448,
        "false_negative": 463, "true_negative": 985,
    }
    assert metrics["linkage_precision"] == pytest.approx(463 / 1911)
    assert metrics["linkage_recall"] == 0.5
    assert metrics["linkage_f1"] == pytest.approx(926 / 2837)
    reduced = reporter["linkage_metrics"](groups, 1)
    assert reduced["weighted_linkage_confusion"]["false_negative"] == 926
    assert reduced["linkage_f1"] == 0


def test_disclosure_effect_pairs_binary_trace_outcomes():
    shown = {"target_disclosed": True}
    hidden = {"target_disclosed": False}
    groups = [(("match_existing", False), [(shown, hidden)] * 500)]
    effect = reporter["effects"](
        groups, np.random.default_rng(42), field="target_disclosed", success=True,
    )
    assert effect["reference_minus_arm_percentage_points"] == pytest.approx(100)
    assert effect["interval_95_percentage_points"] == pytest.approx([100, 100])
    assert effect["fixes"] == 0
    assert effect["regressions"] == 500
