from __future__ import annotations

from typing import Any, Iterable


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def evaluate_predictions(
    queries: Iterable[dict[str, Any]], predictions: Iterable[dict[str, Any]]
) -> dict[str, Any]:
    query_by_id = {str(row["query_id"]): row for row in queries}
    prediction_by_id = {str(row["query_id"]): row for row in predictions}
    tp = fp = fn = tn = 0
    existing_total = new_total = existing_correct = new_correct = failures = 0
    for query_id, gold in query_by_id.items():
        prediction = prediction_by_id.get(query_id)
        expected_existing = gold["expected_decision"] == "match_existing"
        if expected_existing:
            existing_total += 1
        else:
            new_total += 1
        if not prediction or prediction.get("status") != "completed":
            failures += 1
            if expected_existing:
                fn += 1
            else:
                fp += 1
            continue
        decision = prediction.get("decision") or {}
        predicted_existing = decision.get("decision") == "match_existing"
        correct_study = (
            predicted_existing
            and decision.get("matched_study_id") == gold.get("expected_study_id")
        )
        if expected_existing and correct_study:
            tp += 1
            existing_correct += 1
        elif expected_existing and predicted_existing:
            fp += 1
            fn += 1
        elif expected_existing:
            fn += 1
        elif predicted_existing:
            fp += 1
        else:
            tn += 1
            new_correct += 1
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    f1 = _ratio(2 * precision * recall, precision + recall)
    new_precision = _ratio(tn, tn + fn)
    new_recall = _ratio(tn, tn + fp)
    new_f1 = _ratio(2 * new_precision * new_recall, new_precision + new_recall)
    return {
        "query_count": len(query_by_id),
        "completed_prediction_count": len(query_by_id) - failures,
        "failed_prediction_count": failures,
        "existing_study_query_count": existing_total,
        "new_study_query_count": new_total,
        "existing_study_accuracy": _ratio(existing_correct, existing_total),
        "new_study_accuracy": _ratio(new_correct, new_total),
        "exact_outcome_accuracy": _ratio(existing_correct + new_correct, len(query_by_id)),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "new_study_precision": new_precision,
        "new_study_recall": new_recall,
        "new_study_f1": new_f1,
    }
