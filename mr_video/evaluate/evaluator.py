"""
Evaluation module. Compare predictions to ground truth, calculate metrics.
"""

from typing import Dict, List

def evaluate_answers(predictions: List[Dict]) -> Dict:
    """
    Calculate accuracy metrics from predictions.
    Each prediction should have 'correct' and 'q_type'.
    """
    total = len(predictions)
    if total == 0:
        return {}

    correct = sum(1 for p in predictions if p.get("correct"))
    overall_accuracy = correct / total

    # Group by question type
    by_type = {}
    for p in predictions:
        q_type = p.get("q_type", "UNKNOWN")
        if q_type not in by_type:
            by_type[q_type] = {"correct": 0, "total": 0}
        by_type[q_type]["total"] += 1
        if p.get("correct"):
            by_type[q_type]["correct"] += 1

    metrics = {
        "total": total,
        "correct": correct,
        "accuracy_overall": overall_accuracy
    }

    for q_type, stats in by_type.items():
        metrics[f"accuracy_{q_type}"] = stats["correct"] / stats["total"]
        metrics[f"total_{q_type}"] = stats["total"]

    return metrics
