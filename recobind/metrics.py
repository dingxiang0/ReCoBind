from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score


def compute_metrics(labels: list[float], probabilities: list[float], true_pkd: list[float],
                    pred_pkd: list[float], affinity_valid: list[bool]) -> dict[str, float]:
    result: dict[str, float] = {}
    if len(set(labels)) > 1:
        result["auroc"] = float(roc_auc_score(labels, probabilities))
        result["auprc"] = float(average_precision_score(labels, probabilities))
    valid = np.asarray(affinity_valid, dtype=bool)
    if valid.any():
        y, p = np.asarray(true_pkd)[valid], np.asarray(pred_pkd)[valid]
        result["pkd_mae"] = float(mean_absolute_error(y, p))
        result["pkd_pearson"] = float(np.corrcoef(y, p)[0, 1]) if len(y) > 1 else float("nan")
    return result

