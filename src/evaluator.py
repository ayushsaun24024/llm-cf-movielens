import numpy as np
import pandas as pd
from typing import List, Dict, Tuple


def compute_mae(actuals: List[float], predictions: List[float]) -> float:
    if not actuals:
        return float("nan")
    return float(np.mean(np.abs(np.array(actuals) - np.array(predictions))))


def compute_rmse(actuals: List[float], predictions: List[float]) -> float:
    if not actuals:
        return float("nan")
    return float(np.sqrt(np.mean((np.array(actuals) - np.array(predictions)) ** 2)))


def compute_coverage(total_pairs: int, predicted_pairs: int) -> float:
    if total_pairs == 0:
        return 0.0
    return round(predicted_pairs / total_pairs, 4)


def split_by_user_type(
    results: List[Dict],
) -> Tuple[List[Dict], List[Dict]]:
    new_users = [r for r in results if r.get("user_type") == "new_user"]
    veterans = [r for r in results if r.get("user_type") == "veteran_user"]
    return new_users, veterans


def build_evaluation_report(results: List[Dict]) -> Dict:
    all_actuals = [r["actual"] for r in results if "actual" in r]
    all_preds = [r["predicted"] for r in results if "actual" in r]

    new_users, veterans = split_by_user_type(results)
    new_actuals = [r["actual"] for r in new_users if "actual" in r]
    new_preds = [r["predicted"] for r in new_users if "actual" in r]
    vet_actuals = [r["actual"] for r in veterans if "actual" in r]
    vet_preds = [r["predicted"] for r in veterans if "actual" in r]

    return {
        "overall": {
            "mae": compute_mae(all_actuals, all_preds),
            "rmse": compute_rmse(all_actuals, all_preds),
            "count": len(all_actuals),
        },
        "new_users": {
            "mae": compute_mae(new_actuals, new_preds),
            "rmse": compute_rmse(new_actuals, new_preds),
            "count": len(new_actuals),
        },
        "veteran_users": {
            "mae": compute_mae(vet_actuals, vet_preds),
            "rmse": compute_rmse(vet_actuals, vet_preds),
            "count": len(vet_actuals),
        },
    }
