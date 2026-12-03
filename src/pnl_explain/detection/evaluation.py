"""Detection metrics on the out-of-sample period.

Only *material* incidents (desk-level PnL break above the materiality threshold) are
positives. Immaterial incidents - e.g. a bad quote on a vol node the book has no exposure
to - are excluded from the evaluation ("don't care" days): flagging them is neither a hit
nor a false alarm.

Incidents are rare (imbalanced classes), so accuracy is meaningless: a detector that never
alarms is ~85% "accurate". We report instead:

* average precision (area under the precision-recall curve, threshold-free);
* precision / recall / F1 at the calibrated threshold (day level, incident + reversal days);
* incident-day detection rate, overall and per break-size bucket;
* false-alarm rate on clean days and number of alarms on genuine market-stress days.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

BREAK_BUCKETS = (0.0, 5e5, 5e6, np.inf)
BREAK_LABELS = ("< 0.5m EUR", "0.5m - 5m EUR", "> 5m EUR")


def evaluation_labels(
    labels: pd.DataFrame, break_size: pd.Series, materiality: float, first_eval_day: int
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return (eval_labels, eval_mask).

    eval_labels columns: label (positive day), is_incident_day (material incident day),
    is_market_event, incident_type, break_size.
    """
    n = len(labels)
    inc_day = labels["is_incident_day"].to_numpy()
    material_day = inc_day & (break_size.to_numpy() > materiality)
    immaterial_day = inc_day & ~material_day
    material_rev = np.zeros(n, dtype=bool)
    immaterial_rev = np.zeros(n, dtype=bool)
    material_rev[1:] = material_day[:-1]
    immaterial_rev[1:] = immaterial_day[:-1]

    out = pd.DataFrame(
        {
            "label": material_day | material_rev,
            "is_incident_day": material_day,
            "is_market_event": labels["is_market_event"].to_numpy(),
            "incident_type": labels["incident_type"].to_numpy(),
            "break_size": np.where(material_day, break_size.to_numpy(), 0.0),
        },
        index=labels.index,
    )
    mask = np.zeros(n, dtype=bool)
    mask[first_eval_day:] = True
    mask &= ~(immaterial_day | immaterial_rev)
    return out, mask


def evaluate_detector(ratio: pd.Series, labels: pd.DataFrame, eval_mask: np.ndarray) -> dict[str, float]:
    r = ratio[eval_mask].to_numpy()
    lab = labels[eval_mask]
    y = lab["label"].to_numpy()
    alarm = r > 1.0
    tp = int(np.sum(alarm & y))
    fp = int(np.sum(alarm & ~y))
    fn = int(np.sum(~alarm & y))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    inc_day = lab["is_incident_day"].to_numpy()
    events = lab["is_market_event"].to_numpy()
    clean = ~y & ~events
    return {
        "average_precision": float(average_precision_score(y, r)) if y.any() else float("nan"),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "incident_day_detection": float(alarm[inc_day].mean()) if inc_day.any() else float("nan"),
        "false_alarm_rate_clean_days": float(alarm[clean].mean()) if clean.any() else float("nan"),
        "alarms_on_market_events": int(alarm[events].sum()),
        "n_market_events": int(events.sum()),
        "n_material_incidents": int(inc_day.sum()),
        "n_alarms": int(alarm.sum()),
    }


def detection_by_type(ratios: dict[str, pd.Series], labels: pd.DataFrame, eval_mask: np.ndarray) -> pd.DataFrame:
    """Incident-day detection rate per incident type."""
    lab = labels[eval_mask]
    sel = lab["is_incident_day"]
    rows = {}
    for name, ratio in ratios.items():
        alarm = ratio[eval_mask] > 1.0
        rows[name] = alarm[sel].groupby(lab.loc[sel, "incident_type"]).mean()
    table = pd.DataFrame(rows)
    table["n_incidents"] = lab.loc[sel, "incident_type"].value_counts()
    return table


def detection_by_size(ratios: dict[str, pd.Series], labels: pd.DataFrame, eval_mask: np.ndarray) -> pd.DataFrame:
    """Incident-day detection rate per break-size bucket."""
    lab = labels[eval_mask]
    sel = lab["is_incident_day"]
    bucket = pd.cut(lab.loc[sel, "break_size"], BREAK_BUCKETS, labels=BREAK_LABELS)
    rows = {}
    for name, ratio in ratios.items():
        alarm = ratio[eval_mask] > 1.0
        rows[name] = alarm[sel].groupby(bucket, observed=False).mean()
    table = pd.DataFrame(rows)
    table["n_incidents"] = bucket.value_counts()
    return table
