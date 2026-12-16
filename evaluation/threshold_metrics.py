"""ClusterAE에 이미 결정된 context 임계치를 적용하고 결과를 정리한다."""

from __future__ import annotations

from typing import Any

import numpy as np

from core.data import require_equal_lengths
from core.metrics import binary_metrics
from core.predictions import binary_metric_payload


def evaluate_context_thresholds(
    y_true: np.ndarray,
    raw_mse: np.ndarray,
    context_ids: np.ndarray,
    thresholds: dict[int, float],
    *,
    sample_minutes: float,
) -> dict[str, Any]:
    """이미 정한 context별 threshold를 raw MSE에 적용해 운영 지표를 계산한다."""
    y = np.asarray(y_true, dtype=bool).reshape(-1)
    raw = np.asarray(raw_mse, dtype=np.float64).reshape(-1)
    ctx = np.asarray(context_ids, dtype=np.int16).reshape(-1)
    n = require_equal_lengths(y_true=y, raw_mse=raw, context_ids=ctx)

    pred = np.zeros(n, dtype=bool)
    finite = np.isfinite(raw)
    if not thresholds or not all(np.isfinite(v) for v in thresholds.values()):
        raise ValueError("context별 threshold가 없거나 유효하지 않습니다")
    if set(ctx[finite]) - set(thresholds):
        raise ValueError("일부 context에 threshold가 없습니다")
    for cid, thr in thresholds.items():
        mask = finite & (ctx == int(cid))
        pred[mask] = raw[mask] > float(thr)

    bundle = binary_metrics(y, pred, sample_minutes=sample_minutes)
    vals = np.asarray(list(thresholds.values()), dtype=np.float64)
    return {
        **binary_metric_payload(bundle),
        "n_pred_points": int(pred.sum()),
        "threshold_min": float(np.min(vals)),
        "threshold_median": float(np.median(vals)),
        "threshold_max": float(np.max(vals)),
    }


def threshold_summary_row(plmn: str, method: dict[str, Any], vus_pr) -> dict[str, Any]:
    """threshold 비교 JSON의 method를 CSV/JSON 요약 행으로 변환한다."""
    fields = (
        "event_f1", "event_precision", "event_recall",
        "n_gt_events", "n_pred_events", "n_hit_gt", "n_hit_pred",
        "precision", "recall", "f1", "tp", "fp", "fn", "tn",
        "false_alarms_per_day", "n_false_alarm_events", "observation_days",
        "n_detected_events", "n_missed_events", "mean_detection_delay_min",
        "median_detection_delay_min", "n_pred_points",
        "threshold_min", "threshold_median", "threshold_max",
    )
    return {
        "plmn": plmn,
        "method": method["key"],
        "label": method["label"],
        "kind": method["kind"],
        "vus_pr": vus_pr,
        **{key: method.get(key) for key in fields},
    }
