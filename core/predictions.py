"""모델 prediction export와 평가에서 공유하는 변환 유틸리티."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.cache import PRED_DIR
from core.data import require_equal_lengths


def read_json(path: Path) -> dict[str, Any]:
    """UTF-8 JSON 파일을 dict로 읽는다."""
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """연속된 True 구간을 inclusive (start, end) 인덱스 목록으로 변환한다."""
    m = np.asarray(mask, dtype=bool).reshape(-1)
    out: list[tuple[int, int]] = []
    i = 0
    while i < len(m):
        if not m[i]:
            i += 1
            continue
        j = i + 1
        while j < len(m) and m[j]:
            j += 1
        out.append((i, j - 1))
        i = j
    return out


def mask_to_labels(
    times: pd.Series,
    mask: np.ndarray,
    scores: np.ndarray,
    prefix: str,
) -> list[dict[str, Any]]:
    """point mask를 prediction JSON의 range label 목록으로 변환한다."""
    t = pd.to_datetime(pd.Series(times), utc=True)
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    require_equal_lengths(times=t, mask=mask, scores=scores)
    items: list[dict[str, Any]] = []
    for i, (a, b) in enumerate(segments(mask), start=1):
        ss = np.asarray(scores[a : b + 1], dtype=np.float64)
        finite = ss[np.isfinite(ss)]
        items.append(
            {
                "id": f"{prefix}_{i:06d}",
                "kind": "range",
                "start": t.iloc[a].isoformat(),
                "end": t.iloc[b].isoformat(),
                "score": float(np.max(finite)) if finite.size else None,
                "source": prefix,
            }
        )
    return items


def binary_metric_payload(bundle: dict[str, Any]) -> dict[str, Any]:
    """Point/Event/운영 지표를 공통 flat 형식으로 변환한다."""
    event = bundle["event"]
    point = bundle["point"]
    op = bundle["operational"]
    return {
        "event_f1": event.get("f1"),
        "event_precision": event.get("precision"),
        "event_recall": event.get("recall"),
        "n_gt_events": event.get("n_gt_events"),
        "n_pred_events": event.get("n_pred_events"),
        "n_hit_gt": event.get("n_hit_gt"),
        "n_hit_pred": event.get("n_hit_pred"),
        "precision": point.get("precision"),
        "recall": point.get("recall"),
        "f1": point.get("f1"),
        "tp": point.get("tp"),
        "fp": point.get("fp"),
        "fn": point.get("fn"),
        "tn": point.get("tn"),
        "false_alarms_per_day": op.get("false_alarms_per_day"),
        "n_false_alarm_events": op.get("n_false_alarm_events"),
        "observation_days": op.get("observation_days"),
        "mean_detection_delay_min": op.get("mean_detection_delay_min"),
        "median_detection_delay_min": op.get("median_detection_delay_min"),
        "n_detected_events": op.get("n_detected"),
        "n_missed_events": op.get("n_missed"),
    }


def metric_payload(bundle: dict[str, Any]) -> dict[str, Any]:
    """core.metrics.evaluate_valid() 결과를 prediction JSON용 flat payload로 변환한다."""
    vus = bundle["vus"]
    return {
        "primary_metric": "vus_pr",
        "evaluation_input_signature": bundle.get("evaluation_input_signature"),
        "vus_pr": bundle["primary"]["vus_pr"],
        "vus_roc": vus.get("vus_roc"),
        "auc_pr": vus.get("auc_pr"),
        "pr_auc": bundle["pr_auc"],
        "r_auc_pr": vus.get("r_auc_pr"),
        "vus_window": bundle.get("vus_window"),
        **binary_metric_payload(bundle),
        "n_eval": bundle.get("n_eval"),
        "n_pred_points": bundle.get("n_pred_points"),
        "score_distribution": bundle.get("score_distribution"),
        "event_score_diagnostics": bundle.get("event_score_diagnostics"),
    }


def paper_metric_payload(
    bundle: dict[str, Any],
    *,
    eval_split: str = "valid",
    threshold: float | None = None,
    threshold_method: str | None = None,
) -> dict[str, Any]:
    """공통 평가 결과를 prediction JSON의 paper_metrics 구조로 변환한다."""
    point = bundle.get("point") or {}
    event = bundle.get("event") or {}
    op = bundle.get("operational") or {}
    vus = bundle.get("vus") or {}
    thr = threshold if threshold is not None else bundle.get("threshold")
    return {
        "primary_metric": "vus_pr",
        "vus_pr": (bundle.get("primary") or {}).get("vus_pr", vus.get("vus_pr")),
        "vus_roc": vus.get("vus_roc"),
        "pr_auc": bundle.get("pr_auc"),
        "auc_pr": vus.get("auc_pr"),
        "vus_window": bundle.get("vus_window", vus.get("vus_window")),
        "r_auc_pr": vus.get("r_auc_pr"),
        "event": {
            "f1": event.get("f1"),
            "precision": event.get("precision"),
            "recall": event.get("recall"),
            "n_gt_events": event.get("n_gt_events"),
            "n_pred_events": event.get("n_pred_events"),
            "n_hit_gt": event.get("n_hit_gt"),
            "n_hit_pred": event.get("n_hit_pred"),
        },
        "point": {
            "precision": point.get("precision"),
            "recall": point.get("recall"),
            "f1": point.get("f1"),
            "TP": point.get("tp", point.get("TP")),
            "FP": point.get("fp", point.get("FP")),
            "FN": point.get("fn", point.get("FN")),
            "TN": point.get("tn", point.get("TN")),
        },
        "operational": {
            "false_alarms_per_day": op.get("false_alarms_per_day"),
            "mean_detection_delay_min": op.get("mean_detection_delay_min"),
            "median_detection_delay_min": op.get("median_detection_delay_min"),
            "n_false_alarm_events": op.get("n_false_alarm_events"),
            "observation_days": op.get("observation_days"),
            "n_gt_events": op.get("n_gt_events"),
            "n_detected": op.get("n_detected"),
            "n_missed": op.get("n_missed"),
        },
        "score_distribution": bundle.get("score_distribution"),
        "event_score_diagnostics": bundle.get("event_score_diagnostics"),
        "threshold": thr,
        "threshold_method": threshold_method,
        "score_polarity": "higher_is_anomaly",
        "eval_split": eval_split,
        "note": "주요 보고에서 PA-F1 / Accuracy는 제외",
    }


def finite_values(values) -> list[float | None]:
    """JSON에서는 NaN/inf 대신 null을 사용한다."""
    return [float(v) if np.isfinite(v) else None for v in values]


def prediction_payload(
    *, plmn: str, source: str, model: str, run_name: str, eval_split: str,
    times, scores, threshold: float, threshold_method: str,
    feature_columns: list[str], split: dict[str, str], bundle: dict[str, Any],
) -> dict[str, Any]:
    """자체 AE 모델의 공통 prediction JSON. 모델별 학습 정보는 호출자가 추가한다."""
    scores = np.asarray(scores, dtype=np.float64)
    pred = np.isfinite(scores) & (scores > threshold)
    labels = mask_to_labels(times, pred, scores, source)
    return {
        "plmn": plmn, "source": source, "model": model,
        "run_name": run_name, "eval_split": eval_split,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "score_polarity": "higher_is_anomaly",
        "threshold": float(threshold), "threshold_method": threshold_method,
        "feature_columns": list(feature_columns), "feature_mode": "core",
        "n_scores": int(np.isfinite(scores).sum()),
        "n_pred_points": int(pred.sum()), "n_pred_segments": len(labels),
        "split": split, "labels": labels, "metrics": metric_payload(bundle),
        "score_series": {
            "times": [pd.Timestamp(t).isoformat() for t in times],
            "scores": finite_values(scores),
            "threshold": float(threshold),
        },
    }


def save_prediction(payload: dict[str, Any], pred_dir: Path = PRED_DIR) -> str:
    """공통 파일명과 UTF-8 JSON 형식으로 저장한다."""
    path = pred_dir / f"{payload['plmn']}_{payload['source']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)
