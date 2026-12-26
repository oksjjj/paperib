"""기존 VALID anomaly score와 threshold로 전체 평가 지표를 다시 계산한다.

모델 학습, 추론, threshold 재산정 없이 prediction JSON과 결과 요약만 갱신한다.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.features import SAMPLE_MINUTES
from core.metrics import evaluate_valid
from core.predictions import metric_payload, paper_metric_payload
from evaluation.prediction_eval import (
    VUS_SUMMARY_FIELDS, add_prediction_arguments, load_evaluation_input,
    run_prediction_evaluation, write_summary, update_prediction,
)
from evaluation.threshold_metrics import evaluate_context_thresholds, threshold_summary_row


def _refresh_saved_thresholds(doc, plmn, y, vus_pr, evaluated_at):
    """이미 저장된 ClusterAE 비교 임계치도 같은 VALID GT로 재평가한다."""
    block = doc.get("threshold_evaluation") or {}
    if not block.get("methods"):
        return []
    ss = doc["score_series"]
    raw = ss.get("raw_reconstruction_mse") or []
    contexts = ss.get("context_ids") or []
    rows = []
    for method in block["methods"]:
        thresholds = {int(k): float(v) for k, v in method["thresholds_by_context"].items()}
        method.update(evaluate_context_thresholds(
            y, raw, contexts, thresholds, sample_minutes=SAMPLE_MINUTES,
        ))
        rows.append(threshold_summary_row(plmn, method, vus_pr))
    block.update(vus_pr=vus_pr, evaluated_at=evaluated_at)
    return rows


def evaluate_file(path: Path, *, vus_window: int | None = None):
    doc, plmn, y, scores, polarity = load_evaluation_input(path)
    # 평가할 score/threshold가 없으면 정상으로 간주하지 않고 오류로 처리한다.
    if not np.isfinite(scores).any():
        raise ValueError("유효한 anomaly score가 없습니다")
    threshold = doc.get("threshold")
    series_threshold = (doc.get("score_series") or {}).get("threshold")
    if threshold is None:
        threshold = series_threshold
    elif series_threshold is not None and float(threshold) != float(series_threshold):
        raise ValueError("저장된 기본 threshold와 score_series.threshold가 다릅니다")
    if threshold is None or not np.isfinite(float(threshold)):
        raise ValueError("저장된 threshold가 없거나 유효하지 않습니다")
    threshold = float(threshold)
    eval_threshold = -threshold if polarity == "lower_is_anomaly" else threshold

    # 학습 때 사용한 공통 함수로 warm-up 처리와 모든 지표의 계산 기준을 맞춘다.
    bundle = evaluate_valid(y, scores, eval_threshold, vus_window=vus_window)
    flat = metric_payload(bundle)
    paper = paper_metric_payload(
        bundle, eval_split="valid", threshold=threshold,
        threshold_method=doc.get("threshold_method") or (doc.get("paper_metrics") or {}).get("threshold_method"),
    )
    if polarity == "lower_is_anomaly":
        paper["score_polarity"] = polarity

    # score, 예측 이벤트, checkpoint 및 모델별 학습 정보는 변경하지 않는다.
    doc["metrics"] = {**(doc.get("metrics") or {}), **flat}
    doc["paper_metrics"] = {**(doc.get("paper_metrics") or {}), **paper}
    if polarity == "higher_is_anomaly":
        doc["paper_metrics"].pop("score_polarity", None)
    evaluated_at = datetime.now(timezone.utc).isoformat()
    doc["metrics_evaluated_at"] = evaluated_at
    doc["vus_evaluated_at"] = evaluated_at
    threshold_rows = _refresh_saved_thresholds(
        doc, plmn, y, flat["vus_pr"], evaluated_at,
    )
    update_prediction(path, doc)

    row = {
        "plmn": plmn,
        "model": str(doc.get("model") or doc.get("source") or path.stem),
        "file": path.name,
        "eval_split": "valid",
        "threshold": threshold,
        "n_scores": int(np.isfinite(scores).sum()),
        "n_gt_points": flat["tp"] + flat["fn"],
        **{key: value for key, value in flat.items()
           if key not in ("primary_metric", "evaluation_input_signature",
                          "score_distribution", "event_score_diagnostics")},
    }
    return row, threshold_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_prediction_arguments(parser)
    args = parser.parse_args()
    threshold_rows = []

    def evaluate(path):
        row, methods = evaluate_file(path, vus_window=args.vus_window if args.vus_window > 0 else None)
        threshold_rows.extend(methods)
        return row

    def format_row(row):
        event = "N/A" if row["event_f1"] is None else f"{row['event_f1']:.4f}"
        return (
            f"{row['plmn']:>5} {row['model']:<17} "
            f"VUS-PR={row['vus_pr']} PR-AUC={row['pr_auc']} "
            f"Event-F1={event} Point-F1={row['f1']:.4f} "
            f"FA/day={row['false_alarms_per_day']:.3f}"
        )

    print("저장된 VALID score와 threshold로 전체 지표를 재평가합니다.")
    rows = run_prediction_evaluation(args, evaluate, format_row)
    write_summary(rows, "metrics_summary")
    write_summary(rows, "vus_summary", fields=VUS_SUMMARY_FIELDS)
    write_summary(threshold_rows, "clusterae_threshold_summary")


if __name__ == "__main__":
    main()
