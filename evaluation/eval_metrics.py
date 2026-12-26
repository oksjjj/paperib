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
    """이전에 비교한 ClusterAE 임계값 산정 방법별 평가 지표를 다시 계산한다.

    eval_thresholds.py에서 생성한 threshold_evaluation을 사용한다.
    저장된 임계값과 VALID raw MSE를 그대로 사용하며, 현재 전문가 GT(y)로
    Precision, Recall, F1, FA/day 등을 갱신한다. 임계값 재산정이나 학습은 하지 않는다.
    반환값은 clusterae_threshold_summary에 저장할 방법별 요약 행 목록이다.
    """
    # 임계값 비교를 수행한 적이 없는 prediction은 비교 결과가 없으므로 건너뛴다.
    block = doc.get("threshold_evaluation") or {}
    if not block.get("methods"):
        return []

    # 각 시점의 원래 재구성 오차(raw MSE)와 소속 context 번호를 가져온다.
    # 예: raw = [0.3, 0.7, 0.7, 0.9], contexts = [0, 0, 1, 1].
    ss = doc["score_series"]
    raw = ss.get("raw_reconstruction_mse") or []
    contexts = ss.get("context_ids") or []
    rows = []
    for method in block["methods"]:
        # JSON의 dict 키는 문자열이므로 context 번호를 정수로 변환한다.
        # 예: {"0": 0.5, "1": 0.8} → {0: 0.5, 1: 0.8}.
        thresholds = {int(k): float(v) for k, v in method["thresholds_by_context"].items()}

        # 방법별 임계값을 각 context에 적용하고 GT와 비교한다.
        # 위 예에서는 예측 결과가 [False, True, False, True]이다.
        # update()는 기존 method dict의 평가 지표만 갱신하며 임계값/설정은 유지한다.
        method.update(evaluate_context_thresholds(
            y, raw, contexts, thresholds, sample_minutes=SAMPLE_MINUTES,
        ))
        rows.append(threshold_summary_row(plmn, method, vus_pr))

    # VUS-PR은 모델의 anomaly score로 계산한 값이므로 방법별로 다시 계산하지 않는다.
    # block은 doc 내부 dict를 참조하므로 변경 내용이 prediction에도 반영된다.
    block.update(vus_pr=vus_pr, evaluated_at=evaluated_at)
    return rows


def evaluate_file(path: Path, *, vus_window: int | None = None):
    """prediction 하나의 평가 지표를 갱신하고 기본 평가 및 임계값 비교 요약을 반환한다."""
    # 저장된 VALID score 시간에 맞추어 현재 전문가 GT를 읽는다.
    doc, plmn, y, scores = load_evaluation_input(path)
    # 평가할 score/threshold가 없으면 정상으로 간주하지 않고 오류로 처리한다.
    if not np.isfinite(scores).any():
        raise ValueError("유효한 anomaly score가 없습니다")
    threshold = doc.get("threshold")
    if threshold is None or not np.isfinite(float(threshold)):
        raise ValueError("저장된 threshold가 없거나 유효하지 않습니다")
    threshold = float(threshold)

    # 학습 때 사용한 공통 함수로 warm-up 처리와 모든 지표의 계산 기준을 맞춘다.
    bundle = evaluate_valid(y, scores, threshold, vus_window=vus_window)
    # 동일한 평가 결과를 두 JSON 형식으로 정리한다(평가 함수를 다시 호출하지 않는다).
    flat = metric_payload(bundle)
    paper = paper_metric_payload(
        bundle, eval_split="valid", threshold=threshold,
        threshold_method=doc.get("threshold_method") or (doc.get("paper_metrics") or {}).get("threshold_method"),
    )

    # 기존 dict와 새 지표를 병합한다. 같은 키는 새 평가 결과로 덮어쓴다.
    # score, 예측 이벤트, checkpoint 및 모델별 학습 정보는 변경하지 않는다.
    doc["metrics"] = {**(doc.get("metrics") or {}), **flat}
    doc["paper_metrics"] = {**(doc.get("paper_metrics") or {}), **paper}
    evaluated_at = datetime.now(timezone.utc).isoformat()
    doc["metrics_evaluated_at"] = evaluated_at
    doc["vus_evaluated_at"] = evaluated_at
    # ClusterAE의 기존 임계값 비교 결과가 있으면 함께 재평가한 뒤 JSON을 한 번 저장한다.
    threshold_rows = _refresh_saved_thresholds(
        doc, plmn, y, flat["vus_pr"], evaluated_at,
    )
    update_prediction(path, doc)

    # 사업자/모델별 기본 평가 요약 행이다. 별도 임계값 비교 행은 threshold_rows에 있다.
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
        # 파일마다 기본 평가 요약은 반환하고, 임계값 비교 요약은 별도의 목록에 누적한다.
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
