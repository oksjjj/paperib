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

from core.metrics import evaluate_valid
from core.predictions import metric_payload, paper_metric_payload
from evaluation.prediction_eval import (
    VUS_SUMMARY_FIELDS, add_prediction_arguments, load_evaluation_input,
    run_prediction_evaluation, write_summary, update_prediction,
)


def evaluate_file(path: Path, *, vus_window: int | None = None) -> dict[str, Any]:
    """prediction 하나의 평가 지표를 갱신하고 사업자/모델별 평가 요약 행을 반환한다."""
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
    update_prediction(path, doc)

    # 사업자/모델별 평가 요약 행이다.
    row = {
        "plmn": plmn,
        "model": str(doc.get("model") or doc.get("source") or path.stem),
        "file": path.name,
        "eval_split": "valid",
        "threshold": threshold,
        "n_scores": int(np.isfinite(scores).sum()),
        "n_gt_points": flat["tp"] + flat["fn"],
        # flat.items(): 평가 지표 dict의 (키, 값) 쌍을 하나씩 가져온다.
        # {key: value for ... if ...}: 제외 목록에 없는 항목만 새 dict에 담는다.
        # 예: flat = {"primary_metric": "vus_pr", "vus_pr": 0.85, "f1": 0.72}
        #     제외 후 {"vus_pr": 0.85, "f1": 0.72}.
        # 앞의 **는 이 dict를 row 내부에 펼쳐 각 평가 지표를 개별 항목으로 추가한다.
        # 대표 지표 이름, 입력 해시, score 분포·이벤트별 상세 진단은 prediction JSON에는
        # 유지하되 사업자/모델 간 성능 비교용 CSV/JSON 요약에는 포함하지 않는다.
        **{key: value for key, value in flat.items()
           if key not in ("primary_metric", "evaluation_input_signature",
                          "score_distribution", "event_score_diagnostics")},
    }
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_prediction_arguments(parser)
    args = parser.parse_args()

    def evaluate(path):
        return evaluate_file(path, vus_window=args.vus_window if args.vus_window > 0 else None)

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
    # 첫 번째 호출: 모든 평가 지표를 metrics_summary.csv/json에 저장한다.
    write_summary(rows, "metrics_summary")
    # 두 번째 호출: 같은 평가 결과에서 사업자/모델 식별 정보와 VUS 관련 항목만 골라
    # 기존 VUS 전용 요약 파일(vus_summary.csv/json)도 갱신한다.
    # 평가를 두 번 하는 것이 아니라, 한 번 계산한 rows를 서로 다른 항목 구성으로 저장한다.
    write_summary(rows, "vus_summary", fields=VUS_SUMMARY_FIELDS)


if __name__ == "__main__":
    main()
