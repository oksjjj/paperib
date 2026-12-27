#!/usr/bin/env python3
"""저장된 prediction score JSON에서 VUS metric을 다시 계산하는 스크립트.

모델 재학습은 하지 않는다.
저장된 validation score series와 같은 시간축의 전문가 label mask를 만든 뒤
core.metrics.vus_pr()로 VUS를 계산하고, prediction JSON에 다시 기록한다.
모델/사업자별 결과는 콘솔에 출력하며 전체 지표 요약 파일은 eval_metrics.py에서 갱신한다.

사용 예:
  .venv/bin/python -m evaluation.eval_vus --all
  .venv/bin/python -m evaluation.eval_vus --plmn P0480
  .venv/bin/python -m evaluation.eval_vus --all --models cluster_ae hour_ae roca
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

from core.metrics import evaluation_input_signature, evaluation_slice, resolve_vus_window, vus_pr
from evaluation.prediction_eval import (
    VUS_FIELDS, load_evaluation_input, add_prediction_arguments,
    run_prediction_evaluation, update_prediction,
)


def evaluate_file(path: Path, *, vus_window: int | None = None, reuse_own_metrics: bool = False) -> dict[str, Any]:
    doc, plmn, y, scores = load_evaluation_input(path)
    finite = np.isfinite(scores)
    region = evaluation_slice(finite)
    y_eval, scores_eval = y[region], scores[region]
    # window를 한 번만 결정하여 저장된 결과 확인과 실제 재계산에 같은 값을 사용한다.
    vus_window = resolve_vus_window(y_eval, vus_window)

    # 전체 학습 직후에는 자체 AE가 방금 산출한 동일 조건의 VUS를 재사용한다.
    # 외부 모델, warm-up 제외 조건 불일치, 구버전 결과는 기존 방식으로 재평가한다.
    saved = doc.get("metrics") or {}
    model = doc.get("model")
    keys = VUS_FIELDS
    can_reuse = (
        reuse_own_metrics
        and model in {"hour_ae", "cluster_ae", "time_ae", "dual_temporal_ae", "dual_point_ae", "dual_ae"}
        and scores.size > 0 and finite[0]
        and saved.get("vus_window") == vus_window
        and saved.get("evaluation_input_signature") == evaluation_input_signature(y, scores)
        and all(key in saved for key in keys)
        and saved.get("vus_pr") is not None
    )
    if can_reuse:
        result = {key: saved[key] for key in keys}
    else:
        result = vus_pr(y_eval, scores_eval, sliding_window=vus_window)

    vus_payload = {"primary_metric": "vus_pr", **{key: result.get(key) for key in keys}}
    paper = dict(doc.get("paper_metrics") or {})
    paper.update(vus_payload, eval_split=str(doc.get("eval_split") or "valid"))
    doc["paper_metrics"] = paper
    metrics = dict(doc.get("metrics") or {})
    metrics.update(vus_payload)
    doc["metrics"] = metrics
    doc["vus_evaluated_at"] = datetime.now(timezone.utc).isoformat()

    update_prediction(path, doc)

    return {
        "plmn": plmn,
        "model": str(doc.get("model") or doc.get("source") or path.stem),
        "file": path.name,
        "n_scores": int(finite.sum()),
        "n_gt_points": int(y_eval.sum()),
        "vus_pr": result.get("vus_pr"),
        "vus_roc": result.get("vus_roc"),
        "r_auc_pr": result.get("r_auc_pr"),
        "auc_pr": result.get("auc_pr"),
        "vus_window": result.get("vus_window"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    add_prediction_arguments(p)
    # action="store_true": 옵션을 지정하지 않으면 False, 지정하면 True가 된다.
    # --reuse-own-metrics만 입력하면 args.reuse_own_metrics가 True가 된다.
    p.add_argument("--reuse-own-metrics", action="store_true",
                   help="자체 AE를 방금 학습한 경우에만 저장된 동일 조건의 VUS 재사용")
    args = p.parse_args()

    def evaluate(path):
        return evaluate_file(path, vus_window=args.vus_window if args.vus_window > 0 else None,
                             reuse_own_metrics=args.reuse_own_metrics)

    def format_row(row):
        return (
            f"{row['plmn']:>5} {row['model']:<10} "
            f"VUS-PR={row['vus_pr']} VUS-ROC={row['vus_roc']} "
            f"R-AUC-PR={row['r_auc_pr']} AUC-PR={row['auc_pr']} "
            f"VUS-window={row['vus_window']}"
        )

    # prediction JSON의 VUS 관련 항목을 갱신하고 콘솔에 출력한다.
    # 전체 지표 요약(metrics_summary.csv/json)은 eval_metrics.py에서만 저장한다.
    run_prediction_evaluation(args, evaluate, format_row)


if __name__ == "__main__":
    main()
