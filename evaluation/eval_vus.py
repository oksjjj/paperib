#!/usr/bin/env python3
"""저장된 prediction score JSON에서 VUS metric을 다시 계산하는 스크립트.

모델 재학습은 하지 않는다.
저장된 validation score series와 같은 시간축의 전문가 label mask를 만든 뒤
core.metrics.vus_pr()로 VUS를 계산하고, prediction JSON에 다시 기록한다.
마지막으로 모델/사업자별 결과를 summary CSV/JSON으로 저장한다.

사용 예:
  .venv/bin/python scripts/eval_vus.py --all
  .venv/bin/python scripts/eval_vus.py --plmn P0480
  .venv/bin/python scripts/eval_vus.py --all --models cluster_ae hour_ae roca
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.labels import anomaly_mask_for_times, load_labels, label_path
from core.cache import PRED_DIR
from core.data import require_equal_lengths
from core.metrics import evaluation_input_signature, resolve_vus_window, vus_pr
from core.predictions import read_json

RESULT_DIR = ROOT / "results"

from core.features import PAPER_PLMNS


MODEL_FILES = {
    "cluster_ae": "{plmn}_cluster_ae_valid.json",
    "time_ae": "{plmn}_time_ae_valid.json",
    "hour_ae": "{plmn}_hour_ae_valid.json",
    "roca": "{plmn}_roca.json",
    "dual_temporal_ae": "{plmn}_dual_temporal_ae_valid.json",
    "dual_point_ae": "{plmn}_dual_point_ae_valid.json",
    "dual_ae": "{plmn}_dual_ae_valid.json",
}


def _score_series(doc: dict[str, Any]) -> tuple[pd.DatetimeIndex, np.ndarray]:
    ss = doc.get("score_series") or {}
    times = ss.get("times") or []
    scores = ss.get("scores") or []
    require_equal_lengths(times=times, scores=scores)
    if not times:
        raise ValueError("score_series.times/scores가 없습니다")
    t = pd.to_datetime(times, utc=True)
    s = np.asarray(
        [np.nan if x is None else float(x) for x in scores],
        dtype=np.float64,
    )
    return t, s


def evaluate_file(path: Path, *, vus_window: int | None = None, reuse_own_metrics: bool = False) -> dict[str, Any]:
    doc = read_json(path)
    plmn = str(doc.get("plmn") or path.name.split("_")[0])
    gt_path = label_path(plmn)
    if not gt_path.exists():
        raise FileNotFoundError(gt_path)

    times, scores = _score_series(doc)
    labels = load_labels(plmn)
    y = anomaly_mask_for_times(times, labels.get("labels"))

    polarity = str(doc.get("score_polarity") or "higher_is_anomaly")
    score_for_vus = scores if polarity != "lower_is_anomaly" else -scores

    # 전체 학습 직후에는 자체 AE가 방금 산출한 동일 조건의 VUS를 재사용한다.
    # 외부 모델, warm-up 제외 조건 불일치, 구버전 결과는 기존 방식으로 재평가한다.
    saved = doc.get("metrics") or {}
    model = doc.get("model")
    keys = ("vus_pr", "vus_roc", "r_auc_pr", "auc_pr", "vus_window")
    can_reuse = (
        reuse_own_metrics
        and model in {"hour_ae", "cluster_ae", "time_ae", "dual_temporal_ae", "dual_point_ae", "dual_ae"}
        and scores.size > 0 and np.isfinite(scores[0])
        and saved.get("vus_window") == resolve_vus_window(y, vus_window)
        and saved.get("evaluation_input_signature") == evaluation_input_signature(y, score_for_vus)
        and all(key in saved for key in keys)
        and saved.get("vus_pr") is not None
    )
    if can_reuse:
        result = {key: saved[key] for key in keys}
    else:
        result = vus_pr(y, score_for_vus, sliding_window=vus_window)

    vus_payload = {"primary_metric": "vus_pr", **{key: result.get(key) for key in keys}}
    paper = dict(doc.get("paper_metrics") or {})
    paper.update(vus_payload, eval_split=str(doc.get("eval_split") or "valid"))
    doc["paper_metrics"] = paper
    metrics = dict(doc.get("metrics") or {})
    metrics.update(vus_payload)
    doc["metrics"] = metrics
    doc["vus_evaluated_at"] = datetime.now(timezone.utc).isoformat()

    path.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        "plmn": plmn,
        "model": str(doc.get("model") or doc.get("source") or path.stem),
        "file": path.name,
        "n_scores": int(np.isfinite(scores).sum()),
        "n_gt_points": int(y.sum()),
        "vus_pr": result.get("vus_pr"),
        "vus_roc": result.get("vus_roc"),
        "r_auc_pr": result.get("r_auc_pr"),
        "auc_pr": result.get("auc_pr"),
        "vus_window": result.get("vus_window"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    scope = p.add_mutually_exclusive_group(required=True)
    scope.add_argument("--all", action="store_true", help="논문 대상 PLMN 10개를 모두 평가")
    scope.add_argument("--plmn", help="PLMN 하나만 평가")
    p.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODEL_FILES),
        default=list(MODEL_FILES),
        help="평가할 예측 모델",
    )
    p.add_argument(
        "--vus_window",
        type=int,
        default=0,
        help="고정 VUS 허용 구간(포인트). 0이면 GT 이벤트 길이 중앙값",
    )
    p.add_argument("--reuse-own-metrics", action="store_true",
                   help="자체 AE를 방금 학습한 경우에만 저장된 동일 조건의 VUS 재사용")
    args = p.parse_args()

    plmns = PAPER_PLMNS if args.all else [str(args.plmn)]
    rows: list[dict[str, Any]] = []
    failures: list[str] = []

    for plmn in plmns:
        for model in args.models:
            path = PRED_DIR / MODEL_FILES[model].format(plmn=plmn)
            if not path.exists():
                msg = f"[건너뜀] {path.name}: 파일 없음"
                print(msg)
                failures.append(msg)
                continue
            try:
                row = evaluate_file(
                    path,
                    vus_window=(None if args.vus_window <= 0 else args.vus_window),
                    reuse_own_metrics=args.reuse_own_metrics,
                )
                rows.append(row)
                print(
                    f"{plmn:>5} {model:<10} "
                    f"VUS-PR={row['vus_pr']} "
                    f"VUS-ROC={row['vus_roc']} "
                    f"R-AUC-PR={row['r_auc_pr']} "
                    f"AUC-PR={row['auc_pr']} "
                    f"윈도우={row['vus_window']}"
                )
            except Exception as exc:
                msg = f"[오류] {path.name}: {exc}"
                print(msg, file=sys.stderr)
                failures.append(msg)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULT_DIR / "vus_summary.csv"
    json_path = RESULT_DIR / "vus_summary.json"

    if rows:
        fields = list(rows[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        json_path.write_text(
            json.dumps(rows, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"요약 CSV:  {csv_path}")
        print(f"요약 JSON: {json_path}")

    if failures:
        print(f"건너뛰거나 실패한 파일 {len(failures)}개로 완료")
    if not rows:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
