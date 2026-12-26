"""저장된 VALID prediction의 입력 로딩, 실행 범위, 결과 저장을 공유한다."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from core.cache import PRED_DIR
from core.data import require_equal_lengths
from core.features import PAPER_PLMNS
from core.labels import anomaly_mask_for_times, load_labels, label_path
from core.predictions import read_json

RESULT_DIR = Path(__file__).resolve().parents[1] / "results"

MODEL_FILES = {
    "cluster_ae": "{plmn}_cluster_ae_valid.json",
    "time_ae": "{plmn}_time_ae_valid.json",
    "hour_ae": "{plmn}_hour_ae_valid.json",
    "roca": "{plmn}_roca.json",
    "dual_temporal_ae": "{plmn}_dual_temporal_ae_valid.json",
    "dual_point_ae": "{plmn}_dual_point_ae_valid.json",
    "dual_ae": "{plmn}_dual_ae_valid.json",
}

VUS_FIELDS = ("vus_pr", "vus_roc", "r_auc_pr", "auc_pr", "vus_window")
VUS_SUMMARY_FIELDS = (
    "plmn", "model", "file", "n_scores", "n_gt_points", *VUS_FIELDS,
)


def score_series(doc: dict[str, Any]) -> tuple[pd.DatetimeIndex, np.ndarray]:
    ss = doc.get("score_series") or {}
    times = ss.get("times") or []
    scores = ss.get("scores") or []
    require_equal_lengths(times=times, scores=scores)
    if not times:
        raise ValueError("score_series.times/scores가 없습니다")
    return pd.to_datetime(times, utc=True), np.asarray(scores, dtype=np.float64)


def load_evaluation_input(path: Path):
    """저장된 점수 시간축에 현재 전문가 GT를 정렬하고 score 방향을 통일한다."""
    doc = read_json(path)
    if (doc.get("eval_split") or "valid") != "valid":
        raise ValueError("VALID prediction만 평가할 수 있습니다")
    plmn = str(doc.get("plmn") or path.name.split("_")[0])
    gt_path = label_path(plmn)
    if not gt_path.exists():
        raise FileNotFoundError(gt_path)
    times, scores = score_series(doc)
    y = anomaly_mask_for_times(times, load_labels(plmn).get("labels"))
    # 현재 모델은 모두 score가 클수록 이상이다. 구버전의 반대 방향 점수도 읽을 수 있게 한다.
    polarity = doc.get("score_polarity") or "higher_is_anomaly"
    if polarity not in ("higher_is_anomaly", "lower_is_anomaly"):
        raise ValueError(f"지원하지 않는 score_polarity: {polarity}")
    if polarity == "lower_is_anomaly":
        scores = -scores
    return doc, plmn, y, scores, polarity


def add_prediction_arguments(parser: argparse.ArgumentParser) -> None:
    scope = parser.add_mutually_exclusive_group(required=True)
    # action="store_true": --all을 주지 않으면 args.all은 False, 주면 True가 된다.
    # --all 뒤에 별도의 값은 입력하지 않는다.
    scope.add_argument("--all", action="store_true", help="논문 대상 PLMN 10개를 모두 평가")
    scope.add_argument("--plmn", help="PLMN 하나만 평가")
    # nargs="+": 모델 이름을 하나 이상 공백으로 구분하여 입력한다.
    # choices=sorted(MODEL_FILES): MODEL_FILES의 키를 정렬하여 입력 가능한 모델로 제한한다.
    # default=list(MODEL_FILES): --models를 생략하면 모든 모델을 딕셔너리의 키 순서대로 평가한다.
    # 예: --models cluster_ae hour_ae → 두 모델만 평가 (args.models = ["cluster_ae", "hour_ae"]).
    # --all / --plmn은 평가할 사업자를 선택하며, --models는 각 사업자의 평가 대상 모델을 선택한다.
    parser.add_argument("--models", nargs="+", choices=sorted(MODEL_FILES),
                        default=list(MODEL_FILES), help="평가할 예측 모델")
    parser.add_argument("--vus_window", type=int, default=0,
                        help="VUS tolerance window (point). 0이면 GT event 길이 중앙값 사용")


def run_prediction_evaluation(
    args: argparse.Namespace,
    evaluate: Callable[[Path], dict[str, Any]],
    format_row: Callable[[dict[str, Any]], str],
) -> list[dict[str, Any]]:
    """사업자/모델별 평가를 실행하고 성공한 결과만 모은다."""
    plmns = PAPER_PLMNS if args.all else (args.plmn,)
    rows = []
    failures = 0
    for plmn in plmns:
        for model in args.models:
            path = PRED_DIR / MODEL_FILES[model].format(plmn=plmn)
            if not path.exists():
                print(f"[건너뜀] {path.name}: 파일 없음")
                failures += 1
                continue
            try:
                row = evaluate(path)
                print(format_row(row))
                rows.append(row)
            except Exception as exc:
                print(f"[오류] {path.name}: {exc}", file=sys.stderr)
                failures += 1
    if failures:
        print(f"건너뛰거나 실패한 파일 {failures}개")
    if not rows:
        raise SystemExit(1)
    return rows


def update_prediction(path: Path, doc: dict[str, Any]) -> None:
    """평가 중 중단되어도 기존 score JSON이 잘리지 않도록 저장 후 교체한다."""
    # 기존 파일을 재평가할 때도 기본값과 같은 메타데이터는 제거한다.
    # 기본값과 다른 설정은 기존 점수의 해석이 바뀌지 않도록 그대로 유지한다.
    if doc.get("feature_mode") == "core":
        doc.pop("feature_mode")
    for metadata in (doc, doc.get("metrics") or {}, doc.get("paper_metrics") or {}):
        if metadata.get("score_polarity") == "higher_is_anomaly":
            metadata.pop("score_polarity")
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False,
        ) as f:
            tmp = Path(f.name)
            json.dump(doc, f, ensure_ascii=False, indent=2)
        if path.exists():
            tmp.chmod(path.stat().st_mode & 0o777)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def write_summary(rows: list[dict[str, Any]], name: str, *, fields=None) -> None:
    """성공한 이번 실행의 결과를 JSON/CSV로 저장한다."""
    if not rows:
        return
    if fields is not None:
        rows = [{key: row.get(key) for key in fields} for row in rows]
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULT_DIR / f"{name}.json"
    csv_path = RESULT_DIR / f"{name}.csv"
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"요약 CSV:  {csv_path}")
    print(f"요약 JSON: {json_path}")
