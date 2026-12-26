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
    """저장된 score의 시간축에 현재 전문가 GT를 정렬한다."""
    doc = read_json(path)
    if (doc.get("eval_split") or "valid") != "valid":
        raise ValueError("VALID prediction만 평가할 수 있습니다")
    plmn = str(doc.get("plmn") or path.name.split("_")[0])
    gt_path = label_path(plmn)
    if not gt_path.exists():
        raise FileNotFoundError(gt_path)
    times, scores = score_series(doc)
    y = anomaly_mask_for_times(times, load_labels(plmn).get("labels"))
    return doc, plmn, y, scores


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
    tmp = None
    try:
        # tempfile.NamedTemporaryFile(): 파이썬 표준 라이브러리의 임시 파일 생성 함수.
        # 다른 파일과 이름이 충돌하지 않도록 자동으로 고유한 이름의 파일을 만든다.
        # mode="w": 텍스트 쓰기 모드, encoding="utf-8": 한글도 올바르게 기록한다.
        # dir=path.parent: 기존 JSON과 같은 디렉터리에 임시 파일을 생성한다.
        # delete=False: with 블록이 끝나 파일이 닫혀도 삭제하지 않는다.
        # 저장이 끝난 임시 파일로 기존 JSON을 교체해야 하기 때문이다.
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False,
        ) as f:
            # f.name은 실제 임시 파일의 경로이고, json.dump()는 새 내용을 이 파일에 쓴다.
            tmp = Path(f.name)
            json.dump(doc, f, ensure_ascii=False, indent=2)

        # with 블록이 정상 종료되면 임시 파일의 쓰기가 완료되고 파일이 닫힌다.
        # 기존 파일이 있다면 읽기·쓰기·실행 권한(기존 mode의 하위 9비트)을 유지한다.
        if path.exists():
            tmp.chmod(path.stat().st_mode & 0o777)

        # 같은 파일시스템에서 replace()로 기존 JSON을 한 번에 교체한다.
        # 임시 파일 작성 중 오류가 발생해도 교체 전까지 기존 JSON은 그대로 남는다.
        tmp.replace(path)
    finally:
        # 오류가 발생한 경우에도 남은 임시 파일을 삭제한다.
        # 정상 교체 후에는 임시 경로가 없어지므로 missing_ok=True로 오류를 방지한다.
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
