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
    """이미 정한 context별 threshold를 VALID raw MSE에 적용하고 평가 지표를 계산한다.

    y_true, raw_mse, context_ids는 같은 시점 순서로 정렬된 1차원 배열이다.
    thresholds는 context 번호별 임계값 dict이며, 예를 들어 {0: 0.5, 1: 0.8}이다.
    """
    # JSON에서 읽은 리스트도 NumPy 배열로 통일하고 시간축 길이가 같은지 확인한다.
    y = np.asarray(y_true, dtype=bool).reshape(-1)
    raw = np.asarray(raw_mse, dtype=np.float64).reshape(-1)
    ctx = np.asarray(context_ids, dtype=np.int16).reshape(-1)
    n = require_equal_lengths(y_true=y, raw_mse=raw, context_ids=ctx)

    # 처음에는 모든 시점을 정상(False)으로 두고 유효한 MSE에만 임계값을 적용한다.
    pred = np.zeros(n, dtype=bool)
    finite = np.isfinite(raw)
    if not thresholds or not all(np.isfinite(v) for v in thresholds.values()):
        raise ValueError("context별 threshold가 없거나 유효하지 않습니다")
    # 집합의 차집합: 유효한 score가 속한 context 중 임계값 dict에 없는 번호를 찾는다.
    if set(ctx[finite]) - set(thresholds):
        raise ValueError("일부 context에 threshold가 없습니다")
    # 각 context에 속하면서 score가 유효한 시점만 골라 그 context의 임계값을 적용한다.
    # 예: raw=[0.3, 0.7, 0.7, 0.9], ctx=[0, 0, 1, 1], thresholds={0: 0.5, 1: 0.8}
    # context 0의 mask=[True, True, False, False], 예측=[False, True].
    # context 1까지 적용하면 최종 pred=[False, True, False, True]이다.
    for cid, thr in thresholds.items():
        mask = finite & (ctx == int(cid))
        pred[mask] = raw[mask] > float(thr)

    # 예측 결과와 GT를 비교해 Point/Event/운영 지표를 계산한다.
    bundle = binary_metrics(y, pred, sample_minutes=sample_minutes)
    # 하나의 임계값 산정 방법이 여러 context에 만든 임계값의 분포도 함께 요약한다.
    vals = np.asarray(list(thresholds.values()), dtype=np.float64)
    return {
        **binary_metric_payload(bundle),
        "n_pred_points": int(pred.sum()),
        "threshold_min": float(np.min(vals)),
        "threshold_median": float(np.median(vals)),
        "threshold_max": float(np.max(vals)),
    }


def threshold_summary_row(plmn: str, method: dict[str, Any], vus_pr) -> dict[str, Any]:
    """한 사업자의 임계값 산정 방법 하나에 대한 CSV/JSON 요약 행을 만든다.

    method에는 방법의 이름·설정·평가 결과가 들어 있다. 이 함수는 새 지표를
    계산하지 않고 비교 표에 필요한 항목만 선택한다. VUS-PR은 모델 전체 score의 값이다.
    """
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
        # 딕셔너리 컴프리헨션으로 필요한 지표를 꺼내고 **로 현재 dict에 펼친다.
        # method에 없는 항목은 get()에 의해 None으로 채워진다.
        **{key: method.get(key) for key in fields},
    }
