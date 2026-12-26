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
    """이미 산정된 context별 threshold를 적용해 VALID 평가 지표를 계산한다.

    y_true: 각 시점의 전문가 이상 라벨(True=이상, False=정상).
    raw_mse: 각 시점의 원래 재구성 MSE(z-score로 변환하기 전).
    context_ids: 각 시점이 속한 context 번호.
    thresholds: 동일한 산정 방법으로 구한 context별 임계값, 예: {0: 0.5, 1: 0.8}.
    sample_minutes: 한 point의 관측 간격(분). 탐지 지연 및 FA/day 계산에 사용한다.

    예를 들어 MSE가 0.7이어도 context 0에서는 이상이고 context 1에서는 정상이다.
    임계값 자체를 새로 구하지 않고, 기존 임계값에 따른 예측과 GT를 비교한다.
    """
    # 세 입력 배열을 자료형에 맞춰 변환하고 reshape(-1)로 1차원 배열로 만든다.
    # y, raw, ctx의 같은 인덱스는 같은 시점을 나타내므로 길이가 반드시 같아야 한다.
    y = np.asarray(y_true, dtype=bool).reshape(-1)
    raw = np.asarray(raw_mse, dtype=np.float64).reshape(-1)
    ctx = np.asarray(context_ids, dtype=np.int16).reshape(-1)
    n = require_equal_lengths(y_true=y, raw_mse=raw, context_ids=ctx)

    # n개 시점을 모두 정상(False)으로 초기화한다.
    # np.isfinite()는 NaN/±inf를 False로 표시하므로 이런 MSE에는 threshold를 적용하지 않는다.
    pred = np.zeros(n, dtype=bool)
    finite = np.isfinite(raw)

    # not thresholds: 임계값 dict가 비어 있는지 확인한다.
    # thresholds.values(): dict에 저장된 모든 context의 임계값을 가져온다.
    # all(): 모든 임계값이 유한한 수일 때만 True를 반환한다.
    if not thresholds or not all(np.isfinite(v) for v in thresholds.values()):
        raise ValueError("context별 threshold가 없거나 유효하지 않습니다")

    # ctx[finite]: 유효한 MSE를 가진 시점의 context 번호만 선택한다.
    # set()으로 중복 번호를 없앤 뒤 임계값 dict의 키 집합과 차집합을 구한다.
    # 예: {0, 1} - {0} = {1}이면 context 1의 임계값이 누락된 것이다.
    if set(ctx[finite]) - set(thresholds):
        raise ValueError("일부 context에 threshold가 없습니다")

    # 예: raw=[0.3, 0.7, 0.7, 0.9], ctx=[0, 0, 1, 1], thresholds={0: 0.5, 1: 0.8}.
    # items()는 (context 번호, 임계값) 쌍을 하나씩 반환한다.
    for cid, thr in thresholds.items():
        # &는 원소별 AND 연산이다. MSE가 유효하고 현재 context에 속한 위치만 True가 된다.
        # context 0의 mask: [True, True, False, False].
        mask = finite & (ctx == int(cid))

        # boolean indexing: raw[mask]로 True인 위치의 MSE만 가져온다.
        # context 0의 raw[mask]=[0.3, 0.7] → >0.5 → [False, True].
        # pred[mask]에 대입하면 같은 위치의 예측만 갱신한다. 임계값과 같으면 정상이다.
        # context 1까지 적용하면 전체 pred=[False, True, False, True]가 된다.
        pred[mask] = raw[mask] > float(thr)

    # 시간순으로 정렬된 pred와 y를 비교하여 Point/Event/운영 지표를 함께 계산한다.
    bundle = binary_metrics(y, pred, sample_minutes=sample_minutes)

    # context별 임계값을 리스트로 모아 배열로 변환한다. 예: {0: 0.5, 1: 0.8} → [0.5, 0.8].
    # 최소/중앙/최대 임계값은 context별 임계값의 범위를 파악하기 위한 요약값이다.
    vals = np.asarray(list(thresholds.values()), dtype=np.float64)
    return {
        # 중첩된 평가 결과를 평탄한 dict로 변환하고 **로 현재 반환 dict에 펼친다.
        **binary_metric_payload(bundle),
        # boolean 배열에서 True는 1, False는 0이므로 sum()은 이상으로 예측한 point 수이다.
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
