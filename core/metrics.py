"""모델 평가에 공통으로 사용하는 평가 지표 모음.

핵심 지표: VUS-PR
구간 단위 지표: Event-F1
추가 지표: PR-AUC, Precision, Recall, F1
운영 지표: False Alarms / day, Detection Delay

Point-Adjusted F1과 Accuracy는 이상구간을 과도하게 유리하게 평가할 수 있으므로
논문의 primary reporting에서는 의도적으로 제외한다.
"""

from __future__ import annotations

from typing import Any
from hashlib import sha256

import numpy as np
from sklearn.metrics import average_precision_score

from core.features import SAMPLE_MINUTES, MINUTES_PER_DAY
from core.data import require_equal_lengths
from core.predictions import segments

# 관측 기간이 0이어도 FA/day 계산에서 0으로 나누지 않기 위한 하한(일).
MIN_OBSERVATION_DAYS = 1e-12


def point_prf(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    """각 시점을 독립적으로 평가하여 Point Precision/Recall/F1을 계산한다.

    y_true는 전문가 GT, y_pred는 threshold를 적용한 예측이며 True는 이상이다.
    분모가 0이면 해당 지표를 0으로 반환한다.
    """
    y_true = np.asarray(y_true, dtype=bool).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=bool).reshape(-1)
    require_equal_lengths(y_true=y_true, y_pred=y_pred)
    # 두 boolean mask를 원소별로 비교한다. &는 AND, ~는 NOT이다.
    # TP는 이상 정탐, FP는 오탐, FN은 미탐, TN은 정상을 정상으로 예측한 수다.
    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    tn = int((~y_true & ~y_pred).sum())
    # Precision은 예측한 이상 중 정탐 비율, Recall은 실제 이상 중 탐지 비율이다.
    # F1은 두 지표의 조화평균으로 계산한다.
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def event_f1(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int | None]:
    """Event 단위 Precision/Recall/F1을 계산한다.

    GT 이상구간과 예측구간이 한 점이라도 겹치면 해당 event를 탐지한 것으로 본다.
    Point-adjustment처럼 GT 전체 구간을 자동으로 예측으로 채우지는 않는다.
    GT와 예측 event가 모두 없으면 탐지 성능을 평가할 수 없어 P/R/F1을 None으로 반환한다.
    """
    y_true = np.asarray(y_true, dtype=bool).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=bool).reshape(-1)
    require_equal_lengths(y_true=y_true, y_pred=y_pred)
    # 연속된 True를 하나의 event (시작 index, 끝 index)로 묶는다.
    return _event_metrics(segments(y_true), segments(y_pred))


def _event_metrics(gt, pr) -> dict[str, float | int | None]:
    """미리 추출한 GT와 예측 event 목록으로 Event 지표를 계산한다."""
    # 이상도 예측도 없으면 이상 탐지 성능은 평가할 수 없으므로 N/A로 처리한다.
    if not gt and not pr:
        return {
            "precision": None,
            "recall": None,
            "f1": None,
            "n_gt_events": 0,
            "n_pred_events": 0,
            "n_hit_gt": 0,
            "n_hit_pred": 0,
        }
    # 두 event의 시작과 끝 index는 모두 포함된다.
    # GT [a0, a1], 예측 [b0, b1]은 a0 <= b1이고 b0 <= a1이면 겹친다.
    # 예측 event와 하나라도 겹치는 GT event를 각각 한 번씩 센다.
    # 예: GT event 1개가 예측 event 2개와 겹치면 hit_gt=1, hit_pred=2이다.
    hit_gt = 0
    for a0, a1 in gt:
        if any(a0 <= b1 and b0 <= a1 for b0, b1 in pr):
            hit_gt += 1

    # GT와 하나라도 겹치는 예측 event를 각각 한 번씩 센다.
    # 예: 예측 event 1개가 GT event 2개와 겹치면 hit_gt=2, hit_pred=1이다.
    hit_pred = 0
    for b0, b1 in pr:
        if any(a0 <= b1 and b0 <= a1 for a0, a1 in gt):
            hit_pred += 1

    # 각각 예측 event 전체와 GT event 전체를 분모로 사용한다.
    prec = hit_pred / len(pr) if pr else 0.0
    rec = hit_gt / len(gt) if gt else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "n_gt_events": len(gt),
        "n_pred_events": len(pr),
        "n_hit_gt": hit_gt,
        "n_hit_pred": hit_pred,
    }


def false_alarms_per_day(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    sample_minutes: float = SAMPLE_MINUTES,
) -> dict[str, float | int]:
    """GT 이상구간과 전혀 겹치지 않는 예측 event 수를 관측 일수로 나누어 FA/day를 계산한다."""
    event = event_f1(y_true, y_pred)
    return _false_alarm_metrics(len(np.asarray(y_true).reshape(-1)), event, sample_minutes)


def _false_alarm_metrics(n, event, sample_minutes):
    """Event 계산 결과를 재사용하여 관측 일수와 FA/day를 구한다."""
    # GT와 겹치지 않은 예측 event만 false alarm으로 센다.
    fa = event["n_pred_events"] - event["n_hit_pred"]
    # n point의 관측 시간을 분에서 일로 환산한다. 분모가 0이 되지 않도록 하한을 둔다.
    days = max(n * sample_minutes / MINUTES_PER_DAY, MIN_OBSERVATION_DAYS)
    return {
        "n_false_alarm_events": int(fa),
        "observation_days": float(days),
        "false_alarms_per_day": float(fa / days),
    }


def detection_delay(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    sample_minutes: float = SAMPLE_MINUTES,
) -> dict[str, float | int | None]:
    """GT event 시작부터 첫 예측 hit까지의 탐지 지연시간(분)을 계산한다.

    끝까지 탐지되지 않은 event는 평균 지연시간 계산에서는 제외하고,
    놓친 event 수는 n_missed로 따로 기록한다.
    """
    y_true = np.asarray(y_true, dtype=bool).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=bool).reshape(-1)
    require_equal_lengths(y_true=y_true, y_pred=y_pred)
    return _delay_metrics(segments(y_true), y_pred, sample_minutes)


def _delay_metrics(gt, y_pred, sample_minutes):
    """GT event별 첫 탐지 시점을 찾아 지연시간을 계산한다."""
    pred = np.asarray(y_pred, dtype=bool).reshape(-1)
    delays: list[float] = []
    missed = 0
    for a0, a1 in gt:
        # 실제 이상 구간 내부만 탐색하고 첫 예측 hit에서 멈춘다. 시작과 끝을 모두 포함한다.
        hit_idx = None
        for t in range(a0, a1 + 1):
            if pred[t]:
                hit_idx = t
                break
        if hit_idx is None:
            missed += 1
            continue
        # GT 시작부터 첫 탐지까지의 point 수를 분으로 변환한다.
        delays.append((hit_idx - a0) * sample_minutes)
    return {
        "n_gt_events": len(gt),
        "n_detected": len(delays),
        "n_missed": missed,
        "mean_detection_delay_min": float(np.mean(delays)) if delays else None,
        "median_detection_delay_min": float(np.median(delays)) if delays else None,
    }


def binary_metrics(y_true, y_pred, *, sample_minutes: float = SAMPLE_MINUTES):
    """Point/Event/운영 지표를 함께 계산하며 GT와 예측 구간을 재사용한다."""
    point = point_prf(y_true, y_pred)
    # event 목록과 적중 수를 한 번만 계산하여 Event-F1, FA/day, Detection Delay에서 재사용한다.
    gt, pr = segments(y_true), segments(y_pred)
    event = _event_metrics(gt, pr)
    # operational dict 안의 **는 "dict 풀어서 키-값을 여기에 합친다"는 파이썬 문법이다.
    #   정의부 **kwargs(인자를 dict로 모음)와 달리, 여기서는 호출/리터럴 쪽 unpack이다.
    #   예: {**{"a": 1}, **{"b": 2}} → {"a": 1, "b": 2}
    # _false_alarm_metrics → FA 개수, 관측 일수, 일평균 오탐(FA/day)
    # _delay_metrics       → GT 이벤트 탐지 지연(분) 통계
    # 두 dict의 키가 겹치지 않으므로 한 operational 묶음으로 합쳐도 안전하다.
    return {
        "point": point,
        "event": event,
        "operational": {
            **_false_alarm_metrics(
                len(np.asarray(y_true).reshape(-1)), event, sample_minutes
            ),
            **_delay_metrics(gt, y_pred, sample_minutes),
        },
    }


def pr_auc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    """Threshold와 무관하게 anomaly score의 순위 품질을 Average Precision(AP)으로 평가한다."""
    y = np.asarray(y_true, dtype=bool).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    require_equal_lengths(y_true=y, scores=s)
    # NaN과 ±inf 위치는 제외한다. 유효한 point에 정상과 이상이 모두 있어야 평가한다.
    ok = np.isfinite(s)
    if ok.sum() < 2 or y[ok].sum() == 0 or (~y[ok]).sum() == 0:
        return None
    return float(average_precision_score(y[ok].astype(int), s[ok]))


def _median_event_length(y_true: np.ndarray) -> int:
    """전문가가 레이블링한 이상 구간 길이의 중앙값을 point 단위로 계산한다.

    모델마다 입력 window 길이가 다르므로 이를 VUS 평가 기준으로 사용하면
    모델 간 평가 조건이 달라진다. 공정한 비교를 위해 실제 이상 구간의
    길이 중앙값을 공통 VUS tolerance window로 사용한다.

    이상 구간이 없으면 1을 반환하며, 최소값은 1 point이다.
    """
    # 시작과 끝 index를 모두 포함하므로 event 길이는 end - start + 1이다.
    lengths = [b - a + 1 for a, b in segments(np.asarray(y_true, dtype=bool))]
    if not lengths:
        return 1
    return max(int(round(float(np.median(lengths)))), 1)


def resolve_vus_window(
    y_true: np.ndarray,
    sliding_window: int | None = None,
) -> int:
    """모든 모델에 공통으로 사용할 VUS tolerance window를 결정한다.

    값이 없거나 0 이하이면 GT event 길이 중앙값을 자동으로 사용한다.
    """
    if sliding_window is None or int(sliding_window) <= 0:
        return _median_event_length(y_true)
    return max(int(sliding_window), 1)


def score_distribution(
    scores: np.ndarray,
    threshold: float,
) -> dict[str, float | None]:
    """Anomaly score의 분위수, 최대값, threshold 초과 비율을 계산한다.

    TRAIN과 VALID 등에 같은 함수를 적용하여 score 분포 차이를 확인할 수 있다.
    """
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return {
            "fraction_above_threshold": None,
            "q50": None,
            "q90": None,
            "q95": None,
            "q99": None,
            "max": None,
        }
    # boolean 배열의 평균은 True의 비율이다. q95는 score의 95번째 백분위수이다.
    return {
        "fraction_above_threshold": float(np.mean(s > float(threshold))),
        "q50": float(np.quantile(s, 0.50)),
        "q90": float(np.quantile(s, 0.90)),
        "q95": float(np.quantile(s, 0.95)),
        "q99": float(np.quantile(s, 0.99)),
        "max": float(np.max(s)),
    }


def event_score_diagnostics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> list[dict[str, float | int | bool | None]]:
    """GT event별 score 및 탐지 여부를 진단한다.

    각 event의 최대/평균 score가 전체 유효 score 분포에서 어느 위치에 있는지 확인한다.
    """
    y = np.asarray(y_true, dtype=bool).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    require_equal_lengths(y_true=y, scores=s)
    finite_all = np.sort(s[np.isfinite(s)])

    def pct(v: float | None) -> float | None:
        # 정렬된 전체 score 중 v 이하의 비율을 계산한다. 동점도 포함한다 (0~1).
        if v is None or not np.isfinite(v) or finite_all.size == 0:
            return None
        # np.searchsorted()는 정렬된 배열에 v를 삽입할 위치(인덱스)를 찾는다.
        # side="right"는 v와 같은 값이 있으면 그 값들의 오른쪽 위치를 반환하므로
        # 반환된 인덱스는 v 이하인 score의 개수와 같다.
        # 예: finite_all = [0.1, 0.2, 0.2, 0.4], v = 0.2
        # 삽입 위치는 3이고, 전체 4개 중 3개가 v 이하이므로 3 / 4 = 0.75이다.
        return float(np.searchsorted(finite_all, v, side="right") / finite_all.size)

    rows: list[dict[str, float | int | bool | None]] = []
    for event_id, (a, b) in enumerate(segments(y), start=1):
        # 해당 GT 구간에서 유효한 score만 사용한다. threshold를 넘는 point가 하나라도 있으면 탐지이다.
        ss = s[a : b + 1]
        finite = ss[np.isfinite(ss)]
        if finite.size:
            max_score = float(np.max(finite))
            mean_score = float(np.mean(finite))
            pred_points = int(np.sum(finite > float(threshold)))
        else:
            max_score = None
            mean_score = None
            pred_points = 0
        rows.append(
            {
                "event_id": event_id,
                "start_index": int(a),
                "end_index": int(b),
                "length_points": int(b - a + 1),
                "detected": bool(pred_points > 0),
                "n_pred_points": pred_points,
                "max_score": max_score,
                "mean_score": mean_score,
                "max_score_percentile": pct(max_score),
                "mean_score_percentile": pct(mean_score),
            }
        )
    return rows


def vus_pr(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    sliding_window: int | None = None,
) -> dict[str, float | int | None]:
    """공식 vus 패키지를 이용해 VUS-PR 계열 지표를 계산한다.

    scores는 값이 클수록 이상에 가까운 점수이다.
    예: AutoEncoder reconstruction MSE.

    단일 threshold의 예측 결과가 아니라 연속 anomaly score를 전달한다.
    공식 패키지가 threshold와 tolerance window를 변화시키며 지표를 계산한다.
    """
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    n = require_equal_lengths(y_true=y, scores=s)
    ok = np.isfinite(s)
    # 이미 결정된 window는 그대로 사용하고, 값이 없을 때만 GT 길이로 결정한다.
    vus_window = int(sliding_window or 0)
    if vus_window <= 0:
        vus_window = resolve_vus_window(y)
    # 유효 score가 있는 시점에 정상과 이상이 모두 있어야 두 유형을 비교할 수 있다.
    # 한 유형만 있거나 유효 score가 없으면 VUS 계열 지표는 미정의로 처리한다.
    valid_labels = y[ok]
    if not np.any(valid_labels == 0) or not np.any(valid_labels == 1):
        return {
            "vus_pr": None,
            "auc_pr": None,
            "r_auc_pr": None,
            "vus_roc": None,
            "vus_window": vus_window,
        }
    from vus.metrics import get_metrics

    # GT와 score는 같은 시점끼리 대응하므로 NaN이나 ±inf인 score도 삭제하지 않는다.
    # 삭제하는 대신 유효한 score로 채워 원래 배열의 길이와 시간 순서를 유지한다.
    # 예: s  = [NaN, NaN, 0.2, NaN, 0.8, inf]
    #     s2 = [0.2, 0.2, 0.2, 0.2, 0.8, 0.8]
    # 원본 score가 바뀌지 않도록 VUS 평가용 복사본을 만든다.
    s2 = s.copy()

    # ok는 유효한 score에만 True인 배열이다. 모두 True이면 값을 채울 필요가 없다.
    if not ok.all():
        # 유효한 score의 인덱스를 구하고, 그중 첫 번째 인덱스를 찾는다.
        # 위 예시에서는 finite_idx = [2, 4], first = 2이다.
        finite_idx = np.flatnonzero(ok)
        first = int(finite_idx[0])

        # 최초 유효 score 앞에는 참고할 이전 값이 없으므로 최초 유효값으로 채운다.
        # 위 예시에서는 인덱스 0, 1에 s2[2]의 값인 0.2를 넣는다.
        s2[:first] = s2[first]

        # 최초 유효 score 다음부터 끝까지 순회하며 NaN이나 ±inf를 직전 값으로 채운다.
        # 연속해서 유효하지 않은 값이 나타나더라도 앞에서 채운 값이 다음 시점에 이어진다.
        for i in range(first + 1, n):
            if not np.isfinite(s2[i]):
                s2[i] = s2[i - 1]
    # VUS 입력 score를 [0, 1]로 min-max 정규화한다. 상수 score는 모두 0으로 둔다.
    # 이 정규화는 VUS 계산용 복사본에만 적용되며 원래 score와 운영 threshold는 바뀌지 않는다.
    lo, hi = float(np.min(s2)), float(np.max(s2))
    if hi > lo:
        s2 = (s2 - lo) / (hi - lo)
    else:
        s2 = np.zeros_like(s2)
    # get_metrics()는 공식 VUS 패키지에서 제공하는 평가 함수이다.
    # 여러 score threshold에서 Precision, Recall, TPR, FPR 등을 계산하여
    # 일반 AUC, Range-AUC, VUS 등 다양한 평가 지표를 딕셔너리로 반환한다.
    # VUS는 threshold뿐 아니라 tolerance window도 0부터 vus_window까지 변화시키며
    # 각 window에서 계산한 Range-AUC를 평균하여 구한다.
    try:
        res = get_metrics(
            s2,                       # [0, 1]로 정규화한 anomaly score (클수록 이상)
            y.astype(int),            # 시점별 GT label (0: 정상, 1: 이상)
            metric="all",             # 패키지가 제공하는 모든 평가 지표 계산
            slidingWindow=vus_window, # Range-AUC의 window 길이 및 VUS의 최대 window 길이(point 단위)
        )
    except Exception:
        # 패키지가 계산하지 못한 지표는 None으로 기록한다.
        return {
            "vus_pr": None,
            "auc_pr": None,
            "r_auc_pr": None,
            "vus_roc": None,
            "vus_window": vus_window,
        }
    return {
        "vus_pr": _f(res.get("VUS_PR")),
        "auc_pr": _f(res.get("AUC_PR")),
        "r_auc_pr": _f(res.get("R_AUC_PR")),
        "vus_roc": _f(res.get("VUS_ROC")),  # VUS-ROC은 보조 지표로만 사용한다.
        "vus_window": vus_window,
    }


def _f(v: Any) -> float | None:
    """패키지 반환값을 float로 통일하고 변환 불가 또는 NaN이면 None으로 처리한다."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if np.isnan(x):
        return None
    return x


def evaluation_input_signature(y_true: np.ndarray, scores: np.ndarray) -> str:
    """GT와 anomaly score를 하나의 SHA-256 해시값으로 표현한다.

    기존 평가 결과를 저장할 때 이 해시값도 함께 저장한다.
    재평가 시 현재 해시값과 비교하여 GT 또는 score가 변경되었는지 확인한다.
    해시값과 VUS window 등 재사용 조건이 같으면 기존 VUS 결과를 재사용할 수 있다.
    """
    # 입력 배열의 자료형을 각각 bool과 float64로 통일하고 1차원으로 변환한다.
    # 예: GT [0, 1]과 [False, True]를 같은 bool 배열로 취급한다.
    y = np.asarray(y_true, dtype=bool).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    require_equal_lengths(y_true=y, scores=s)

    # SHA-256 해시 객체를 생성한다.
    digest = sha256()
    # tobytes()는 배열의 값을 저장된 순서대로 바이트로 변환한다.
    # update()를 연속으로 호출하면 GT의 바이트 뒤에 score의 바이트가 이어져
    # 두 배열의 값을 하나의 해시를 계산하는 데 사용한다.
    digest.update(y.tobytes())
    digest.update(s.tobytes())

    # 최종 256비트 해시값을 64자리의 16진수 문자열로 반환한다.
    return digest.hexdigest()


def evaluation_slice(finite: np.ndarray) -> slice:
    """유효 score의 boolean mask에서 초기 warm-up을 제외할 범위를 정한다.

    window를 구성할 과거 데이터가 부족한 초기 warm-up 구간의 score는 NaN이다.
    np.isfinite(scores)를 적용하면 NaN은 False, 유효 score는 True가 된다.
    첫 True 이전의 구간만 평가에서 제외하며, 중간의 False는 시간축 유지를 위해 남겨 둔다.
    유효 score가 하나도 없으면 전체 범위를 반환한다.
    """
    # np.flatnonzero(): True인 위치의 인덱스를 1차원 배열로 반환한다.
    # 예: finite = [False, False, True, True] → indices = [2, 3].
    indices = np.flatnonzero(finite)
    # slice(2, None)은 인덱스 2부터 배열 끝까지 선택한다.
    # GT와 score에 같은 slice를 적용하여 초기 warm-up만 제외한다.
    return slice(int(indices[0]) if indices.size else 0, None)


def evaluate_valid(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    *,
    vus_window: int | None = None,
    sample_minutes: float = SAMPLE_MINUTES,
) -> dict[str, Any]:
    """한 사업자의 하나의 평가 split에 대해 논문에서 필요한 전체 metric 묶음을 계산한다.

    scores는 값이 클수록 이상에 가까운 점수이며,
    현재 binary prediction은 score > threshold일 때 anomaly로 판단한다.
    """
    y = np.asarray(y_true, dtype=bool).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    n = require_equal_lengths(y_true=y, scores=scores)
    # NaN/±inf는 window warm-up 또는 수치 계산에서 발생할 수 있다.
    # 유효한 score에만 threshold를 적용하고 나머지 위치는 False로 유지한다.
    ok = np.isfinite(scores)
    pred = np.zeros(n, dtype=bool)
    pred[ok] = scores[ok] > float(threshold)

    # RoCA 등 window 기반 모델의 초기 warm-up은 score가 없어 평가에서 제외한다.
    # 점수, GT, 예측 mask에 반드시 동일한 구간을 적용한다.
    region = evaluation_slice(ok)
    y_e, pred_e, s_e = y[region], pred[region], scores[region]

    # Threshold 기반 탐지 성능과 threshold-independent score 순위 성능을 각각 평가한다.
    binary = binary_metrics(y_e, pred_e, sample_minutes=sample_minutes)
    vus = vus_pr(y_e, s_e, sliding_window=vus_window)
    ap = pr_auc(y_e, s_e)
    # 모델이 놓친 GT event와 전체 score 분포를 추가로 진단한다.
    score_diag = score_distribution(s_e, threshold)
    event_diag = event_score_diagnostics(y_e, s_e, threshold)

    return {
        "primary": {"vus_pr": vus.get("vus_pr")},
        **binary,
        # PR-AUC는 AP 결과를 우선하고, 미정의이면 VUS 패키지의 AUC-PR을 사용한다.
        "pr_auc": ap if ap is not None else vus.get("auc_pr"),
        "vus": vus,
        "vus_window": vus.get("vus_window"),
        "score_distribution": score_diag,
        "event_score_diagnostics": event_diag,
        "threshold": float(threshold),
        "evaluation_input_signature": evaluation_input_signature(y, scores),
        "n_eval": int(len(y_e)),
        "n_pred_points": int(pred_e.sum()),
    }
