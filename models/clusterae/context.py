"""TRAIN-only temporal context discovery 로직.

하루 288개 5분 slot의 robust profile을 만들고,
연속성 제약이 있는 Dynamic Programming 분할과 silhouette로 K를 선택한다.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

from core.features import SAMPLE_MINUTES, SLOTS_PER_HOUR, SLOTS_PER_DAY, fit_robust_scaler
from models.config import MIN_CONTEXT_COUNT


def slot_label(slot: int) -> str:
    """0~287의 5분 slot 번호를 HH:MM 문자열로 변환한다."""
    hour = int(slot) // SLOTS_PER_HOUR
    minute = (int(slot) % SLOTS_PER_HOUR) * int(SAMPLE_MINUTES)
    return f"{hour:02d}:{minute:02d}"


def build_train_slot_profiles(
    train_raw: np.ndarray,
    train_slots: np.ndarray,
    *,
    use_mad: bool,
) -> dict[str, Any]:
    """TRAIN만 사용해 하루의 각 5분 slot에 대한 robust profile을 만든다.

    먼저 TRAIN raw feature를 RobustScaler로 변환한 뒤,
    같은 slot에 속한 여러 날짜의 값을 median과 선택적으로 MAD로 요약한다.
    TRAIN에 특정 slot이 하나도 없으면 validation/test를 참고하지 않고,
    시계방향 거리상 가장 가까운 TRAIN 관측 slot의 profile을 복사한다.
    """
    # counter = raw의 M### feature. 지표마다 숫자 단위·크기가 크게 다르다.
    # 스케일 없이 거리를 재면 값이 큰 counter가 slot 간 유사도를 거의 독점한다.
    # 그래서 clustering 전에 RobustScaler로 feature별 크기를 맞춘다.
    clustering_input_scaler = fit_robust_scaler(train_raw)
    train_scaled = clustering_input_scaler.transform(train_raw)

    observed_slots = np.unique(train_slots).astype(int)
    if observed_slots.size == 0:
        raise RuntimeError("관측된 TRAIN 시간 slot이 없습니다")

    observed_profiles: dict[int, np.ndarray] = {}
    observed_counts: dict[int, int] = {}

    # 같은 시각(예: 매일 09:00)에 기록된 TRAIN 행들을 묶는다. 날짜 순서를 학습하는 과정은 아니다.
    for slot in observed_slots:
        # train_slots == slot: 해당 slot이면 True, 아니면 False인 1차원 bool 마스크.
        # train_scaled[마스크]: True인 행만 모은 2차원 배열.
        #   → block shape = (그 slot에서 관측된 날짜/행 수, F)
        # median profile은 (F,), MAD까지 붙이면 (2F,)이다.
        block = train_scaled[train_slots == slot]
        med = np.median(block, axis=0)
        if use_mad:
            mad = np.median(np.abs(block - med), axis=0)
            profile = np.concatenate([med, mad], axis=0)
        else:
            profile = med
        observed_profiles[int(slot)] = profile.astype(np.float64)
        observed_counts[int(slot)] = int(len(block))

    all_slots = np.arange(SLOTS_PER_DAY, dtype=int)
    missing_slots: list[int] = []
    profiles: list[np.ndarray] = []
    counts: list[int] = []

    # 완성할 slot profile은 하루 288개의 고정 길이 표이다.
    for slot in all_slots:
        if int(slot) in observed_profiles:
            profiles.append(observed_profiles[int(slot)])
            counts.append(observed_counts[int(slot)])
            continue

        missing_slots.append(int(slot))
        # TRAIN에 이 slot이 없으면, 관측된 slot 중 원형 거리가 가장 가까운 것의 profile을 복사한다.
        # 원형 거리: min(|a-b|, 288-|a-b|)  (자정 경계도 이웃으로 취급)
        #
        # observed_slots와 circular는 같은 길이·같은 순서의 짝이다.
        #   예: 빈 slot=0, observed_slots=[2, 10, 287]
        #   |2-0|,|10-0|,|287-0| → [2, 10, 287]
        #   288-|·|            → [286, 278, 1]
        #   circular=minimum   → [2, 10, 1]   ← 관측 slot별 원형 거리
        # np.argmin(circular) → 2  (거리 1이 가장 작음 = 배열의 2번 위치)
        # observed_slots[2]   → 287  (= nearest_slot, 실제 slot 번호)
        circular = np.minimum(
            np.abs(observed_slots - slot),
            SLOTS_PER_DAY - np.abs(observed_slots - slot),
        )
        nearest_slot = int(observed_slots[int(np.argmin(circular))])
        profiles.append(observed_profiles[nearest_slot].copy())
        counts.append(0)

    # profiles: slot마다 길이 F(또는 2F)인 1차원 profile 288개.
    # np.vstack: 그걸 행으로 쌓아 (288, F 또는 2F) 행렬로 만든다.
    #   행=slot(0~287), 열=profile 차원(median[, MAD]).
    #
    # 스케일을 두 번 하는 이유 (대상이 다른 행렬이다):
    #   1) 앞의 input_scaler: raw TRAIN (n_train, F)의 counter 열 크기 맞춤
    #      → 같은 slot의 여러 날짜 값을 median/MAD로 요약하기 전 단계
    #   2) 여기 profile_scaler: 요약 결과인 (288, F 또는 2F) 행렬의 열 크기 맞춤
    #      → slot 간 SSE/silhouette 거리를 위한 단계
    # median만 써도, slot 요약 후 열별 분포 스케일이 다시 달라질 수 있다.
    # MAD를 붙이면 앞 F열(중앙값)과 뒤 F열(변동성)의 크기·의미가 더 달라지므로
    # 거리 계산 전에 profile 행렬을 한 번 더 열별로 맞춘다.
    profile_matrix = np.vstack(profiles)
    profile_scaler = fit_robust_scaler(profile_matrix)
    profile_matrix_scaled = profile_scaler.transform(profile_matrix)

    return {
        "slots": all_slots,
        "observed_slots": observed_slots,
        "missing_slots": missing_slots,
        "profiles": profile_matrix,
        "profiles_scaled": profile_matrix_scaled,
        "slot_counts": np.asarray(counts, dtype=int),
        "input_scaler": clustering_input_scaler,
        "profile_scaler": profile_scaler,
    }


def build_segment_cost_matrix(
    x: np.ndarray,
    *,
    min_segment_slots: int,
) -> np.ndarray:
    """모든 연속 시간구간 [start, end)에 대해 구간 내부 SSE cost를 계산한다."""
    n, _d = x.shape
    m = int(min_segment_slots)
    # cost는 (n+1)×(n+1) 표. 인덱스는 slot 번호가 아니라 "경계 위치" 0..n 이다.
    #   예: n=288이면 경계 0,1,...,288 → 구간 [a,b)는 slot a,a+1,...,b-1.
    # cost[a,b] = 그 구간 profile들의 평균(중심)으로부터의 제곱거리 합(SSE).
    #   값이 작을수록 그 구간을 한 context로 묶기 좋다.
    # 처음엔 전부 inf로 두고, 아래에서 길이 >= m 인 (a,b)만 유한 SSE로 채운다.
    #   길이 < m 이거나 a>=b 인 칸은 inf로 남아 "쓸 수 없는 구간"이 된다.
    cost = np.full((n + 1, n + 1), np.inf, dtype=np.float64)

    # 구간 SSE를 빠르게 쓰기 위한 누적합(prefix). 매번 slot을 다시 더하지 않는다.
    # 앞에 0을 붙여 인덱스를 맞춘다: cum_sum[0]=0, cum_sum[1]=x[0], cum_sum[2]=x[0]+x[1], ...
    #   즉 cum_sum[i] = x[0] + ... + x[i-1]  (처음 i개 행의 벡터 합)
    #   따라서 cum_sum[b] - cum_sum[a] = x[a] + ... + x[b-1]  → 구간 [a,b) 합
    # cum_sq도 같은 방식: cum_sq[i] = ||x[0]||² + ... + ||x[i-1]||²
    #   cum_sq[b] - cum_sq[a] = 구간 [a,b) 의 sum(||x||²)
    # shape 차이:
    #   cum_sum: (n+1, D) — 각 slot이 D차원 벡터라 차원별 합을 유지 (D=F 또는 2F)
    #   cum_sq:  (n+1,)   — slot마다 ||x||²는 스칼라 하나라 1차원 누적합
    # 아래 SSE 계산에 이 두 값을 쓴다.
    cum_sum = np.vstack(
        [np.zeros((1, x.shape[1]), dtype=np.float64), np.cumsum(x, axis=0)]
    )
    cum_sq = np.concatenate(
        [[0.0], np.cumsum(np.sum(x * x, axis=1), dtype=np.float64)]
    )

    for start in range(n):
        ends = np.arange(start + m, n + 1, dtype=int)
        if ends.size == 0:
            continue
        sums = cum_sum[ends] - cum_sum[start]
        # lengths: 각 끝점 end에 대해 구간 [start, end)의 slot 개수 = end - start.
        #   ends = [start+m, start+m+1, ..., n] 이므로
        #   lengths = [m, m+1, ..., n-start]  (최소 길이 m부터 하루 끝까지)
        #   예: start=10, m=3, n=288 → lengths = [3, 4, 5, ..., 278]
        lengths = (ends - start).astype(np.float64)
        # SSE(Sum of Squared Errors): 구간 안 profile들이 평균(중심)에서 얼마나 흩어졌는지.
        #   sum_i ||x_i - mean||² = sum(||x_i||²) - ||합||² / 길이
        # 값이 작을수록 그 구간을 한 context로 묶기 좋다. 끝점마다 벡터로 한꺼번에 계산한다.
        # sums shape: (끝점 개수, D). sums*sums도 동일.
        # np.sum(..., axis=1): 열(D, feature) 방향으로 더해 각 끝점의 ||합||² 스칼라를 만든다.
        #   → 결과 shape (끝점 개수,) 예: [||합_e1||², ||합_e2||², ...]
        # lengths도 (끝점 개수,)라서 원소별 나눗셈이 된다.
        # shape (E = 끝점 개수):
        #   cum_sq[ends]  → (E,)  ends로 여러 칸을 한 번에 고름
        #   cum_sq[start] → 스칼라  (start는 int 하나)
        #   (E,) - 스칼라     → 브로드캐스트로 (E,)  (각 끝점에서 같은 start 누적합을 뺌)
        #   np.sum(...)/lengths → (E,)
        #   최종 sse          → (E,)  끝점마다 SSE 하나
        sse = (
            cum_sq[ends]
            - cum_sq[start]
            - np.sum(sums * sums, axis=1) / lengths
        )
        # 부동소수점 오차로 이론상 0인 SSE가 약간 음수가 되는 경우를 보정한다.
        cost[start, ends] = np.maximum(sse, 0.0)

    return cost


def optimal_contiguous_partition(
    cost: np.ndarray,
    *,
    k: int,
    min_segment_slots: int,
) -> tuple[np.ndarray, list[int], float]:
    """00:00~23:55의 288개 slot을 정확히 K개의 연속 구간으로 나눌 때 전체 SSE가 최소인 분할을 찾는다."""
    n = cost.shape[0] - 1
    m = int(min_segment_slots)

    # 각 context는 최소 m slot이므로 K개를 만들려면 최소 k*m slot이 필요하다.
    # k*m > n 이면 하루 길이가 모자라 연속 분할이 불가능하다 (max_feasible_k = n//m 과 동일).
    if k < 1 or k * m > n:
        raise ValueError(
            f"K={k} 분할이 불가능합니다 (n_slots={n}, min_segment_slots={m})"
        )

    # DP는 하루를 00:00부터 순서대로 채워 나간다 (왼쪽→오른쪽).
    # 표 크기 (k+1, n+1). 행=구간 개수 seg(0..k), 열=j(0..n).
    # j는 "하루 전체가 아니라, 시작부터 경계 j까지만 본 상태"를 뜻한다.
    #   즉 아직 slot j..n-1은 이 칸의 문제에 포함하지 않는다.
    # dp[seg, j]: slot [0, j) = 0..j-1 만으로 정확히 seg개 context를 만들 때 최소 총 SSE.
    #   예: dp[2, 100] = slot 0..99만 가지고 2구간으로 나눈 최적 비용
    # prev[seg, j]: 그 해에서 seg번째(마지막) 구간의 시작 경계 a. 구간은 [a, j).
    #   [0, a) 쪽 최적은 dp[seg-1, a]에 이미 있다. 경계 복원 때 prev를 역추적한다.
    dp = np.full((k + 1, n + 1), np.inf, dtype=np.float64)
    prev = np.full((k + 1, n + 1), -1, dtype=np.int32)
    # 기저 조건: slot 0개 + 구간 0개 → 비용 0. 그 외 (0개 slot에 구간>0 등)는 inf로 둔다.
    dp[0, 0] = 0.0

    # --- 왜 이 루프가 전역 최적(최소 총 SSE)을 보장하는가 ---
    # 목표는 하루 [0,n)를 정확히 K개 연속 구간으로 나누되, 구간 SSE 합을 최소화하는 것이다.
    # 최적 분할의 마지막 구간이 [a*, n)라면, 앞 [0,a*)도 반드시 (K-1)개 구간의 최적이어야 한다.
    #   (앞이 최적이 아니면 앞만 더 싸게 바꿔 전체도 더 싸지므로 모순.)
    # 그래서 작은 문제부터 쌓는다:
    #   dp[seg, end] = min_a  dp[seg-1, a] + cost[a, end]
    # seg=1..K, end를 가능한 범위에서 모두 채우면, 마지막에 dp[K, n]이
    # "전체 + K구간" 최적 비용이 된다. (전형적인 구간 분할 DP / 최적 부분구조)
    #
    # 루프 안의 end는 매 칸마다 바뀐다. 하루 전체의 끝 n에 고정된 게 아니다.
    # 다만 seg=K일 때만 j_max=n 이 되어 end가 n까지 가고, 그때 dp[K, n]이 채워진다.
    # (seg < K이면 뒤에 남은 구간 자리 때문에 j_max < n → end가 n에 못 미침.)
    #
    # seg: 지금부터 "정확히 seg개 context"로 나눈 상태를 채운다 (1..k).
    for seg in range(1, k + 1):
        # 이 seg개로 [0, end)를 덮으려면 end는 최소 seg*m.
        # 뒤에 아직 (k-seg)개 구간이 남으므로, 끝에 최소 (k-seg)*m slot을 남겨 end ≤ n-(k-seg)*m.
        #   seg=K → (k-seg)=0 → j_max=n  → end가 n까지 (하루 전체 칸을 채움)
        #   seg=1, K=4, m=6, n=288 → j_max=288-18=270 등 (아직 뒤에 3구간 자리 확보)
        j_min = seg * m
        j_max = n - (k - seg) * m

        for end in range(j_min, j_max + 1):
            # dp[seg, end]를 채울 때, [0, end)를 seg개로 나눈다고 보면
            #   앞 seg-1개 구간: [0, a)
            #   마지막(seg번째) 구간: [a, end)
            # 이므로 "마지막"은 하루 전체의 끝이 아니라, 지금 보고 있는 prefix [0, end) 안에서의 마지막이다.
            # end==n 이고 seg==K일 때만 이 "마지막"이 하루 전체의 마지막 구간이 된다.
            # a(=starts) 후보 범위: 앞쪽도 각 ≥m, 마지막도 ≥m → a ∈ [(seg-1)*m, end-m].
            start_min = (seg - 1) * m
            start_max = end - m
            starts = np.arange(start_min, start_max + 1, dtype=int)
            # 후보 a(=starts)마다 총비용 = 앞쪽 최적 + 마지막 구간 비용.
            #   values[i] = dp[seg-1, starts[i]] + cost[starts[i], end]
            # values와 starts는 같은 길이·같은 순서의 짝이다.
            #   예: starts=[6,7,8], values=[12.0, 10.5, 11.2]
            # np.argmin(values) → values 안에서 최솟값의 위치(인덱스).
            #   예: 1 → starts[1]=7 이 최선의 마지막 구간 시작 a.
            # best_value는 그 때의 총 SSE → dp[seg, end]에 저장.
            values = dp[seg - 1, starts] + cost[starts, end]
            best_pos = int(np.argmin(values))
            best_start = int(starts[best_pos])
            best_value = float(values[best_pos])

            if np.isfinite(best_value):
                dp[seg, end] = best_value
                prev[seg, end] = best_start

    # 루프가 끝난 뒤 우리가 실제로 쓰는 답은 오직 dp[k, n] (end=n, seg=K).
    #   = 하루 전체 [0, n)를 정확히 K구간으로 나눈 최소 총 SSE.
    # 여전히 inf면, 허용되는 연속 분할 경로를 하나도 못 찾은 것이다
    #   (예: 최소 길이 제약 때문에 모든 후보가 막힘). 경계를 역추적할 수 없어 중단한다.
    if not np.isfinite(dp[k, n]):
        raise RuntimeError(f"K={k} 연속 분할을 구성하지 못했습니다")

    # 경계 복원도 end=n에서 시작한다 (하루의 오른쪽 끝).
    # prev[seg, end] = 그 칸에서 고른 마지막 구간의 시작 a → 구간 [a, end).
    # 그다음 end←a 로 한 칸 왼쪽으로 옮겨 seg-1개를 복원한다. 끝까지 가면 0..n 경계가 모인다.
    boundaries = [n]
    end = n
    for seg in range(k, 0, -1):
        start = int(prev[seg, end])
        if start < 0:
            raise RuntimeError(f"DP 역추적이 잘못되었습니다 (K={k}, 구간={seg})")
        boundaries.append(start)
        end = start
    boundaries = sorted(boundaries)

    # 각 연속 구간에 0부터 context ID를 부여한다. 같은 context의 slot은 서로 연속이다.
    labels = np.empty(n, dtype=np.int16)
    for context_id, (a, b) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        labels[a:b] = context_id

    return labels, boundaries, float(dp[k, n])


def fit_context_segmentation(
    slot_info: dict[str, Any],
    cfg: Any,
) -> dict[str, Any]:
    """TRAIN slot profile만 사용해 K개의 연속 temporal context를 찾는다."""
    # x shape: (288, F) 또는 MAD 사용 시 (288, 2F). 행=slot, 열=스케일된 profile 차원.
    x = np.asarray(slot_info["profiles_scaled"], dtype=np.float64)
    n_slots = len(x)

    if n_slots != SLOTS_PER_DAY:
        raise RuntimeError(f"하루 slot은 {SLOTS_PER_DAY}개여야 합니다 (실제={n_slots})")

    m = int(cfg.min_segment_slots)
    if m < 1:
        raise RuntimeError("min_segment_slots는 1 이상이어야 합니다")

    # 각 context는 최소 m개 slot이어야 하므로, K의 이론상 최댓값은 floor(288/m).
    #   예: m=3이면 288//3=96 → context를 96개보다 많이 둘 수 없다.
    # // 는 정수 나눗셈(내림).
    max_feasible_k = n_slots // m

    # K가 명시되면 한 후보만 평가하고, 아니면 허용 범위 내 여러 K를 평가한다.
    if cfg.k > 0:
        candidate_ks = [int(cfg.k)]
    else:
        lower = max(int(cfg.k_min), MIN_CONTEXT_COUNT)
        upper = min(int(cfg.k_max), max_feasible_k, n_slots - 1)
        if lower > upper:
            raise RuntimeError(
                f"K 범위가 잘못되었습니다: {lower}..{upper} "
                f"(min_segment_slots={m})"
            )
        candidate_ks = list(range(lower, upper + 1))

    # cost[a,b] = slot 구간 [a,b)를 "한 context"로 묶을 때의 SSE(내부 흩어짐).
    #   짧아서 허용되지 않는 구간(길이 < m)은 inf.
    # 이 표는 "구간 하나"의 비용만 담으므로 K(몇 개로 나눌지)와 무관하다.
    # 아래에서 K=2,3,...마다 DP로 최적 경계를 찾을 때 같은 cost를 반복 사용한다.
    # (K마다 cost를 다시 만들 필요가 없다.)
    cost = build_segment_cost_matrix(
        x,
        min_segment_slots=m,
    )

    # 같은 K 후보를 두 리스트에 나눠 담는다. 필터링 차이는 없고(둘 다 성공한 K 전부),
    # 용도·형태만 다르다.
    # candidates: 점수·요약만 담은 dict. 나중에 candidate_scores로 그대로 반환(기록/비교용).
    # accepted:  실제 분할 결과(labels, boundaries)까지 든 튜플. 여기서 best K를 고르고
    #            최종 slot_to_context / segments를 만들 때 쓴다.
    candidates: list[dict[str, Any]] = []
    accepted: list[tuple[float, int, np.ndarray, list[int], float]] = []

    for k in candidate_ks:
        if k < MIN_CONTEXT_COUNT or k > max_feasible_k:
            continue

        labels, boundaries, within_sse = optimal_contiguous_partition(
            cost,
            k=int(k),
            min_segment_slots=m,
        )

        # silhouette는 구간 내부 거리와 다른 구간까지의 거리의 상대적 크기를 비교한다.
        # np.bincount(labels, minlength=k):
        #   labels  = 길이 n의 context ID 배열 (값 0..k-1). 각 원소는 "그 slot이 속한 context".
        #   minlength = 결과 배열의 최소 길이. 어떤 ID가 labels에 한 번도 없어도
        #     sizes[id]=0 칸을 남겨 길이를 항상 k로 맞춘다 (빈 구간 누락 방지).
        #   반환 sizes[i] = (labels == i)인 slot 개수 = context i의 구간 길이.
        #   예: labels=[0,0,0,1,1,2,...], k=3 → sizes ≈ [길이0, 길이1, 길이2]
        # 아래에서 sizes.min()/max()로 최단·최장 구간 길이를 보고,
        # 모든 구간이 최소 길이 m 이상인지(meets_min_length) 판정한다.
        sizes = np.bincount(labels, minlength=int(k))
        sil = float(silhouette_score(x, labels, metric="euclidean"))

        row = {
            "k": int(k),
            "silhouette": sil,
            "within_sse": float(within_sse),
            "min_segment_slots": int(sizes.min()),
            "max_segment_slots": int(sizes.max()),
            "boundaries": [int(v) for v in boundaries],
            # True면 모든 context 구간 길이가 m 이상 (최소 길이 조건을 만족).
            "meets_min_length": bool(int(sizes.min()) >= m),
        }
        # 요약 기록용 (labels 배열은 넣지 않음).
        candidates.append(row)
        # 선택용: (silhouette, k, labels, boundaries, within_sse).
        # labels.copy()는 이후 k 루프에서 labels를 덮어써도 이 후보 결과가 안 바뀌게 복사.
        accepted.append(
            (sil, int(k), labels.copy(), list(boundaries), float(within_sse))
        )

    if not accepted:
        raise RuntimeError("가능한 연속 K 분할이 없습니다")

    # 여러 K 후보 중 하나를 고른다.
    # accepted 한 원소 = (silhouette, k, labels, boundaries, within_sse)
    #   item[0] = silhouette, item[1] = k
    #
    # --k로 K를 고정한 경우:
    #   candidate_ks = [그 K] 하나 → 루프도 한 번 → accepted 원소도 하나.
    #   아래 sort는 실질적으로 아무 일도 없고, accepted[0]이 곧 그 분할이다.
    # --k를 안 준 경우(자동):
    #   accepted에 k_min..k_max 후보가 여러 개 들어 있고, silhouette 최댓값을 고른다.
    #
    # sort의 key=lambda item: (-item[0], item[1]) 의미:
    #   1순위: silhouette가 큰 쪽이 앞 (오름차순 sort이므로 -를 붙여 "큰 값이 작아지게" 함)
    #   2순위: silhouette가 같으면 k가 작은 쪽이 앞 (단순한 분할 선호)
    # 정렬 후 accepted[0]이 최종 선택.
    accepted.sort(key=lambda item: (-item[0], item[1]))
    best_sil, selected_k, labels, boundaries, within_sse = accepted[0]

    segments: list[dict[str, Any]] = []
    for context_id, (a, b) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        segments.append(
            {
                "context_id": int(context_id),
                "start_slot": int(a),
                "end_slot": int(b - 1),
                "start": slot_label(int(a)),
                "end": slot_label(int(b - 1)),
                "n_slots": int(b - a),
            }
        )

    return {
        "selected_k": int(selected_k),
        "selected_silhouette": float(best_sil),
        "selected_within_sse": float(within_sse),
        "slot_to_context": labels.astype(np.int16),
        "segments": segments,
        "boundaries": [int(v) for v in boundaries],
        "missing_slots": list(slot_info.get("missing_slots") or []),
        "candidate_scores": sorted(candidates, key=lambda r: r["k"]),
    }


def context_ids_from_slots(
    slots: np.ndarray,
    slot_to_context: np.ndarray,
) -> np.ndarray:
    """샘플마다의 slot 번호를, TRAIN에서 정한 context ID로 바꾼다.

    slots: 길이 = 샘플 수. 각 원소는 그 행의 5분 시각 번호 (0~287).
      예: 00:00 → 0, 09:00 → 108, 23:55 → 287.
      TRAIN/VALID/TEST 모두 같은 형식의 배열이 들어온다 (prep["train_slots"] 등).

    slot_to_context: 길이 = 288. 인덱스 = slot 번호, 값 = context ID.
      fit_context_segmentation이 만든 labels와 같은 표.
      예: K=3, 경계가 [0, 72, 180, 288]이면
        slot 0..71   → context 0
        slot 72..179 → context 1
        slot 180..287 → context 2
        즉 slot_to_context[0]=0, slot_to_context[108]=1, slot_to_context[200]=2.
    """
    # numpy 고급 인덱싱: 길이 N인 slots로 길이 288 표를 한꺼번에 조회한다.
    #   slots            = [0, 0, 108, 200]
    #   slot_to_context  = 위 예
    #   결과             = [0, 0, 1, 2]   # 길이 = 샘플 수
    # 같은 시각이면 날짜·split이 달라도 항상 같은 context ID가 나온다.
    # TRAIN에서 만든 표를 VALID/TEST에도 그대로 적용한다.
    return slot_to_context[np.asarray(slots, dtype=int)].astype(np.int16)
