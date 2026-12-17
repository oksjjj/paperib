"""논문 실험에서 공통으로 사용하는 사업자 목록과 feature 정의."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

# 원본 시계열의 고정 관측 간격(분). FA/day 및 탐지 지연시간 환산에 사용한다.
SAMPLE_MINUTES: float = 5.0
MINUTES_PER_HOUR = 60
HOURS_PER_DAY = 24
MINUTES_PER_DAY = MINUTES_PER_HOUR * HOURS_PER_DAY
SLOTS_PER_HOUR = int(MINUTES_PER_HOUR / SAMPLE_MINUTES)
SLOTS_PER_DAY = HOURS_PER_DAY * SLOTS_PER_HOUR

# 논문 평가 대상 10개 사업자. 순서는 결과 표와 UI에서도 공통으로 사용한다.
PAPER_PLMNS: tuple[str, ...] = (
    "P0480",
    "P0714",
    "P1888",
    "P0975",
    "P2309",
    "P1921",
    "P1575",
    "P0139",
    "P2291",
    "P0110",
)

# 전문가가 실제 anomaly 판단에 사용하는 11개 core counter.
# 모델 입력 순서도 이 순서를 그대로 사용한다.
CORE_FEATURES: tuple[str, ...] = (
    "M971",
    "M185",
    "M855",
    "M965",
    "M162",
    "M843",
    "M430",
    "M874",
    "M037",
    "M419",
    "M618",
)

def metric_columns(df: pd.DataFrame) -> list[str]:
    """DataFrame에 실제로 존재하는 11개 core feature를 고정 순서대로 반환한다."""
    present = set(df.columns)
    return [c for c in CORE_FEATURES if c in present]


def local_slot_ids(local_times: pd.Series) -> np.ndarray:
    """로컬 시각 Series의 각 행을 5분 단위 slot 번호(0~287)로 변환한다."""
    # local_times: 시각 하나가 아니라 timezone이 반영된 Timestamp들의 Series.
    hour = local_times.dt.hour.to_numpy(dtype=np.int16)
    minute = local_times.dt.minute.to_numpy(dtype=np.int16)
    return (hour * SLOTS_PER_HOUR + minute // int(SAMPLE_MINUTES)).astype(np.int16)


def time_features(local_times: pd.Series) -> np.ndarray:
    """하루 288개 slot을 sin/cos 시간 조건으로 변환한다."""
    angle = 2 * np.pi * local_slot_ids(local_times).astype(np.float64) / SLOTS_PER_DAY
    return np.column_stack((np.sin(angle), np.cos(angle))).astype(np.float32)



def fit_robust_scaler(x: np.ndarray) -> RobustScaler:
    """자체 모델의 feature별 median/IQR 스케일러를 TRAIN 배열에 fit한다."""
    # x shape: (n_samples, n_features). 예: TRAIN 행 × M### 열, 또는 slot × profile 차원.
    # 스케일은 열(feature) 방향이다. 각 열마다 median/IQR을 따로 구해
    #   (x[:, j] - median_j) / IQR_j 로 변환한다. 행(샘플)끼리는 섞지 않는다.
    # with_centering=True: 각 열에서 중앙값(median)을 빼 중심을 0 근처로 맞춘다.
    # with_scaling=True: 아래 quantile_range로 구한 IQR로 나눠 열별 크기를 맞춘다.
    # quantile_range=(25, 75): 25%~75% 구간(IQR)을 스케일로 쓴다.
    #   평균/표준편차보다 이상치에 덜 민감하다.
    # .fit(x): 위 통계를 x의 각 열에서 추정해 스케일러에 저장한다.
    return RobustScaler(
        with_centering=True,
        with_scaling=True,
        quantile_range=(25.0, 75.0),
    ).fit(x)
