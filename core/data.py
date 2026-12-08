"""UI와 독립적인 연구용 데이터 로딩, 시간순 분할, 스케일링 유틸리티.

이 파일은 모델 학습·평가·UI가 함께 사용하는 데이터 접근의 canonical 공통 계층이다.
raw CSV 로딩, cache 조회, 시간순 분할과 모델용 전처리만 제공한다.
순위 계산 및 cache 관리 기능은 core/cache.py, 화면 경계 계산은 ui/tool.py에 둔다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from core.features import metric_columns
from core.labels import human_anomaly_mask, load_labels

REPO = Path(__file__).resolve().parents[1]
IB_DATA_DIR = REPO / "data" / "ib_data"
DATA_DIR = IB_DATA_DIR / "raw"
CACHE_DIR = IB_DATA_DIR / "cache"
LABEL_DIR = IB_DATA_DIR / "labels"

DEFAULT_WINDOW = 100
DEFAULT_TRAIN_RATIO = 0.6
DEFAULT_VALID_RATIO = 0.2


def data_signature(data_dir: Path = DATA_DIR) -> tuple[tuple[str, int, int], ...]:
    """raw CSV 목록/크기/수정시간으로 cache 유효성을 판단할 signature를 만든다."""
    # 디렉터리가 없으면 빈 signature → 캐시와도 절대 일치하지 않음
    if not data_dir.exists():
        return ()
    # 각 원소: (파일명, 바이트 크기, 수정시각 ns). 정렬해 순서를 고정한다.
    rows: list[tuple[str, int, int]] = []
    for path in sorted(data_dir.glob("*.csv")):
        stat = path.stat()
        # 내용 해시 대신 메타데이터만 모아 빠른 변경 감지에 쓴다.
        rows.append((path.name, int(stat.st_size), int(stat.st_mtime_ns)))
    return tuple(rows)


def load_plmn(
    plmn: str,
    *,
    data_dir: Path = DATA_DIR,
    use_cache: bool = True,
) -> pd.DataFrame:
    """여러 raw CSV에서 한 PLMN의 행만 모아 시간순 DataFrame으로 반환한다.

    이 함수는 모델 학습용이므로 UI 표시용 파생 데이터를 만들지 않는다.
    cache에도 원래 raw counter와 time/PLMN column만 유지한다.
    """
    # PLMN별 pickle 캐시: raw가 같으면 CSV 재스캔을 건너뛴다.
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{plmn}.pkl"
    signature = data_signature(data_dir)

    # 캐시 hit: 저장된 signature가 현재 raw와 같으면 바로 반환
    if use_cache and cache_path.exists():
        try:
            cached = pd.read_pickle(cache_path)
            if cached.attrs.get("signature") == signature:
                return cached
        except Exception:
            # 깨진/구버전 pickle은 무시하고 아래에서 다시 만든다.
            pass

    # --- 캐시 miss: raw CSV에서 해당 PLMN만 모아 재구성 ---
    # Path.glob: 디렉터리에서 패턴(*.csv)에 맞는 파일 경로를 순회한다.
    # sorted로 파일 처리 순서를 이름 기준 고정한다.
    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"raw CSV가 없습니다: {data_dir}")

    parts: list[pd.DataFrame] = []
    for path in csv_files:
        frame = pd.read_csv(path)
        if "PLMN" not in frame.columns:
            continue
        # 타입 혼재(숫자/문자)에 대비해 문자열로 비교
        part = frame[frame["PLMN"].astype(str) == str(plmn)]
        if not part.empty:
            parts.append(part)

    if not parts:
        raise ValueError(f"PLMN={plmn} 데이터가 없습니다.")

    # 여러 CSV 조각을 하나로 합치고 시간순으로 정렬
    df = pd.concat(parts, ignore_index=True)
    # sort_values("time"): time 컬럼 기준으로 오름차순 정렬
    # reset_index(drop=True): 정렬로 헝클어진 인덱스를 0,1,2...로 다시 매기고
    #   옛 인덱스는 버리고(drop) 새 연속 인덱스만 남긴다.
    df = df.sort_values("time").reset_index(drop=True)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    # 다음에 캐시 유효성 비교할 때 쓸 signature를 DataFrame에 붙인다.
    df.attrs["signature"] = signature

    if use_cache:
        try:
            df.to_pickle(cache_path)
        except Exception:
            # 디스크 쓰기 실패해도 메모리 결과는 반환한다.
            pass

    return df


def split_indices(
    n: int,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    valid_ratio: float = DEFAULT_VALID_RATIO,
) -> tuple[int, int]:
    """전체 길이를 시간순 TRAIN / VALID / TEST 경계 인덱스로 변환한다."""
    # 예: n=100, 0.6/0.2 → train_end=60, valid_end=80
    #   [0:train_end)=TRAIN, [train_end:valid_end)=VALID, [valid_end:)=TEST
    # max(..., 1) / train_end+1: 구간이 비지 않도록 최소 길이 보장
    train_end = max(int(n * train_ratio), 1)
    valid_end = max(int(n * (train_ratio + valid_ratio)), train_end + 1)
    return train_end, min(valid_end, n)


def prepare_unlabeled_base(
    plmn: str,
    tz_name: str,
    *,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    valid_ratio: float = DEFAULT_VALID_RATIO,
) -> dict[str, Any]:
    """HourAE/ClusterAE/TimeAE/DualAE가 공유하는 라벨 없는 기본 데이터 묶음을 만든다.

    raw 로딩, 11개 core feature 선택, NaN/±inf 처리, UTC/KST 시간 변환,
    시간순 split까지만 공통으로 수행한다. hour/slot/context 계산과 scaler fit은
    각 모델의 training.py가 담당한다.
    """
    df = load_plmn(plmn)
    cols = metric_columns(df)
    if not cols:
        raise RuntimeError(f"{plmn}: no raw feature columns")

    values = df[cols].to_numpy(dtype=np.float64)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)

    times = pd.to_datetime(df["time"], utc=True)
    local_times = times.dt.tz_convert(tz_name)
    train_end, valid_end = split_indices(
        len(df),
        train_ratio=train_ratio,
        valid_ratio=valid_ratio,
    )

    return {
        "df": df,
        "cols": cols,
        "times": times,
        "local_times": local_times,
        "train_end": train_end,
        "valid_end": valid_end,
        "train": values[:train_end],
        "valid": values[train_end:valid_end],
        "test": values[valid_end:],
        "split": {
            "train_time_end": str(times.iloc[train_end - 1]),
            "valid_time_start": str(times.iloc[train_end]),
            "valid_time_end": str(times.iloc[valid_end - 1]),
            "test_time_start": str(times.iloc[valid_end]),
            "test_time_end": str(times.iloc[-1]),
        },
    }


def prepare_plmn(
    plmn: str,
    *,
    window: int = DEFAULT_WINDOW,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    valid_ratio: float = DEFAULT_VALID_RATIO,
) -> dict[str, Any]:
    """RoCA 같은 window baseline용 공통 데이터 묶음을 만든다.

    1. raw DataFrame 로딩
    2. 11개 core feature 선택
    3. NaN/±inf를 0으로 치환
    4. 시간순 split
    5. TRAIN에만 MinMaxScaler fit
    6. VALID/TEST는 같은 scaler로 transform
    7. 전문가 label은 평가용 mask로만 준비
    """
    df = load_plmn(plmn)
    cols = metric_columns(df)
    if not cols:
        raise RuntimeError(f"{plmn}: 사용할 core feature가 없습니다.")

    # df[cols]: 선택한 metric 컬럼만 뽑은 DataFrame (행=시점, 열=feature)
    # to_numpy: pandas → 2차원 numpy 배열로 변환. 모델/스케일러 입력 형태.
    #   shape 예: (시점 수 n, feature 수)  ← float64
    values = df[cols].to_numpy(dtype=np.float64)
    # nan_to_num: 학습이 깨지지 않게 비정상 숫자를 0으로 치환
    #   NaN(결측) → 0,  +inf → 0,  -inf → 0
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    # 시간 컬럼도 UTC datetime으로 맞춰 둔다 (split 경계·라벨 매칭용)
    times = pd.to_datetime(df["time"], utc=True)

    n = len(df)
    train_end, valid_end = split_indices(n, train_ratio, valid_ratio)

    # 스케일은 TRAIN에만 fit → VALID/TEST에 같은 변환을 적용 (정보 누수 방지)
    scaler = MinMaxScaler()
    train_s = scaler.fit_transform(values[:train_end]).astype(np.float32)
    valid_s = scaler.transform(values[train_end:valid_end]).astype(np.float32)
    test_s = scaler.transform(values[valid_end:]).astype(np.float32)
    full_s = np.concatenate([train_s, valid_s, test_s], axis=0)

    # 사람(전문가) 라벨 → 시점별 anomaly bool mask
    # load_labels: PLMN별 label JSON을 읽는다.
    #   예: {"plmn": "...", "labels": [{"start": "...", "end": "..."}, ...]}
    #   파일이 없으면 labels=[] 인 빈 문서를 준다.
    # human_anomaly_mask: 각 label 구간 [start, end]에 들어가는 행을 True로 표시.
    #   결과 shape = (n,) bool 배열. True = 그 시점이 anomaly로 표시됨.
    # 주의: 학습 손실의 정답(y)으로 쓰지 않고, VALID/TEST 평가용으로만 쓴다.
    label_doc = load_labels(plmn)
    # y_full: 전체 시점 anomaly 여부. 예 n=100이면
    #   [False, False, True, True, ..., False]  (길이 100)
    # label_doc.get("labels"): JSON의 구간 리스트. 없으면 None → 전부 False.
    y_full = human_anomaly_mask(df, label_doc.get("labels"))
    # 시간순 split과 같은 경계로 mask도 자른다.
    # 예: train_end=60, valid_end=80, n=100 이면
    #   y_full[0:60]   → TRAIN 구간 (여기선 변수로 안 남김; 평가 비대상)
    #   y_valid = y_full[60:80]  → VALID 20개
    #   y_test  = y_full[80:]    → TEST 20개
    y_valid = y_full[train_end:valid_end]
    y_test = y_full[valid_end:]

    # export/UI에서 쓸 수 있게 split 경계를 문자열 timestamp로도 남긴다.
    split_meta = {
        "train_time_end": str(times.iloc[train_end - 1]),
        "valid_time_start": str(times.iloc[train_end]),
        "valid_time_end": str(times.iloc[valid_end - 1]),
        "test_time_start": str(times.iloc[valid_end]) if valid_end < n else str(times.iloc[-1]),
        "test_time_end": str(times.iloc[-1]),
    }

    return {
        "plmn": plmn,
        "df": df,
        "cols": cols,
        "scaler": scaler,
        "window": int(window),
        "train_end": train_end,
        "valid_end": valid_end,
        "n": n,
        "train": train_s,
        "valid": valid_s,
        "test": test_s,
        "full": full_s,
        "times": times,
        "y_valid": y_valid.astype(bool),
        "y_test": y_test.astype(bool),
        "y_full": y_full.astype(bool),
        "split": split_meta,
    }
