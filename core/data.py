"""모델 학습 및 평가에 사용하는 데이터 로딩과 전처리 기능.

raw CSV 로딩, cache 조회, 시간축 길이 검사, 시간순 분할과 모델용 전처리를 제공한다.
signature, 경로, 순위 계산 및 cache 관리는 core/cache.py에서 담당한다.
"""

from __future__ import annotations

from collections.abc import Sized
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.cache import CACHE_DIR, DATA_DIR, data_signature, merge_plmn_parts, read_valid_plmn_cache
from core.features import metric_columns

DEFAULT_TRAIN_RATIO = 0.6
DEFAULT_VALID_RATIO = 0.2


def require_equal_lengths(**series: Sized) -> int:
    """동일한 시간축의 배열 길이를 확인한다. 불일치하면 데이터를 자르지 않고 오류를 발생시킨다."""
    # **는 파이썬 기본 문법이다 (임의 개수 키워드 인자 수집).
    #   정의: def f(**kwargs)  → 호출 시 a=1, b=2처럼 넘긴 인자를 dict로 모은다.
    #   호출: f(**{"a": 1})   → dict를 풀어 a=1 형태로 전달한다.
    # 여기서 **series는 전자다. 인자 개수가 고정이 아니어도 된다.
    #   예: require_equal_lengths(y_true=y, scores=s)
    #   → series == {"y_true": y, "scores": s}
    # *args와 **kwargs의 차이:
    #   위치 인자: 이름 없이 순서대로 전달한 값. def f(*args)에서 f(10, 20)이면
    #     args == (10, 20)처럼 튜플에 모인다.
    #   키워드 인자: 이름=값 형태로 전달한 값. def f(**kwargs)에서 f(a=10, b=20)이면
    #     kwargs == {"a": 10, "b": 20}처럼 딕셔너리에 모인다.
    #   args/kwargs는 관례적인 변수명이며 다른 이름을 사용해도 된다.
    #   이 함수는 배열뿐 아니라 배열의 이름도 필요하므로 *args 대신 **series를 사용한다.
    #
    # series.items()는 (키, 값) 쌍을 순회한다.
    #   name   = 인자 이름 문자열 ("y_true", "scores", ...)
    #   values = 그 이름에 대응되는 실제 배열
    # 아래는 각 배열의 길이만 모아 dict를 만든다.
    #   예: lengths == {"y_true": 1000, "scores": 1000}
    lengths = {name: len(values) for name, values in series.items()}
    # lengths.values()는 키를 빼고 "길이 숫자"만 꺼낸다.
    #   예: lengths.values() → dict_values([1000, 1000])
    # set: 파이썬 내장 자료형으로, 중복 없는 값 모음이다. 순서는 보장하지 않는다.
    #   set([1000, 1000, 998]) → {1000, 998}   (같은 값은 하나만 남음)
    #   {1000}은 원소가 1개인 set을 직접 쓴 표기다 (dict의 {키: 값}과 다름).
    # set(...)은 괄호로 호출해 set을 만드는 코드이다.
    #   참고: set[int]처럼 대괄호를 쓰면 "int를 담는 set"이라는 타입 힌트일 뿐이고
    #   실행 시 동작에는 영향이 없다.
    # set(...)으로 중복을 제거하면, 길이가 모두 같을 때 {1000}처럼 원소 1개만 남는다.
    # 원소가 2개 이상이면(예: {1000, 998}) 길이가 다른 것이므로 에러로 중단한다.
    if len(set(lengths.values())) != 1:
        detail = ", ".join(f"{name}={length}" for name, length in lengths.items())
        raise ValueError(f"시계열 길이가 다릅니다: {detail}")
    # lengths.values()에서 공통 길이 숫자 하나(예: 1000)를 꺼내 반환한다.
    return next(iter(lengths.values()))


def load_plmn(
    plmn: str,
    *,
    data_dir: Path = DATA_DIR,
    use_cache: bool = True,
) -> pd.DataFrame:
    """여러 raw CSV에서 한 PLMN의 행만 모아 시간순 DataFrame으로 반환한다.

    cache에는 원래 raw counter와 time/PLMN column만 유지한다.
    """
    # PLMN별 pickle 캐시: raw가 같으면 CSV 재스캔을 건너뛴다.
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{plmn}.pkl"
    signature = data_signature(data_dir)

    # 캐시 hit: 저장된 signature가 현재 raw와 같으면 바로 반환
    if use_cache:
        cached = read_valid_plmn_cache(cache_path, signature)
        if cached is not None:
            return cached

    # --- 캐시 miss: raw CSV에서 해당 PLMN만 모아 재구성 ---
    # signature 원소는 (파일명, 크기, mtime). name만 쓰고 나머지(_, _)는 무시한다.
    # data_dir / name: Path의 / 연산으로 경로를 이어 붙인다 (나눗셈 아님).
    #   예: Path(".../raw") / "masked_....csv" → Path(".../raw/masked_....csv")
    csv_files = [data_dir / name for name, _, _ in signature]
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

    df = merge_plmn_parts(parts, signature)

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
    """모든 모델(HourAE/ClusterAE/TimeAE/DualAE/RoCA)이 공유하는 라벨 없는 기본 데이터 묶음을 만든다.

    raw 로딩, 11개 core feature 선택, NaN/±inf 처리, UTC/KST 시간 변환,
    시간순 split까지만 공통으로 수행한다. hour/slot/context 계산과 scaler fit은
    각 모델의 학습 코드가 담당한다. 전문가 라벨은 평가 단계에서만 로딩한다.
    """
    df = load_plmn(plmn)
    cols = metric_columns(df)
    if not cols:
        raise RuntimeError(f"{plmn}: raw feature 열이 없습니다")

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
