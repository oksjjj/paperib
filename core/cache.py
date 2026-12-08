"""PLMN cache 관리 및 사업자 순위 계산 (학습 전처리와 별도).

데이터 로더, UI 및 cache 생성 스크립트가 공유한다. 모델 학습 알고리즘과는 별개다.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
IB_DATA_DIR = REPO / "data" / "ib_data"
DATA_DIR = IB_DATA_DIR / "raw"
CACHE_DIR = IB_DATA_DIR / "cache"
LABEL_DIR = IB_DATA_DIR / "labels"

RANK_CACHE_PATH = LABEL_DIR / "plmn_rank.csv"
RANK_SIGNATURE_PATH = CACHE_DIR / "plmn_rank.signature"


def data_signature(data_dir: Path = DATA_DIR) -> tuple[tuple[str, int, int], ...]:
    """raw CSV 목록/크기/수정시간으로 cache 유효성을 판단할 signature를 만든다."""
    # 디렉터리가 없으면 빈 signature 반환
    if not data_dir.exists():
        return ()
    # 각 원소: (파일명, 바이트 크기, 수정시각 ns). 정렬해 순서를 고정한다.
    rows: list[tuple[str, int, int]] = []
    for path in sorted(data_dir.glob("*.csv")):
        stat = path.stat()
        # 내용 해시 대신 메타데이터만 모아 빠른 변경 감지에 쓴다.
        rows.append((path.name, int(stat.st_size), int(stat.st_mtime_ns)))
    return tuple(rows)


def data_signature_text(data_dir: Path = DATA_DIR) -> str:
    """raw CSV signature를 파일 저장/비교에 사용할 안정적인 문자열로 반환한다."""
    # json.dumps: Python 객체(튜플 목록) → JSON 문자열로 직렬화한다.
    #   예: (("a.csv", 10, 99),) → '[["a.csv",10,99]]'
    # ensure_ascii=False: 한글 등 비ASCII를 \uXXXX로 이스케이프하지 않음
    # separators=(",", ":"): 공백 없는 콤팩트 JSON → 비교/저장 결과가 항상 동일
    return json.dumps(data_signature(data_dir), ensure_ascii=False, separators=(",", ":"))


# plmn: str | None = None
#   - plmn: 인자 이름
#   - str | None: 문자열 또는 None (Python 3.10+ 타입 힌트)
#   - = None: 생략 시 기본값 None → 전체 캐시 삭제 대상으로 해석
# -> int: 삭제된 파일 개수를 int로 반환
def clear_plmn_cache(plmn: str | None = None) -> int:
    """공통 PLMN pickle cache를 삭제하고 삭제된 파일 수를 반환한다."""
    if not CACHE_DIR.exists():
        return 0
    # plmn이 주어지면 그 파일만, 아니면 cache 디렉터리의 모든 .pkl
    targets = [CACHE_DIR / f"{plmn}.pkl"] if plmn else list(CACHE_DIR.glob("*.pkl"))
    removed = 0
    for path in targets:
        # UI score cache는 별도 이름 규칙이므로 전체 삭제 시에도 건드리지 않는다.
        if "_score_" in path.name:
            continue
        if path.exists():
            path.unlink()  # 파일 삭제
            removed += 1
    return removed


def build_plmn_ranking(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """raw CSV 전체에서 PLMN별 M971 합계를 계산해 내림차순 순위를 만든다."""
    # PLMN → M971 누적합. 여러 CSV에 걸친 합을 모은다.
    sums: dict[str, int] = {}
    for path in sorted(data_dir.glob("*.csv")):
        try:
            # 필요한 두 컬럼만 읽어 메모리를 줄인다.
            chunk = pd.read_csv(path, usecols=["PLMN", "M971"])
        except ValueError:
            # PLMN 또는 M971이 없는 CSV는 건너뛴다.
            continue
        # groupby("PLMN")["M971"].sum():
        #   같은 PLMN 행들의 M971을 더해 Series(index=PLMN, value=합)를 만든다.
        #   예: PLMN A가 10,20 → part["A"] == 30
        part = chunk.groupby("PLMN")["M971"].sum()
        # 파일마다 나온 부분합을 전역 dict에 더한다.
        # sums.get(key, 0): 처음 본 PLMN이면 0부터 시작.
        for plmn, value in part.items():
            key = str(plmn)
            sums[key] = sums.get(key, 0) + int(value)

    # sums dict → 2열 DataFrame(PLMN, M971_sum)으로 만든다.
    # keys()/values()는 같은 삽입 순서를 따르므로 행이 짝을 맞춘다.
    # sort_values(..., ascending=False): M971_sum 큰 쪽이 위로 (내림차순)
    # reset_index(drop=True): 정렬 후 인덱스를 0,1,2...로 다시 매긴다.
    rank_df = (
        pd.DataFrame({"PLMN": list(sums.keys()), "M971_sum": list(sums.values())})
        .sort_values("M971_sum", ascending=False)
        .reset_index(drop=True)
    )
    # insert(0, ...): 맨 앞 열에 rank를 넣는다. index+1 → 1등, 2등, ...
    rank_df.insert(0, "rank", rank_df.index + 1)
    return rank_df


def save_ranking_cache(rank_df: pd.DataFrame, signature: str | None = None) -> None:
    """PLMN 순위와 raw 데이터 signature를 공통 data 영역에 저장한다."""
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # 순위 표 + 그 순위가 어떤 raw snapshot으로 만들어졌는지 signature를 함께 저장
    rank_df.to_csv(RANK_CACHE_PATH, index=False)
    RANK_SIGNATURE_PATH.write_text(
        signature or data_signature_text(DATA_DIR),
        encoding="utf-8",
    )


def load_or_build_ranking(top_n: int | None = None) -> pd.DataFrame:
    """현재 raw snapshot과 일치하는 순위 cache를 읽고 필요하면 다시 계산한다."""
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    signature = data_signature_text(DATA_DIR)
    cached_signature = None
    if RANK_SIGNATURE_PATH.exists():
        try:
            cached_signature = RANK_SIGNATURE_PATH.read_text(encoding="utf-8").strip()
        except OSError:
            pass

    if RANK_CACHE_PATH.exists() and cached_signature == signature:
        # 캐시 hit: raw가 안 바뀌었으면 저장된 순위 CSV를 그대로 사용
        rank_df = pd.read_csv(RANK_CACHE_PATH)
    elif any(DATA_DIR.glob("*.csv")):
        # raw는 있는데 캐시가 없거나 오래됨 → 다시 계산 후 저장
        rank_df = build_plmn_ranking(DATA_DIR)
        save_ranking_cache(rank_df, signature)
    elif RANK_CACHE_PATH.exists():
        # raw CSV가 없어도 예전 캐시가 있으면 그걸로 fallback
        rank_df = pd.read_csv(RANK_CACHE_PATH)
    else:
        raise FileNotFoundError(f"No source CSV or ranking cache found under {DATA_DIR}")

    # top_n이 있으면 상위 N개만 잘라 반환
    if top_n is not None:
        rank_df = rank_df.head(top_n).copy()
    return rank_df.reset_index(drop=True)


