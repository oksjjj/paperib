"""PLMN cache 관리 및 사업자 순위 계산 (학습 전처리와 별도).

데이터 로더, UI 및 cache 생성 스크립트가 공유한다. 모델 학습 알고리즘과는 별개다.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO / "data"
DATA_DIR = DATA_ROOT / "raw"
CACHE_DIR = DATA_ROOT / "cache"
LABEL_DIR = DATA_ROOT / "labels"
PRED_DIR = DATA_ROOT / "predictions"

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


def data_signature_text(data_dir: Path = DATA_DIR, *, signature=None) -> str:
    """raw CSV signature를 파일 저장/비교에 사용할 안정적인 문자열로 반환한다."""
    # json.dumps: Python 객체(튜플 목록) → JSON 문자열로 직렬화한다.
    #   예: (("a.csv", 10, 99),) → '[["a.csv",10,99]]'
    # ensure_ascii=False: 한글 등 비ASCII를 \uXXXX로 이스케이프하지 않음
    # separators=(",", ":"): 공백 없는 콤팩트 JSON → 비교/저장 결과가 항상 동일
    return json.dumps(data_signature(data_dir) if signature is None else signature, ensure_ascii=False, separators=(",", ":"))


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


def load_ranking(top_n: int | None = None) -> pd.DataFrame:
    """build_ib_cache.py가 생성한 순위 파일을 읽는다."""
    # 순위 생성은 build_ib_cache.py에서만 수행한다.
    command = "python scripts/build_ib_cache.py"
    if not RANK_CACHE_PATH.exists():
        raise FileNotFoundError(f"순위 캐시가 없습니다. 실행: {command}")

    # raw가 있으면 signature를 검사하여 오래된 순위를 사용하지 않는다.
    # raw가 없는 환경에서는 저장된 순위 CSV를 그대로 읽을 수 있다.
    if any(DATA_DIR.glob("*.csv")):
        try:
            cached_signature = RANK_SIGNATURE_PATH.read_text(encoding="utf-8").strip()
        except OSError:
            cached_signature = None
        if cached_signature != data_signature_text(DATA_DIR):
            raise RuntimeError(f"순위 캐시가 오래되었습니다. 실행: {command}")

    rank_df = pd.read_csv(RANK_CACHE_PATH)
    if top_n is not None:
        rank_df = rank_df.head(top_n).copy()
    return rank_df.reset_index(drop=True)


def read_valid_plmn_cache(path: Path, signature) -> pd.DataFrame | None:
    """signature가 일치하는 캐시만 반환한다. 손상된 캐시는 다시 생성한다."""
    if path.exists():
        try:
            cached = pd.read_pickle(path)
            if cached.attrs.get("signature") == signature:
                return cached
        except Exception:
            pass
    return None


def merge_plmn_parts(parts: list[pd.DataFrame], signature) -> pd.DataFrame:
    """raw 조각을 기존 방식 그대로 병합하고 cache signature를 기록한다."""
    df = pd.concat(parts, ignore_index=True).sort_values("time").reset_index(drop=True)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.attrs["signature"] = signature
    return df
