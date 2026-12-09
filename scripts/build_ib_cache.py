#!/usr/bin/env python3
"""raw CSV가 변경된 뒤 공통 IB 데이터 캐시와 PLMN 순위를 다시 만드는 스크립트.

data/ib_data/raw 아래의 CSV를 한 번씩 읽어 다음 산출물을 만든다.

- data/ib_data/cache/{PLMN}.pkl
- data/ib_data/labels/plmn_rank.csv
- data/ib_data/cache/plmn_rank.signature

core/features.py의 PAPER_PLMNS에 정의된 10개 사업자만 캐시한다.
기존 캐시는 자동 삭제하지 않는다.

사용 예:
  python scripts/build_ib_cache.py
  python scripts/build_ib_cache.py --force
"""

from __future__ import annotations

import argparse

import os
import sys
import time

from collections import defaultdict

from pathlib import Path
import pandas as pd

# 직접 실행할 때도 core.cache를 import할 수 있도록 저장소 루트를 검색 경로에 추가한다.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 경로 상수와 캐시 관리 함수는 core/cache.py에서 공통으로 관리한다.
from core.cache import (  # noqa: E402
    CACHE_DIR,
    DATA_DIR,
    LABEL_DIR,
    data_signature,
    RANK_CACHE_PATH,
    data_signature_text,
    save_ranking_cache,
)
from core.features import PAPER_PLMNS  # noqa: E402


# 핵심 함수: CSV를 한 번씩 읽어 PLMN별 데이터와 전체 M971 순위를 함께 생성한다.
def _build_all_caches(
    *,
    force: bool,
) -> tuple[pd.DataFrame, int]:
    """모든 CSV를 한 번씩만 읽어 사업자별 pickle을 만들고 트래픽 순위 DataFrame을 반환한다.

    파일마다 모든 사업자를 반복해서 다시 읽는 대신, 한 번의 scan에서 PLMN별 조각을
    모아두었다가 마지막에 합치므로 대량 CSV에서도 불필요한 I/O를 줄인다.
    """
    # 논문 연구 대상 전체를 집합으로 관리하여 raw 데이터 누락 검사에 사용한다.
    targets = set(PAPER_PLMNS)

    # 저장 디렉터리를 준비하고 현재 raw CSV의 파일명·크기·수정시각을 signature로 기록한다.
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    signature = data_signature(DATA_DIR)

    csv_files = sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files under {str(DATA_DIR.resolve())}")

    # parts: PLMN별 DataFrame 조각 목록, m971_sum: PLMN별 Attach 시도 횟수 누적합.
    # defaultdict는 새로운 PLMN에 각각 빈 리스트와 0을 자동으로 할당한다.
    parts: dict[str, list[pd.DataFrame]] = defaultdict(list)
    m971_sum: dict[str, int] = defaultdict(int)

    print(f"scanning {len(csv_files)} CSV files...")
    t_scan = time.time()
    # 1. CSV를 순회하며 사업자별 데이터를 수집한다.
    for i, file in enumerate(csv_files, start=1):
        path = os.path.join(DATA_DIR, file)
        df = pd.read_csv(path, encoding="utf-8-sig")
        if "PLMN" not in df.columns:
            print(f"  skip {file} (no PLMN column)")
            continue
        # 논문 대상 10개 PLMN만 추출하여 캐시와 순위 생성에 사용한다.
        df = df[df["PLMN"].astype(str).isin(PAPER_PLMNS)]
        if "M971" in df.columns:
            for plmn, value in df.groupby("PLMN")["M971"].sum().items():
                m971_sum[str(plmn)] += int(value)
        # 캐시에는 논문 대상 PLMN의 원래 행을 모은다.
        # 이 단계에서는 feature 선택, 정규화, 결측 처리, 데이터 분할을 하지 않는다.
        for plmn, group in df.groupby("PLMN", sort=False):
            plmn = str(plmn)
            parts[plmn].append(group)
        if i % 10 == 0 or i == len(csv_files):
            print(f"  [{i}/{len(csv_files)}] {file}  (groups={len(parts)})")
    print(f"scan done in {time.time() - t_scan:.1f}s")

    # 논문 대상 PLMN의 데이터가 누락되면 일부만 생성하고 성공한 것처럼 종료하지 않는다.
    missing = targets - parts.keys()
    if missing:
        raise ValueError(f"Missing raw data for PLMNs: {', '.join(sorted(missing))}")

    # 2. 논문 대상 PLMN의 전체 raw 기간 M971 합계로 순위와 signature를 저장한다.
    # 이 순위는 모델 학습용 TRAIN 통계가 아니다.
    rank_df = (
        pd.DataFrame({"PLMN": list(m971_sum.keys()), "M971_sum": list(m971_sum.values())})
        .sort_values("M971_sum", ascending=False)
        .reset_index(drop=True)
    )
    rank_df.insert(0, "rank", rank_df.index + 1)
    save_ranking_cache(rank_df, data_signature_text(DATA_DIR))

    # 3. raw 데이터 수집 및 누락 검사가 완료된 후 PLMN별 pickle을 저장한다.
    # 기존 캐시를 미리 삭제하지 않으므로 raw 조회 실패 시 기존 캐시가 유지된다.
    write_plmns = sorted(parts.keys())
    print(f"writing {len(write_plmns)} pickle caches (signature={signature})...")
    t_write = time.time()
    written = 0
    skipped = 0
    for i, plmn in enumerate(write_plmns, start=1):
        cache_path = str(CACHE_DIR / f"{plmn}.pkl")
        # 일반 실행에서는 signature가 일치하는 기존 캐시의 병합과 저장을 생략한다.
        # --force를 지정하면 기존 캐시 검사를 건너뛰고 다시 저장한다.
        # 캐시 읽기 오류 또는 signature 불일치 시에도 새로 생성한다.
        if not force and os.path.exists(cache_path):
            try:
                cached = pd.read_pickle(cache_path)
                if cached.attrs.get("signature") == signature:
                    skipped += 1
                    if i % 100 == 0 or i == len(write_plmns):
                        print(f"  [{i}/{len(write_plmns)}] skip {plmn} (fresh)")
                    continue
            except Exception:
                pass

        # 4. 여러 CSV의 동일 PLMN 행을 병합하고 시간순 정렬 및 UTC 변환을 수행한다.
        # 원래 counter 값은 유지하며 중복 timestamp 제거 또는 보간은 하지 않는다.
        df = pd.concat(parts[plmn], ignore_index=True)
        df = df.sort_values("time").reset_index(drop=True)
        df["time"] = pd.to_datetime(df["time"], utc=True)
        # DataFrame에 원본 signature를 함께 저장해 이후 cache 유효성 검사에 사용한다.
        df.attrs["signature"] = signature
        df.to_pickle(cache_path)
        written += 1
        # 캐시 저장이 완료된 PLMN의 원본 DataFrame 조각에 대한 참조를 해제하여 메모리 사용량을 줄인다.
        parts[plmn] = []
        if i % 50 == 0 or i == len(write_plmns):
            print(f"  [{i}/{len(write_plmns)}] wrote {plmn} ({len(df):,} rows)")

    print(
        f"write done in {time.time() - t_write:.1f}s "
        f"(written={written}, skipped={skipped})"
    )
    return rank_df, written


# 논문 대상 전체의 캐시와 순위를 생성한다.
def preprocess(
    *,
    force: bool,
) -> None:
    t0 = time.time()

    print(f"data dir:  {str(DATA_DIR.resolve())}")
    print(f"cache dir: {str(CACHE_DIR.resolve())}")
    print(f"labels dir:{str(LABEL_DIR.resolve())}")
    print("existing label JSON files: preserved")
    print(f"signature: {data_signature_text(DATA_DIR)}")

    # 논문 대상 전체의 캐시 생성 및 순위 저장을 수행한다.
    rank_df, written = _build_all_caches(force=force)

    print(f"rank file: {RANK_CACHE_PATH} ({len(rank_df)} PLMNs)")
    print(f"done in {time.time() - t0:.1f}s (written={written})")


# 명령행 옵션을 정의하고 preprocess()에 전달한다.
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rebuild shared IB PLMN caches after updating raw CSV files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  python scripts/build_ib_cache.py\n"
            "  python scripts/build_ib_cache.py --force\n"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="논문 대상 전체 PLMN 캐시를 강제로 다시 저장",
    )
    args = parser.parse_args()
    preprocess(
        force=args.force,
    )


# 직접 실행할 때만 main()을 호출한다. import만으로 캐시를 생성하지 않는다.
if __name__ == "__main__":
    main()
