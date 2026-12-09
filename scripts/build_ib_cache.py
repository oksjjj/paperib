#!/usr/bin/env python3
"""raw CSV가 변경된 뒤 공통 IB 데이터 캐시와 PLMN 순위를 다시 만드는 스크립트.

data/ib_data/raw 아래의 CSV를 한 번씩 읽어 다음 산출물을 만든다.

- data/ib_data/cache/{PLMN}.pkl
- data/ib_data/labels/plmn_rank.csv
- data/ib_data/cache/plmn_rank.signature

기본 실행은 core/features.py의 PAPER_PLMNS에 정의된 10개 사업자를 캐시하고
연구 대상 밖의 오래된 일반 pickle은 정리한다. --plmn으로 일부 사업자를 선택할 수 있다.

사용 예:
  python scripts/build_ib_cache.py
  python scripts/build_ib_cache.py --force
  python scripts/build_ib_cache.py --plmn P0480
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


def _prune_caches(keep: set[str]) -> int:
    """keep 목록에 없는 사업자의 공통 PLMN cache를 삭제하고 삭제 개수를 반환한다."""
    if not CACHE_DIR.is_dir():
        return 0
    removed = 0
    # 일반 PLMN pickle 중 보존 대상에 없는 파일만 삭제한다. UI score cache는 제외한다.
    for name in os.listdir(CACHE_DIR):
        if not name.endswith(".pkl") or "_score_" in name:
            continue
        plmn = name[:-4]
        if plmn in keep:
            continue
        os.remove(str(CACHE_DIR / name))
        removed += 1
    return removed


# 핵심 함수: CSV를 한 번씩 읽어 PLMN별 데이터와 전체 M971 순위를 함께 생성한다.
def _build_all_caches(
    *,
    targets: set[str],
    force: bool,
) -> tuple[pd.DataFrame, int]:
    """모든 CSV를 한 번씩만 읽어 사업자별 pickle을 만들고 트래픽 순위 DataFrame을 반환한다.

    파일마다 모든 사업자를 반복해서 다시 읽는 대신, 한 번의 scan에서 PLMN별 조각을
    모아두었다가 마지막에 합치므로 대량 CSV에서도 불필요한 I/O를 줄인다.
    """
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
        # 순위는 선택한 캐시 대상과 관계없이 논문 대상 10개 PLMN 전체를 기준으로 계산한다.
        df = df[df["PLMN"].astype(str).isin(PAPER_PLMNS)]
        if "M971" in df.columns:
            for plmn, value in df.groupby("PLMN")["M971"].sum().items():
                m971_sum[str(plmn)] += int(value)
        # 캐시에는 선택한 논문 대상 PLMN의 원래 행을 모은다.
        # 이 단계에서는 feature 선택, 정규화, 결측 처리, 데이터 분할을 하지 않는다.
        for plmn, group in df.groupby("PLMN", sort=False):
            plmn = str(plmn)
            if plmn not in targets:
                continue
            parts[plmn].append(group)
        if i % 10 == 0 or i == len(csv_files):
            print(f"  [{i}/{len(csv_files)}] {file}  (groups={len(parts)})")
    print(f"scan done in {time.time() - t_scan:.1f}s")

    # 요청한 PLMN의 데이터가 누락되면 일부만 생성하고 성공한 것처럼 종료하지 않는다.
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

    # 3. 수집한 데이터를 PLMN별 pickle로 저장한다.
    write_plmns = sorted(parts.keys())
    print(f"writing {len(write_plmns)} pickle caches (signature={signature})...")
    t_write = time.time()
    written = 0
    skipped = 0
    for i, plmn in enumerate(write_plmns, start=1):
        cache_path = str(CACHE_DIR / f"{plmn}.pkl")
        # 기존 pickle의 signature가 일치하면 병합과 저장을 생략한다.
        # 읽기 오류 또는 signature 불일치 시 새로 생성한다. CSV 조회 자체는 이미 수행되었다.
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
        # 저장이 끝난 PLMN의 조각 목록 참조를 해제한다.
        parts[plmn] = []
        if i % 50 == 0 or i == len(write_plmns):
            print(f"  [{i}/{len(write_plmns)}] wrote {plmn} ({len(df):,} rows)")

    print(
        f"write done in {time.time() - t_write:.1f}s "
        f"(written={written}, skipped={skipped})"
    )
    return rank_df, written


# 기본값은 논문 대상 전체이며 --plmn을 지정하면 해당 사업자만 처리한다.
def preprocess(
    *,
    plmns: list[str] | None,
    force: bool,
    prune: bool,
) -> None:
    t0 = time.time()
    paper_plmns = set(PAPER_PLMNS)
    targets = set(plmns) if plmns else paper_plmns
    unknown = targets - paper_plmns
    if unknown:
        raise ValueError(f"Unknown paper PLMNs: {', '.join(sorted(unknown))}")

    # --force는 아래 저장 단계에서 선택한 캐시만 다시 쓰도록 한다.
    # 기존 파일을 미리 삭제하지 않으므로 raw 조회 실패 시 기존 캐시를 유지한다.
    # 기본 전체 실행은 연구 대상 밖의 일반 캐시도 정리한다.
    prune = prune or not plmns

    print(f"data dir:  {str(DATA_DIR.resolve())}")
    print(f"cache dir: {str(CACHE_DIR.resolve())}")
    print(f"labels dir:{str(LABEL_DIR.resolve())}")
    print("existing label JSON files: preserved")
    print(f"signature: {data_signature_text(DATA_DIR)}")

    # 선택한 PLMN의 캐시 생성 및 전체 순위 저장을 수행한다.
    rank_df, written = _build_all_caches(targets=targets, force=force)

    # 일부 PLMN만 재생성해도 나머지 논문 대상 캐시는 보존한다.
    if prune:
        removed = _prune_caches(paper_plmns)
        print(f"pruned {removed} pickle(s) outside paper PLMNs")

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
            "  python scripts/build_ib_cache.py --plmn P0480\n"
        ),
    )
    # action='append'는 --plmn 옵션을 반복 지정할 수 있도록 한다.
    parser.add_argument(
        "--plmn",
        action="append",
        default=None,
        choices=PAPER_PLMNS,
        help="논문 대상 PLMN 지정 (반복 가능, 생략 시 전체)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="선택한 PLMN 캐시를 강제로 다시 저장",
    )
    parser.add_argument(
        "--prune",
        action="store_true",
        help="논문 대상 밖의 일반 캐시 삭제 (전체 실행 시 기본 적용)",
    )
    args = parser.parse_args()
    preprocess(
        plmns=args.plmn,
        force=args.force,
        prune=args.prune,
    )


# 직접 실행할 때만 main()을 호출한다. import만으로 캐시를 생성하지 않는다.
if __name__ == "__main__":
    main()
