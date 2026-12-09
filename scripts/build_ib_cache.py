#!/usr/bin/env python3
"""raw CSV가 변경된 뒤 공통 IB 데이터 캐시와 PLMN 순위를 다시 만드는 스크립트.

data/ib_data/raw 아래의 CSV를 한 번씩 읽어 다음 산출물을 만든다.

- data/ib_data/cache/{PLMN}.pkl
- data/ib_data/labels/plmn_rank.csv
- data/ib_data/cache/plmn_rank.signature

기본 실행은 저장소 루트의 top100.txt에 포함된 사업자만 캐시하고
목록 밖의 오래된 pickle은 정리한다.

사용 예:
  python scripts/build_ib_cache.py
  python scripts/build_ib_cache.py --force
  python scripts/build_ib_cache.py --all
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
    build_plmn_ranking,
    clear_plmn_cache,
    data_signature_text,
    save_ranking_cache,
)


# PLMN 목록 파일을 읽고 각 줄의 공백과 빈 줄을 제거한다.
def _read_plmn_list(path: str | Path) -> list[str]:
    text = Path(path).read_text(encoding="utf-8")
    return [line.strip() for line in text.splitlines() if line.strip()]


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
    targets: set[str] | None,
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
        # 순위 계산은 캐시 생성 대상과 관계없이 모든 PLMN의 M971 부분합을 누적한다.
        if "M971" in df.columns:
            for plmn, value in df.groupby("PLMN")["M971"].sum().items():
                m971_sum[str(plmn)] += int(value)
        # 캐시에는 대상 PLMN의 원래 행을 모은다. targets=None이면 전체 사업자가 대상이다.
        # 이 단계에서는 feature 선택, 정규화, 결측 처리, 데이터 분할을 하지 않는다.
        for plmn, group in df.groupby("PLMN", sort=False):
            plmn = str(plmn)
            if targets is not None and plmn not in targets:
                continue
            parts[plmn].append(group)
        if i % 10 == 0 or i == len(csv_files):
            print(f"  [{i}/{len(csv_files)}] {file}  (groups={len(parts)})")
    print(f"scan done in {time.time() - t_scan:.1f}s")

    # 2. 전체 raw 기간의 M971 합계를 내림차순 정렬하여 순위와 signature를 저장한다.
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


def _default_top100_path() -> Path:
    return ROOT / "top100.txt"


# 실행 옵션에 따라 대상 PLMN을 선택하고 일괄 캐시 생성 및 정리 작업을 제어한다.
def preprocess(
    *,
    top: int | None,
    plmns: list[str] | None,
    from_file: str | None,
    all_plmns: bool,
    force: bool,
    prune: bool,
) -> None:
    t0 = time.time()
    # --force는 대상 선택 전에 전체 일반 pickle을 삭제한다. 특정 PLMN만 지정해도 동일하다.
    if force:
        n = clear_plmn_cache()
        print(f"cleared {n} cached pickle files")

    # 대상 선택 우선순위: --plmn → --all → --from-file → --top → top100.txt.
    # None은 전체 PLMN, set은 지정된 사업자 집합을 의미한다.
    targets: set[str] | None = None
    if plmns:
        targets = set(plmns)
    elif all_plmns:
        targets = None
        print("caching every PLMN found in data/")
    elif from_file:
        path = Path(from_file)
        # 현재 경로에서 목록 파일을 찾지 못하면 저장소 루트 기준으로 다시 찾는다.
        if not path.is_file():
            alt = ROOT / from_file
            path = alt if alt.is_file() else path
        targets = set(_read_plmn_list(path))
        print(f"from-file {path}: {len(targets)} PLMNs")
    # --top은 대상 선정을 위한 순위 계산 후 실제 캐시 생성에서 CSV를 다시 조회한다.
    elif top is not None:
        print("building ranking for --top filter...")
        rank_df = build_plmn_ranking(DATA_DIR)
        save_ranking_cache(rank_df)
        targets = set(rank_df.head(top)["PLMN"].astype(str).tolist())
        print(f"filtering to top {top}: {len(targets)} PLMNs")
    else:
        # 옵션이 없으면 top100.txt를 사용하며 목록 밖의 일반 캐시도 자동 정리한다.
        path = _default_top100_path()
        if not path.is_file():
            raise FileNotFoundError(
                f"Default PLMN list not found: {path}\n"
                "Pass --from-file, --top N, --plmn, or --all."
            )
        targets = set(_read_plmn_list(path))
        print(f"default {path.name}: {len(targets)} PLMNs")
        prune = True

    print(f"data dir:  {str(DATA_DIR.resolve())}")
    print(f"cache dir: {str(CACHE_DIR.resolve())}")
    print(f"labels dir:{str(LABEL_DIR.resolve())}")
    print("existing label JSON files: preserved")
    print(f"signature: {data_signature_text(DATA_DIR)}")

    # 선택한 PLMN의 캐시 생성 및 전체 순위 저장을 수행한다.
    rank_df, written = _build_all_caches(targets=targets, force=force)

    # 정리 옵션이 활성화된 경우에만 대상 외 일반 pickle을 삭제한다.
    if prune and targets is not None:
        removed = _prune_caches(targets)
        print(f"pruned {removed} pickle(s) outside selected set")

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
            "  python scripts/build_ib_cache.py --all\n"
        ),
    )
    parser.add_argument(
        "--top",
        type=int,
        default=None,
        help="Only cache top-N PLMNs by M971 sum",
    )
    parser.add_argument(
        "--from-file",
        default=None,
        metavar="PATH",
        help="Only cache PLMN ids listed in a text file (one per line)",
    )
    # action='append'는 --plmn 옵션을 반복 지정할 수 있도록 한다.
    parser.add_argument(
        "--plmn",
        action="append",
        default=None,
        help="Specific PLMN id (repeatable)",
    )
    # store_true 옵션은 지정 시 True, 생략 시 False이다.
    parser.add_argument(
        "--all",
        action="store_true",
        help="Cache every PLMN found in data/ (ignore top100.txt)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete existing pickles first, then rebuild",
    )
    parser.add_argument(
        "--prune",
        action="store_true",
        help="After rebuild, delete pickles not in the selected PLMN set "
        "(on by default when using top100.txt)",
    )
    args = parser.parse_args()
    preprocess(
        top=args.top,
        plmns=args.plmn,
        from_file=args.from_file,
        all_plmns=args.all,
        force=args.force,
        prune=args.prune,
    )


# 직접 실행할 때만 main()을 호출한다. import만으로 캐시를 생성하지 않는다.
if __name__ == "__main__":
    main()
