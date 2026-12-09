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

# 타입 힌트를 나중에 해석하도록 한다. Path | str 등의 타입 표기를 사용할 때 유용하다.
from __future__ import annotations

# argparse: 터미널에서 전달받은 --plmn, --all 등의 실행 옵션을 해석한다.
import argparse
# os: 디렉터리의 파일 목록 조회, 파일 존재 여부 확인 및 삭제 등에 사용한다.
import os
# sys: Python이 모듈을 검색하는 경로(sys.path)를 설정하는 데 사용한다.
import sys
# time: CSV 읽기와 pickle 저장에 걸린 시간을 측정한다.
import time
# defaultdict: 존재하지 않는 key에 접근했을 때 지정한 기본값을 자동으로 만든다.
# PLMN별 DataFrame 목록(list)과 M971 누적합(int)을 편리하게 관리하는 데 사용한다.
from collections import defaultdict
# Path: 문자열 대신 경로 객체를 사용하여 디렉터리와 파일 경로를 조합한다.
from pathlib import Path

# pandas: CSV 읽기, 사업자별 그룹화, DataFrame 병합 및 pickle 저장을 담당한다.
import pandas as pd

# __file__: 현재 스크립트 파일의 경로. resolve(): 절대 경로로 변환한다.
# parents[0]은 scripts/, parents[1]은 저장소 최상위 paperib/이다.
ROOT = Path(__file__).resolve().parents[1]
# scripts/에서 직접 실행해도 core.cache를 import할 수 있도록
# 저장소 루트를 Python 모듈 검색 경로 앞에 추가한다.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 경로와 캐시 관리 함수는 core/cache.py에서 공통으로 정의한다.
# noqa: E402는 sys.path 설정 뒤 import하는 이 위치에 대한 린터 경고를 억제한다.
from core.cache import (  # noqa: E402
    # 사업자별 pickle을 저장하는 디렉터리
    CACHE_DIR,
    # 사용자가 준비한 raw CSV가 들어 있는 디렉터리
    DATA_DIR,
    # 전문가 라벨과 PLMN 순위 CSV가 저장되는 디렉터리
    LABEL_DIR,
    # raw CSV의 파일명·크기·수정시각으로 현재 데이터 상태를 확인한다.
    data_signature,
    # PLMN 순위 CSV의 전체 경로
    RANK_CACHE_PATH,
    # raw CSV 전체에서 사업자별 M971 합계와 순위를 계산한다.
    build_plmn_ranking,
    # 기존 일반 PLMN pickle을 삭제한다.
    clear_plmn_cache,
    # signature를 순위 캐시에 저장할 JSON 문자열로 변환한다.
    data_signature_text,
    # 순위 CSV 및 해당 raw 데이터의 signature를 저장한다.
    save_ranking_cache,
)


# ── 1. 캐시 생성 대상 사업자 목록 읽기 ────────────────────
# 함수명 앞의 _는 이 스크립트 내부에서 사용하는 보조 함수라는 관례이다.
# path는 문자열 또는 Path 객체이며, 결과는 PLMN 문자열들의 리스트이다.
def _read_plmn_list(path: str | Path) -> list[str]:
    # 텍스트 파일을 UTF-8로 읽어 하나의 문자열로 가져온다.
    text = Path(path).read_text(encoding="utf-8")
    # splitlines(): 줄 단위 분리, strip(): 각 줄 앞뒤 공백 제거.
    # 리스트 컴프리헨션의 if 조건으로 빈 줄은 제외한다.
    # 예: 'P0480\n P0714\n\n' → ['P0480', 'P0714'].
    return [line.strip() for line in text.splitlines() if line.strip()]


# ── 2. 불필요한 사업자 캐시 정리 ─────────────────────────
# keep은 보존할 PLMN의 집합(set)이다. 집합은 중복을 제거하고 포함 여부를 빠르게 검사한다.
def _prune_caches(keep: set[str]) -> int:
    """keep 목록에 없는 사업자의 공통 PLMN cache를 삭제하고 삭제 개수를 반환한다."""
    # 캐시 디렉터리가 아직 없으면 삭제할 파일도 없으므로 0을 반환한다.
    if not CACHE_DIR.is_dir():
        return 0
    # 실제로 삭제한 파일 수를 세기 위한 변수이다.
    removed = 0
    # os.listdir()는 디렉터리 안의 파일/폴더 이름 목록을 반환한다.
    for name in os.listdir(CACHE_DIR):
        # 일반 PLMN pickle만 정리한다. 다른 확장자와 UI score cache는 보존한다.
        if not name.endswith(".pkl") or "_score_" in name:
            continue
        # 문자열 슬라이싱으로 마지막 4글자 '.pkl'을 제거한다.
        # 예: 'P0480.pkl' → 'P0480'.
        plmn = name[:-4]
        # 보존 대상이면 continue로 현재 반복을 건너뛴다.
        if plmn in keep:
            continue
        # 보존 대상에 없으면 해당 pickle만 삭제한다. raw CSV와 라벨 JSON은 건드리지 않는다.
        os.remove(str(CACHE_DIR / name))
        removed += 1
    return removed


# ── 3. raw CSV 일괄 조회 및 사업자별 캐시 생성 ────────────
# 이 스크립트의 핵심 함수이다.
# 매 사업자마다 모든 CSV를 반복해서 읽는 대신 CSV 하나를 읽을 때
# 모든 대상 PLMN의 조각을 모아 나중에 한꺼번에 병합한다.
# 매개변수 앞 *는 targets와 force를 반드시 이름을 지정해 전달한다는 뜻이다.
def _build_all_caches(
    *,
    targets: set[str] | None,
    force: bool,
) -> tuple[pd.DataFrame, int]:
    """모든 CSV를 한 번씩만 읽어 사업자별 pickle을 만들고 트래픽 순위 DataFrame을 반환한다.

    파일마다 모든 사업자를 반복해서 다시 읽는 대신, 한 번의 scan에서 PLMN별 조각을
    모아두었다가 마지막에 합치므로 대량 CSV에서도 불필요한 I/O를 줄인다.
    """
    # parents=True: 필요한 상위 디렉터리도 생성한다.
    # exist_ok=True: 이미 디렉터리가 있으면 오류를 발생시키지 않는다.
    # LABEL_DIR는 전문가 라벨을 작성하려는 것이 아니라 순위 CSV를 저장하기 위해 준비한다.
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # 현재 raw CSV snapshot을 식별하는 tuple을 구한다.
    # 예: (('masked_01.csv', 파일크기, 수정시각_ns), ...).
    # 나중에 기존 pickle의 attrs['signature']와 비교한다.
    signature = data_signature(DATA_DIR)

    # raw 디렉터리에서 .csv로 끝나는 이름만 선택하고 이름 순서대로 정렬한다.
    # 현재 구현은 masked_ 접두사를 검사하지 않고 확장자만 검사한다.
    csv_files = sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".csv"))
    # 읽을 CSV가 없다면 빈 캐시를 만드는 대신 명확한 오류를 발생시킨다.
    if not csv_files:
        raise FileNotFoundError(f"No CSV files under {str(DATA_DIR.resolve())}")

    # parts: PLMN → 여러 CSV에서 모은 해당 사업자의 DataFrame 조각 목록.
    # defaultdict(list)는 처음 보는 PLMN에 자동으로 빈 리스트 []를 만든다.
    # 예: {'P0480': [파일1의 행들, 파일2의 행들], 'P0714': [...]}.
    parts: dict[str, list[pd.DataFrame]] = defaultdict(list)
    # m971_sum: PLMN → 전체 raw 파일에서 누적한 M971(Attach 시도 횟수).
    # defaultdict(int)의 기본값은 0이므로 처음 보는 사업자에도 += 연산이 가능하다.
    m971_sum: dict[str, int] = defaultdict(int)

    print(f"scanning {len(csv_files)} CSV files...")
    # CSV 조회를 시작한 시각을 기록한다. 학습에 쓰는 시계열 timestamp와는 별개다.
    t_scan = time.time()
    # enumerate는 (순번, 파일명)을 반환한다. start=1은 진행률 표시를 1부터 시작하게 한다.
    for i, file in enumerate(csv_files, start=1):
        # raw 디렉터리와 파일명을 연결하여 CSV 경로를 만든다.
        path = os.path.join(DATA_DIR, file)
        # 파일 전체를 DataFrame으로 읽는다. utf-8-sig는 UTF-8 BOM이 있어도 처리할 수 있다.
        df = pd.read_csv(path, encoding="utf-8-sig")
        # 사업자 식별 컬럼이 없으면 그룹화할 수 없으므로 해당 CSV는 건너뛴다.
        if "PLMN" not in df.columns:
            print(f"  skip {file} (no PLMN column)")
            continue
        # (1) 순위 계산: 현재 CSV에서 사업자별 M971의 합계를 구한다.
        # 캐시 생성 대상(targets)과 관계없이 모든 사업자의 합계를 누적한다.
        if "M971" in df.columns:
            # groupby('PLMN'): 같은 사업자끼리 행을 묶는다.
            # ['M971'].sum(): 각 그룹에서 M971을 합산한다.
            # items(): (사업자 ID, 부분합) 쌍을 하나씩 꺼낸다.
            for plmn, value in df.groupby("PLMN")["M971"].sum().items():
                # ID를 문자열로 통일하고 이전 파일들에서 누적한 합에 현재 부분합을 더한다.
                m971_sum[str(plmn)] += int(value)
        # (2) 캐시 데이터 수집: 현재 CSV 전체를 PLMN별 DataFrame으로 나눈다.
        # sort=False는 그룹 키 정렬을 생략한다. 시간순 정렬은 나중에 병합한 뒤 수행한다.
        for plmn, group in df.groupby("PLMN", sort=False):
            # PLMN 목록의 문자열 ID와 동일한 타입으로 맞춘다.
            plmn = str(plmn)
            # targets=None이면 전체 사업자를 대상으로 한다.
            # 집합이 지정되어 있으면 집합에 없는 PLMN의 데이터는 캐시에 넣지 않는다.
            if targets is not None and plmn not in targets:
                continue
            # 현재 파일의 PLMN별 행 전체를 리스트에 추가한다.
            # 이 단계에서는 정규화, 결측값 치환, feature 선택, TRAIN/VALID/TEST 분할을 하지 않는다.
            parts[plmn].append(group)
        # 10개 파일마다 또는 마지막 파일에서 진행 상황을 표시한다.
        # %는 나머지 연산자로, i % 10 == 0이면 10의 배수이다.
        if i % 10 == 0 or i == len(csv_files):
            print(f"  [{i}/{len(csv_files)}] {file}  (groups={len(parts)})")
    # 시작 시각과 현재 시각의 차이로 CSV 조회 소요 시간을 출력한다(.1f: 소수점 한 자리).
    print(f"scan done in {time.time() - t_scan:.1f}s")

    # 선택된 캐시 대상과 관계없이 M971 합계를 확인할 수 있는 모든 PLMN의 전체 순위는 항상 저장한다.
    # (3) 누적 합계 딕셔너리를 PLMN, M971_sum 두 열의 DataFrame으로 변환한다.
    # keys()와 values()의 순서는 서로 대응한다. M971 합계가 큰 순서대로 정렬한다.
    rank_df = (
        pd.DataFrame({"PLMN": list(m971_sum.keys()), "M971_sum": list(m971_sum.values())})
        .sort_values("M971_sum", ascending=False)
        .reset_index(drop=True)
    )
    # reset_index(drop=True)로 만든 0부터 시작하는 인덱스에 1을 더해 순위를 만든다.
    # insert(0, ...): rank 열을 맨 앞에 추가한다.
    rank_df.insert(0, "rank", rank_df.index + 1)
    # plmn_rank.csv와 plmn_rank.signature를 함께 저장한다.
    # 이 순위는 현재 raw 전체 기간의 합계이며 모델 학습용 TRAIN 통계는 아니다.
    save_ranking_cache(rank_df, data_signature_text(DATA_DIR))

    # (4) 실제 cache를 만들 데이터가 있는 PLMN 목록을 정렬한다.
    write_plmns = sorted(parts.keys())
    print(f"writing {len(write_plmns)} pickle caches (signature={signature})...")
    # pickle 저장 단계의 시작 시각과 신규 저장/재사용 개수를 기록한다.
    t_write = time.time()
    written = 0
    skipped = 0
    # 수집한 PLMN별 DataFrame 조각을 하나씩 처리한다.
    for i, plmn in enumerate(write_plmns, start=1):
        # 예: P0480 → data/ib_data/cache/P0480.pkl.
        cache_path = str(CACHE_DIR / f"{plmn}.pkl")
        # 강제 재생성이 아니고 기존 pickle이 있으면 다시 쓸 필요가 있는지 확인한다.
        if not force and os.path.exists(cache_path):
            try:
                # 기존 DataFrame을 읽는다. 자체 생성한 신뢰할 수 있는 pickle을 전제로 한다.
                cached = pd.read_pickle(cache_path)
                # attrs는 DataFrame에 부가 정보를 저장하는 딕셔너리이다.
                # signature가 같으면 raw CSV가 이전과 같은 상태라고 판단한다.
                # 파일 내용의 해시를 검사하는 것은 아니다.
                if cached.attrs.get("signature") == signature:
                    # 재사용한 캐시의 수를 증가시킨다.
                    skipped += 1
                    if i % 100 == 0 or i == len(write_plmns):
                        print(f"  [{i}/{len(write_plmns)}] skip {plmn} (fresh)")
                    # 이미 최신 캐시이므로 아래의 concat 및 pickle 쓰기를 건너뛴다.
                    # 주의: 앞 단계의 CSV 조회 자체는 이미 수행한 상태이다.
                    continue
            # pickle이 깨졌거나 읽기 중 오류가 발생하면 기존 파일을 재사용하지 않고
            # 아래에서 raw CSV 조각으로 다시 생성한다.
            except Exception:
                pass

        # (5) 해당 PLMN의 여러 DataFrame을 행 방향(axis=0, 기본값)으로 병합한다.
        # ignore_index=True는 각 파일의 기존 인덱스 대신 새 연속 인덱스를 만든다.
        df = pd.concat(parts[plmn], ignore_index=True)
        # 여러 파일에서 모은 관측값을 time 기준 오름차순으로 정렬한다.
        # 정렬 전 인덱스는 버리고 0부터 다시 번호를 매긴다.
        # 현재 구현은 중복 timestamp를 제거하거나 누락 시점을 보간하지 않는다.
        df = df.sort_values("time").reset_index(drop=True)
        # time 열을 UTC timezone을 가진 pandas datetime으로 변환한다.
        df["time"] = pd.to_datetime(df["time"], utc=True)
        # 캐시를 만들 때의 raw 상태를 DataFrame 메타데이터로 기록한다.
        df.attrs["signature"] = signature
        # DataFrame과 attrs를 pickle로 저장한다. 모델 입력용 정규화는 수행하지 않는다.
        df.to_pickle(cache_path)
        # 실제 새로 저장한 PLMN 캐시 수를 증가시킨다.
        written += 1
        # 저장을 마친 PLMN의 조각 목록 참조를 해제하여 메모리 사용량을 줄인다.
        parts[plmn] = []
        if i % 50 == 0 or i == len(write_plmns):
            print(f"  [{i}/{len(write_plmns)}] wrote {plmn} ({len(df):,} rows)")

    print(
        f"write done in {time.time() - t_write:.1f}s "
        f"(written={written}, skipped={skipped})"
    )
    # 전체 PLMN 순위 DataFrame과 이번 실행에서 새로 저장한 pickle 개수를 반환한다.
    return rank_df, written


# ── 4. 기본 사업자 목록의 경로 ───────────────────────────
def _default_top100_path() -> Path:
    # 옵션이 없으면 저장소 루트의 top100.txt를 읽는다.
    # 파일명과 달리 실제 대상 개수는 파일에 포함된 PLMN 목록에 의해 결정된다.
    return ROOT / "top100.txt"


# ── 5. 옵션에 따른 캐시 생성 대상 결정 및 전체 작업 실행 ──
# 모델 전처리 함수가 아니라 raw CSV 기반 캐시 생성 작업을 제어하는 함수이다.
# 반환값은 없고 파일을 저장/정리하며 진행 상황을 출력한다.
def preprocess(
    *,
    top: int | None,
    plmns: list[str] | None,
    from_file: str | None,
    all_plmns: bool,
    force: bool,
    prune: bool,
) -> None:
    # 전체 작업의 실행 시간을 측정하기 위한 시작 시각이다.
    t0 = time.time()
    # --force를 지정하면 대상 PLMN 선택 전에 기존 일반 pickle을 모두 삭제한다.
    # 특정 PLMN만 지정했더라도 이 삭제는 전체 일반 pickle에 적용되므로 주의한다.
    if force:
        n = clear_plmn_cache()
        print(f"cleared {n} cached pickle files")

    # None은 모든 PLMN, set은 특정 PLMN 목록을 뜻한다.
    # 아래 if/elif의 우선순위: --plmn → --all → --from-file → --top → 기본 목록.
    # 여러 옵션을 동시에 지정하면 처음 만족한 분기만 실행된다.
    targets: set[str] | None = None
    # --plmn P0480 --plmn P0714처럼 직접 지정한 사업자를 선택한다.
    if plmns:
        targets = set(plmns)
    # --all: raw에 실제 존재하는 모든 사업자를 캐시 대상으로 한다.
    elif all_plmns:
        targets = None
        print("caching every PLMN found in data/")
    # --from-file PATH: 지정한 텍스트 파일의 PLMN 목록을 사용한다.
    elif from_file:
        path = Path(from_file)
        # 현재 작업 디렉터리에서 파일을 찾지 못하면 저장소 루트를 기준으로도 찾는다.
        if not path.is_file():
            alt = ROOT / from_file
            path = alt if alt.is_file() else path
        # 목록을 읽어 집합으로 변환하고 중복 ID를 제거한다.
        targets = set(_read_plmn_list(path))
        print(f"from-file {path}: {len(targets)} PLMNs")
    # --top N: 전체 M971 합계 순위에서 상위 N개 사업자를 선택한다.
    # 이 분기는 대상 선정을 위해 먼저 전체 raw를 조회하고, 이후 캐시 생성 때 다시 조회한다.
    elif top is not None:
        print("building ranking for --top filter...")
        # core/cache.py에서 전체 PLMN 순위를 계산한다.
        rank_df = build_plmn_ranking(DATA_DIR)
        save_ranking_cache(rank_df)
        # head(top): 앞의 N개 행, ['PLMN']: ID 열 선택, astype(str): 문자열 변환.
        # tolist()로 리스트를 만든 뒤 set으로 변환한다.
        targets = set(rank_df.head(top)["PLMN"].astype(str).tolist())
        print(f"filtering to top {top}: {len(targets)} PLMNs")
    else:
        # 별도 옵션이 없으면 top100.txt를 기준으로 캐시 대상을 제한한다.
        # 기본 목록 파일의 경로를 구한다.
        path = _default_top100_path()
        if not path.is_file():
            raise FileNotFoundError(
                f"Default PLMN list not found: {path}\n"
                "Pass --from-file, --top N, --plmn, or --all."
            )
        targets = set(_read_plmn_list(path))
        print(f"default {path.name}: {len(targets)} PLMNs")
        # 기본 목록을 사용할 때는 목록 밖의 일반 캐시도 자동 정리한다.
        prune = True

    # 작업 대상 경로 및 signature를 출력해 올바른 데이터로 실행하는지 확인할 수 있게 한다.
    print(f"data dir:  {str(DATA_DIR.resolve())}")
    print(f"cache dir: {str(CACHE_DIR.resolve())}")
    print(f"labels dir:{str(LABEL_DIR.resolve())}")
    print("existing label JSON files: preserved")
    print(f"signature: {data_signature_text(DATA_DIR)}")

    # 위에서 결정한 대상 사업자 목록으로 실제 일괄 캐시 생성 함수를 호출한다.
    rank_df, written = _build_all_caches(targets=targets, force=force)

    # 정리 옵션이 활성화되고 특정 대상 집합이 존재할 때만
    # 집합에 포함되지 않은 일반 pickle을 삭제한다. 전체 대상(None)일 때는 정리하지 않는다.
    if prune and targets is not None:
        removed = _prune_caches(targets)
        print(f"pruned {removed} pickle(s) outside selected set")

    print(f"rank file: {RANK_CACHE_PATH} ({len(rank_df)} PLMNs)")
    print(f"done in {time.time() - t0:.1f}s (written={written})")


# ── 6. 터미널 실행 옵션 정의 및 진입점 ────────────────────
def main() -> None:
    # 명령행 옵션을 처리하는 객체를 생성한다. --help로 설명과 사용 예시를 볼 수 있다.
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
    # --top 10처럼 정수를 받는다. 생략하면 None이다.
    parser.add_argument(
        "--top",
        type=int,
        default=None,
        help="Only cache top-N PLMNs by M971 sum",
    )
    # --from-file PATH: PLMN 목록 파일 경로를 문자열로 받는다.
    parser.add_argument(
        "--from-file",
        default=None,
        metavar="PATH",
        help="Only cache PLMN ids listed in a text file (one per line)",
    )
    # action='append': --plmn 옵션을 반복할 때 각각의 값을 리스트에 추가한다.
    parser.add_argument(
        "--plmn",
        action="append",
        default=None,
        help="Specific PLMN id (repeatable)",
    )
    # action='store_true': 옵션이 있으면 True, 없으면 False가 된다.
    parser.add_argument(
        "--all",
        action="store_true",
        help="Cache every PLMN found in data/ (ignore top100.txt)",
    )
    # --force: 기존 일반 pickle을 삭제하고 다시 생성하는 옵션이다.
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete existing pickles first, then rebuild",
    )
    # --prune: 생성 대상에서 제외된 사업자의 일반 pickle을 정리한다.
    parser.add_argument(
        "--prune",
        action="store_true",
        help="After rebuild, delete pickles not in the selected PLMN set "
        "(on by default when using top100.txt)",
    )
    # 터미널 인자를 해석하여 Namespace 객체 args에 저장한다.
    # --from-file처럼 하이픈이 있는 옵션 이름은 args.from_file로 접근한다.
    args = parser.parse_args()
    # 파싱한 옵션을 실제 작업 함수에 keyword argument로 전달한다.
    preprocess(
        top=args.top,
        plmns=args.plmn,
        from_file=args.from_file,
        all_plmns=args.all,
        force=args.force,
        prune=args.prune,
    )


# 파일을 직접 실행한 경우에만 main()을 호출한다.
# 다른 모듈에서 이 파일을 import할 때는 캐시 생성이 자동으로 실행되지 않는다.
if __name__ == "__main__":
    main()
