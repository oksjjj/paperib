# ib_data/ (`data/ib_data/`)

```text
data/ib_data/
├── raw/masked_*.csv          # paper 10 PLMN only · de-identified · git 추적
├── raw/*_mapping.txt         # 로컬 전용 · git 금지 (역매핑)
├── _local_raw_full/          # 전체 PLMN raw (로컬 전용 · git 금지)
├── cache/{PLMN}.pkl          # 공통 PLMN 로딩 캐시 · 로컬 전용
├── labels/{PLMN}_labels.json
└── predictions/{PLMN}_*.json
```

**보안:** `plmn_mapping.txt` / `metric_mapping.txt`(masked ↔ 원본명)는 **로컬 전용**.  
git·문서·이슈·주석에 대응표를 올리지 않는다.

## 연구 데이터 준비

사용자가 준비한 논문 대상 비식별화 CSV를 `raw/masked_*.csv`로 배치한다. 별도의 추출 스크립트는 사용하지 않는다.

라벨링 캐시:

```bash
python scripts/build_ib_cache.py
# 기본값은 PAPER_PLMNS 10개 전체이며 --plmn P0480 / --force / --prune 옵션 사용 가능
```
