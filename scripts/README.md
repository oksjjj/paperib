# scripts/

이미 준비된 `data/raw/masked_*.csv`를 기반으로 Cache 생성 및 실행 검증에 사용하는 스크립트입니다. 모든 명령은 저장소 루트에서 실행합니다.

| 파일 | 용도 |
|---|---|
| `build_ib_cache.py` | PAPER_PLMNS 10개 사업자의 캐시 및 순위 생성 |
| `smoke_test.py` | 핵심 모듈 import, 모델 forward, 데이터 로딩 및 의존성 검사 |
| `test_common.py` | 합성 데이터 기반 공통 기능 회귀 검사 (torch/vus 불필요) |

```bash
# 논문 대상 10개 사업자의 공통 캐시 생성 및 검증
.venv/bin/python scripts/build_ib_cache.py
.venv/bin/python scripts/smoke_test.py
.venv/bin/python -m unittest scripts.test_common
```

## VUS 재평가

저장된 validation score JSON을 사용해 모델 재학습 없이 VUS 지표를 계산합니다.

```bash
.venv/bin/python -m evaluation.eval_vus --all
```

모델을 제한하려면:

```bash
.venv/bin/python -m evaluation.eval_vus --all --models cluster_ae hour_ae roca
```

결과는 각 prediction JSON의 `paper_metrics` / `metrics`에 기록되고,
`results/vus_summary.csv`와 `results/vus_summary.json`에도 저장됩니다.


## ClusterAE threshold 비교

기존 ClusterAE checkpoint를 재사용하여 재학습 없이 operational threshold를 비교합니다.

비교 방법:
- 현재 `mean + kσ`
- train quantile
- `median + k·1.4826·MAD`
- POT/EVT (GPD)

10개 사업자 전체:

```bash
.venv/bin/python -m evaluation.eval_thresholds --all
```

한 사업자만:

```bash
.venv/bin/python -m evaluation.eval_thresholds --plmn P0480
```

기본 후보를 직접 지정하려면:

```bash
.venv/bin/python -m evaluation.eval_thresholds \
  --all \
  --quantiles 0.99 0.995 0.999 \
  --mad_k 3 4 5 \
  --pot_alpha 0.01 0.005 0.001 \
  --pot_u_quantile 0.98
```

결과:
- 각 `Pxxxx_cluster_ae_valid.json`의 `threshold_evaluation`
- `results/clusterae_threshold_summary.csv`
- `results/clusterae_threshold_summary.json`

UI의 모델 metrics 패널에도 threshold 방법별 Event-F1, Point-F1,
Precision, Recall, FA/day 비교표가 표시됩니다.

## 전체 모델 학습 및 VALID 평가

```bash
.venv/bin/python scripts/run_all_models.py
```

`core/features.py`의 `PAPER_PLMNS`를 직접 사용하여 HourAE, ClusterAE, TimeAE, RoCA, DualAE를 각각 학습하고 VUS 및 ClusterAE 임계치 평가를 실행한다. 한 사업자만 확인할 때는 `--plmn P0480`을 추가한다. TEST는 기본 실험에서 보류한다. 자체 모델의 방금 계산한 VUS는 입력 및 window가 동일한 때만 재사용한다. RoCA는 별도 학습·export 및 재평가 흐름을 유지한다. ClusterAE 임계치 비교는 동일 raw signature의 새 checkpoint에 저장된 clean TRAIN score를 이용한다.
