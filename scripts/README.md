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

## 전체 지표 재평가 (학습 없이)

기존 `data/predictions/*.json`에 저장된 VALID anomaly score와 기본 threshold를 사용한다.
현재 전문가 GT를 score의 시간축에 맞춰 평가하므로 라벨이나 지표 계산 로직이 바뀌었을 때 모델을 다시 학습할 필요가 없다.

```bash
.venv/bin/python -m evaluation.eval_metrics --all
```

특정 사업자/모델만 평가:

```bash
.venv/bin/python -m evaluation.eval_metrics --plmn P0480
.venv/bin/python -m evaluation.eval_metrics --all --models cluster_ae hour_ae
```

- VUS 계열, PR-AUC, Point P/R/F1, Event P/R/F1, FA/day, 탐지 지연 및 진단 지표를 다시 계산한다.
- `core/metrics.py`의 `evaluate_valid()`를 그대로 사용한다. warm-up도 동일하게 처리하고 VUS window는 현재 평가 GT 기준으로 다시 정한다(`--vus_window`로 명시 가능).
- Prediction JSON의 `metrics`, `paper_metrics`, `metrics_evaluated_at` 및 `vus_evaluated_at`을 갱신한다. 기존 score, threshold, prediction label, checkpoint 및 학습 정보는 유지한다.
- ClusterAE에 이미 저장된 `threshold_evaluation`이 있으면 해당 context별 임계치와 raw MSE를 사용해 비교 지표도 다시 계산한다. 새 임계치를 찾지는 않는다.
- `results/metrics_summary.csv/json`, `results/vus_summary.csv/json` 및 기존 임계치 비교 결과가 있는 경우 `results/clusterae_threshold_summary.csv/json`을 이번 실행의 성공한 결과로 갱신한다.
- TEST는 평가하지 않는다. 누락된 prediction이나 GT 파일은 건너뛰거나 오류로 표시하며, 유효한 score/threshold가 없는 경우 임의로 평가하지 않는다.

## VUS만 재평가

저장된 validation score JSON을 사용해 모델 재학습 없이 VUS 지표를 계산합니다. 전체 지표 재평가와 동일하게 초기 warm-up을 제외합니다.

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

## 콘솔 출력 형식

진행 안내, 저장 위치, 오류 메시지는 한국어로 표시한다. 학습 및 수치 로그는 `Epoch`, `Loss`, `train_samples`, `stage1_loss`, `final_loss`, `FA/day` 등 통상적인 영어 용어를 사용한다.

## 모델별 독립 학습 및 VALID 평가

각 runner는 해당 모델만 학습·평가한다. 예를 들어 ClusterAE를 실행해도 HourAE를 재학습하지 않는다. 필요한 모델의 명령만 실행한다.

```bash
.venv/bin/python -m models.hourae.run_plmn --plmn P0480
.venv/bin/python -m models.clusterae.run_plmn --plmn P0480
.venv/bin/python -m models.timeae.run_plmn --plmn P0480
.venv/bin/python -m models.dualae.run_plmn --plmn P0480
.venv/bin/python -m models.roca.run_plmn --plmn P0480
```

자체 AE 4개 모델은 동일한 공통 CLI를 사용한다. `--plmn`과 `--all`은 동시에 지정할 수 없으며, 둘 다 생략하면 논문 대상 목록의 첫 번째 사업자(P0480)를 실행한다. `--eval_test`를 지정하면 VALID와 TEST를 평가하고, 생략하면 VALID만 평가한다.

DualAE는 기본적으로 `M971` 하나를 `timeseries_base`로 사용한다. `--timeseries_base_cols`에 하나 이상의 core feature를 지정하면 지정한 열의 window를 LSTM 기반 Temporal AE로 복원하고, 나머지 열을 MLP 기반 Point AE로 복원한다. Point AE에는 현재 시점의 timeseries_base 전체가 시간 조건과 함께 입력된다.

```bash
# 여러 feature를 timeseries_base로 지정하는 사용 예시
.venv/bin/python -m models.dualae.run_plmn --plmn P0480 --timeseries_base_cols M971 M185
```

기존 MLP Temporal AE의 checkpoint는 LSTM 구조와 호환되지 않으므로 새로운 구조의 점수를 얻으려면 DualAE를 다시 학습해야 한다. 재학습하면 기존 DualAE checkpoint와 prediction JSON을 덮어쓰므로 MLP baseline이나 다른 설정의 비교 실험 결과는 별도 보관한다.

특정 모델만 논문 대상 10개 사업자 전체에 학습하려면 다음 중 필요한 명령을 실행한다.

```bash
.venv/bin/python -m models.hourae.run_plmn --all
.venv/bin/python -m models.clusterae.run_plmn --all
.venv/bin/python -m models.timeae.run_plmn --all
.venv/bin/python -m models.dualae.run_plmn --all
```

RoCA는 외부 모델의 별도 CLI를 유지하며, `--plmn`으로 한 사업자를 지정한다. 모든 모델을 한꺼번에 실행하는 명령은 아래의 전체 모델 학습 스크립트이다.

## 전체 모델 학습 및 VALID 평가

```bash
.venv/bin/python scripts/run_all_models.py
```

`core/features.py`의 `PAPER_PLMNS`를 직접 사용하여 HourAE, ClusterAE, TimeAE, RoCA, DualAE를 각각 학습하고 VUS 및 ClusterAE 임계치 평가를 실행한다. 한 사업자만 확인할 때는 `--plmn P0480`을 추가한다. TEST는 기본 실험에서 보류한다. 자체 모델의 방금 계산한 VUS는 입력 및 window가 동일한 때만 재사용한다. RoCA는 별도 학습·export 및 재평가 흐름을 유지한다. ClusterAE 임계치 비교는 동일 raw signature의 새 checkpoint에 저장된 clean TRAIN score를 이용한다.
