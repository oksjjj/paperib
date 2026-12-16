# results/

실험 지표·스윕 요약 (가중치 `.pt` 제외). Codex / 원격에서도 동일 숫자를 보도록 git에 추적한다.

```text
results/
│   ├── valid_metrics.json
│   ├── hp_random_results.csv
│   └── …
└── roca/{PLMN}/
    └── valid_metrics.json
```

예측 시계열 전체는 `data/predictions/*.json`.
라벨은 `data/labels/*_labels.json`.


## 저장된 VALID score 재평가 결과

`python -m evaluation.eval_metrics --all` 실행 시:

- `metrics_summary.csv/json`: 사업자·모델별 전체 평가 지표
- `vus_summary.csv/json`: VUS 계열 평가 지표
- `clusterae_threshold_summary.csv/json`: 이미 저장된 임계치 비교 방법의 재평가 지표 (비교 결과가 있을 때)

각 prediction JSON의 `metrics`와 `paper_metrics`도 갱신한다.
일부 사업자/모델만 평가하면 요약은 이번 실행에서 성공한 범위의 결과로 덮어쓴다.
미정의 지표는 JSON에서 `null`, CSV에서는 빈 칸으로 저장한다.
