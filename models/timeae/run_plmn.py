"""시간 분할 없이 sin/cos 조건을 사용하는 사업자별 단일 TimeAE 실행 코드."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from core.features import SAMPLE_MINUTES, time_features
from core.data import prepare_unlabeled_base
from core.labels import anomaly_mask_for_times, load_labels
from core.metrics import evaluate_valid, resolve_vus_window
from core.predictions import finite_values, prediction_payload, save_prediction
from models.config import AEConfig, add_ae_arguments, validate_ae_arguments
from models.pointae import device_for_run, fit_decontaminated_group, score_grouped_models

ROOT = Path(__file__).resolve().parents[2]


def run(plmn, cfg, eval_test=False):
    device = device_for_run()
    prep = prepare_unlabeled_base(plmn, cfg.timezone)
    a, b = prep["train_end"], prep["valid_end"]
    context = time_features(prep["local_times"])
    # 전체 TRAIN을 하나의 그룹으로 처리한다. 시간대별 모델 분할은 없다.
    art = fit_decontaminated_group(
        prep["train"], cfg=cfg, device=device, group_seed=0,
        group_name="TimeAE", time_features=context[:a],
    )
    scores = {}
    model_cache = {}
    for name, lo, hi in (("valid", a, b), ("test", b, len(context))):
        if name == "test" and not eval_test:
            continue
        # score_grouped_models는 HourAE/ClusterAE와 같은 "그룹별 모델" 형식을 받는다.
        #   group_ids: 각 행이 몇 번 그룹인지. TimeAE는 모델이 하나라 전부 0.
        #     np.zeros(hi-lo) → 길이 = 이번 split 행 수, 값 = 모두 0. 예: [0,0,0,...]
        #   artifacts: {그룹번호: 학습 결과}. TimeAE는 art가 1개뿐이라 {0: art}로 맞춘다.
        #     HourAE는 {0: art0, 1: art1, ...}, ClusterAE는 context 번호가 키가 된다.
        scores[name] = score_grouped_models(
            prep[name], np.zeros(hi-lo, dtype=int), {0: art},
            n_features=len(prep["cols"]), cfg=cfg, device=device,
            time_features=context[lo:hi], model_cache=model_cache,
        )

    # checkpoint에는 두 단계 scaler/weight 및 시간 feature 정의를 보존한다.
    # path = 저장할 파일. 예: models/timeae/model/P2291/time_ae.pt
    # path.parent = 그 파일이 들어갈 폴더. 예: models/timeae/model/P2291
    # torch.save는 파일을 쓰지만, 폴더가 없으면 실패하므로 먼저 폴더를 만든다.
    #   parents=True  → 중간 폴더(model 등)가 없어도 위쪽부터 같이 생성
    #   exist_ok=True → 폴더가 이미 있어도 에러 없이 통과
    path = ROOT / "models/timeae/model" / plmn / "time_ae.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"feature_columns": prep["cols"], "config": asdict(cfg),
                "time_dim": 2, "time_encoding": "하루 시각의 sin/cos",
                "artifacts": art.checkpoint_payload(include_losses=True)}, path)

    # 전문가 라벨은 학습과 점수 산출이 모두 끝난 뒤 평가에만 읽는다.
    y = anomaly_mask_for_times(prep["times"], load_labels(plmn).get("labels"))
    window = resolve_vus_window(y[a:b], None)
    threshold = float(cfg.threshold_sigma)
    for name, lo, hi in (("valid", a, b), ("test", b, len(y))):
        if name == "test" and not eval_test:
            continue
        z, mse = scores[name]
        times = prep["times"].iloc[lo:hi].reset_index(drop=True)
        bundle = evaluate_valid(y[lo:hi], z, threshold,
                                vus_window=window, sample_minutes=SAMPLE_MINUTES)
        payload = prediction_payload(
            plmn=plmn, source=f"time_ae_{name}", model="time_ae",
            run_name="하루 시각 조건 단일 모델", eval_split=name, times=times,
            scores=z, threshold=threshold, threshold_method="clean TRAIN MSE 평균+표준편차 배수",
            feature_columns=prep["cols"], split=prep["split"], bundle=bundle,
        )
        payload["timezone"] = cfg.timezone
        payload["metrics"].update(train_labels_used=False, validation_labels_used_for_training=False)
        payload["training"] = {
            "config": asdict(cfg), "time_encoding": "하루 시각의 sin/cos",
            "n_train": art.n_train, "n_removed_stage1": art.n_removed,
            "final_train_mse_mean": art.final_score_mean,
            "final_train_mse_std": art.final_score_std,
        }
        payload["score_series"]["raw_reconstruction_mse"] = finite_values(mse)
        out = save_prediction(payload)
        print(f"{plmn} {name} VUS-PR={payload['metrics']['vus_pr']} | 저장: {out}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plmn", default="P0480")
    p.add_argument("--eval_test", action="store_true")
    # HourAE와 동일한 기본 학습 설정으로 비교한다.
    add_ae_arguments(p)
    args = vars(p.parse_args())
    plmn, eval_test = args.pop("plmn"), args.pop("eval_test")
    cfg = AEConfig(**args)
    validate_ae_arguments(p, cfg, full=False)
    run(plmn, cfg, eval_test)


if __name__ == "__main__":
    main()
