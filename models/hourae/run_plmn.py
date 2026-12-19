#!/usr/bin/env python3
"""하루를 24개 고정 시간대로 나누는 HourAE 실행 코드.

각 local hour h ∈ {0,...,23}에 대해 다음 과정을 독립적으로 수행한다.

1. 해당 hour의 모든 unlabeled TRAIN point로 Stage-1 AutoEncoder를 학습한다.
2. TRAIN point별 reconstruction MSE를 계산한다.
3. reconstruction error 상위 q%(기본 5%)를 anomaly candidate로 제거한다.
4. 남은 point만 사용해 새로운 Final AutoEncoder를 처음부터 다시 학습한다.
5. retained TRAIN의 최종 reconstruction error 분포를 계산한다.
6. 각 point score를 z=(MSE-mean_h)/std_h 형태로 보정한다.
7. z > threshold_sigma이면 anomaly point로 판단한다.

모델 학습, decontamination, score 생성에는 anomaly label을 사용하지 않는다.
전문가 label은 모든 score가 결정된 뒤 VALID/TEST 평가에만 사용한다.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO / "models" / "hourae" / "model"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from core.features import SAMPLE_MINUTES, HOURS_PER_DAY
from core.data import prepare_unlabeled_base
from core.labels import anomaly_mask_for_times, load_labels
from core.metrics import evaluate_valid, resolve_vus_window
from core.predictions import finite_values, prediction_payload, metric_payload, save_prediction
from models.pointae import (
    DecontaminatedAEArtifacts,
    device_for_run,
    fit_decontaminated_group,
    score_grouped_models,
    set_seed,
)


from models.config import AEConfig, add_ae_arguments, ae_config_values, validate_ae_arguments

def hour_summary(
    artifacts: dict[int, DecontaminatedAEArtifacts],
    cfg: AEConfig,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # 하루를 고정 24시간대로 나눈 후 같은 hour에 속한 TRAIN 행만 모아 독립 AE를 학습한다.
    for hour in range(HOURS_PER_DAY):
        art = artifacts[hour]
        rows.append(
            {
                "hour": hour,
                **art.training_summary(cfg.threshold_sigma),
            }
        )

    return rows


def save_checkpoint(
    plmn: str,
    artifacts: dict[int, DecontaminatedAEArtifacts],
    cols: list[str],
    cfg: AEConfig,
) -> str:
    # 학습 결과를 PLMN별 .pt 한 파일에 묶어 저장한다.
    # path = 저장할 파일. 예: models/hourae/model/P2291/hour_ae.pt
    # path.parent = 그 파일이 들어갈 폴더. 예: models/hourae/model/P2291
    # torch.save는 파일을 쓰지만, 폴더가 없으면 실패하므로 먼저 폴더를 만든다.
    #   parents=True  → 중간 폴더(model 등)가 없어도 위쪽부터 같이 생성
    #   exist_ok=True → 폴더가 이미 있어도 에러 없이 통과
    path = MODEL_DIR / plmn / "hour_ae.pt"
    path.parent.mkdir(parents=True, exist_ok=True)

    # torch.save에 넣는 dict 구조:
    #   feature_columns — 학습에 쓴 metric 컬럼 이름 목록 (추론 시 동일 순서 필요)
    #   config          — AEConfig를 dict로 변환한 하이퍼파라미터
    #   hours           — 시간대(0~23)별 모델·스케일러·점수 통계
    #     final_state / stage1_state — AE 가중치 (추론은 주로 final_state)
    #     stage1_scaler / final_scaler — 각 단계 RobustScaler
    #     stage1_threshold_mse — Stage-1에서 상위 % 자를 때 쓴 MSE 경계
    #     final_score_mean / final_score_std — clean TRAIN MSE의 평균·표준편차 (z-score용)
    #     n_train / n_removed — 원래 TRAIN 수, Stage-1에서 제거한 수
    torch.save(
        {
            "feature_columns": cols,
            "config": asdict(cfg),
            "hours": {
                str(hour): art.checkpoint_payload()
                for hour, art in artifacts.items()
            },
        },
        path,
    )
    return str(path)


def write_prediction(
    *,
    plmn: str,
    split_name: str,
    times: pd.Series,
    local_times: pd.Series,
    hours: np.ndarray,
    scores: np.ndarray,
    raw_mse: np.ndarray,
    threshold: float,
    bundle: dict[str, Any],
    cols: list[str],
    cfg: AEConfig,
    artifacts: dict[int, DecontaminatedAEArtifacts],
    split_meta: dict[str, str],
) -> str:
    payload = prediction_payload(
        plmn=plmn, source=f"hour_ae_{split_name}", model="hour_ae",
        run_name="24h_iterative", eval_split=split_name,
        times=times, scores=scores, threshold=threshold,
        threshold_method="per_hour_clean_train_mse_mean_plus_sigma",
        feature_columns=cols, split=split_meta, bundle=bundle,
    )
    payload["timezone"] = cfg.timezone
    payload["n_hour_models"] = HOURS_PER_DAY
    payload["metrics"].update(
        test_held_out=split_name != "test", train_labels_used=False,
        validation_labels_used_for_training=False,
    )
    payload.update({
        "training": {
            "method": "24_hour_autoencoder_iterative_decontamination",
            "config": asdict(cfg),
            "hour_models": hour_summary(artifacts, cfg),
            "note": (
                "Stage-1에서 reconstruction error 상위 구간을 제거한 뒤, "
                "남은 TRAIN 포인트로 Final AutoEncoder를 처음부터 다시 학습한다. "
                "라벨은 학습·점수 산출이 모두 끝난 뒤에만 읽는다."
            ),
        },
    })
    payload["score_series"].update(
        local_times=[pd.Timestamp(x).isoformat() for x in local_times],
        raw_reconstruction_mse=finite_values(raw_mse),
        hours=[int(x) for x in hours],
    )
    return save_prediction(payload)


def run(
    *,
    plmn: str,
    cfg: AEConfig,
    eval_test: bool,
) -> dict[str, Any]:
    set_seed(cfg.seed)
    # 실행 장치 결정 후 라벨 없이 원본 데이터와 시간순 split을 준비한다.
    device = device_for_run()
    prep = prepare_unlabeled_base(plmn, cfg.timezone)
    hours = prep["local_times"].dt.hour.to_numpy(dtype=np.int16)
    a, b = prep["train_end"], prep["valid_end"]
    prep["train_hours"] = hours[:a]
    prep["valid_hours"] = hours[a:b]
    prep["test_hours"] = hours[b:]

    print(
        f"device={device} PLMN={plmn} features={len(prep['cols'])} "
        f"timezone={cfg.timezone}",
        flush=True,
    )
    print(
        f"stage1_remove_pct={cfg.stage1_remove_pct}% "
        f"threshold=mean+{cfg.threshold_sigma}sigma",
        flush=True,
    )
    print(
        "이상 라벨 없이 24개 시간대별 AutoEncoder를 학습한다",
        flush=True,
    )

    t0 = time.time()
    artifacts: dict[int, DecontaminatedAEArtifacts] = {}

    for hour in range(HOURS_PER_DAY):
        # flatnonzero: 조건이 True인 위치의 1차원 인덱스 배열을 반환한다.
        # 예: train_hours가 [0,3,0]이면 hour=0일 때 idx=[0,2].
        idx = np.flatnonzero(prep["train_hours"] == hour)
        # HourAE에서는 hour 번호를 group_seed로 사용한다.
        # 공통 fit_decontaminated_group() 안에서
        #   Stage-1 seed = cfg.seed + hour
        #   Final seed   = cfg.seed + 1000 + hour
        # 로 계산된다. 따라서 hour별 AE끼리, 그리고 같은 hour의 Stage-1/Final끼리
        # 서로 다른 초기 weight와 shuffle 순서에서 시작한다.
        art = fit_decontaminated_group(
            prep["train"][idx],
            cfg=cfg,
            device=device,
            group_seed=hour,
            group_name=f"hour {hour:02d}",
        )
        artifacts[hour] = art

        print(
            f"  hour={hour:02d} train_samples={art.n_train} "
            f"removed={art.n_removed} clean_samples={art.n_train - art.n_removed} "
            f"stage1_loss={art.stage1_final_loss:.6f} "
            f"final_loss={art.final_final_loss:.6f}",
            flush=True,
        )

    # 모델 학습이 끝난 후 각 split의 모든 시점에 해당 그룹의 최종 모델을 적용한다.
    # TRAIN의 제거된 시점도 여기서 점수를 계산한다. 추론이므로 파라미터를 갱신하지 않는다.
    model_cache = {}
    train_scores, _train_raw = score_grouped_models(
        prep["train"],
        prep["train_hours"],
        artifacts,
        n_features=len(prep["cols"]),
        cfg=cfg,
        device=device,
        model_cache=model_cache,
    )
    valid_scores, valid_raw = score_grouped_models(
        prep["valid"],
        prep["valid_hours"],
        artifacts,
        n_features=len(prep["cols"]),
        cfg=cfg,
        device=device,
        model_cache=model_cache,
    )
    if eval_test:
        test_scores, test_raw = score_grouped_models(
            prep["test"],
            prep["test_hours"],
            artifacts,
            n_features=len(prep["cols"]),
            cfg=cfg,
            device=device,
            model_cache=model_cache,
        )

    # 그룹별 clean TRAIN 평균/표준편차로 이미 z-score를 만들었으므로 공통 z 임계치를 사용한다.
    threshold = float(cfg.threshold_sigma)
    # 후속 임계치 실험에서 모델을 다시 학습할 필요가 없도록 scaler와 가중치 등을 저장한다.
    model_path = save_checkpoint(
        plmn,
        artifacts,
        prep["cols"],
        cfg,
    )

    print(
        "학습·점수 산출 완료; 평가용으로만 전문가 라벨을 읽는다",
        flush=True,
    )
    # 중요: 학습과 점수 산출이 완료된 뒤에야 전문가 GT를 읽는다. 아래에서는 성능 평가에만 사용한다.
    label_doc = load_labels(plmn)
    y_full = anomaly_mask_for_times(
        prep["times"],
        label_doc.get("labels"),
    )
    # 점수와 GT가 동일한 시간순 split 및 인덱스를 사용하도록 원본 마스크를 자른다.
    y_valid = y_full[prep["train_end"] : prep["valid_end"]]
    y_test = y_full[prep["valid_end"] :]

    # VUS 평가용 범위 설정과 운영 threshold 기반 point/event 성능을 공통 평가 함수에서 계산한다.
    valid_vus_window = resolve_vus_window(y_valid, None)
    valid_bundle = evaluate_valid(
        y_valid,
        valid_scores,
        threshold,
        vus_window=valid_vus_window,
        sample_minutes=SAMPLE_MINUTES,
    )

    valid_times = prep["times"].iloc[
        prep["train_end"] : prep["valid_end"]
    ].reset_index(drop=True)
    valid_local_times = prep["local_times"].iloc[
        prep["train_end"] : prep["valid_end"]
    ].reset_index(drop=True)

    # UI에서 동일 시점의 점수, threshold, 예측 이벤트와 평가 결과를 확인할 수 있도록 저장한다.
    valid_path = write_prediction(
        plmn=plmn,
        split_name="valid",
        times=valid_times,
        local_times=valid_local_times,
        hours=prep["valid_hours"],
        scores=valid_scores,
        raw_mse=valid_raw,
        threshold=threshold,
        bundle=valid_bundle,
        cols=prep["cols"],
        cfg=cfg,
        artifacts=artifacts,
        split_meta=prep["split"],
    )

    result: dict[str, Any] = {
        "plmn": plmn,
        "model_path": model_path,
        "valid_path": valid_path,
        "valid": metric_payload(valid_bundle),
        "elapsed_sec": time.time() - t0,
        "train_labels_used": False,
    }

    print(
        f"VALID VUS-PR={valid_bundle['primary']['vus_pr']} "
        f"PR-AUC={valid_bundle['pr_auc']} "
        f"Event-F1={valid_bundle['event']['f1']} "
        f"Event-Recall={valid_bundle['event']['recall']} "
        f"FA/day={valid_bundle['operational']['false_alarms_per_day']} "
        f"VUS-window={valid_vus_window}",
        flush=True,
    )

    print("GT event score diagnostics:", flush=True)
    for row in valid_bundle.get("event_score_diagnostics") or []:
        pct = row.get("max_score_percentile")
        pct_text = "N/A" if pct is None else f"{100.0 * pct:.1f}%"
        print(
            f"  event={row['event_id']} max_score_percentile={pct_text} "
            f"detected={row['detected']} "
            f"pred_points={row['n_pred_points']}",
            flush=True,
        )

    finite_train = train_scores[np.isfinite(train_scores)]
    if finite_train.size:
        print(
            f"TRAIN score: mean={np.mean(finite_train):.3f} "
            f"std={np.std(finite_train):.3f} "
            f"q99={np.quantile(finite_train, 0.99):.3f} "
            f"max={np.max(finite_train):.3f}",
            flush=True,
        )

    # TEST 평가를 요청한 경우에만 최종 TEST 결과를 계산하고 저장한다.
    if eval_test:
        test_bundle = evaluate_valid(
            y_test,
            test_scores,
            threshold,
            vus_window=valid_vus_window,
            sample_minutes=SAMPLE_MINUTES,
        )
        test_times = prep["times"].iloc[
            prep["valid_end"] :
        ].reset_index(drop=True)
        test_local_times = prep["local_times"].iloc[
            prep["valid_end"] :
        ].reset_index(drop=True)

        test_path = write_prediction(
            plmn=plmn,
            split_name="test",
            times=test_times,
            local_times=test_local_times,
            hours=prep["test_hours"],
            scores=test_scores,
            raw_mse=test_raw,
            threshold=threshold,
            bundle=test_bundle,
            cols=prep["cols"],
            cfg=cfg,
            artifacts=artifacts,
            split_meta=prep["split"],
        )
        result["test"] = metric_payload(test_bundle)
        result["test_path"] = test_path

        print(
            f"TEST VUS-PR={test_bundle['primary']['vus_pr']} "
            f"PR-AUC={test_bundle['pr_auc']} "
            f"Event-F1={test_bundle['event']['f1']} "
            f"Event-Recall={test_bundle['event']['recall']} "
            f"FA/day={test_bundle['operational']['false_alarms_per_day']} "
            f"VUS-window={valid_vus_window} (validation에서 고정)",
            flush=True,
        )

    return result


def main() -> None:
    # CLI 파서를 만들고, -h 도움말 description에 파일 맨 위 docstring(__doc__)을 넣는다.
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plmn", default="P0480")
    add_ae_arguments(p)
    p.add_argument(
        "--eval_test",
        action="store_true",
        help="기본은 validation만 평가한다. 이 옵션을 주면 남겨 둔 test 구간까지 평가한다.",
    )
    args = p.parse_args()

    validate_ae_arguments(p, args)

    # argparse로 받은 실험 설정을 AEConfig에 전달한다. 실제 모델 학습은 run()에서 시작한다.
    cfg = AEConfig(**ae_config_values(args))

    run(
        plmn=args.plmn,
        cfg=cfg,
        eval_test=args.eval_test,
    )


if __name__ == "__main__":
    main()
