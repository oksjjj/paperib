"""M971 시계열 AE와 Failure Cause point AE를 독립적으로 학습하는 DualAE."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from core.data import prepare_unlabeled_base
from core.features import SAMPLE_MINUTES, PAPER_PLMNS, time_features, fit_robust_scaler
from core.labels import anomaly_mask_for_times, load_labels
from core.metrics import evaluate_valid, resolve_vus_window
from core.predictions import finite_values, prediction_payload, save_prediction
from models.config import AEConfig, MIN_AE_TRAIN_POINTS, add_ae_arguments, validate_ae_arguments
from models.pointae import (
    device_for_run, fit_decontaminated_group,
    score_grouped_models,
)

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("dual_temporal_ae", "dual_point_ae", "dual_ae")
# 기본 window는 12 point(5분 간격 기준 1시간), 최소 2 point는 시계열 비교에 필요하다.
DEFAULT_DUALAE_WINDOW = 12
MIN_TEMPORAL_WINDOW = 2


def causal_windows(attempt: np.ndarray, window: int) -> np.ndarray:
    """현재 및 과거 M971만 포함하는 stride=1 window. 행 i의 끝은 i+window-1."""
    if window < MIN_TEMPORAL_WINDOW or len(attempt) < window:
        raise ValueError("window 길이가 유효하지 않습니다.")
    return np.lib.stride_tricks.sliding_window_view(attempt, window).copy()


def fit_branch(values, conditions, n_train, cfg, device, name):
    """각 branch의 TRAIN만으로 독립적인 Stage-1 제거와 Final AE 학습을 수행한다."""
    art = fit_decontaminated_group(
        values[:n_train], cfg=cfg, device=device, group_seed=0,
        group_name=name, time_features=conditions[:n_train],
    )
    z, mse = score_grouped_models(
        values, np.zeros(len(values), dtype=int), {0: art},
        n_features=values.shape[1], cfg=cfg, device=device,
        time_features=conditions,
    )
    print(f"{name}: train_samples={art.n_train} removed={art.n_removed} "
          f"final_loss={art.final_final_loss:.6f}", flush=True)
    return art, z, mse


def run(plmn: str, cfg: AEConfig, window: int = DEFAULT_DUALAE_WINDOW, eval_test: bool = False):
    device = device_for_run()
    prep = prepare_unlabeled_base(plmn, cfg.timezone)
    a, b = prep["train_end"], prep["valid_end"]
    cols = list(prep["cols"])
    if "M971" not in cols or len(cols) < 2:
        raise ValueError("M971과 Failure Cause feature가 필요합니다.")
    if window < MIN_TEMPORAL_WINDOW or a - window + 1 < MIN_AE_TRAIN_POINTS:
        raise ValueError("TRAIN에서 충분한 window를 구성할 수 없습니다.")
    values = np.concatenate([prep["train"], prep["valid"], prep["test"]], axis=0)
    attempt_idx = cols.index("M971")
    attempt = values[:, attempt_idx]
    cause_cols = [c for c in cols if c != "M971"]
    causes = np.delete(values, attempt_idx, axis=1)
    context = time_features(prep["local_times"])
    n = len(values)

    # Temporal AE: window 끝 시점의 sin/cos를 조건으로 사용한다.
    # TRAIN window는 끝 시점이 TRAIN 안에 있는 것만 사용한다.
    # VALID/TEST 첫 window는 이미 관측한 이전 split의 과거 데이터만 참조한다.
    offset = window - 1
    windows = causal_windows(attempt, window)
    temporal_art, temporal_z, temporal_mse = fit_branch(
        windows, context[offset:], a - offset, cfg, device, "DualAE Temporal",
    )
    # 원래 point 시간축으로 정렬한다. 처음 W-1개는 window가 없으므로 NaN이다.
    temporal_z = np.pad(temporal_z, (offset, 0), constant_values=np.nan)
    temporal_mse = np.pad(temporal_mse, (offset, 0), constant_values=np.nan)

    # Point AE: 현재 M971은 복원할 feature가 아니라 알려진 조건이다.
    # M971의 단위가 sin/cos와 크게 다르므로 전체 TRAIN에서만 RobustScaler를 fit한다.
    # 이 조건 scaler는 Stage-1/Final에서 고정하고, Cause scaler는 각 단계에서 새로 fit한다.
    attempt_scaler = fit_robust_scaler(attempt[:a, None])
    attempt_scaled = attempt_scaler.transform(attempt[:, None])
    point_context = np.column_stack([context, attempt_scaled]).astype(np.float32)
    point_art, point_z, point_mse = fit_branch(
        causes, point_context, a, cfg, device, "DualAE Point",
    )

    # 두 branch의 clean TRAIN 기준 z-score 중 큰 값을 사용한다.
    # z>threshold의 OR와 동일하며, 통합 score를 별도로 재표준화하지 않는다.
    # Temporal warm-up 동안은 Point score만 존재한다.
    combined_z = np.fmax(temporal_z, point_z)
    threshold = float(cfg.threshold_sigma)
    # path = 저장할 파일. 예: models/dualae/model/P2291/dual_ae.pt
    # path.parent = 그 파일이 들어갈 폴더. 예: models/dualae/model/P2291
    # torch.save는 파일을 쓰지만, 폴더가 없으면 실패하므로 먼저 폴더를 만든다.
    #   parents=True  → 중간 폴더(model 등)가 없어도 위쪽부터 같이 생성
    #   exist_ok=True → 폴더가 이미 있어도 에러 없이 통과
    path = ROOT / "models/dualae/model" / plmn / "dual_ae.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "config": asdict(cfg), "window": window, "cause_columns": cause_cols,
        "temporal_artifacts": temporal_art.checkpoint_payload(include_losses=True), "point_artifacts": point_art.checkpoint_payload(include_losses=True),
        "point_attempt_scaler": attempt_scaler,
        "temporal_conditions": ["sin", "cos"],
        "point_conditions": ["sin", "cos", "M971"],
    }, path)

    # 전문가 라벨은 두 모델 학습과 모든 score 산출이 끝난 뒤에만 읽는다.
    # 개별 branch도 기존 전체 이상 이벤트 GT를 사용한다(유형별 GT 평가는 아님).
    y = anomaly_mask_for_times(prep["times"], load_labels(plmn).get("labels"))
    vus_window = resolve_vus_window(y[a:b], None)
    branches = (
        ("dual_temporal_ae", temporal_z, temporal_mse, ["M971"], temporal_art),
        ("dual_point_ae", point_z, point_mse, cause_cols, point_art),
        ("dual_ae", combined_z, None, cols, None),
    )
    for split, lo, hi in (("valid", a, b), ("test", b, n)):
        if split == "test" and not eval_test:
            continue
        times = prep["times"].iloc[lo:hi].reset_index(drop=True)
        for model, z, mse, features, art in branches:
            s = z[lo:hi]
            source = f"{model}_{split}"
            bundle = evaluate_valid(y[lo:hi], s, threshold, vus_window=vus_window,
                                    sample_minutes=SAMPLE_MINUTES)
            training = {"config": asdict(cfg), "window": window,
                        "time_encoding": "하루 시각의 sin/cos"}
            if art is not None:
                training.update(n_train=art.n_train, n_removed_stage1=art.n_removed,
                                final_train_mse_mean=art.final_score_mean,
                                final_train_mse_std=art.final_score_std)
            else:
                training["fusion"] = "두 가지 z-score 중 큰 값"
            if model == "dual_point_ae":
                training["condition_columns"] = ["sin", "cos", "M971"]
            payload = prediction_payload(
                plmn=plmn, source=source, model=model, run_name="paperib",
                eval_split=split, times=times, scores=s, threshold=threshold,
                threshold_method=(
                    "두 가지 z-score 중 큰 값"
                    if art is None
                    else "clean TRAIN MSE 평균+표준편차 배수"
                ),
                feature_columns=features, split=prep["split"], bundle=bundle,
            )
            payload["timezone"] = cfg.timezone
            payload["metrics"].update(train_labels_used=False,
                                      validation_labels_used_for_training=False,
                                      gt_scope="전체 이상 이벤트")
            payload["training"] = training
            if mse is not None:
                payload["score_series"]["raw_reconstruction_mse"] = finite_values(mse[lo:hi])
            out = save_prediction(payload)
            print(f"{plmn} {source} VUS-PR={payload['metrics']['vus_pr']} | 저장: {out}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    # add_mutually_exclusive_group(): 서로 동시에 쓸 수 없는 옵션 묶음을 만든다.
    #   이 그룹에 넣은 옵션은 명령줄에서 하나만 줄 수 있다.
    #   --plmn P0110         → 한 사업자만 실행
    #   --all                → 논문 대상 10개 사업자 전부 실행
    #   --plmn P0110 --all   → argparse가 "not allowed with" 에러를 내고 종료
    # 둘 다 안 주면 --plmn 기본값 P0480으로 실행한다.
    scope = p.add_mutually_exclusive_group()
    scope.add_argument("--plmn", default="P0480")
    scope.add_argument("--all", action="store_true")
    p.add_argument("--window", type=int, default=DEFAULT_DUALAE_WINDOW)
    p.add_argument("--eval_test", action="store_true")
    add_ae_arguments(p)
    args = vars(p.parse_args())
    plmn, all_plmns = args.pop("plmn"), args.pop("all")
    window, eval_test = args.pop("window"), args.pop("eval_test")
    cfg = AEConfig(**args)
    validate_ae_arguments(p, cfg, full=False)
    if window < MIN_TEMPORAL_WINDOW:
        p.error("window는 2 이상이어야 합니다.")
    for target in PAPER_PLMNS if all_plmns else (plmn,):
        run(target, cfg, window, eval_test)


if __name__ == "__main__":
    main()
