"""timeseries_base의 LSTM AE와 feature_base의 MLP AE를 독립적으로 학습하는 DualAE."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
import torch

from core.data import prepare_unlabeled_base
from core.features import SAMPLE_MINUTES, time_features, fit_robust_scaler
from core.labels import anomaly_mask_for_times, load_labels
from core.metrics import evaluate_valid, resolve_vus_window
from core.predictions import finite_values, prediction_payload, save_prediction
from models.config import (
    AEConfig, MIN_AE_TRAIN_POINTS, add_ae_arguments, ae_config_values,
    ae_target_plmns, validate_ae_arguments,
)
from models.pointae import (
    PointAutoEncoder, device_for_run, fit_decontaminated_group,
    score_grouped_models,
)
from models.dualae.temporal import LSTMWindowAutoEncoder

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("dual_temporal_ae", "dual_point_ae", "dual_ae")
# 기본 window는 12 point(5분 간격 기준 1시간), 최소 2 point는 시계열 비교에 필요하다.
DEFAULT_DUALAE_WINDOW = 12
MIN_TEMPORAL_WINDOW = 2
# 현재 실험에서는 한 feature를 사용한다. 여러 feature를 지정할 수도 있다.
DEFAULT_TIMESERIES_BASE_COLUMNS = ("M971",)


def resolve_base_columns(
    cols: list[str], timeseries_base_cols: list[str] | tuple[str, ...],
) -> tuple[list[str], list[str]]:
    """시계열 AE의 복원 대상과 나머지 point AE의 복원 대상을 분리한다."""
    timeseries_base_cols = list(timeseries_base_cols)
    if not timeseries_base_cols:
        raise ValueError("timeseries_base feature를 하나 이상 지정해야 합니다.")
    if len(set(timeseries_base_cols)) != len(timeseries_base_cols):
        raise ValueError("timeseries_base feature를 중복 지정할 수 없습니다.")
    missing = [c for c in timeseries_base_cols if c not in cols]
    if missing:
        raise ValueError(f"사용할 수 없는 timeseries_base feature: {missing}")
    # timeseries_base는 지정한 열 순서, feature_base는 원래 feature 순서를 유지한다.
    feature_base_cols = [c for c in cols if c not in timeseries_base_cols]
    if not feature_base_cols:
        raise ValueError("feature_base feature가 하나 이상 남아 있어야 합니다.")
    return timeseries_base_cols, feature_base_cols


def causal_windows(timeseries_base: np.ndarray, window: int) -> np.ndarray:
    """(N, K)의 현재·과거 W개 시점을 (N-W+1, W, K)의 LSTM window로 구성한다."""
    if timeseries_base.ndim != 2 or timeseries_base.shape[1] == 0:
        raise ValueError("timeseries_base는 feature가 하나 이상인 2차원 배열이어야 합니다.")
    if window < MIN_TEMPORAL_WINDOW or len(timeseries_base) < window:
        raise ValueError("window 길이가 유효하지 않습니다.")
    # np.lib.stride_tricks.sliding_window_view(): 길이 W의 window를 한 칸씩
    # 이동하며 겹치는 구간을 생성한다. 데이터를 복사하지 않고 view를 반환한다.
    # timeseries_base의 shape은 (N, K)이다. N은 시점 수, K는 feature 수이다.
    # axis=0은 시간축(행) 방향으로만 window를 생성한다는 뜻이다.
    # 반환 shape: (N-W+1, K, W)
    #   axis 0: window 번호 (N-W+1개)
    #   axis 1: feature 번호 (K개)
    #   axis 2: window 내부의 시점 번호 (W개)
    # 예: N=6, K=2, W=3인 입력
    #   [[1, 10], [2, 20], [3, 30], [4, 40], [5, 50], [6, 60]]
    #   → windows.shape = (4, 2, 3)
    #   → windows[0] = [[1, 2, 3], [10, 20, 30]] (feature별 시점 배열)
    windows = np.lib.stride_tricks.sliding_window_view(timeseries_base, window, axis=0)
    # transpose(0, 2, 1): axis 0은 유지하고 axis 1과 axis 2의 순서를 바꾼다.
    #   (N-W+1, K, W) → (N-W+1, W, K)
    #   예: (4, 2, 3) → (4, 3, 2)
    #   첫 window: [[1, 2, 3], [10, 20, 30]] → [[1, 10], [2, 20], [3, 30]]
    #   이제 각 시점의 K개 feature가 함께 묶이고 오래된 시점부터 정렬된다.
    # LSTM은 시간축을 별도로 처리하므로 (window 개수, W, K)를 유지한다.
    # .copy(): 원본 배열과 메모리를 공유하지 않는 독립적인 배열을 반환한다.
    return windows.transpose(0, 2, 1).copy()


def fit_branch(values, conditions, n_train, cfg, device, name, *, model_factory=PointAutoEncoder):
    """각 branch의 TRAIN만으로 독립적인 Stage-1 제거와 Final AE 학습을 수행한다."""
    if values.ndim == 3:
        # RobustScaler는 2차원 입력을 받는다. 기존과 동일하게 window의 각 시점·feature
        # 조합별로 스케일을 추정하기 위해 (N_window, W, K) → (N_window, W*K)로 펼친다.
        # 이는 공통 전처리/학습 형식일 뿐이며, LSTM 내부에서 다시 (B,W,K)로 복원한다.
        values = values.reshape(len(values), -1)
    art = fit_decontaminated_group(
        values[:n_train], cfg=cfg, device=device, group_seed=0,
        group_name=name, time_features=conditions[:n_train], model_factory=model_factory,
    )
    z, mse = score_grouped_models(
        values, np.zeros(len(values), dtype=int), {0: art},
        n_features=values.shape[1], cfg=cfg, device=device,
        time_features=conditions, model_factory=model_factory,
    )
    print(f"{name}: train_samples={art.n_train} removed={art.n_removed} "
          f"final_loss={art.final_final_loss:.6f}", flush=True)
    return art, z, mse


def run(
    plmn: str,
    cfg: AEConfig,
    window: int = DEFAULT_DUALAE_WINDOW,
    eval_test: bool = False,
    timeseries_base_cols: list[str] | tuple[str, ...] = DEFAULT_TIMESERIES_BASE_COLUMNS,
):
    device = device_for_run()
    prep = prepare_unlabeled_base(plmn, cfg.timezone)
    a, b = prep["train_end"], prep["valid_end"]
    cols = list(prep["cols"])
    timeseries_base_cols, feature_base_cols = resolve_base_columns(cols, timeseries_base_cols)
    if window < MIN_TEMPORAL_WINDOW or a - window + 1 < MIN_AE_TRAIN_POINTS:
        raise ValueError("TRAIN에서 충분한 window를 구성할 수 없습니다.")
    values = np.concatenate([prep["train"], prep["valid"], prep["test"]], axis=0)
    # N개 시점, F개 전체 feature 중 K개를 timeseries_base로 사용한다.
    # timeseries_base: (N, K), feature_base: (N, F-K).
    timeseries_base = values[:, [cols.index(c) for c in timeseries_base_cols]]
    feature_base = values[:, [cols.index(c) for c in feature_base_cols]]
    context = time_features(prep["local_times"])
    temporal_conditions = ["sin", "cos"]
    point_conditions = [*temporal_conditions, *timeseries_base_cols]
    n = len(values)

    # Temporal AE: window 끝 시점의 sin/cos를 조건으로 사용한다.
    # TRAIN window는 끝 시점이 TRAIN 안에 있는 것만 사용한다.
    # VALID/TEST가 시작되더라도 window를 새로 시작하지 않고 이전 구간의
    # 관측값을 이어서 사용한다.
    # 예: window=3이면 VALID 첫 시점의 window는
    # TRAIN 마지막 2개 시점과 VALID 첫 시점으로 구성된다.
    # 현재 시점 이후의 미래 데이터는 포함하지 않는다.
    offset = window - 1
    windows = causal_windows(timeseries_base, window)
    # model_factory: 공통 학습·추론 함수가 어떤 AE를 생성할지 지정하는 callable이다.
    # 기본값은 PointAutoEncoder(MLP)이지만, 여기서는 LSTMWindowAutoEncoder를 사용한다.
    # functools.partial(): 함수나 클래스의 일부 인자를 미리 지정한 callable을 만든다.
    # partial(LSTMWindowAutoEncoder, window=window)는 window만 미리 지정하며,
    # 이 시점에 LSTM 모델을 생성하는 것은 아니다.
    # 이후 공통 함수가 n_features, hidden_dim, latent_dim, time_dim을 넘겨 모델을 생성한다.
    # 예: window=12이면 model_factory(n_features=12, hidden_dim=32, latent_dim=8, time_dim=2)
    #     → LSTMWindowAutoEncoder(n_features=12, hidden_dim=32, latent_dim=8, time_dim=2, window=12)
    # Stage-1, Final AE 및 추론 모델을 동일한 구조로 각각 생성할 수 있다.
    temporal_art, temporal_z, temporal_mse = fit_branch(
        windows, context[offset:], a - offset, cfg, device, "DualAE Temporal",
        model_factory=partial(LSTMWindowAutoEncoder, window=window),
    )
    # Temporal AE는 완성된 window마다 z-score와 MSE를 하나씩 반환한다.
    # 첫 window는 원본의 0~W-1번 시점으로 구성되며, 첫 score는 끝 시점(W-1번)에 대응한다.
    # 따라서 score 배열의 길이는 N-W+1이고, 원본 시간축(N개 시점)과 맞추려면
    # 앞쪽에 offset=W-1개의 빈 값을 추가해야 한다.
    # np.pad(array, (before, after), constant_values=값): 1차원 배열의 앞과 뒤에
    # 지정한 개수만큼 값을 추가한다. 기본 mode="constant"는 지정된 상수로 채운다.
    # (offset, 0)은 앞에 offset개를 추가하고 뒤에는 아무것도 추가하지 않는다는 뜻이다.
    # 예: N=5, W=3이면 offset=2이고, score=[0.2, 0.5, 0.8]에서
    #   np.pad(score, (2, 0), constant_values=np.nan) → [NaN, NaN, 0.2, 0.5, 0.8].
    # 처음 W-1개 시점은 완성된 window가 없어 score를 계산할 수 없으므로 NaN으로 둔다.
    # z-score와 원래 복원오차 MSE 모두 같은 방식으로 정렬한다.
    temporal_z = np.pad(temporal_z, (offset, 0), constant_values=np.nan)
    temporal_mse = np.pad(temporal_mse, (offset, 0), constant_values=np.nan)

    # Point AE: 현재 시점의 timeseries_base K개는 복원 대상이 아니라 조건이다.
    # 전체 TRAIN에서 각 열의 RobustScaler를 fit하고 Stage-1/Final 사이에 고정한다.
    # 복원 대상인 feature_base의 scaler는 각 단계에서 새로 fit한다.
    timeseries_base_scaler = fit_robust_scaler(timeseries_base[:a])
    timeseries_base_scaled = timeseries_base_scaler.transform(timeseries_base)
    # 시간 sin/cos 2개와 현재 timeseries_base K개를 연결한다. shape: (N, 2+K).
    point_ae_context = np.column_stack([context, timeseries_base_scaled]).astype(np.float32)
    point_art, point_z, point_mse = fit_branch(
        feature_base, point_ae_context, a, cfg, device, "DualAE Point",
    )

    # 두 branch의 clean TRAIN 기준 z-score 중 큰 값을 사용한다.
    # z>threshold의 OR와 동일하며, 통합 score를 별도로 재표준화하지 않는다.
    # Temporal warm-up 동안은 Point score만 존재한다.
    #
    # np.fmax(a, b): 같은 위치끼리 비교해 더 큰 값을 고른다. 결과는 a, b와 같은 shape.
    #   np.maximum과 달리, 한쪽이 NaN이면 NaN이 아닌 쪽 값을 쓴다.
    #   예: temporal_z = [NaN, NaN, 1.2, 4.0]
    #       point_z    = [0.5, 2.1, 3.0, 1.1]
    #       np.fmax    → [0.5, 2.1, 3.0, 4.0]
    #   앞의 두 시점은 Temporal window가 아직 안 채워져 NaN이므로 Point 점수만 남는다.
    #   np.maximum이었다면 그 자리가 NaN이 되어 warm-up 구간 점수가 사라진다.
    # 둘 다 NaN이면 결과도 NaN이다.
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
        "config": asdict(cfg), "window": window,
        "temporal_architecture": "LSTM", "point_architecture": "MLP",
        "timeseries_base_columns": timeseries_base_cols,
        "feature_base_columns": feature_base_cols,
        "temporal_artifacts": temporal_art.checkpoint_payload(include_losses=True),
        "point_artifacts": point_art.checkpoint_payload(include_losses=True),
        "point_timeseries_base_scaler": timeseries_base_scaler,
        "temporal_conditions": temporal_conditions,
        "point_conditions": point_conditions,
    }, path)

    # 전문가 라벨은 두 모델 학습과 모든 score 산출이 끝난 뒤에만 읽는다.
    # 개별 branch도 기존 전체 이상 이벤트 GT를 사용한다(유형별 GT 평가는 아님).
    y = anomaly_mask_for_times(prep["times"], load_labels(plmn).get("labels"))
    vus_window = resolve_vus_window(y[a:b], None)
    branches = (
        ("dual_temporal_ae", temporal_z, temporal_mse, timeseries_base_cols, temporal_art),
        ("dual_point_ae", point_z, point_mse, feature_base_cols, point_art),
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
            training = {
                "config": asdict(cfg), "window": window,
                "temporal_architecture": "LSTM", "point_architecture": "MLP",
                "timeseries_base_columns": timeseries_base_cols,
                "feature_base_columns": feature_base_cols,
                "time_encoding": "하루 시각의 sin/cos",
            }
            # TemporalAE와 PointAE의 개별 평가 결과에는 각 AE의 학습 통계를 기록한다.
            if art is not None:
                training.update(n_train=art.n_train, n_removed_stage1=art.n_removed,
                                final_train_mse_mean=art.final_score_mean,
                                final_train_mse_std=art.final_score_std)
            else:
                # DualAE는 두 AE의 이상 점수를 결합하므로 별도의 학습 통계가 없다.
                training["fusion"] = "두 가지 z-score 중 큰 값"
            if model == "dual_temporal_ae":
                training["condition_columns"] = temporal_conditions
            elif model == "dual_point_ae":
                training["condition_columns"] = point_conditions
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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    add_ae_arguments(p)
    p.add_argument("--window", type=int, default=DEFAULT_DUALAE_WINDOW)
    # nargs="+": 옵션을 지정하면 feature명을 하나 이상 입력한다.
    # 생략하면 기본 목록을 사용한다. 나머지 열은 자동으로 feature_base가 된다.
    p.add_argument(
        "--timeseries_base_cols", nargs="+", metavar="FEATURE",
        default=DEFAULT_TIMESERIES_BASE_COLUMNS,
        help="시계열 AE의 복원 대상 feature 목록. 여러 feature는 공백으로 구분한다. "
             "예: --timeseries_base_cols M971 M185 (기본값: %(default)s)",
    )
    args = p.parse_args()

    validate_ae_arguments(p, args)
    if args.window < MIN_TEMPORAL_WINDOW:
        p.error(f"--window는 {MIN_TEMPORAL_WINDOW} 이상이어야 합니다")
    cfg = AEConfig(**ae_config_values(args))

    for plmn in ae_target_plmns(args):
        run(plmn=plmn, cfg=cfg, window=args.window, eval_test=args.eval_test,
            timeseries_base_cols=args.timeseries_base_cols)


if __name__ == "__main__":
    main()
