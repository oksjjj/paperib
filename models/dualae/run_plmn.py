"""M971 시계열 AE와 Failure Cause point AE를 독립적으로 학습하는 DualAE."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from core.data import prepare_unlabeled_base
from core.features import PAPER_PLMNS
from core.labels import human_anomaly_mask, load_labels
from core.metrics import evaluate_valid, resolve_vus_window
from core.predictions import mask_to_labels, metric_payload
from models.hourae.training import Config
from models.pointae import (
    device_for_run, fit_decontaminated_group, fit_robust_scaler,
    score_grouped_models,
)
from models.timeae.run_plmn import time_features

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("dual_temporal_ae", "dual_point_ae", "dual_ae")


def causal_windows(attempt: np.ndarray, window: int) -> np.ndarray:
    """현재 및 과거 M971만 포함하는 stride=1 window. 행 i의 끝은 i+window-1."""
    if window < 2 or len(attempt) < window:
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
    print(f"{name}: train={art.n_train} removed={art.n_removed} "
          f"final_loss={art.final_final_loss:.6f}", flush=True)
    return art, z, mse


def run(plmn: str, cfg: Config, window: int = 12, eval_test: bool = False):
    device = device_for_run()
    prep = prepare_unlabeled_base(plmn, cfg.timezone)
    a, b = prep["train_end"], prep["valid_end"]
    cols = list(prep["cols"])
    if "M971" not in cols or len(cols) < 2:
        raise ValueError("M971과 Failure Cause feature가 필요합니다.")
    if window < 2 or a - window + 1 < 20:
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
    path = ROOT / "models/dualae/model" / plmn / "paperib/dual_ae.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "config": asdict(cfg), "window": window, "cause_columns": cause_cols,
        "temporal_artifacts": asdict(temporal_art), "point_artifacts": asdict(point_art),
        "point_attempt_scaler": attempt_scaler,
        "temporal_conditions": ["sin", "cos"],
        "point_conditions": ["sin", "cos", "M971"],
    }, path)

    # 전문가 라벨은 두 모델 학습과 모든 score 산출이 끝난 뒤에만 읽는다.
    # 개별 branch도 기존 전체 이상 이벤트 GT를 사용한다(유형별 GT 평가는 아님).
    y = human_anomaly_mask(prep["df"], load_labels(plmn).get("labels")).astype(bool)
    vus_window = resolve_vus_window(y[a:b], None)
    pred_dir = ROOT / "data/ib_data/predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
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
            pred = np.isfinite(s) & (s > threshold)
            source = f"{model}_{split}"
            labels = mask_to_labels(times, pred, s, source)
            bundle = evaluate_valid(y[lo:hi], s, threshold, vus_window=vus_window,
                                    sample_minutes=cfg.sample_minutes)
            series = {"times": [t.isoformat() for t in times],
                      "scores": [float(v) if np.isfinite(v) else None for v in s],
                      "threshold": threshold}
            if mse is not None:
                series["raw_reconstruction_mse"] = [
                    float(v) if np.isfinite(v) else None for v in mse[lo:hi]
                ]
            training = {"config": asdict(cfg), "window": window,
                        "time_encoding": "daily_slot_sin_cos"}
            if art is not None:
                training.update(n_train=art.n_train, n_removed_stage1=art.n_removed,
                                final_train_mse_mean=art.final_score_mean,
                                final_train_mse_std=art.final_score_std)
            else:
                training["fusion"] = "max_branch_z"
            if model == "dual_point_ae":
                training["condition_columns"] = ["sin", "cos", "M971"]
            payload = {
                "plmn": plmn, "source": source, "model": model,
                "run_name": "paperib", "eval_split": split,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "score_polarity": "higher_is_anomaly", "threshold": threshold,
                "threshold_method": "max_branch_z" if art is None else "clean_train_mse_mean_plus_sigma",
                "timezone": cfg.timezone, "feature_columns": features,
                "feature_mode": "core", "split": prep["split"],
                "n_scores": int(np.isfinite(s).sum()), "n_pred_points": int(pred.sum()),
                "n_pred_segments": len(labels), "labels": labels,
                "metrics": {**metric_payload(bundle), "train_labels_used": False,
                            "validation_labels_used_for_training": False,
                            "gt_scope": "all_attach_anomalies"},
                "training": training, "score_series": series,
            }
            out = pred_dir / f"{plmn}_{source}.json"
            out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"{plmn} {source} VUS-PR={payload['metrics']['vus_pr']} saved={out}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    scope = p.add_mutually_exclusive_group()
    scope.add_argument("--plmn", default="P0480")
    scope.add_argument("--all", action="store_true")
    p.add_argument("--window", type=int, default=12)
    p.add_argument("--eval_test", action="store_true")
    defaults = Config()
    for key in ("timezone", "stage1_remove_pct", "threshold_sigma", "hidden_dim",
                "latent_dim", "stage1_epochs", "final_epochs", "batch_size", "lr",
                "weight_decay", "seed"):
        value = getattr(defaults, key)
        p.add_argument("--" + key, type=type(value), default=value)
    args = vars(p.parse_args())
    plmn, all_plmns = args.pop("plmn"), args.pop("all")
    window, eval_test = args.pop("window"), args.pop("eval_test")
    cfg = Config(**args)
    if not 0 < cfg.stage1_remove_pct < 50 or cfg.threshold_sigma <= 0 or window < 2:
        p.error("제거 비율은 (0,50), threshold는 양수, window는 2 이상이어야 합니다.")
    for target in PAPER_PLMNS if all_plmns else (plmn,):
        run(target, cfg, window, eval_test)


if __name__ == "__main__":
    main()
