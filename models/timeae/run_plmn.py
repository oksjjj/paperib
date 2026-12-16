"""시간 분할 없이 sin/cos 조건을 사용하는 사업자별 단일 TimeAE 실행 코드."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from core.features import SAMPLE_MINUTES
from core.data import prepare_unlabeled_base
from core.labels import anomaly_mask_for_times, load_labels
from core.metrics import evaluate_valid, resolve_vus_window
from core.predictions import mask_to_labels, metric_payload
from models.config import AEConfig
from models.pointae import device_for_run, fit_decontaminated_group, score_grouped_models

ROOT = Path(__file__).resolve().parents[2]


def time_features(local_times):
    """하루 288개 slot을 원 위의 두 좌표로 표현한다. 시간은 복원하지 않는다."""
    slot = local_times.dt.hour.to_numpy() * 12 + local_times.dt.minute.to_numpy() // 5
    angle = 2 * np.pi * slot / 288
    return np.column_stack((np.sin(angle), np.cos(angle))).astype(np.float32)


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
    for name, lo, hi in (("train", 0, a), ("valid", a, b), ("test", b, len(context))):
        scores[name] = score_grouped_models(
            prep[name], np.zeros(hi-lo, dtype=int), {0: art},
            n_features=len(prep["cols"]), cfg=cfg, device=device,
            time_features=context[lo:hi],
        )

    # checkpoint에는 두 단계 scaler/weight 및 시간 feature 정의를 보존한다.
    path = ROOT / "models/timeae/model" / plmn / "time_ae.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"feature_columns": prep["cols"], "config": asdict(cfg),
                "time_dim": 2, "time_encoding": "daily_slot_sin_cos",
                "artifacts": asdict(art)}, path)

    # 전문가 라벨은 학습과 점수 산출이 모두 끝난 뒤 평가에만 읽는다.
    y = anomaly_mask_for_times(prep["df"]["time"], load_labels(plmn).get("labels")).astype(bool)
    window = resolve_vus_window(y[a:b], None)
    threshold = float(cfg.threshold_sigma)
    pred_dir = ROOT / "data/predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    for name, lo, hi in (("valid", a, b), ("test", b, len(y))):
        if name == "test" and not eval_test:
            continue
        z, mse = scores[name]
        times = prep["times"].iloc[lo:hi].reset_index(drop=True)
        pred = np.isfinite(z) & (z > threshold)
        bundle = evaluate_valid(y[lo:hi], z, threshold,
                                vus_window=window, sample_minutes=SAMPLE_MINUTES)
        labels = mask_to_labels(times, pred, z, f"time_ae_{name}")
        payload = {
            "plmn": plmn, "source": f"time_ae_{name}", "model": "time_ae",
            "run_name": "daily_time_conditioned", "eval_split": name,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "score_polarity": "higher_is_anomaly", "threshold": threshold,
            "threshold_method": "clean_train_mse_mean_plus_sigma",
            "timezone": cfg.timezone, "feature_columns": prep["cols"],
            "feature_mode": "core", "split": prep["split"],
            "n_scores": int(np.isfinite(z).sum()), "n_pred_points": int(pred.sum()),
            "n_pred_segments": len(labels), "labels": labels,
            "metrics": {**metric_payload(bundle), "train_labels_used": False,
                        "validation_labels_used_for_training": False},
            "training": {"config": asdict(cfg), "time_encoding": "daily_slot_sin_cos",
                         "n_train": art.n_train, "n_removed_stage1": art.n_removed,
                         "final_train_mse_mean": art.final_score_mean,
                         "final_train_mse_std": art.final_score_std},
            "score_series": {"times": [t.isoformat() for t in times],
                             "scores": [float(v) if np.isfinite(v) else None for v in z],
                             "raw_reconstruction_mse": [float(v) if np.isfinite(v) else None for v in mse],
                             "threshold": threshold},
        }
        out = pred_dir / f"{plmn}_time_ae_{name}.json"
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{plmn} {name} VUS-PR={payload['metrics']['vus_pr']} 저장={out}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plmn", default="P0480")
    p.add_argument("--eval_test", action="store_true")
    # HourAE와 동일한 기본 학습 설정으로 비교한다.
    defaults = AEConfig()
    for key in ("timezone", "stage1_remove_pct", "threshold_sigma", "hidden_dim",
                "latent_dim", "stage1_epochs", "final_epochs", "batch_size", "lr",
                "weight_decay", "seed"):
        value = getattr(defaults, key)
        p.add_argument("--" + key, type=type(value), default=value)
    args = vars(p.parse_args())
    plmn, eval_test = args.pop("plmn"), args.pop("eval_test")
    cfg = AEConfig(**args)
    if not 0 < cfg.stage1_remove_pct < 50 or cfg.threshold_sigma <= 0:
        p.error("stage1_remove_pct는 (0, 50) 사이, threshold_sigma는 양수여야 합니다")
    run(plmn, cfg, eval_test)


if __name__ == "__main__":
    main()
