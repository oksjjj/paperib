#!/usr/bin/env python3
"""TRAIN 데이터에서 시간 context를 자동으로 찾는 ClusterAE 실행 코드.

HourAE와 비교했을 때 AE 구조와 decontamination 방식은 그대로 두고,
시간대를 나누는 방식만 데이터 기반 adaptive segmentation으로 바꾼 실험이다.

전체 흐름:
1. 데이터를 시간순으로 TRAIN / VALID / TEST로 분할한다.
2. TRAIN만 사용해 하루의 각 5분 slot을 robust temporal profile로 표현한다.
3. 하루 288개 slot을 K개의 연속 시간 context로 나눈다.
4. 각 K에 대해 Dynamic Programming으로 구간 내부 SSE가 최소인 연속 분할을 찾는다.
5. --k를 고정하지 않았다면 TRAIN-only silhouette score가 가장 높은 K를 선택한다.
6. 각 context마다 iterative decontamination AutoEncoder를 학습한다.
7. 각 point는 자신의 5분 slot이 속한 context의 AutoEncoder로 score를 계산한다.
8. 모든 모델 학습과 score 생성이 끝난 뒤에만 전문가 label을 읽어 평가한다.
9. 같은 하이퍼파라미터의 고정 24시간 HourAE baseline도 함께 학습해 VALID 성능을 비교한다.

Anomaly score는 11개 core feature의 대칭적인 reconstruction MSE를 사용한다.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO / "models" / "clusterae" / "model"
PRED_DIR = REPO / "data" / "ib_data" / "predictions"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from core.features import SAMPLE_MINUTES
from core.data import prepare_unlabeled_base
from core.labels import human_anomaly_mask, load_labels
from core.metrics import evaluate_valid, resolve_vus_window
from core.predictions import mask_to_labels, metric_payload
from models.pointae import (
    DecontaminatedAEArtifacts,
    device_for_run,
    fit_decontaminated_group,
    score_grouped_models,
    set_seed,
)


def _load_hourae():
    """고정 24시간 분할 baseline인 새 HourAE runner 모듈을 불러온다."""
    from models.hourae import run_plmn as mod
    return mod


from models.clusterae.context import (
    local_slot_ids,
    build_train_slot_profiles,
    fit_context_segmentation,
    context_ids_from_slots,
    slot_label,
)
from models.clusterae.config import ClusterAEConfig
from models.config import AEConfig

def context_summary(
    artifacts: dict[int, DecontaminatedAEArtifacts],
    slot_to_context: np.ndarray,
    cfg: ClusterAEConfig,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for context_id in sorted(artifacts):
        art = artifacts[context_id]
        slots = np.flatnonzero(slot_to_context == context_id)
        rows.append(
            {
                "context_id": int(context_id),
                "n_slots": int(len(slots)),
                "slots": [slot_label(int(s)) for s in slots],
                "n_train": art.n_train,
                "n_removed_stage1": art.n_removed,
                "removed_fraction": art.n_removed / art.n_train,
                "n_final_train": art.n_train - art.n_removed,
                "stage1_threshold_mse": art.stage1_threshold_mse,
                "final_train_mse_mean": art.final_score_mean,
                "final_train_mse_std": art.final_score_std,
                "decision_threshold_sigma": cfg.threshold_sigma,
                "decision_threshold_mse": (
                    art.final_score_mean
                    + cfg.threshold_sigma * art.final_score_std
                ),
                "stage1_final_train_loss": art.stage1_final_loss,
                "final_final_train_loss": art.final_final_loss,
            }
        )

    return rows


def segmentation_payload(
    segment_info: dict[str, Any],
) -> dict[str, Any]:
    slot_to_context = segment_info["slot_to_context"]
    return {
        "method": "train_only_robust_profile_contiguous_dp",
        "selected_k": int(segment_info["selected_k"]),
        "selected_silhouette": float(
            segment_info["selected_silhouette"]
        ),
        "candidate_scores": segment_info["candidate_scores"],
        "selected_within_sse": float(segment_info["selected_within_sse"]),
        "segments": segment_info["segments"],
        "missing_train_slots": [
            slot_label(int(x)) for x in segment_info["missing_slots"]
        ],
        "slot_to_context": {
            slot_label(slot): int(slot_to_context[slot])
            for slot in range(288)
        },
    }


def save_checkpoint(
    plmn: str,
    artifacts: dict[int, DecontaminatedAEArtifacts],
    cols: list[str],
    cfg: ClusterAEConfig,
    segment_info: dict[str, Any],
) -> str:
    path = MODEL_DIR / plmn / "paperib" / "cluster_ae.pt"
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "feature_columns": cols,
            "config": asdict(cfg),
            "segmentation": segmentation_payload(segment_info),
            "contexts": {
                str(context_id): {
                    "final_state": art.final_state,
                    "stage1_state": art.stage1_state,
                    "stage1_scaler": art.stage1_scaler,
                    "final_scaler": art.final_scaler,
                    "stage1_threshold_mse": art.stage1_threshold_mse,
                    "final_score_mean": art.final_score_mean,
                    "final_score_std": art.final_score_std,
                    "n_train": art.n_train,
                    "n_removed": art.n_removed,
                }
                for context_id, art in artifacts.items()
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
    slots: np.ndarray,
    context_ids: np.ndarray,
    scores: np.ndarray,
    raw_mse: np.ndarray,
    threshold: float,
    bundle: dict[str, Any],
    cols: list[str],
    cfg: ClusterAEConfig,
    artifacts: dict[int, DecontaminatedAEArtifacts],
    segment_info: dict[str, Any],
    split_meta: dict[str, str],
) -> str:
    # NaN 등 점수가 없는 위치는 제외하고 TRAIN 기준 임계치를 넘는 시점만 이상으로 예측한다.
    pred = np.isfinite(scores) & (scores > threshold)
    labels = mask_to_labels(
        times,
        pred,
        scores,
        f"cluster_ae_{split_name}",
    )

    payload = {
        "plmn": plmn,
        "source": f"cluster_ae_{split_name}",
        "model": "cluster_ae",
        "run_name": "k_context_iterative",
        "eval_split": split_name,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "score_polarity": "higher_is_anomaly",
        "threshold": float(threshold),
        "threshold_method": (
            "per_context_clean_train_mse_mean_plus_sigma"
        ),
        "timezone": cfg.timezone,
        "n_context_models": int(segment_info["selected_k"]),
        "feature_columns": cols,
        "feature_mode": "core",
        "n_scores": int(np.isfinite(scores).sum()),
        "n_pred_points": int(pred.sum()),
        "n_pred_segments": len(labels),
        "split": split_meta,
        "labels": labels,
        "metrics": {
            **metric_payload(bundle),
            "test_held_out": split_name != "test",
            "train_labels_used": False,
            "validation_labels_used_for_training": False,
            "validation_labels_used_for_context_selection": False,
        },
        "segmentation": segmentation_payload(segment_info),
        "training": {
            "method": (
                "train_only_contiguous_context_segmentation_plus_"
                "iterative_decontamination_autoencoder"
            ),
            "config": asdict(cfg),
            "context_models": context_summary(
                artifacts,
                segment_info["slot_to_context"],
                cfg,
            ),
            "note": (
                "K와 연속 시간 경계는 TRAIN 프로파일에서만 정한다. "
                "이상 점수는 대칭 평균제곱 재구성 오차를 사용한다."
            ),
        },
        "score_series": {
            "times": [pd.Timestamp(x).isoformat() for x in times],
            "local_times": [
                pd.Timestamp(x).isoformat() for x in local_times
            ],
            "slots": [slot_label(int(x)) for x in slots],
            "context_ids": [int(x) for x in context_ids],
            "scores": [
                float(x) if np.isfinite(x) else None
                for x in scores
            ],
            "raw_reconstruction_mse": [
                float(x) if np.isfinite(x) else None
                for x in raw_mse
            ],
            "threshold": float(threshold),
        },
    }

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    path = PRED_DIR / f"{plmn}_cluster_ae_{split_name}.json"
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return str(path)


def print_context_map(
    segment_info: dict[str, Any],
    train_context_ids: np.ndarray,
) -> None:
    k = int(segment_info["selected_k"])
    print(
        f"선택 K={k} "
        f"silhouette={segment_info['selected_silhouette']:.4f} "
        f"내부SSE={segment_info['selected_within_sse']:.4f}",
        flush=True,
    )

    print("K 후보 (TRAIN 연속 분할):", flush=True)
    for row in segment_info["candidate_scores"]:
        mark = "*" if row["k"] == k else " "
        print(
            f" {mark} K={row['k']:02d} "
            f"sil={row['silhouette']:.4f} "
            f"SSE={row['within_sse']:.2f} "
            f"최소slot={row['min_segment_slots']}",
            flush=True,
        )

    print("발견한 연속 context:", flush=True)
    for seg in segment_info["segments"]:
        c = int(seg["context_id"])
        n_train = int(np.sum(train_context_ids == c))
        print(
            f"  context={c} {seg['start']} ~ {seg['end']} "
            f"slot수={seg['n_slots']} 학습포인트={n_train}",
            flush=True,
        )



def _metric_delta(
    context_metrics: dict[str, Any],
    hour_metrics: dict[str, Any],
    key: str,
) -> float | None:
    a = context_metrics.get(key)
    b = hour_metrics.get(key)
    if a is None or b is None:
        return None
    return float(a) - float(b)


def print_hour24_comparison(
    *,
    selected_k: int,
    context_metrics: dict[str, Any],
    hour_metrics: dict[str, Any],
) -> None:
    """ClusterAE와 HourAE의 validation metric을 한눈에 비교할 수 있는 간단한 표를 출력한다."""
    print("", flush=True)
    print("=" * 86, flush=True)
    print(
        f"VALID 비교: 적응형 K={selected_k}개 context 대 고정 24시간 AE",
        flush=True,
    )
    print("=" * 86, flush=True)
    print(
        f"{'지표':<20} {'적응형K':>16} {'24시간':>16} {'차이(K-24)':>16}",
        flush=True,
    )

    rows = [
        ("VUS-PR", "vus_pr"),
        ("PR-AUC", "pr_auc"),
        ("Event-F1", "event_f1"),
        ("Event-Recall", "event_recall"),
        ("Point-F1", "f1"),
        ("FA/day", "false_alarms_per_day"),
    ]

    for label, key in rows:
        a = context_metrics.get(key)
        b = hour_metrics.get(key)
        d = _metric_delta(context_metrics, hour_metrics, key)

        def fmt(v: Any) -> str:
            return "없음" if v is None else f"{float(v):.6f}"

        print(
            f"{label:<20} {fmt(a):>16} {fmt(b):>16} {fmt(d):>16}",
            flush=True,
        )

    print("=" * 86, flush=True)


def run_hour24_baseline(
    *,
    plmn: str,
    cfg: ClusterAEConfig,
    eval_test: bool,
) -> dict[str, Any]:
    """공정한 비교를 위해 ClusterAE와 동일한 AE/decontamination 설정으로 기존 HourAE baseline을 다시 학습한다."""
    hourae = _load_hourae()
    hour_cfg = AEConfig(
        timezone=cfg.timezone,
        stage1_remove_pct=cfg.stage1_remove_pct,
        threshold_sigma=cfg.threshold_sigma,
        hidden_dim=cfg.hidden_dim,
        latent_dim=cfg.latent_dim,
        stage1_epochs=cfg.stage1_epochs,
        final_epochs=cfg.final_epochs,
        batch_size=cfg.batch_size,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        seed=cfg.seed,
    )
    return hourae.run(
        plmn=plmn,
        cfg=hour_cfg,
        eval_test=eval_test,
    )


def run(
    *,
    plmn: str,
    cfg: ClusterAEConfig,
    eval_test: bool,
    compare_hour24: bool = True,
) -> dict[str, Any]:
    set_seed(cfg.seed)
    # 실행 장치 결정 후 라벨 없이 원본 데이터와 시간순 split을 준비한다.
    device = device_for_run()
    prep = prepare_unlabeled_base(plmn, cfg.timezone)
    slots = local_slot_ids(prep["local_times"])
    a, b = prep["train_end"], prep["valid_end"]
    prep["train_slots"] = slots[:a]
    prep["valid_slots"] = slots[a:b]
    prep["test_slots"] = slots[b:]

    print(
        f"장치={device} plmn={plmn} feature수={len(prep['cols'])} "
        f"시간대={cfg.timezone}",
        flush=True,
    )
    print(
        "TRAIN만으로 5분 slot robust profile과 연속 context를 구성한다",
        flush=True,
    )

    # TRAIN에 있는 동일 5분 slot의 robust profile을 만든다. VALID/TEST 데이터는 사용하지 않는다.
    slot_info = build_train_slot_profiles(
        prep["train"],
        prep["train_slots"],
        use_mad=cfg.profile_use_mad,
    )
    # 동적 계획법과 silhouette를 사용해 하루의 연속 context 경계 및 K를 확정한다.
    segment_info = fit_context_segmentation(slot_info, cfg)

    # 확정한 slot→context 매핑을 TRAIN/VALID/TEST에 그대로 사용한다. 평가 구간으로 다시 분할하지 않는다.
    train_context_ids = context_ids_from_slots(
        prep["train_slots"],
        segment_info["slot_to_context"],
    )
    valid_context_ids = context_ids_from_slots(
        prep["valid_slots"],
        segment_info["slot_to_context"],
    )
    test_context_ids = context_ids_from_slots(
        prep["test_slots"],
        segment_info["slot_to_context"],
    )

    print_context_map(segment_info, train_context_ids)

    print(
        f"stage1 제거비율={cfg.stage1_remove_pct}% "
        f"임계값=mean+{cfg.threshold_sigma}sigma",
        flush=True,
    )
    print(
        "이상 라벨 없이 K개 context AutoEncoder를 학습한다",
        flush=True,
    )

    t0 = time.time()
    artifacts: dict[int, DecontaminatedAEArtifacts] = {}

    # TRAIN에서 발견한 K개 context 각각에 대해 독립적인 scaler와 두 단계 AE를 학습한다.
    for context_id in range(int(segment_info["selected_k"])):
        idx = np.flatnonzero(train_context_ids == context_id)
        # ClusterAE에서는 context_id를 group_seed로 사용한다.
        # 공통 fit_decontaminated_group() 안에서
        #   Stage-1 seed = cfg.seed + context_id
        #   Final seed   = cfg.seed + 1000 + context_id
        # 로 계산된다. 따라서 context별 AE끼리, 그리고 같은 context의
        # Stage-1/Final끼리 서로 다른 초기 weight와 shuffle 순서에서 시작한다.
        # 이 규칙은 HourAE와 동일해서 두 방법의 AE 학습 조건도 일관되게 유지된다.
        art = fit_decontaminated_group(
            prep["train"][idx],
            cfg=cfg,
            device=device,
            group_seed=context_id,
            group_name=f"context {context_id}",
        )
        artifacts[context_id] = art

        print(
            f"  context={context_id} 학습={art.n_train} "
            f"제거={art.n_removed} 최종={art.n_train - art.n_removed} "
            f"stage1_loss={art.stage1_final_loss:.6f} "
            f"final_loss={art.final_final_loss:.6f}",
            flush=True,
        )

    # 모델 학습이 끝난 후 각 split의 모든 시점에 해당 그룹의 최종 모델을 적용한다.
    # TRAIN의 제거된 시점도 여기서 점수를 계산한다. 추론이므로 파라미터를 갱신하지 않는다.
    train_scores, _train_raw = score_grouped_models(
        prep["train"],
        train_context_ids,
        artifacts,
        n_features=len(prep["cols"]),
        cfg=cfg,
        device=device,
    )
    valid_scores, valid_raw = score_grouped_models(
        prep["valid"],
        valid_context_ids,
        artifacts,
        n_features=len(prep["cols"]),
        cfg=cfg,
        device=device,
    )
    test_scores, test_raw = score_grouped_models(
        prep["test"],
        test_context_ids,
        artifacts,
        n_features=len(prep["cols"]),
        cfg=cfg,
        device=device,
    )

    # 그룹별 clean TRAIN 평균/표준편차로 이미 z-score를 만들었으므로 공통 z 임계치를 사용한다.
    threshold = float(cfg.threshold_sigma)
    # 후속 임계치 실험에서 모델을 다시 학습할 필요가 없도록 scaler와 가중치 등을 저장한다.
    model_path = save_checkpoint(
        plmn,
        artifacts,
        prep["cols"],
        cfg,
        segment_info,
    )

    print(
        "학습·점수 산출 완료; 평가용으로만 전문가 라벨을 읽는다",
        flush=True,
    )
    # 중요: 학습과 점수 산출이 완료된 뒤에야 전문가 GT를 읽는다. 아래에서는 성능 평가에만 사용한다.
    label_doc = load_labels(plmn)
    y_full = human_anomaly_mask(
        prep["df"],
        label_doc.get("labels"),
    ).astype(bool)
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
        slots=prep["valid_slots"],
        context_ids=valid_context_ids,
        scores=valid_scores,
        raw_mse=valid_raw,
        threshold=threshold,
        bundle=valid_bundle,
        cols=prep["cols"],
        cfg=cfg,
        artifacts=artifacts,
        segment_info=segment_info,
        split_meta=prep["split"],
    )

    result: dict[str, Any] = {
        "plmn": plmn,
        "selected_k": int(segment_info["selected_k"]),
        "selected_silhouette": float(
            segment_info["selected_silhouette"]
        ),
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
        f"일평균오탐={valid_bundle['operational']['false_alarms_per_day']} "
        f"VUS-window={valid_vus_window}",
        flush=True,
    )

    print("GT 이벤트별 최대 점수 백분위:", flush=True)
    for row in valid_bundle.get("event_score_diagnostics") or []:
        pct = row.get("max_score_percentile")
        pct_text = "없음" if pct is None else f"{100.0 * pct:.1f}%"
        print(
            f"  이벤트 {row['event_id']}: {pct_text} "
            f"탐지={row['detected']} "
            f"예측포인트수={row['n_pred_points']}",
            flush=True,
        )

    finite_train = train_scores[np.isfinite(train_scores)]
    if finite_train.size:
        print(
            f"TRAIN 보정 점수: 평균={np.mean(finite_train):.3f} "
            f"표준편차={np.std(finite_train):.3f} "
            f"q99={np.quantile(finite_train, 0.99):.3f} "
            f"최대={np.max(finite_train):.3f}",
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
            slots=prep["test_slots"],
            context_ids=test_context_ids,
            scores=test_scores,
            raw_mse=test_raw,
            threshold=threshold,
            bundle=test_bundle,
            cols=prep["cols"],
            cfg=cfg,
            artifacts=artifacts,
            segment_info=segment_info,
            split_meta=prep["split"],
        )
        result["test"] = metric_payload(test_bundle)
        result["test_path"] = test_path

        print(
            f"TEST VUS-PR={test_bundle['primary']['vus_pr']} "
            f"PR-AUC={test_bundle['pr_auc']} "
            f"Event-F1={test_bundle['event']['f1']} "
            f"Event-Recall={test_bundle['event']['recall']} "
            f"일평균오탐={test_bundle['operational']['false_alarms_per_day']} "
            f"VUS-window={valid_vus_window} (validation에서 고정)",
            flush=True,
        )

    # 같은 AE 및 오염 제거 설정으로 고정 24시간 baseline을 실행하여 분할 방식 차이를 비교한다.
    if compare_hour24:
        print("", flush=True)
        print(
            "동일한 AE 하이퍼파라미터로 고정 24시간 HourAE를 학습한다",
            flush=True,
        )
        hour24_result = run_hour24_baseline(
            plmn=plmn,
            cfg=cfg,
            eval_test=eval_test,
        )
        result["hour24_baseline"] = hour24_result

        print_hour24_comparison(
            selected_k=int(segment_info["selected_k"]),
            context_metrics=result["valid"],
            hour_metrics=hour24_result["valid"],
        )


    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plmn", default="P0480")
    p.add_argument("--timezone", default="Asia/Seoul")

    p.add_argument(
        "--k",
        type=int,
        default=0,
        help="연속 구간 개수를 고정한다. 0이면 TRAIN만으로 K를 자동 선택한다",
    )
    p.add_argument("--k_min", type=int, default=2)
    p.add_argument("--k_max", type=int, default=24)
    p.add_argument("--min_segment_slots", type=int, default=3)
    p.add_argument(
        "--median_only_profile",
        action="store_true",
        help="median+MAD 대신 median만으로 slot을 분할한다",
    )

    p.add_argument("--stage1_remove_pct", type=float, default=5.0)
    p.add_argument("--threshold_sigma", type=float, default=3.0)
    p.add_argument("--hidden_dim", type=int, default=32)
    p.add_argument("--latent_dim", type=int, default=8)
    p.add_argument("--stage1_epochs", type=int, default=50)
    p.add_argument("--final_epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=2)

    p.add_argument(
        "--skip_hour24_compare",
        action="store_true",
        help="고정 24시간 HourAE 재학습과 비교를 건너뛴다",
    )
    p.add_argument(
        "--eval_test",
        action="store_true",
        help="기본은 validation만 평가한다. 이 옵션을 주면 남겨 둔 test 구간까지 평가한다.",
    )
    args = p.parse_args()

    if args.k < 0:
        p.error("--k는 0(자동) 또는 2 이상이어야 합니다")
    if args.k == 1:
        p.error("--k=1은 전역 AE이며 context 분할이 아닙니다")
    if args.k_min < 2:
        p.error("--k_min은 2 이상이어야 합니다")
    if args.k_max < args.k_min:
        p.error("--k_max는 k_min 이상이어야 합니다")
    if args.min_segment_slots < 1:
        p.error("--min_segment_slots는 1 이상이어야 합니다")

    if not (0.0 < args.stage1_remove_pct < 50.0):
        p.error("--stage1_remove_pct는 (0, 50) 사이여야 합니다")
    if args.threshold_sigma <= 0:
        p.error("--threshold_sigma는 0보다 커야 합니다")
    if args.hidden_dim < 2:
        p.error("--hidden_dim은 2 이상이어야 합니다")
    if args.latent_dim < 1 or args.latent_dim >= args.hidden_dim:
        p.error("--latent_dim은 1 이상이고 hidden_dim보다 작아야 합니다")
    if args.stage1_epochs < 1 or args.final_epochs < 1:
        p.error("epochs는 1 이상이어야 합니다")
    if args.batch_size < 1:
        p.error("--batch_size는 1 이상이어야 합니다")
    if args.lr <= 0:
        p.error("--lr는 0보다 커야 합니다")

    # argparse로 받은 실험 설정을 ClusterAEConfig에 전달한다. 실제 모델 학습은 run()에서 시작한다.
    cfg = ClusterAEConfig(
        timezone=args.timezone,
        k=args.k,
        k_min=args.k_min,
        k_max=args.k_max,
        min_segment_slots=args.min_segment_slots,
        profile_use_mad=not args.median_only_profile,
        stage1_remove_pct=args.stage1_remove_pct,
        threshold_sigma=args.threshold_sigma,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        stage1_epochs=args.stage1_epochs,
        final_epochs=args.final_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
    )

    run(
        plmn=args.plmn,
        cfg=cfg,
        eval_test=args.eval_test,
        compare_hour24=not args.skip_hour24_compare,
    )


if __name__ == "__main__":
    main()
