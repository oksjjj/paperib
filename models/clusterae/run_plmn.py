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
import sys
import time
# dataclasses.asdict: 파이썬 표준 라이브러리.
# @dataclass 객체의 필드 이름·값을 일반 dict로 복사한다.
#   예: asdict(cfg) → {"timezone": "Asia/Seoul", "k": 0, "hidden_dim": 32, ...}
# dataclass 객체는 torch.save/JSON에 그대로 넣기 불편해서, 저장 전에 dict로 바꾼다.
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO / "models" / "clusterae" / "model"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from core.features import SAMPLE_MINUTES, SLOTS_PER_DAY, local_slot_ids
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


from models.clusterae.context import (
    build_train_slot_profiles,
    fit_context_segmentation,
    context_ids_from_slots,
    slot_label,
)
from models.config import (
    AEConfig, ClusterAEConfig, MIN_CONTEXT_COUNT,
    add_ae_arguments, ae_config_values, validate_ae_arguments,
)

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
                **art.training_summary(cfg.threshold_sigma),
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
            for slot in range(SLOTS_PER_DAY)
        },
    }


def save_checkpoint(
    plmn: str,
    artifacts: dict[int, DecontaminatedAEArtifacts],
    cols: list[str],
    cfg: ClusterAEConfig,
    segment_info: dict[str, Any],
    raw_signature,
) -> str:
    # path = 저장할 파일. 예: models/clusterae/model/P2291/cluster_ae.pt
    # path.parent = 그 파일이 들어갈 폴더. 예: models/clusterae/model/P2291
    # torch.save는 파일을 쓰지만, 폴더가 없으면 실패하므로 먼저 폴더를 만든다.
    #   parents=True  → 중간 폴더(model 등)가 없어도 위쪽부터 같이 생성
    #   exist_ok=True → 폴더가 이미 있어도 에러 없이 통과
    path = MODEL_DIR / plmn / "cluster_ae.pt"
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "feature_columns": cols,
            # asdict(cfg): ClusterAEConfig 객체를 {"k": 0, "min_segment_slots": 3, ...} dict로 변환.
            # 나중에 체크포인트를 열면 어떤 하이퍼파라미터로 학습했는지 그대로 확인할 수 있다.
            "config": asdict(cfg),
            "segmentation": segmentation_payload(segment_info),
            "raw_signature": raw_signature,
            "contexts": {
                str(context_id): {**art.checkpoint_payload(), "final_clean_scores": art.final_clean_scores}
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
    payload = prediction_payload(
        plmn=plmn, source=f"cluster_ae_{split_name}", model="cluster_ae",
        run_name="k_context_iterative", eval_split=split_name,
        times=times, scores=scores, threshold=threshold,
        threshold_method="per_context_clean_train_mse_mean_plus_sigma",
        feature_columns=cols, split=split_meta, bundle=bundle,
    )
    payload["timezone"] = cfg.timezone
    payload["n_context_models"] = int(segment_info["selected_k"])
    # dict.update(...): 이미 있는 payload["metrics"] dict에 키를 추가·덮어쓴다.
    # prediction_payload()가 metrics에 VUS, F1 같은 평가 숫자를 이미 넣어 두었고,
    # 여기서는 그 dict를 통째로 바꾸지 않고 아래 기록용 플래그만 더한다.
    #   예: metrics = {"vus_pr": 0.81, "f1": 0.7, ...}
    #        update 후 → {"vus_pr": 0.81, "f1": 0.7, ...,
    #                     "test_held_out": True, "train_labels_used": False, ...}
    # 같은 키가 이미 있으면 새 값으로 바뀌고, 없으면 새로 생긴다.
    payload["metrics"].update(
        # VALID/TRAIN 파일을 쓸 때는 True, TEST 파일일 때만 False.
        #   "이 파일의 점수를 최종 시험 구간으로 쓰지 않았다"는 표시.
        test_held_out=split_name != "test",
        # 학습·분할에 TRAIN 전문가 라벨을 쓰지 않았다는 표시.
        train_labels_used=False,
        # 학습에 VALID 전문가 라벨을 쓰지 않았다는 표시.
        validation_labels_used_for_training=False,
        # K·context 경계를 고를 때 VALID 전문가 라벨을 쓰지 않았다는 표시.
        validation_labels_used_for_context_selection=False,
    )
    payload["segmentation"] = segmentation_payload(segment_info)
    payload.update({
        "training": {
            "method": (
                "train_only_contiguous_context_segmentation_plus_"
                "iterative_decontamination_autoencoder"
            ),
            # 예측 JSON에도 같은 설정 dict를 넣어, 파일만 보고 학습 조건을 재현할 수 있게 한다.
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
    })
    payload["score_series"].update(
        local_times=[pd.Timestamp(x).isoformat() for x in local_times],
        raw_reconstruction_mse=finite_values(raw_mse),
        slots=[slot_label(int(x)) for x in slots],
        context_ids=[int(x) for x in context_ids],
    )
    return save_prediction(payload)


def print_context_map(
    segment_info: dict[str, Any],
    train_context_ids: np.ndarray,
) -> None:
    """학습 직전에, TRAIN에서 고른 시간 분할 결과를 콘솔에 보여 준다.

    segment_info: fit_context_segmentation이 돌려준 결과 dict.
      selected_k          최종으로 고른 context 개수
      selected_silhouette 그 K에서의 silhouette 점수
      selected_within_sse 그 K에서의 구간 내부 SSE 합 (분할 비용)
      candidate_scores    시도한 각 K의 점수 요약 리스트
      segments            선택된 K일 때의 연속 구간 정보
                          예: {"context_id": 1, "start": "06:00", "end": "14:55",
                               "n_slots": 108}

    train_context_ids: 길이 = TRAIN 샘플 수.
      context_ids_from_slots가 각 TRAIN 행의 slot을 context ID로 바꾼 배열.
      예: [0, 0, 1, 1, 2, ...]
    """
    # 최종 선택 한 줄.
    # selected_k=3 silhouette=0.4123 within_sse=1234.5678
    k = int(segment_info["selected_k"])
    print(
        f"selected_k={k} "
        f"silhouette={segment_info['selected_silhouette']:.4f} "
        f"within_sse={segment_info['selected_within_sse']:.4f}",
        flush=True,
    )

    # candidate_scores는 K 오름차순으로 정렬되어 있다 (context.py 반환부).
    # 한 줄 예:  * K=03 sil=0.4123 SSE=1234.57 min_slots=24
    # mark: 선택된 K 앞에 * 를 붙이고, 나머지는 공백. 표가 흔들리지 않게 폭을 맞춤.
    # :02d  → K를 두 자리로 (3 → 03)
    # :.4f  → silhouette 소수 4자리
    # :.2f  → SSE 소수 2자리
    # min_slots: 그 K 분할에서 가장 짧은 context의 slot 수 (길이 하한 확인용).
    print("K 후보 (TRAIN 연속 분할):", flush=True)
    for row in segment_info["candidate_scores"]:
        mark = "*" if row["k"] == k else " "
        print(
            f" {mark} K={row['k']:02d} "
            f"sil={row['silhouette']:.4f} "
            f"SSE={row['within_sse']:.2f} "
            f"min_slots={row['min_segment_slots']}",
            flush=True,
        )

    # 선택된 분할의 각 context를 시각 구간으로 보여 준다.
    # 한 줄 예:   context=1 06:00 ~ 14:55 n_slots=108 train_points=2160
    # n_slots     = 그 context가 차지하는 5분 slot 개수 (하루 시각 폭)
    # train_points = TRAIN 샘플 중 그 context에 속한 행 수 (여러 날짜가 쌓인 개수)
    #   train_context_ids == c  → 같은 길이의 True/False 마스크
    #   np.sum(...)             → True 개수 = 해당 context의 TRAIN 행 수
    print("발견한 연속 context:", flush=True)
    for seg in segment_info["segments"]:
        c = int(seg["context_id"])
        n_train = int(np.sum(train_context_ids == c))
        print(
            f"  context={c} {seg['start']} ~ {seg['end']} "
            f"n_slots={seg['n_slots']} train_points={n_train}",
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
            return "N/A" if v is None else f"{float(v):.6f}"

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
    from models.hourae import run_plmn as hourae
    hour_cfg = AEConfig(**ae_config_values(cfg))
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
        f"device={device} PLMN={plmn} features={len(prep['cols'])} "
        f"timezone={cfg.timezone}",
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
        f"stage1_remove_pct={cfg.stage1_remove_pct}% "
        f"threshold=mean+{cfg.threshold_sigma}sigma",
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
        # np.flatnonzero(조건 배열):
        #   입력이 True/False(또는 0이 아닌 값)인 1차원 배열일 때,
        #   True인 위치의 인덱스만 모아 1차원으로 반환한다.
        #   "flat"은 입력을 한 줄로 펼친 뒤 인덱스를 준다는 뜻. 여기선 원래 1차원이라
        #   그냥 "몇 번째 행인지" 번호 목록이 된다.
        #
        # train_context_ids == context_id
        #   → 길이 = TRAIN 샘플 수인 bool 마스크. 해당 context면 True.
        #   예: train_context_ids = [0, 0, 1, 1, 0], context_id = 0
        #        마스크             = [T, T, F, F, T]
        #        np.flatnonzero(...) → idx = [0, 1, 4]
        #
        # 아래에서 prep["train"][idx]로 그 context에 속한 TRAIN 행만 뽑아 AE를 학습한다.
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
            f"  context={context_id} train_samples={art.n_train} "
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
        train_context_ids,
        artifacts,
        n_features=len(prep["cols"]),
        cfg=cfg,
        device=device,
        model_cache=model_cache,
    )
    valid_scores, valid_raw = score_grouped_models(
        prep["valid"],
        valid_context_ids,
        artifacts,
        n_features=len(prep["cols"]),
        cfg=cfg,
        device=device,
        model_cache=model_cache,
    )
    if eval_test:
        test_scores, test_raw = score_grouped_models(
            prep["test"],
            test_context_ids,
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
        segment_info,
        prep["df"].attrs.get("signature"),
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
            f"FA/day={test_bundle['operational']['false_alarms_per_day']} "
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
    defaults = ClusterAEConfig()
    p.add_argument("--plmn", default="P0480")

    p.add_argument(
        "--k",
        type=int,
        default=defaults.k,
        help="연속 구간 개수를 고정한다. 0이면 TRAIN만으로 K를 자동 선택한다",
    )
    p.add_argument("--k_min", type=int, default=defaults.k_min)
    p.add_argument("--k_max", type=int, default=defaults.k_max)
    p.add_argument("--min_segment_slots", type=int, default=defaults.min_segment_slots)
    # action="store_true": 옵션을 안 주면 False, 주면 True (별도 값을 받지 않는 on/off 스위치).
    p.add_argument(
        "--median_only_profile",
        action="store_true",
        help="median+MAD 대신 median만으로 slot을 분할한다",
    )

    add_ae_arguments(p)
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

    # k=0은 자동 선택이고, 하나의 context는 전역 AE이므로 분할이 아니다.
    if args.k < 0 or 0 < args.k < MIN_CONTEXT_COUNT:
        p.error(f"--k는 0(자동) 또는 {MIN_CONTEXT_COUNT} 이상이어야 합니다")
    if args.k_min < MIN_CONTEXT_COUNT:
        p.error(f"--k_min은 {MIN_CONTEXT_COUNT} 이상이어야 합니다")
    if args.k_max < args.k_min:
        p.error("--k_max는 k_min 이상이어야 합니다")
    if args.min_segment_slots < 1:
        p.error("--min_segment_slots는 1 이상이어야 합니다")

    validate_ae_arguments(p, args)

    # argparse로 받은 실험 설정을 ClusterAEConfig에 전달한다. 실제 모델 학습은 run()에서 시작한다.
    cfg = ClusterAEConfig(
        k=args.k,
        k_min=args.k_min,
        k_max=args.k_max,
        min_segment_slots=args.min_segment_slots,
        profile_use_mad=not args.median_only_profile,
        **ae_config_values(args),
    )

    run(
        plmn=args.plmn,
        cfg=cfg,
        eval_test=args.eval_test,
        compare_hour24=not args.skip_hour24_compare,
    )


if __name__ == "__main__":
    main()
