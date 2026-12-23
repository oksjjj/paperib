#!/usr/bin/env python3
"""ClusterAE를 다시 학습하지 않고 operational threshold 규칙들을 비교하는 스크립트.

각 temporal context의 Final clean TRAIN reconstruction-error 분포만 이용해
threshold를 계산하고, VALID 전문가 label은 결과 평가에만 사용한다.

비교 방법:
- 현재 방식인 mean + k*sigma
- TRAIN empirical quantile
- robust median + k * 1.4826 * MAD
- POT/EVT의 GPD tail fit

결과는 각 ClusterAE validation prediction JSON의 threshold_evaluation에 저장하고,
results/clusterae_threshold_summary.csv/json에도 요약한다.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import genpareto

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.data import prepare_unlabeled_base, require_equal_lengths
from core.labels import anomaly_mask_for_times, load_labels, label_path
from core.cache import PRED_DIR, data_signature
from core.predictions import read_json
from evaluation.prediction_eval import write_summary, update_prediction
from evaluation.threshold_metrics import evaluate_context_thresholds, threshold_summary_row
from models.pointae import build_point_autoencoder_from_state, reconstruction_mse

MODEL_DIR = ROOT / "models" / "clusterae" / "model"

from core.features import SAMPLE_MINUTES, PAPER_PLMNS, SLOTS_PER_DAY, local_slot_ids
from models.config import ClusterAEConfig, MIN_SCORE_STD
from models.clusterae.context import context_ids_from_slots, slot_label

# 점수 분포를 추정할 때 사용하는 기존 경험적 최소 샘플 수.
MIN_THRESHOLD_TRAIN_SCORES = 8
# 정규분포에서 MAD를 표준편차와 같은 척도로 변환하는 계수.
MAD_NORMAL_SCALE = 1.4826
# POT는 중앙값보다 높은 tail을 사용한다. 적합에 필요한 최소 초과 데이터 수는 경험적 기준이다.
POT_MIN_TAIL_QUANTILE = 0.5
MIN_POT_EXCEEDANCES = 5
# GPD 역누적분포 함수에 확률 1을 전달해 무한대가 되는 것을 방지한다.
POT_CDF_EPSILON = 1e-12



def _slot_map(segmentation: dict[str, Any]) -> np.ndarray:
    mapping = segmentation.get("slot_to_context") or {}
    if len(mapping) != SLOTS_PER_DAY:
        raise ValueError(f"체크포인트 segmentation.slot_to_context는 슬롯 {SLOTS_PER_DAY}개여야 합니다")
    return np.asarray(
        [int(mapping[slot_label(i)]) for i in range(SLOTS_PER_DAY)],
        dtype=np.int16,
    )


def _clean_train_scores(
    plmn: str,
    checkpoint: dict[str, Any],
) -> tuple[dict[int, np.ndarray], Any]:
    cfg_dict = dict(checkpoint.get("config") or {})
    # 이전 checkpoint에는 관측 간격이 Config에 저장되어 있었다.
    cfg_dict.pop("sample_minutes", None)
    cfg = ClusterAEConfig(**cfg_dict)
    # 새 체크포인트에는 학습에서 이미 계산한 clean TRAIN score가 있다.
    # raw 데이터가 바뀌었거나 구버전이면 이전처럼 모델로부터 다시 계산한다.
    contexts = checkpoint.get("contexts") or {}
    if contexts and checkpoint.get("raw_signature") == data_signature():
        stored = {}
        for key, item in contexts.items():
            if item.get("final_clean_scores") is None:
                break
            scores = np.asarray(item["final_clean_scores"], dtype=np.float64)
            scores = scores[np.isfinite(scores)]
            if scores.size < MIN_THRESHOLD_TRAIN_SCORES:
                break
            stored[int(key)] = scores
        if len(stored) == len(contexts):
            return stored, cfg

    prep = prepare_unlabeled_base(plmn, cfg.timezone)
    slots = local_slot_ids(prep["local_times"])
    a, b = prep["train_end"], prep["valid_end"]
    prep["train_slots"] = slots[:a]
    prep["valid_slots"] = slots[a:b]
    prep["test_slots"] = slots[b:]

    ckpt_cols = list(checkpoint.get("feature_columns") or [])
    if ckpt_cols and ckpt_cols != list(prep["cols"]):
        raise ValueError(
            "체크포인트 feature 열이 현재 데이터 feature 열과 다릅니다"
        )

    slot_to_context = _slot_map(checkpoint["segmentation"])
    train_context_ids = context_ids_from_slots(
        prep["train_slots"],
        slot_to_context,
    )
    n_features = len(prep["cols"])
    out: dict[int, np.ndarray] = {}

    for key, item in (checkpoint.get("contexts") or {}).items():
        cid = int(key)
        idx = np.flatnonzero(train_context_ids == cid)
        if idx.size == 0:
            continue

        raw = prep["train"][idx]
        stage1_model = build_point_autoencoder_from_state(
            item["stage1_state"],
            n_features=n_features,
            hidden_dim=int(cfg.hidden_dim),
            latent_dim=int(cfg.latent_dim),
            device=torch.device("cpu"),
        )
        x1 = item["stage1_scaler"].transform(raw).astype(np.float32)
        stage1_scores = reconstruction_mse(
            stage1_model,
            x1,
            batch_size=int(cfg.batch_size),
            device=torch.device("cpu"),
        )
        clean = stage1_scores <= float(item["stage1_threshold_mse"])
        if int(clean.sum()) < MIN_THRESHOLD_TRAIN_SCORES:
            raise ValueError(f"{plmn} context {cid}: 정상 학습 샘플이 너무 적습니다")

        final_model = build_point_autoencoder_from_state(
            item["final_state"],
            n_features=n_features,
            hidden_dim=int(cfg.hidden_dim),
            latent_dim=int(cfg.latent_dim),
            device=torch.device("cpu"),
        )
        x2 = item["final_scaler"].transform(raw[clean]).astype(np.float32)
        scores = reconstruction_mse(
            final_model,
            x2,
            batch_size=int(cfg.batch_size),
            device=torch.device("cpu"),
        )
        scores = np.asarray(scores, dtype=np.float64)
        scores = scores[np.isfinite(scores)]
        if scores.size < MIN_THRESHOLD_TRAIN_SCORES:
            raise ValueError(f"{plmn} context {cid}: 유한한 정상 학습 점수가 없습니다")
        out[cid] = scores

    return out, cfg


def _mad_threshold(scores: np.ndarray, k: float) -> float:
    med = float(np.median(scores))
    mad = float(np.median(np.abs(scores - med)))
    robust_sigma = MAD_NORMAL_SCALE * mad
    if not np.isfinite(robust_sigma) or robust_sigma < MIN_SCORE_STD:
        robust_sigma = float(np.std(scores, ddof=0))
    if not np.isfinite(robust_sigma) or robust_sigma < MIN_SCORE_STD:
        robust_sigma = MIN_SCORE_STD
    return float(med + float(k) * robust_sigma)


def _pot_threshold(
    scores: np.ndarray,
    *,
    u_quantile: float,
    alpha: float,
    min_exceedances: int,
) -> tuple[float, dict[str, Any]]:
    s = np.asarray(scores, dtype=np.float64)
    s = s[np.isfinite(s)]
    n = int(s.size)
    if n < MIN_THRESHOLD_TRAIN_SCORES:
        raise ValueError("POT용 학습 점수가 너무 적습니다")

    u = float(np.quantile(s, u_quantile))
    excess = s[s > u] - u
    p_u = float(len(excess) / n)

    fallback_q = float(np.clip(1.0 - alpha, 0.0, 1.0))
    fallback = float(np.quantile(s, fallback_q))

    meta: dict[str, Any] = {
        "u_quantile": float(u_quantile),
        "u": u,
        "alpha": float(alpha),
        "n_train": n,
        "n_exceedances": int(len(excess)),
        "exceedance_fraction": p_u,
        "fallback": False,
    }

    if len(excess) < int(min_exceedances) or alpha <= 0 or alpha >= p_u:
        meta["fallback"] = True
        meta["fallback_reason"] = "꼬리 샘플 부족 또는 alpha 범위 오류"
        return fallback, meta

    try:
        shape, loc, scale = genpareto.fit(excess, floc=0.0)
        if not np.isfinite(shape) or not np.isfinite(scale) or scale <= 0:
            raise ValueError("GPD 적합이 유효하지 않습니다")
        conditional_cdf = 1.0 - float(alpha / p_u)
        conditional_cdf = float(np.clip(conditional_cdf, 0.0, 1.0 - POT_CDF_EPSILON))
        y = float(
            genpareto.ppf(
                conditional_cdf,
                c=float(shape),
                loc=0.0,
                scale=float(scale),
            )
        )
        threshold = float(u + y)
        if not np.isfinite(threshold):
            raise ValueError("POT 임계값이 유한하지 않습니다")
        meta.update(
            {
                "gpd_shape": float(shape),
                "gpd_scale": float(scale),
                "conditional_cdf": conditional_cdf,
            }
        )
        return threshold, meta
    except Exception as exc:
        meta["fallback"] = True
        meta["fallback_reason"] = f"GPD 적합 실패:{type(exc).__name__}"
        return fallback, meta


def _method_specs(args: argparse.Namespace, cfg: Any) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = [
        {
            "key": f"sigma_{float(cfg.threshold_sigma):g}",
            "label": f"평균 + {float(cfg.threshold_sigma):g}σ (현재)",
            "kind": "sigma",
            "k": float(cfg.threshold_sigma),
        }
    ]
    for q in args.quantiles:
        specs.append(
            {
                "key": f"quantile_{q:g}",
                "label": f"분위수 q={q:g}",
                "kind": "quantile",
                "q": float(q),
            }
        )
    for k in args.mad_k:
        specs.append(
            {
                "key": f"mad_{k:g}",
                "label": f"중앙값 + {k:g}·1.4826MAD",
                "kind": "mad",
                "k": float(k),
            }
        )
    for alpha in args.pot_alpha:
        specs.append(
            {
                "key": f"pot_a{alpha:g}",
                "label": f"POT α={alpha:g}",
                "kind": "pot",
                "alpha": float(alpha),
                "u_quantile": float(args.pot_u_quantile),
                "min_exceedances": int(args.pot_min_exceedances),
            }
        )
    return specs


def _thresholds_for_method(
    clean_scores: dict[int, np.ndarray],
    spec: dict[str, Any],
) -> tuple[dict[int, float], dict[int, dict[str, Any]]]:
    thresholds: dict[int, float] = {}
    details: dict[int, dict[str, Any]] = {}

    for cid, scores in clean_scores.items():
        kind = spec["kind"]
        if kind == "sigma":
            mu = float(np.mean(scores))
            sd = float(np.std(scores, ddof=0))
            if not np.isfinite(sd) or sd < MIN_SCORE_STD:
                sd = MIN_SCORE_STD
            thr = float(mu + float(spec["k"]) * sd)
            meta = {"mean": mu, "std": sd}
        elif kind == "quantile":
            thr = float(np.quantile(scores, float(spec["q"])))
            meta = {"q": float(spec["q"])}
        elif kind == "mad":
            thr = _mad_threshold(scores, float(spec["k"]))
            meta = {
                "median": float(np.median(scores)),
                "mad": float(np.median(np.abs(scores - np.median(scores)))),
                "k": float(spec["k"]),
            }
        elif kind == "pot":
            thr, meta = _pot_threshold(
                scores,
                u_quantile=float(spec["u_quantile"]),
                alpha=float(spec["alpha"]),
                min_exceedances=int(spec["min_exceedances"]),
            )
        else:
            raise ValueError(f"알 수 없는 threshold 종류: {kind}")
        thresholds[int(cid)] = float(thr)
        details[int(cid)] = meta

    return thresholds, details


def evaluate_plmn(plmn: str, args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pred_path = PRED_DIR / f"{plmn}_cluster_ae_valid.json"
    ckpt_path = MODEL_DIR / plmn / "cluster_ae.pt"
    gt_path = label_path(plmn)

    if not pred_path.exists():
        raise FileNotFoundError(pred_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"{ckpt_path} (ClusterAE 체크포인트가 필요합니다. 없으면 로컬에서 다시 실행하세요)"
        )
    if not gt_path.exists():
        raise FileNotFoundError(gt_path)

    pred_doc = read_json(pred_path)
    ss = pred_doc.get("score_series") or {}
    times = pd.to_datetime(ss.get("times") or [], utc=True)
    raw_values = ss.get("raw_reconstruction_mse") or []
    raw_mse = np.asarray(
        [np.nan if x is None else float(x) for x in raw_values],
        dtype=np.float64,
    )
    context_ids = np.asarray(ss.get("context_ids") or [], dtype=np.int16)
    n = require_equal_lengths(times=times, raw_mse=raw_mse, context_ids=context_ids)
    if n == 0:
        raise ValueError(f"{pred_path.name}: raw score/context 시계열이 없습니다")

    label_doc = load_labels(plmn)
    y = anomaly_mask_for_times(times, label_doc.get("labels"))

    try:
        checkpoint = torch.load(
            ckpt_path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(
            ckpt_path,
            map_location="cpu",
        )
    clean_scores, cfg = _clean_train_scores(plmn, checkpoint)
    specs = _method_specs(args, cfg)

    methods: list[dict[str, Any]] = []
    flat_rows: list[dict[str, Any]] = []
    vus_pr = (pred_doc.get("paper_metrics") or {}).get("vus_pr")
    if vus_pr is None:
        vus_pr = (pred_doc.get("metrics") or {}).get("vus_pr")

    for spec in specs:
        thresholds, details = _thresholds_for_method(clean_scores, spec)
        metrics = evaluate_context_thresholds(
            y,
            raw_mse,
            context_ids,
            thresholds,
            sample_minutes=SAMPLE_MINUTES,
        )
        row = {
            "key": spec["key"],
            "label": spec["label"],
            "kind": spec["kind"],
            "parameters": {k: v for k, v in spec.items() if k not in {"key", "label", "kind"}},
            **metrics,
            "thresholds_by_context": {
                str(k): float(v) for k, v in thresholds.items()
            },
            "fit_details_by_context": {
                str(k): v for k, v in details.items()
            },
        }
        methods.append(row)
        flat_rows.append(threshold_summary_row(plmn, row, vus_pr))

    block = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "eval_split": "valid",
        "model": "cluster_ae",
        "threshold_source": "context별 Final clean TRAIN 재구성 오차",
        "validation_labels_used_for_threshold_selection": False,
        "validation_labels_used_for_evaluation_only": True,
        "score_basis": "원 재구성 MSE",
        "vus_pr": vus_pr,
        "methods": methods,
        "note": (
            "방법 비교는 validation 진단용이다. validation 오라클 임계값을 "
            "최종 TEST 성능으로 선택해 보고하지 않는다."
        ),
    }
    pred_doc["threshold_evaluation"] = block
    update_prediction(pred_path, pred_doc)
    return flat_rows, block


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    scope = p.add_mutually_exclusive_group(required=True)
    # action="store_true": --all을 주지 않으면 args.all은 False, 주면 True가 된다.
    # --all 뒤에 별도의 값은 입력하지 않는다.
    scope.add_argument("--all", action="store_true")
    scope.add_argument("--plmn")
    p.add_argument(
        "--quantiles",
        nargs="+",
        type=float,
        default=[0.99, 0.995, 0.999],
    )
    p.add_argument(
        "--mad_k",
        nargs="+",
        type=float,
        default=[3.0, 4.0, 5.0],
    )
    p.add_argument(
        "--pot_alpha",
        nargs="+",
        type=float,
        default=[0.01, 0.005, 0.001],
        help="목표 무조건 상위 꼬리 확률",
    )
    p.add_argument(
        "--pot_u_quantile",
        type=float,
        default=0.98,
        help="POT 초기 꼬리 임계 분위수",
    )
    p.add_argument(
        "--pot_min_exceedances",
        type=int,
        default=20,
    )
    args = p.parse_args()

    for q in args.quantiles:
        if not 0.0 < q < 1.0:
            p.error("--quantiles 값은 (0,1) 범위여야 합니다")
    for k in args.mad_k:
        if k <= 0:
            p.error("--mad_k 값은 0보다 커야 합니다")
    for a in args.pot_alpha:
        if not 0.0 < a < 1.0:
            p.error("--pot_alpha 값은 (0,1) 범위여야 합니다")
    if not POT_MIN_TAIL_QUANTILE < args.pot_u_quantile < 1.0:
        p.error(f"--pot_u_quantile은 ({POT_MIN_TAIL_QUANTILE},1) 범위여야 합니다")
    if args.pot_min_exceedances < MIN_POT_EXCEEDANCES:
        p.error(f"--pot_min_exceedances는 {MIN_POT_EXCEEDANCES} 이상이어야 합니다")

    plmns = PAPER_PLMNS if args.all else [str(args.plmn)]
    rows: list[dict[str, Any]] = []
    failures: list[str] = []

    for plmn in plmns:
        try:
            plmn_rows, _ = evaluate_plmn(plmn, args)
            rows.extend(plmn_rows)
            print(f"\n[{plmn}]")
            for r in plmn_rows:
                event_f1 = "N/A" if r["event_f1"] is None else f"{r['event_f1']:.4f}"
                print(
                    f"  {r['label']:<30} "
                    f"Event-F1={event_f1} "
                    f"Point-F1={r['f1']:.4f} "
                    f"P={r['precision']:.4f} R={r['recall']:.4f} "
                    f"FA/day={r['false_alarms_per_day']:.3f}"
                )
        except Exception as exc:
            msg = f"[오류] {plmn}: {exc}"
            print(msg, file=sys.stderr)
            failures.append(msg)

    write_summary(rows, "clusterae_threshold_summary")

    if failures:
        print(f"실패한 PLMN {len(failures)}개로 완료")
    if not rows:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
