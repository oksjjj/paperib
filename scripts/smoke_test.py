#!/usr/bin/env python3
"""리팩터링 후 핵심 import와 최소 forward pass를 빠르게 확인하는 smoke test.

전체 모델을 학습하지 않고 다음만 검사한다.

1. core 모듈 import
2. HourAE / ClusterAE point AE forward
3. ClusterAE context discovery 함수 import
4. RoCA window 변환과 backbone forward
5. evaluation 모듈 import
6. 연구 계층(core/models/evaluation)의 UI 의존성 금지
7. UI 퍼사드 import
8. raw 데이터가 있으면 첫 논문 PLMN의 11개 core feature 로딩

실행:
    .venv/bin/python scripts/smoke_test.py
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def check(name: str, fn) -> None:
    print(f"[검사] {name}")
    fn()
    print(f"[통과] {name}")


def _assert_research_layers_do_not_import_ui() -> None:
    """core/models/evaluation 계층이 ui 패키지를 참조하지 않는지 정적으로 검사한다."""
    violations: list[str] = []
    for rel in ("core", "models", "evaluation"):
        for path in (ROOT / rel).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                module = None
                if isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                    if module == "ui" or module.startswith("ui."):
                        violations.append(f"{path.relative_to(ROOT)}:{node.lineno} -> from {module}")
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        module = alias.name
                        if module == "ui" or module.startswith("ui."):
                            violations.append(f"{path.relative_to(ROOT)}:{node.lineno} -> import {module}")
    if violations:
        raise AssertionError(
            "research 계층에서 ui 의존성이 발견되었습니다:\n" + "\n".join(violations)
        )


def main() -> None:
    from core.features import CORE_FEATURES, PAPER_PLMNS
    from core.cache import DATA_DIR
    from core.data import load_plmn
    from core.metrics import point_prf
    from models.pointae import PointAutoEncoder
    from models.clusterae.context import slot_label
    from models.roca.config import RoCAConfig
    from models.roca.dataset import block_to_nct
    from models.roca.network import base_Model
    from models.roca.loss import roca_loss

    check(
        "core 지표",
        lambda: point_prf(
            np.array([False, True]),
            np.array([False, True]),
        ),
    )

    def _hour_forward() -> None:
        model = PointAutoEncoder(
            n_features=len(CORE_FEATURES),
            hidden_dim=32,
            latent_dim=8,
        )
        y = model(torch.zeros(2, len(CORE_FEATURES)))
        assert tuple(y.shape) == (2, len(CORE_FEATURES))

    check("HourAE 순전파", _hour_forward)

    def _context_forward() -> None:
        model = PointAutoEncoder(
            n_features=len(CORE_FEATURES),
            hidden_dim=32,
            latent_dim=8,
        )
        y = model(torch.zeros(2, len(CORE_FEATURES)))
        assert tuple(y.shape) == (2, len(CORE_FEATURES))
        assert slot_label(0) == "00:00"
        assert slot_label(287) == "23:55"

    check("ClusterAE 순전파/context 보조", _context_forward)

    def _time_forward() -> None:
        from core.features import time_features
        from models.config import AEConfig
        from models.pointae import fit_decontaminated_group, score_grouped_models
        import pandas as pd
        times = pd.Series(pd.date_range("2026-01-01", periods=32, freq="5min"))
        context = time_features(times)
        assert context.shape == (32, 2)
        assert np.allclose(context[0], [0, 1])
        x = np.random.default_rng(2).normal(size=(32, len(CORE_FEATURES)))
        cfg = AEConfig(stage1_epochs=1, final_epochs=1)
        device = torch.device("cpu")
        art = fit_decontaminated_group(x, cfg=cfg, device=device, group_seed=0,
                                      group_name="TimeAE 스모크", time_features=context)
        grouped = np.zeros(len(x), dtype=int)
        model_cache = {}
        z, mse = score_grouped_models(x, grouped, {0: art},
                                      n_features=x.shape[1], cfg=cfg, device=device,
                                      time_features=context, model_cache=model_cache)
        cached_model = model_cache[0]
        z2, mse2 = score_grouped_models(x, grouped, {0: art},
                                        n_features=x.shape[1], cfg=cfg, device=device,
                                        time_features=context, model_cache=model_cache)
        assert model_cache[0] is cached_model
        np.testing.assert_array_equal(z, z2)
        np.testing.assert_array_equal(mse, mse2)
        assert z.shape == mse.shape == (len(x),)
        assert np.isfinite(z).all()

    check("TimeAE 2단계 학습과 채점", _time_forward)

    def _dual_forward() -> None:
        from functools import partial
        from models.dualae.run_plmn import causal_windows, fit_branch
        from models.dualae.temporal import LSTMWindowAutoEncoder
        from models.config import AEConfig
        cfg = AEConfig(stage1_epochs=1, final_epochs=1)
        device = torch.device("cpu")
        rng = np.random.default_rng(2)
        # 단일·복수 timeseries_base에서 window, 조건 차원 및 score 정렬을 검증한다.
        n, window, n_train, n_features = 40, 12, 36, 11
        offset = window - 1
        for k in (1, 2):
            timeseries_base = rng.normal(size=(n, k))
            feature_base = rng.normal(size=(n, n_features - k))
            windows = causal_windows(timeseries_base, window)
            assert windows.shape == (n - offset, window, k)
            np.testing.assert_array_equal(windows[0], timeseries_base[:window])
            np.testing.assert_array_equal(windows[-1], timeseries_base[-window:])
            context = np.zeros((n, 2))
            point_ae_context = np.column_stack([context, timeseries_base])
            temporal_art, tz, _ = fit_branch(
                windows, context[offset:], n_train - offset, cfg, device, "temporal 스모크",
                model_factory=partial(LSTMWindowAutoEncoder, window=window),
            )
            point_art, pz, _ = fit_branch(feature_base, point_ae_context, n_train,
                                          cfg, device, "point 스모크")
            # 실제 LSTM 학습/가중치 및 Point AE의 MLP 구조가 유지되는지 검사한다.
            for state in (temporal_art.stage1_state, temporal_art.final_state):
                assert state["encoder.weight_ih_l0"].shape == (4 * cfg.hidden_dim, k + 2)
                assert state["decoder.weight_ih_l0"].shape == (4 * cfg.hidden_dim, cfg.latent_dim + 2)
                assert state["output.weight"].shape == (k, cfg.hidden_dim)
            assert "encoder.0.weight" in point_art.final_state
            assert tz.shape == (n - offset,) and np.isfinite(tz).all()
            z = np.fmax(np.pad(tz, (offset, 0), constant_values=np.nan), pz)
            assert z.shape == (n,) and np.isfinite(z).all()

    check("DualAE 인과 윈도우와 독립 분기 학습", _dual_forward)

    def _roca_forward() -> None:
        cfg = RoCAConfig(input_channels=len(CORE_FEATURES))
        block = np.zeros((64, len(CORE_FEATURES)), dtype=np.float32)
        windows, ends = block_to_nct(
            block,
            window=cfg.window_size,
            time_step=cfg.time_step,
        )
        assert windows.ndim == 3
        assert len(windows) == len(ends)

        model = base_Model(cfg, torch.device("cpu"))
        model.eval()
        with torch.no_grad():
            z, z_hat = model(torch.from_numpy(windows[:2]).float())
        assert z.shape == z_hat.shape

    check("RoCA 윈도우/backbone 순전파", _roca_forward)

    def _roca_candidates() -> None:
        # 원본은 두 후보 수를 각각 내림하며 작은 배치에 이상 후보를 강제로 넣지 않는다.
        cfg = RoCAConfig()
        for n in (16, 1536):
            z = torch.stack((torch.linspace(-1, 1, n), torch.ones(n)), dim=1)
            loss, _, normal, anomaly = roca_loss(z, z, torch.tensor([1., 0.]), cfg.warmup, cfg, z.device)
            expected = normal.sort().values[:int(n * (1 - cfg.nu))]
            high = anomaly.sort().values[:int(n * cfg.nu)]
            torch.testing.assert_close(loss, torch.cat([expected, cfg.mu * high]).mean())

    check("RoCA 정상·이상 후보 수", _roca_candidates)

    def _evaluation_imports() -> None:
        import evaluation.eval_metrics  # noqa: F401

    check("evaluation 모듈 import", _evaluation_imports)

    check("연구 계층의 UI import 없음", _assert_research_layers_do_not_import_ui)

    def _ui_facades() -> None:
        # app.py 자체는 Dash 서버용 startup state를 만들기 때문에 여기서는
        # app이 사용하는 역할별 facade까지만 import한다.
        import ui.data_view  # noqa: F401
        import ui.plotting  # noqa: F401
        import ui.ui_labels  # noqa: F401
        import ui.ui_predictions  # noqa: F401

    check("UI 퍼사드 import", _ui_facades)

    def _ui_score_rule() -> None:
        import pandas as pd
        from ui.tool import (
            ANOMALY_SCORE_KEY, compute_detection_metrics, rebuild_pred_labels_for_threshold,
            thresholds_from_pred_doc, apply_threshold_mode,
        )

        scores = np.array([np.nan, 0., 1., 2.])
        y = np.array([False, False, False, True])
        result = compute_detection_metrics(scores, y, 1.)
        assert result["point"]["f1"] == 1.
        assert result["n_pred"] == 1

        times = pd.date_range("2026-01-01", periods=len(scores), freq="5min", tz="UTC")
        df = pd.DataFrame({"time": times, ANOMALY_SCORE_KEY: scores})
        labels = rebuild_pred_labels_for_threshold(df, {"source": "roca"}, 1.)
        assert len(labels) == 1
        assert labels[0]["start"] == times[-1].isoformat()
        assert labels[0]["score"] == 2.

        # 최상위 threshold는 0도 유효하며, 값이 없으면 None을 반환한다.
        doc = {"source": "roca", "threshold": 0.}
        thresholds = thresholds_from_pred_doc(doc)
        assert thresholds["pot"] == 0.
        assert thresholds_from_pred_doc({})["pot"] is None
        doc["score_series"] = {"times": [t.isoformat() for t in times], "scores": [None, 0., 1., 2.]}
        doc["thresholds"] = {**thresholds, "best_f1_point": 1.}
        doc["labels_by_mode"] = {"pot": rebuild_pred_labels_for_threshold(df, doc, 0.), "best_f1_point": labels}
        selected = apply_threshold_mode(df, doc, threshold_mode="best_f1_point")
        assert selected["threshold"] == 1.
        assert thresholds_from_pred_doc(selected)["pot"] == 0.
        restored = apply_threshold_mode(df, selected, threshold_mode="pot")
        assert restored["threshold"] == 0.
        assert "threshold" not in restored["score_series"]

    check("UI 이상 점수와 threshold 비교", _ui_score_rule)

    if DATA_DIR.exists() and any(DATA_DIR.glob("*.csv")):
        def _data_load() -> None:
            plmn = PAPER_PLMNS[0]
            df = load_plmn(plmn)
            present = [c for c in CORE_FEATURES if c in df.columns]
            if not present:
                raise RuntimeError(f"{plmn}: core feature가 하나도 없습니다.")
            print(
                f"        {plmn}: 행={len(df):,}, "
                f"core feature={len(present)}"
            )

        check("raw PLMN 데이터 로드", _data_load)
    else:
        print("[건너뜀] raw PLMN 데이터 로드: data/raw/*.csv 없음")

    print("\n모든 스모크 테스트를 통과했습니다.")


if __name__ == "__main__":
    main()
