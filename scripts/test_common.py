"""공통 기능 회귀 검사. torch/vus 없이도 실행: python -m unittest scripts.test_common"""
from __future__ import annotations

import argparse
import ast
from contextlib import redirect_stderr
from functools import partial
import io
from dataclasses import asdict
import json
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, call, patch

import numpy as np
import pandas as pd

from core import cache, data, labels, metrics, predictions
from core.features import (
    PAPER_PLMNS, SAMPLE_MINUTES, SLOTS_PER_HOUR, SLOTS_PER_DAY,
    local_slot_ids, time_features, fit_robust_scaler,
)
from models.clusterae.context import fit_context_segmentation, slot_label
from models.roca import export_predictions as roca_predictions
from models.config import (
    AEConfig, ClusterAEConfig, MIN_AE_TRAIN_POINTS, MIN_CONTEXT_COUNT, add_ae_arguments,
    ae_config_values, ae_target_plmns, validate_ae_arguments,
)
from evaluation import eval_vus, eval_metrics, prediction_eval
from scripts import run_all_models


class CommonRegression(unittest.TestCase):
    def test_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw = root / "raw"
            raw.mkdir()
            pd.DataFrame({"PLMN": ["P0480", "P0000"], "time": ["2026-01-01 00:05", "2026-01-01 00:00"], "M971": [2, 9]}).to_csv(raw / "a.csv", index=False)
            pd.DataFrame({"PLMN": ["P0480"], "time": ["2026-01-01 00:00"], "M971": [1]}).to_csv(raw / "b.csv", index=False)
            with patch.object(data, "CACHE_DIR", root / "cache"):
                first = data.load_plmn("P0480", data_dir=raw)
                with patch.object(pd, "read_csv", side_effect=AssertionError("cache hit 재조회")):
                    second = data.load_plmn("P0480", data_dir=raw)
                pd.testing.assert_frame_equal(first, second)
                self.assertEqual(first["M971"].tolist(), [1, 2])
                self.assertEqual(str(first["time"].dt.tz), "UTC")
                signature = cache.data_signature(raw)
                self.assertEqual(first.attrs["signature"], signature)
                self.assertEqual(cache.data_signature_text(raw), cache.data_signature_text(signature=signature))
                self.assertIsNone(cache.read_valid_plmn_cache(root / "cache/P0480.pkl", ()))

    def test_time_and_mask(self):
        times = pd.Series(pd.date_range("2026-01-01", periods=288, freq="5min", tz="UTC"))
        self.assertEqual(SLOTS_PER_HOUR, 12)
        self.assertEqual(SLOTS_PER_DAY, 288)
        self.assertEqual(slot_label(0), "00:00")
        self.assertEqual(slot_label(SLOTS_PER_DAY - 1), "23:55")
        slots = local_slot_ids(times)
        np.testing.assert_array_equal(slots, np.arange(288))
        angle = 2 * np.pi * np.arange(288) / 288
        np.testing.assert_array_equal(time_features(times), np.column_stack((np.sin(angle), np.cos(angle))).astype(np.float32))
        mask = labels.anomaly_mask_for_times(times, [{"start": times[1].isoformat(), "end": times[3].isoformat()}])
        self.assertIsInstance(mask, np.ndarray)
        self.assertEqual(mask.dtype, bool)
        self.assertEqual(predictions.segments(mask), [(1, 3)])

    def test_binary_metrics(self):
        y = np.array([0, 1, 1, 0, 0, 1, 0], bool)
        pred = np.array([0, 0, 1, 0, 1, 0, 0], bool)
        result = metrics.binary_metrics(y, pred)
        self.assertEqual(result["point"], metrics.point_prf(y, pred))
        self.assertEqual(result["event"], metrics.event_f1(y, pred))
        self.assertEqual(result["event"]["n_hit_gt"], 1)
        self.assertEqual(result["operational"]["n_false_alarm_events"], 1)
        self.assertEqual(result["operational"]["mean_detection_delay_min"], 5)
        self.assertEqual(result["operational"]["n_missed"], 1)
        self.assertEqual(result["operational"], {**metrics.false_alarms_per_day(y, pred), **metrics.detection_delay(y, pred)})

    def test_event_metrics_empty_and_nonempty(self):
        for y, pred, expected in (
            ([0, 0], [0, 0], (None, None, None, 0, 0, 0, 0)),
            ([0, 0], [0, 1], (0., 0., 0., 0, 1, 0, 0)),
            ([0, 1], [0, 0], (0., 0., 0., 1, 0, 0, 0)),
            ([0, 1], [0, 1], (1., 1., 1., 1, 1, 1, 1)),
            ([1, 0], [0, 1], (0., 0., 0., 1, 1, 0, 0)),
        ):
            with self.subTest(y=y, pred=pred):
                y, pred = np.array(y, bool), np.array(pred, bool)
                bundle = metrics.binary_metrics(y, pred)
                event = bundle["event"]
                self.assertEqual(event, metrics.event_f1(y, pred))
                keys = ("precision", "recall", "f1", "n_gt_events",
                        "n_pred_events", "n_hit_gt", "n_hit_pred")
                self.assertEqual(tuple(event[k] for k in keys), expected)
                op = bundle["operational"]
                self.assertEqual(op["n_false_alarm_events"], expected[4] - expected[6])
                self.assertEqual(op, {**metrics.false_alarms_per_day(y, pred),
                                      **metrics.detection_delay(y, pred)})
                if expected[3] == expected[4] == 0:
                    self.assertEqual(op["false_alarms_per_day"], 0.)
                    self.assertIsNone(op["mean_detection_delay_min"])

    def test_event_overlap_includes_endpoints(self):
        # GT [1, 3]과 예측 [3, 4]는 끝점 하나를 공유하므로 탐지.
        # 예측 [6, 6]은 어느 GT와도 겹치지 않는다.
        result = metrics._event_metrics([(1, 3), (8, 9)], [(3, 4), (6, 6)])
        self.assertEqual(result["n_hit_gt"], 1)
        self.assertEqual(result["n_hit_pred"], 1)
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["f1"], 0.5)

        # 한 예측 event가 두 GT event와 겹쳐도 hit_pred는 한 번, hit_gt는 두 번 센다.
        result = metrics._event_metrics([(1, 3), (5, 6)], [(3, 5)])
        self.assertEqual(result["n_hit_gt"], 2)
        self.assertEqual(result["n_hit_pred"], 1)
        self.assertEqual(result["f1"], 1.0)

        # GT 종료 직후 시작하는 예측은 겹치지 않는다.
        self.assertEqual(metrics._event_metrics([(1, 3)], [(4, 5)])["f1"], 0.0)

    def test_event_metrics_empty_prediction_export(self):
        y = np.zeros(8, dtype=bool)
        scores = np.zeros(8)
        times = pd.Series(pd.date_range("2026-01-01", periods=8, freq="5min", tz="UTC"))
        vus = {"vus_pr": None, "auc_pr": None, "r_auc_pr": None, "vus_roc": None, "vus_window": 1}
        with patch.object(metrics, "vus_pr", return_value=vus):
            bundle = metrics.evaluate_valid(y, scores, 1.)
        payload = predictions.prediction_payload(
            plmn="P0480", source="hour_ae_valid", model="hour_ae",
            run_name="test", eval_split="valid", times=times, scores=scores,
            threshold=1., threshold_method="test", feature_columns=["M971"],
            split={}, bundle=bundle,
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(predictions.save_prediction(payload, Path(folder)))
            exported = predictions.read_json(path)["metrics"]
        for name in ("event_precision", "event_recall", "event_f1"):
            self.assertIn(name, exported)
            self.assertIsNone(exported[name])
        self.assertEqual(exported["n_gt_events"], 0)
        self.assertEqual(exported["n_pred_events"], 0)
        self.assertEqual(exported["false_alarms_per_day"], 0.)
        self.assertEqual(exported["f1"], 0.)

    def test_roca_prediction_default_metadata(self):
        times = pd.Series(pd.date_range("2026-01-01", periods=8, freq="5min", tz="UTC"))
        scores = np.array([0., 2., 3., 0., 0., 0., 0., 0.])
        vus = {"vus_pr": .8, "auc_pr": .7, "r_auc_pr": .75, "vus_roc": .9, "vus_window": 2}
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(roca_predictions, "PRED_DIR", folder), \
                patch.object(metrics, "vus_pr", return_value=vus):
            path = roca_predictions.write_roca_prediction(
                plmn="P0480", times_valid=times, scores_valid=scores,
                y_valid=scores > 1., threshold=1., feature_columns=["M971"],
                window=2, split={},
            )
            exported = predictions.read_json(Path(path))
        self.assertEqual(exported["feature_columns"], ["M971"])
        self.assertEqual(exported["threshold"], 1.)
        self.assertNotIn("threshold", exported["score_series"])
        self.assertNotIn("feature_mode", exported)
        for metadata in (exported, exported["metrics"], exported["paper_metrics"]):
            self.assertNotIn("score_polarity", metadata)
        self.assertEqual(exported["n_pred_points"], 2)

    def test_point_prf_zero_denominator(self):
        perfect = metrics.point_prf(np.array([0, 1]), np.array([0, 1]))
        self.assertEqual((perfect["precision"], perfect["recall"], perfect["f1"]), (1., 1., 1.))
        for y, pred in (([0, 0], [0, 0]), ([0, 1], [0, 0]), ([0, 0], [0, 1]), ([], [])):
            with self.subTest(y=y, pred=pred):
                result = metrics.point_prf(np.array(y), np.array(pred))
                self.assertEqual((result["precision"], result["recall"], result["f1"]), (0., 0., 0.))

    def test_mismatched_lengths(self):
        y = np.array([0, 1, 0], dtype=bool)
        short = np.array([0., 1.])
        for name, fn in (
            ("point_prf", lambda: metrics.point_prf(y, short)),
            ("event_f1", lambda: metrics.event_f1(y, short)),
            ("false_alarms_per_day", lambda: metrics.false_alarms_per_day(y, short)),
            ("detection_delay", lambda: metrics.detection_delay(y, short)),
            ("binary_metrics", lambda: metrics.binary_metrics(y, short)),
            ("pr_auc", lambda: metrics.pr_auc(y, short)),
            ("event_score_diagnostics", lambda: metrics.event_score_diagnostics(y, short, 1.)),
            ("vus_pr", lambda: metrics.vus_pr(y, short)),
            ("evaluate_valid", lambda: metrics.evaluate_valid(y, short, 1.)),
            ("evaluation_input_signature", lambda: metrics.evaluation_input_signature(y, short)),
        ):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, r"시계열 길이가 다릅니다:.*=3.*=2"):
                    fn()

        times = pd.date_range("2026-01-01", periods=3, freq="5min", tz="UTC")
        with self.assertRaisesRegex(ValueError, r"times=3.*scores=2"):
            predictions.mask_to_labels(times, y, short, "test")
        with self.assertRaisesRegex(ValueError, r"times=3.*scores=2"):
            prediction_eval.score_series({"score_series": {
                "times": [t.isoformat() for t in times], "scores": short.tolist(),
            }})

    def test_warmup_length_preserved(self):
        y = np.array([0, 1, 0, 1], dtype=bool)
        scores = np.array([np.nan, 2., 0., 3.])
        mock_vus = {"vus_pr": .8, "auc_pr": .7, "r_auc_pr": .75, "vus_roc": .9, "vus_window": 1}
        with patch.object(metrics, "vus_pr", return_value=mock_vus) as evaluate:
            result = metrics.evaluate_valid(y, scores, 1.)
        self.assertEqual(result["n_eval"], 3)
        np.testing.assert_array_equal(evaluate.call_args.args[0], y[1:])
        np.testing.assert_array_equal(evaluate.call_args.args[1], scores[1:])
        self.assertEqual(result["evaluation_input_signature"], metrics.evaluation_input_signature(y, scores))

    def test_vus_window_resolved_only_when_needed(self):
        y = np.array([0, 1, 1, 0, 0, 0, 0, 0])
        scores = np.arange(8, dtype=float)
        # 실제 VUS 패키지 없이 package 호출 시 전달되는 window를 검사한다.
        stub = ModuleType("vus.metrics")
        stub.get_metrics = Mock(return_value={
            "VUS_PR": .8, "AUC_PR": .7, "R_AUC_PR": .75, "VUS_ROC": .9,
        })
        with patch.dict("sys.modules", {"vus": ModuleType("vus"), "vus.metrics": stub}):
            for supplied, expected in ((7, 7), (None, 2), (0, 2), (-1, 2)):
                with self.subTest(sliding_window=supplied), \
                        patch.object(metrics, "resolve_vus_window",
                                     wraps=metrics.resolve_vus_window) as resolve:
                    result = metrics.vus_pr(y, scores, sliding_window=supplied)
                    self.assertEqual(result["vus_window"], expected)
                    self.assertEqual(stub.get_metrics.call_args.kwargs["slidingWindow"], expected)
                    if supplied == 7:
                        resolve.assert_not_called()
                    else:
                        resolve.assert_called_once()

    def test_vus_requires_valid_normal_and_anomaly_scores(self):
        stub = ModuleType("vus.metrics")
        stub.get_metrics = Mock(return_value={
            "VUS_PR": .8, "AUC_PR": .7, "R_AUC_PR": .75, "VUS_ROC": .9,
        })
        with patch.dict("sys.modules", {"vus": ModuleType("vus"), "vus.metrics": stub}):
            # 유효한 정상/이상 point가 모두 있으면 8개 미만이어도 평가를 시도한다.
            result = metrics.vus_pr([0, 1, 0], [0.1, 0.9, 0.2], sliding_window=1)
            self.assertEqual(result["vus_pr"], .8)
            stub.get_metrics.assert_called_once()
            stub.get_metrics.reset_mock()

            # 유효 score가 없거나, 유효 score의 GT가 한 유형으로만 구성된 경우는 미정의다.
            for y, scores in (
                ([], []),
                ([0, 0], [0.1, 0.2]),
                ([1, 1], [0.8, 0.9]),
                ([0, 1], [np.nan, 0.9]),
                ([0, 1], [0.1, np.inf]),
            ):
                with self.subTest(y=y, scores=scores):
                    result = metrics.vus_pr(y, scores, sliding_window=1)
                    for key in ("vus_pr", "auc_pr", "r_auc_pr", "vus_roc"):
                        self.assertIsNone(result[key])
                    self.assertEqual(result["vus_window"], 1)
            stub.get_metrics.assert_not_called()

    def test_prediction_and_vus_reuse(self):
        times = pd.Series(pd.date_range("2026-01-01", periods=8, freq="5min", tz="UTC"))
        y = np.array([False, True, True, False, False, False, False, False])
        scores = np.array([0., 2., 3., .5, 0., 0., 0., 0.])
        vus = {"vus_pr": .8, "auc_pr": .7, "r_auc_pr": .75, "vus_roc": .9, "vus_window": 2}
        with patch.object(metrics, "vus_pr", return_value=vus):
            bundle = metrics.evaluate_valid(y, scores, 1.)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            payload = predictions.prediction_payload(
                plmn="P0480", source="hour_ae_valid", model="hour_ae",
                run_name="test", eval_split="valid", times=times, scores=scores,
                threshold=1., threshold_method="test", feature_columns=["M971"],
                split={}, bundle=bundle,
            )
            self.assertEqual(payload["labels"][0]["id"], "hour_ae_valid_000001")
            self.assertEqual(payload["labels"][0]["score"], 3.)
            self.assertEqual(payload["n_pred_points"], 2)
            self.assertEqual(payload["threshold"], 1.)
            self.assertNotIn("threshold", payload["score_series"])
            self.assertEqual(payload["feature_columns"], ["M971"])
            self.assertNotIn("feature_mode", payload)
            self.assertNotIn("score_polarity", payload)
            self.assertNotIn("score_polarity", predictions.paper_metric_payload(bundle))
            path = Path(predictions.save_prediction(payload, root))
            gt = root / "P0480_labels.json"
            gt.write_text("{}", encoding="utf-8")
            doc = {"labels": [{"start": times[1].isoformat(), "end": times[2].isoformat()}]}
            with patch.object(prediction_eval, "label_path", return_value=gt), patch.object(prediction_eval, "load_labels", return_value=doc), patch.object(eval_vus, "vus_pr", return_value=vus) as calculate:
                row = eval_vus.evaluate_file(path, reuse_own_metrics=True)
                self.assertEqual(row["vus_pr"], .8)
                calculate.assert_not_called()
                eval_vus.evaluate_file(path)
                calculate.assert_called_once()
                doc["labels"][0]["end"] = times[3].isoformat()
                with patch.object(eval_vus, "resolve_vus_window",
                                  wraps=metrics.resolve_vus_window) as resolve:
                    eval_vus.evaluate_file(path, reuse_own_metrics=True)
                    resolve.assert_called_once()
                self.assertEqual(calculate.call_count, 2)
                self.assertEqual(calculate.call_args.kwargs["sliding_window"], 3)

    def test_full_metric_reevaluation(self):
        """기존 점수/threshold/학습 정보는 유지하고 두 metric 형식만 갱신한다."""
        times = pd.date_range("2026-01-01", periods=10, freq="5min", tz="UTC")
        scores = [None, None, 0., 0., 0., 0., 0., 0., 0., 0.]
        vus = {"vus_pr": None, "auc_pr": None, "r_auc_pr": None, "vus_roc": None, "vus_window": 1}
        original = {
            "plmn": "P0480", "model": "cluster_ae", "eval_split": "valid",
            "threshold": 2., "threshold_method": "saved", "labels": [],
            "feature_columns": ["M971"],
            "training": {"checkpoint": "original.pt"},
            "updated_at": "original",
            "score_series": {
                "times": [t.isoformat() for t in times], "scores": scores,
                "raw_reconstruction_mse": scores, "context_ids": [0] * 10,
            },
            "metrics": {"event_f1": 1., "event_precision": 1., "event_recall": 1.,
                        "extra": "preserve"},
            "paper_metrics": {"event": {"f1": 1., "precision": 1., "recall": 1.}},
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "P0480_cluster_ae_valid.json"
            gt = root / "P0480_labels.json"
            gt.write_text("{}", encoding="utf-8")
            path.write_text(json.dumps(original), encoding="utf-8")
            with patch.object(prediction_eval, "label_path", return_value=gt), \
                    patch.object(prediction_eval, "load_labels", return_value={"labels": []}), \
                    patch.object(metrics, "vus_pr", return_value=vus) as calculate:
                row = eval_metrics.evaluate_file(path)
                calculate.assert_called_once()
                self.assertEqual(len(calculate.call_args.args[0]), 8)
            exported = predictions.read_json(path)
            for key in ("threshold", "threshold_method", "labels", "training", "updated_at"):
                self.assertEqual(exported[key], original[key])
            self.assertEqual(exported["score_series"], original["score_series"])
            self.assertEqual(exported["feature_columns"], original["feature_columns"])
            self.assertNotIn("feature_mode", exported)
            for metadata in (exported, exported["metrics"], exported["paper_metrics"]):
                self.assertNotIn("score_polarity", metadata)
            self.assertEqual(exported["metrics"]["extra"], "preserve")
            self.assertEqual(exported["metrics"]["n_eval"], 8)
            self.assertEqual(exported["metrics"]["tn"], 8)
            self.assertEqual(row["false_alarms_per_day"], 0.)
            for key in ("event_f1", "event_precision", "event_recall"):
                self.assertIsNone(exported["metrics"][key])
                self.assertIsNone(row[key])
            for key in ("f1", "precision", "recall"):
                self.assertIsNone(exported["paper_metrics"]["event"][key])
            self.assertEqual(exported["paper_metrics"]["point"]["TN"], 8)
            self.assertNotIn("threshold_evaluation", exported)

            # CLI도 기존 raw/checkpoint/model을 읽지 않고 동일 결과를 생성한다.
            with patch.object(prediction_eval, "RESULT_DIR", root), \
                    patch.object(prediction_eval, "PRED_DIR", root), \
                    patch.object(prediction_eval, "label_path", return_value=gt), \
                    patch.object(prediction_eval, "load_labels", return_value={"labels": []}), \
                    patch.object(metrics, "vus_pr", return_value=vus), \
                    patch("sys.argv", ["eval_metrics", "--plmn", "P0480", "--models", "cluster_ae"]):
                eval_metrics.main()
            self.assertIsNone(predictions.read_json(root / "metrics_summary.json")[0]["event_f1"])
            summary = pd.read_csv(root / "metrics_summary.csv")
            self.assertTrue(pd.isna(summary.loc[0, "event_f1"]))
            self.assertEqual(summary.loc[0, "false_alarms_per_day"], 0.)
            # VUS 항목까지 전체 요약에 포함하고 별도의 VUS 요약은 생성하지 않는다.
            for key in prediction_eval.VUS_FIELDS:
                self.assertIn(key, summary.columns)
            self.assertFalse((root / "vus_summary.json").exists())
            self.assertFalse((root / "vus_summary.csv").exists())

            # VUS만 재평가할 때 전체 지표 요약을 덮어쓰거나 별도 파일을 생성하지 않는다.
            before = (root / "metrics_summary.json").read_bytes()
            with patch.object(prediction_eval, "RESULT_DIR", root), \
                    patch.object(prediction_eval, "PRED_DIR", root), \
                    patch.object(prediction_eval, "label_path", return_value=gt), \
                    patch.object(prediction_eval, "load_labels", return_value={"labels": []}), \
                    patch.object(eval_vus, "vus_pr", return_value=vus), \
                    patch("sys.argv", ["eval_vus", "--plmn", "P0480", "--models", "cluster_ae"]):
                eval_vus.main()
            self.assertEqual((root / "metrics_summary.json").read_bytes(), before)
            self.assertFalse((root / "vus_summary.json").exists())
            self.assertFalse((root / "vus_summary.csv").exists())

    def test_reevaluation_without_polarity_and_missing_threshold(self):
        times = pd.date_range("2026-01-01", periods=8, freq="5min", tz="UTC")
        doc = {
            "plmn": "P0480", "model": "roca", "eval_split": "valid",
            "score_series": {
                "times": [t.isoformat() for t in times],
                "scores": [0., 2., 2., 1., 0., 0., 0., 0.],
            },
        }
        gt_doc = {"labels": [{"start": times[1].isoformat(), "end": times[2].isoformat()}]}
        vus = {"vus_pr": .8, "auc_pr": .7, "r_auc_pr": .75, "vus_roc": .9, "vus_window": 2}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "P0480_roca.json"
            gt = root / "P0480_labels.json"
            gt.write_text("{}", encoding="utf-8")
            path.write_text(json.dumps(doc), encoding="utf-8")
            with patch.object(prediction_eval, "label_path", return_value=gt), \
                    patch.object(prediction_eval, "load_labels", return_value=gt_doc), \
                    patch.object(metrics, "vus_pr", return_value=vus) as calculate:
                before = path.read_bytes()
                with self.assertRaisesRegex(ValueError, "threshold"):
                    eval_metrics.evaluate_file(path)
                calculate.assert_not_called()
                self.assertEqual(path.read_bytes(), before)
                doc["threshold"] = 1.
                path.write_text(json.dumps(doc), encoding="utf-8")
                row = eval_metrics.evaluate_file(path)
                self.assertEqual(row["event_f1"], 1.)
                self.assertEqual(row["f1"], 1.)
                exported = predictions.read_json(path)
                self.assertEqual(exported["score_series"], doc["score_series"])
                self.assertEqual(exported["threshold"], 1.)
                self.assertEqual(exported["paper_metrics"]["threshold"], 1.)
                self.assertNotIn("score_polarity", exported["paper_metrics"])
                self.assertNotIn("score_polarity", exported)
                self.assertNotIn("feature_mode", exported)

    def test_vus_only_uses_same_warmup_region(self):
        y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0], bool)
        scores = np.array([np.nan, np.nan, 0., 2., 0., 0., 0., 0., 0., 0.])
        vus = {"vus_pr": .8, "auc_pr": .7, "r_auc_pr": .75, "vus_roc": .9, "vus_window": 1}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "P0480_roca.json"
            path.write_text("{}", encoding="utf-8")
            with patch.object(eval_vus, "load_evaluation_input",
                              return_value=({"model": "roca"}, "P0480", y, scores)), \
                    patch.object(eval_vus, "vus_pr", return_value=vus) as calculate:
                row = eval_vus.evaluate_file(path)
                np.testing.assert_array_equal(calculate.call_args.args[0], y[2:])
                np.testing.assert_array_equal(calculate.call_args.args[1], scores[2:])
                self.assertEqual(row["n_gt_points"], 1)

    def test_cluster_checkpoint_uses_common_payload(self):
        # 임계값 비교 실험용 데이터 없이 공통 AE checkpoint 형식만 저장한다.
        path = Path(__file__).resolve().parents[1] / "models/clusterae/run_plmn.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        fn = next(node for node in tree.body
                  if isinstance(node, ast.FunctionDef) and node.name == "save_checkpoint")
        art = Mock()
        art.checkpoint_payload.return_value = {"final_score_mean": 1., "final_score_std": 2.}
        cfg = ClusterAEConfig()
        with tempfile.TemporaryDirectory() as folder:
            torch = Mock()
            namespace = {"MODEL_DIR": Path(folder), "torch": torch, "asdict": asdict,
                         "segmentation_payload": lambda info: info}
            exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), namespace)
            result = namespace["save_checkpoint"]("P0480", {0: art}, ["M971"], cfg, {})
            self.assertEqual(result, str(Path(folder) / "P0480/cluster_ae.pt"))
            payload, saved_path = torch.save.call_args.args
            self.assertEqual(payload, {
                "feature_columns": ["M971"], "config": asdict(cfg),
                "segmentation": {}, "contexts": {"0": art.checkpoint_payload.return_value},
            })
            self.assertEqual(saved_path, Path(result))
            art.checkpoint_payload.assert_called_once()

    def test_cluster_config(self):
        cfg = ClusterAEConfig(k=4, k_min=2, k_max=24, min_segment_slots=3,
                              profile_use_mad=False, stage1_epochs=7)
        self.assertIsInstance(cfg, AEConfig)
        self.assertEqual(ClusterAEConfig(**asdict(cfg)), cfg)
        self.assertEqual(AEConfig(**ae_config_values(cfg)).stage1_epochs, 7)
        self.assertNotIn("k", asdict(AEConfig()))
        self.assertEqual(ClusterAEConfig().k, 0)
        self.assertEqual(ClusterAEConfig().k_min, MIN_CONTEXT_COUNT)
        self.assertTrue(ClusterAEConfig().profile_use_mad)

    def test_context_minimum_and_fixed_k(self):
        # 두 개의 일정한 profile 구간이 있는 하루.
        profiles = np.repeat([0., 1.], SLOTS_PER_DAY // 2).reshape(-1, 1)
        slot_info = {"profiles_scaled": profiles}
        cfg = ClusterAEConfig(k=0, k_min=MIN_CONTEXT_COUNT,
                              k_max=MIN_CONTEXT_COUNT)
        self.assertEqual(fit_context_segmentation(slot_info, cfg)["selected_k"], MIN_CONTEXT_COUNT)

        # 자동 탐색 하한보다 작은 K라도 최소 context 개수 이상이면 직접 지정할 수 있다.
        cfg = ClusterAEConfig(k=MIN_CONTEXT_COUNT, k_min=MIN_CONTEXT_COUNT + 1)
        self.assertEqual(fit_context_segmentation(slot_info, cfg)["selected_k"], MIN_CONTEXT_COUNT)

        cfg = ClusterAEConfig(k=MIN_CONTEXT_COUNT - 1)
        with self.assertRaisesRegex(RuntimeError, "가능한 연속 K 분할이 없습니다"):
            fit_context_segmentation(slot_info, cfg)

    def test_model_runners_do_not_import_other_models(self):
        # 공통 학습 유틸리티는 사용할 수 있지만 다른 모델 runner에 의존하면 안 된다.
        root = Path(__file__).resolve().parents[1]
        model_names = ("hourae", "clusterae", "timeae", "dualae", "roca")
        for name in model_names:
            source = (root / "models" / name / "run_plmn.py").read_text(encoding="utf-8")
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    modules = [node.module or ""]
                else:
                    continue
                for module in modules:
                    self.assertFalse(any(
                        module == f"models.{other}" or module.startswith(f"models.{other}.")
                        for other in model_names if other != name
                    ), f"{name}: 다른 모델 모듈을 import합니다: {module}")

    def test_run_all_models_runs_each_model_once(self):
        with patch("sys.argv", ["run_all_models.py", "--plmn", "P0480"]), \
                patch.object(run_all_models, "execute") as execute:
            run_all_models.main()
        self.assertEqual(execute.call_args_list, [
            call("models.hourae.run_plmn", "--plmn", "P0480"),
            call("models.clusterae.run_plmn", "--plmn", "P0480"),
            call("models.timeae.run_plmn", "--plmn", "P0480"),
            call("models.roca.run_plmn", "--plmn", "P0480"),
            call("models.dualae.run_plmn", "--plmn", "P0480"),
            call("evaluation.eval_vus", "--plmn", "P0480", "--reuse-own-metrics"),
        ])

    def test_cli_defaults(self):
        parser = argparse.ArgumentParser()
        add_ae_arguments(parser)
        args = parser.parse_args([])
        self.assertEqual(AEConfig(**ae_config_values(args)), AEConfig())
        self.assertEqual(ae_target_plmns(args), (PAPER_PLMNS[0],))
        self.assertFalse(args.eval_test)
        self.assertEqual(parser.parse_args(["--stage1_epochs", "7"]).stage1_epochs, 7)
        self.assertEqual(ae_target_plmns(parser.parse_args(["--all"])), PAPER_PLMNS)
        self.assertEqual(ae_target_plmns(parser.parse_args(["--plmn", "P0110"])), ("P0110",))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["--plmn", "P0110", "--all"])

    def _runner_cli(self, name):
        # 실제 runner의 main()만 실행한다. torch 및 실제 데이터가 없어도
        # argparse, config 생성, 사업자별 run() 호출을 검사할 수 있다.
        path = Path(__file__).resolve().parents[1] / "models" / name / "run_plmn.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        main = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == "main")
        run = Mock()
        namespace = {
            "__doc__": ast.get_docstring(tree),
            "argparse": argparse,
            "AEConfig": AEConfig,
            "ClusterAEConfig": ClusterAEConfig,
            "MIN_CONTEXT_COUNT": MIN_CONTEXT_COUNT,
            "add_ae_arguments": add_ae_arguments,
            "ae_config_values": ae_config_values,
            "ae_target_plmns": ae_target_plmns,
            "validate_ae_arguments": validate_ae_arguments,
            "run": run,
        }
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in (
                        "DEFAULT_DUALAE_WINDOW", "MIN_TEMPORAL_WINDOW",
                        "DEFAULT_TIMESERIES_BASE_COLUMNS",
                    ):
                        namespace[target.id] = ast.literal_eval(node.value)
        exec(compile(ast.Module(body=[main], type_ignores=[]), str(path), "exec"), namespace)
        return namespace["main"], run

    def test_own_model_cli_scope_and_config(self):
        for name in ("hourae", "clusterae", "timeae", "dualae"):
            main, run = self._runner_cli(name)
            for flags, targets, eval_test in (
                ([], (PAPER_PLMNS[0],), False),
                (["--plmn", "P0110"], ("P0110",), False),
                (["--all", "--eval_test"], PAPER_PLMNS, True),
            ):
                with self.subTest(model=name, flags=flags):
                    run.reset_mock()
                    with patch("sys.argv", [name, *flags, "--stage1_epochs", "7"]):
                        main()
                    self.assertEqual([c.kwargs["plmn"] for c in run.call_args_list], list(targets))
                    for c in run.call_args_list:
                        self.assertEqual(c.kwargs["eval_test"], eval_test)
                        cfg_type = ClusterAEConfig if name == "clusterae" else AEConfig
                        self.assertEqual(c.kwargs["cfg"], cfg_type(stage1_epochs=7))

    def test_own_model_cli_validation(self):
        invalid = (
            ["--all", "--plmn", "P0110"],
            ["--stage1_remove_pct", "0"],
            ["--threshold_sigma", "0"],
            ["--hidden_dim", "1"],
            ["--latent_dim", "32"],
            ["--stage1_epochs", "0"],
            ["--final_epochs", "0"],
            ["--batch_size", "0"],
            ["--lr", "0"],
        )
        for name in ("hourae", "clusterae", "timeae", "dualae"):
            main, run = self._runner_cli(name)
            for flags in invalid:
                with self.subTest(model=name, flags=flags):
                    with patch("sys.argv", [name, *flags]), redirect_stderr(io.StringIO()), \
                            self.assertRaises(SystemExit) as error:
                        main()
                    self.assertEqual(error.exception.code, 2)
                    run.assert_not_called()

    def test_own_model_specific_cli(self):
        main, run = self._runner_cli("clusterae")
        with patch("sys.argv", ["clusterae", "--k", "4", "--median_only_profile"]):
            main()
        self.assertEqual(run.call_args.kwargs["cfg"], ClusterAEConfig(k=4, profile_use_mad=False))
        main, run = self._runner_cli("dualae")
        with patch("sys.argv", ["dualae", "--window", "6"]):
            main()
        self.assertEqual(run.call_args.kwargs["window"], 6)
        self.assertEqual(tuple(run.call_args.kwargs["timeseries_base_cols"]), ("M971",))
        with patch("sys.argv", ["dualae", "--timeseries_base_cols", "M185", "M971"]):
            main()
        self.assertEqual(run.call_args.kwargs["timeseries_base_cols"], ["M185", "M971"])
        for name, flags in (("clusterae", ["--k", "1"]), ("dualae", ["--window", "1"])):
            main, run = self._runner_cli(name)
            with self.subTest(model=name):
                with patch("sys.argv", [name, *flags]), redirect_stderr(io.StringIO()), \
                        self.assertRaises(SystemExit):
                    main()
                run.assert_not_called()


    def _dual_runner_namespace(self, **dependencies):
        # torch 없이 실제 runner의 입력 분리, window 구성 및 run()을 검사한다.
        path = Path(__file__).resolve().parents[1] / "models/dualae/run_plmn.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = ("resolve_base_columns", "causal_windows", "fit_branch", "run")
        constants = ("MIN_TEMPORAL_WINDOW", "DEFAULT_DUALAE_WINDOW",
                     "DEFAULT_TIMESERIES_BASE_COLUMNS")
        nodes = [node for node in tree.body
                 if (isinstance(node, ast.FunctionDef) and node.name in names
                     and node.name not in dependencies)
                 or (isinstance(node, ast.Assign) and any(
                     isinstance(t, ast.Name) and t.id in constants
                     for t in node.targets))]
        namespace = {"np": np, "AEConfig": AEConfig, "PointAutoEncoder": Mock(), **dependencies}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
        return namespace

    def test_dualae_base_groups_and_windows(self):
        namespace = self._dual_runner_namespace()
        resolve = namespace["resolve_base_columns"]
        windows = namespace["causal_windows"]

        cols = ["M971", "M185", "M855", "M965"]
        self.assertEqual(resolve(cols, ("M971",)), (["M971"], cols[1:]))
        self.assertEqual(resolve(cols, ["M855", "M971"]), (["M855", "M971"], ["M185", "M965"]))
        for selected in ([], ["M971", "M971"], ["M000"], cols):
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                resolve(cols, selected)

        # K=1: 기존 1차원 시계열 window와 값과 순서가 정확히 같다.
        series = np.arange(5)
        np.testing.assert_array_equal(windows(series[:, None], 3)[:, :, 0],
                                      np.lib.stride_tricks.sliding_window_view(series, 3))
        # K=2: LSTM이 시간축을 직접 처리하도록 (window 개수,W,K)로 유지한다.
        multi = np.column_stack([series, 10 * series])
        np.testing.assert_array_equal(windows(multi, 3), [
            [[0, 0], [1, 10], [2, 20]],
            [[1, 10], [2, 20], [3, 30]],
            [[2, 20], [3, 30], [4, 40]],
        ])
        for values, window in ((series, 3), (np.empty((5, 0)), 3), (multi, 1), (multi, 6)):
            with self.subTest(shape=values.shape, window=window), self.assertRaises(ValueError):
                windows(values, window)

    def test_dualae_fit_branch_shares_common_pipeline(self):
        # LSTM window는 scaler에서만 펼치며, 같은 model_factory로 학습·추론한다.
        windows = np.arange(24, dtype=float).reshape(4, 3, 2)
        context = np.zeros((4, 2))
        factory = Mock()
        art = Mock(n_train=3, n_removed=0, final_final_loss=0.1)
        fit = Mock(return_value=art)
        score = Mock(return_value=(np.zeros(4), np.zeros(4)))
        namespace = self._dual_runner_namespace(
            fit_decontaminated_group=fit, score_grouped_models=score)
        namespace["fit_branch"](windows, context, 3, AEConfig(), "cpu", "test",
                                model_factory=factory)
        np.testing.assert_array_equal(fit.call_args.args[0], windows[:3].reshape(3, 6))
        np.testing.assert_array_equal(score.call_args.args[0], windows.reshape(4, 6))
        np.testing.assert_array_equal(fit.call_args.kwargs["time_features"], context[:3])
        self.assertIs(fit.call_args.kwargs["model_factory"], factory)
        self.assertIs(score.call_args.kwargs["model_factory"], factory)
        self.assertEqual(score.call_args.kwargs["n_features"], 6)


    def test_dualae_run_base_inputs_and_metadata(self):
        # 실제 run()과 전처리를 사용하되 AE 학습, 평가 및 저장 I/O만 대체한다.
        n, a, b, window = 40, 30, 35, 3
        cols = ["M971", "M185", "M855", "M965"]
        values = np.arange(n * len(cols), dtype=float).reshape(n, len(cols))
        times = pd.Series(pd.date_range("2026-01-01", periods=n, freq="5min", tz="UTC"))
        prep = {"cols": cols, "train": values[:a], "valid": values[a:b],
                "test": values[b:], "times": times, "local_times": times,
                "train_end": a, "valid_end": b, "split": {}}

        def branch(x, conditions, n_train, cfg, device, name, **kwargs):
            art = Mock(n_train=n_train, n_removed=0, final_score_mean=0., final_score_std=1.)
            score = np.arange(len(x), dtype=float)
            return art, score, score

        def payload(**kwargs):
            return {"model": kwargs["model"], "feature_columns": kwargs["feature_columns"],
                    "metrics": {"vus_pr": None}, "score_series": {"scores": kwargs["scores"]}}

        for selected in (None, ["M855", "M971"]):
            with self.subTest(selected=selected), tempfile.TemporaryDirectory() as folder:
                fit = Mock(side_effect=branch)
                lstm = Mock()
                checkpoint = Mock()
                save = Mock(return_value="test.json")
                namespace = self._dual_runner_namespace(
                    ROOT=Path(folder), torch=Mock(save=checkpoint), asdict=asdict,
                    partial=partial, LSTMWindowAutoEncoder=lstm,
                    MIN_AE_TRAIN_POINTS=MIN_AE_TRAIN_POINTS, SAMPLE_MINUTES=SAMPLE_MINUTES,
                    device_for_run=lambda: "cpu", prepare_unlabeled_base=lambda *_: prep,
                    time_features=time_features, fit_robust_scaler=fit_robust_scaler,
                    fit_branch=fit, load_labels=lambda _: {"labels": []},
                    anomaly_mask_for_times=labels.anomaly_mask_for_times,
                    resolve_vus_window=lambda *_: 1, evaluate_valid=Mock(return_value={}),
                    prediction_payload=payload, finite_values=predictions.finite_values,
                    save_prediction=save,
                )
                args = {} if selected is None else {"timeseries_base_cols": selected}
                namespace["run"]("P0480", AEConfig(), window=window, **args)
                base_cols = ["M971"] if selected is None else selected
                other_cols = [c for c in cols if c not in base_cols]
                base = values[:, [cols.index(c) for c in base_cols]]
                other = values[:, [cols.index(c) for c in other_cols]]
                context = time_features(times)
                tx, tc, t_train = fit.call_args_list[0].args[:3]
                px, pc, p_train = fit.call_args_list[1].args[:3]
                self.assertEqual(fit.call_count, 2)
                temporal_factory = fit.call_args_list[0].kwargs['model_factory']
                self.assertIs(temporal_factory.func, lstm)
                self.assertEqual(temporal_factory.keywords, {'window': window})
                self.assertNotIn('model_factory', fit.call_args_list[1].kwargs)
                np.testing.assert_array_equal(tx, np.stack([
                    base[i:i+window] for i in range(n-window+1)
                ]))
                np.testing.assert_array_equal(tc, context[window-1:])
                self.assertEqual(t_train, a-window+1)
                np.testing.assert_array_equal(px, other)
                expected_context = np.column_stack([
                    context, fit_robust_scaler(base[:a]).transform(base)
                ]).astype(np.float32)
                np.testing.assert_array_equal(pc, expected_context)
                self.assertEqual(p_train, a)
                saved = checkpoint.call_args.args[0]
                self.assertEqual(saved["temporal_architecture"], "LSTM")
                self.assertEqual(saved["point_architecture"], "MLP")
                self.assertEqual(saved["timeseries_base_columns"], base_cols)
                self.assertEqual(saved["feature_base_columns"], other_cols)
                self.assertEqual(saved["point_conditions"], ["sin", "cos", *base_cols])
                self.assertEqual(saved["point_timeseries_base_scaler"].n_features_in_, len(base_cols))
                exports = {c.args[0]["model"]: c.args[0] for c in save.call_args_list}
                self.assertEqual(set(exports), {"dual_temporal_ae", "dual_point_ae", "dual_ae"})
                self.assertEqual(exports["dual_temporal_ae"]["feature_columns"], base_cols)
                self.assertEqual(exports["dual_point_ae"]["feature_columns"], other_cols)
                self.assertEqual(exports["dual_point_ae"]["training"]["condition_columns"],
                                 ["sin", "cos", *base_cols])
                self.assertEqual(exports["dual_ae"]["training"]["timeseries_base_columns"], base_cols)
                self.assertEqual(exports["dual_ae"]["training"]["temporal_architecture"], "LSTM")
                np.testing.assert_array_equal(
                    exports["dual_ae"]["score_series"]["scores"],
                    np.fmax(exports["dual_temporal_ae"]["score_series"]["scores"],
                            exports["dual_point_ae"]["score_series"]["scores"]),
                )


if __name__ == "__main__":
    unittest.main()
