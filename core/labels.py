"""전문가 GT label을 모델 평가에서 사용하기 위한 최소 공통 기능."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
LABEL_DIR = REPO / "data" / "labels"


def label_path(plmn: str) -> Path:
    """한 사업자의 전문가 label JSON 경로를 반환한다."""
    return LABEL_DIR / f"{plmn}_labels.json"


def empty_label_doc(plmn: str) -> dict[str, Any]:
    """label 파일이 없을 때 사용할 최소 문서 구조를 반환한다."""
    return {
        "plmn": plmn,
        "updated_at": None,
        "labels": [],
    }


def load_labels(plmn: str) -> dict[str, Any]:
    """전문가가 작성한 이상 구간 레이블 JSON을 읽는다.

    전문가 레이블은 모델 학습에 사용하지 않고 탐지 성능 평가에만 사용한다.
    성능 평가에는 이상 구간 정보(labels)만 필요하며,
    이상 판단 사유(reason)는 사용하지 않는다.
    """
    path = label_path(plmn)
    if not path.exists():
        return empty_label_doc(plmn)
    with path.open(encoding="utf-8") as f:
        doc = json.load(f)
    doc.setdefault("plmn", plmn)
    doc.setdefault("labels", [])
    return doc


def anomaly_mask_for_times(
    times: pd.DatetimeIndex | pd.Series,
    labels: list[dict[str, Any]] | None,
) -> np.ndarray:
    """전문가 이상 구간 레이블을 각 시점의 정상/이상 boolean 배열로 변환한다.

    시작 시각과 종료 시각을 포함한 이상 구간은 True, 나머지는 False로 표시한다.
    """
    t = pd.to_datetime(times, utc=True)
    mask = np.zeros(len(t), dtype=bool)
    if not labels or not len(t):
        return mask

    for item in labels:
        if not isinstance(item, dict) or not item.get("start"):
            continue
        start = pd.to_datetime(item["start"], utc=True)
        end = pd.to_datetime(item.get("end") or item["start"], utc=True)
        mask |= (t >= start) & (t <= end)
    return mask
