"""전문가 GT label을 모델 평가에서 사용하기 위한 최소 공통 기능."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.cache import LABEL_DIR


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
    # dict.setdefault(key, default): key가 없으면 default 값을 추가하고,
    # 이미 key가 있으면 기존 값을 그대로 유지한다(기존 값이 None인 경우에도 유지한다).
    # 예: plmn이 없으면 인자로 받은 plmn을 넣고, labels가 없으면 빈 리스트를 넣는다.
    # 반환값은 해당 key의 값이지만, 여기서는 doc에 필요한 기본 항목을 보완하는 용도로 사용한다.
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
        mask |= np.asarray((t >= start) & (t <= end), dtype=bool)
    return mask
