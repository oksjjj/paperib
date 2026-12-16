"""ClusterAE 전용 시간 context 설정. 공통 AE 설정은 상속한다."""

from __future__ import annotations

from dataclasses import dataclass

from models.config import AEConfig


@dataclass
class ClusterAEConfig(AEConfig):
    # k=0이면 TRAIN silhouette로 context 수를 선택하고 양수면 고정한다.
    k: int = 0
    k_min: int = 2
    k_max: int = 24
    # 연속 구간 최소 길이: 3 slot이면 15분이다. MAD는 시간대별 산포 정보의 포함 여부이다.
    min_segment_slots: int = 3
    profile_use_mad: bool = True
