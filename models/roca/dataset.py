"""RoCA용 sliding-window 데이터셋.

입력 시계열 (T, F)을 여러 window로 자른 뒤,
PyTorch Conv1d가 기대하는 channel-first 형태 (N, C, T_window)로 바꾼다.
각 원본 window에 대해 RoCA 학습용 weak/strong augmentation도 함께 생성한다.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from models.roca.official.augmentations import DataTransform


def subsequences(sequence: np.ndarray, window_size: int, time_step: int) -> np.ndarray:
    """원본 RoCA의 subsequences 로직을 옮긴 함수.

    sequence를 window_size 길이의 연속 구간으로 자르고,
    다음 window 시작점은 time_step만큼 이동한다.

    예:
        window_size=4, time_step=2
        [0,1,2,3], [2,3,4,5], [4,5,6,7], ...

    반환 shape는 입력이 2차원일 때 (N, window, F)다.
    """
    # np.ascontiguousarray()는 배열의 원소가 행 순서(C 순서)로 메모리에 연속되도록 한다.
    # 이미 이 순서로 연속된 배열은 그대로 사용하고, 슬라이싱 등으로 원소 사이에 간격이 있으면 복사한다.
    # 예를 들어 시점마다 특성이 3개인 float32 배열은 한 시점이 3 × 4 = 12바이트를 차지한다.
    # 아래에서는 이처럼 원소 크기와 특성 수로 다음 시점까지의 바이트 간격(stride)을 계산하므로
    # 실제 메모리 배치도 이 계산과 일치해야 window가 올바른 시점을 참조한다.
    # PyTorch의 sequence.contiguous()도 기본 설정에서 같은 역할을 한다.
    # 단, NumPy의 strides는 바이트 단위이고 PyTorch의 stride()는 원소 개수 단위다.
    # 위 예에서 한 시점 이동은 NumPy에서는 12바이트, PyTorch에서는 원소 3개에 해당한다.
    sq = np.ascontiguousarray(sequence)
    # sq.shape는 1차원 입력이면 (T,), 2차원 입력이면 (T, F)이다.
    # 두 경우 모두 sq.shape[0]은 전체 시점 수 T이고, F는 시점당 특성 수이다.
    # 첫 window가 인덱스 0부터 window_size개 시점을 차지하므로 뒤에 T - window_size개가 남는다.
    # window를 한 번 이동할 때마다 끝점도 time_step만큼 이동한다.
    # 따라서 남은 길이를 time_step으로 나눈 몫은 이동 가능한 횟수이고,
    # 나머지 a는 마지막 window 뒤에 남아 다음 이동에 부족한 시점 수이다.
    # 첫 window를 세기 위한 +1은 window 개수를 구할 때만 필요하다.
    # 예를 들어 T=9, window_size=4, time_step=2이면 9 - 4 = 2 × 2 + 1이다.
    # 두 번 이동하면 0~3, 2~5, 4~7까지 총 3개 window가 만들어지고 인덱스 8만 남는다(a=1).
    a = (sq.shape[0] - window_size) % time_step

    # 첫 번째 축(시간)에서 마지막 a개 시점을 제외한다. 2차원 입력의 특성 축은 그대로 유지된다.
    if a != 0:
        sq = sq[: sq.shape[0] - a]

    # 첫 window를 만든 뒤 이동할 수 있는 횟수에 첫 window 자체를 포함하기 위해 1을 더한다.
    # 위 예에서 마지막 한 시점을 제외하면 길이가 8이므로 (8 - 4) // 2 + 1 = 3개이다.
    n_windows = (sq.shape[0] - window_size) // time_step + 1

    if sq.ndim == 1:
        # 시점마다 값이 하나이므로 결과의 두 축은 (window 개수 N, window 내 시점 수)이다.
        shape = (n_windows, window_size)
        # 다음 window의 시작점까지는 time_step개 원소, 같은 window의 다음 시점까지는 1개 원소를 건너간다.
        # 원소 하나의 바이트 수인 sq.itemsize를 곱하면 각 축의 이동 거리가 바이트 단위가 된다.
        # 예를 들어 float32이고 time_step=2이면 stride는 (8, 4)바이트이다.
        stride = sq.itemsize * np.array([time_step * 1, 1])
    elif sq.ndim == 2:
        # 각 시점의 특성 F개를 유지하므로 결과의 세 축은 (N, window_size, F)이다.
        shape = (n_windows, window_size, sq.shape[1])
        # 한 시점이 F개 원소로 이루어져 다음 window까지는 time_step × F개,
        # 같은 window의 다음 시점까지는 F개, 같은 시점의 다음 특성까지는 1개 원소만큼 이동한다.
        # 예를 들어 float32이고 time_step=2, F=3이면 stride는 (24, 12, 4)바이트이다.
        stride = sq.itemsize * np.array([time_step * sq.shape[1], sq.shape[1], 1])
    else:
        raise ValueError(f"1차원 또는 2차원이어야 합니다 (ndim={sq.ndim})")

    # np.lib.stride_tricks는 배열의 메모리 접근 간격(stride)을 이용해 다양한 view를 만드는 NumPy 모듈이다.
    # 이 모듈의 as_strided()는 sq의 데이터를 복사하지 않고 같은 메모리를 여러 window 형태로 보여 주는 배열(view)을 만든다.
    # shape는 각 축의 크기, strides는 각 축의 인덱스가 1 증가할 때 이동할 바이트 수를 지정한다.
    # 예를 들어 sq = [0, 1, 2, 3, 4, 5, 6, 7]이 float32 배열이면 원소 하나는 4바이트이다.
    # shape=(3, 4), strides=(8, 4)이면 한 행에서 4바이트씩 이동하며 값 4개를 읽고,
    # 다음 행은 이전 행의 시작점에서 8바이트(원소 2개) 뒤에 시작한다.
    # 따라서 view는 [[0, 1, 2, 3], [2, 3, 4, 5], [4, 5, 6, 7]]이 된다.
    # 이때 view[0, 2]와 view[1, 0]은 모두 sq[2]를 가리켜 한쪽을 바꾸면 다른 쪽과 sq도 바뀐다.
    # result = view.copy()로 복사하면 다음 두 가지가 달라진다.
    # 1. result는 sq와 별도의 메모리에 저장되므로 result를 수정해도 sq는 바뀌지 않는다.
    # 2. result 안에서도 겹쳤던 값이 각 위치에 따로 저장되므로 window끼리 같은 원소를 공유하지 않는다.
    # 예를 들어 result[0, 2] = 99로 바꿔도 result[1, 0]과 sq[2]는 모두 2로 유지된다.
    return np.lib.stride_tricks.as_strided(sq, shape=shape, strides=stride).copy()


class RoCAWindowDataset(Dataset):
    """RoCA 학습 batch에 필요한 원본/증강 window를 제공한다.

    각 item:
        x      : 원본 window, shape=(C, T)
        y      : 현재 paperib에서는 학습에 사용하지 않는 dummy label
        aug1   : weak augmentation
        aug2   : strong augmentation

    RoCA는 실제 anomaly label 없이 학습하므로 train_y는 모두 0으로 넣는다.
    """

    def __init__(self, samples_nct: np.ndarray, labels: np.ndarray, config: Any):
        if samples_nct.ndim != 3:
            raise ValueError("입력은 (N, C, T)여야 합니다")
        # 전체 입력은 (N,C,T), label은 (N,)이다. PyTorch 계산용 dtype으로 맞춘다.
        self.x_data = torch.from_numpy(samples_nct.astype(np.float32))
        self.y_data = torch.from_numpy(labels.astype(np.int64))
        self.len = self.x_data.shape[0]
        # 원본 구현과 같이 Dataset 초기화 시 두 증강 view를 미리 생성한다.
        self.aug1, self.aug2 = DataTransform(self.x_data, config)
        if isinstance(self.aug1, np.ndarray):
            self.aug1 = torch.from_numpy(self.aug1.astype(np.float32))
        if isinstance(self.aug2, np.ndarray):
            self.aug2 = torch.from_numpy(self.aug2.astype(np.float32))

    def __getitem__(self, index: int):
        # DataLoader는 이 네 항목을 각각 쌓아 batch를 구성한다.
        return self.x_data[index], self.y_data[index], self.aug1[index], self.aug2[index]

    def __len__(self) -> int:
        return self.len


def block_to_nct(
    block: np.ndarray,
    *,
    window: int,
    time_step: int,
) -> tuple[np.ndarray, np.ndarray]:
    """연속 block을 RoCA 입력 window로 바꾸고 각 window의 마지막 point 위치를 반환한다.

    입력:
        block: (T, F)

    출력:
        nct : (N, C=F, T_window)
        ends: 각 window가 원본 block의 어느 point에서 끝나는지 나타내는 인덱스

    RoCA score는 window 하나당 하나가 나오므로, 나중에 이 end index 위치에
    해당 score를 배치해 point-wise score series로 변환한다.
    """
    # 먼저 사람이 보기 쉬운 (N, window, F) 형태의 window를 만든다.
    wins = subsequences(block, window, time_step)
    n = wins.shape[0]

    # 각 window의 이상 점수를 해당 window의 마지막 시점에 배치하기 위해 원본 block에서의 인덱스를 구한다.
    # 첫 window는 인덱스 0부터 window개 시점을 포함하므로 마지막 인덱스는 window - 1이다.
    # window가 time_step씩 이동하므로 ends[i] = (window - 1) + i * time_step이다.
    # np.arange(start, stop, step)는 stop을 포함하지 않는다. 따라서 stop을 첫 종료 인덱스에서
    # n번 이동한 위치로 지정하면 i가 0부터 n - 1까지인 종료 인덱스 n개가 생성된다.
    # 예를 들어 window=4, time_step=2, n=3이면 각 구간은 0~3, 2~5, 4~7이다.
    # np.arange(3, 9, 2)는 9를 제외하므로 ends는 [3, 5, 7]이 된다.
    ends = np.arange(window - 1, window - 1 + n * time_step, time_step, dtype=np.int64)
    # wins의 축은 0번이 window 개수(N), 1번이 window 안의 시간(T), 2번이 특성(F)이다.
    # PyTorch Conv1d는 (N, C, T) 형태로 입력을 받아 마지막 축을 따라 필터를 이동시킨다.
    # 각 특성을 하나의 채널(C)로 사용하므로 특성 축을 가운데에, 시간 축을 마지막에 둔다.
    # transpose(0, 2, 1)은 기존 축을 0번, 2번, 1번 순서로 배치한다.
    # 예를 들어 window가 3개이고 각 window가 4개 시점과 2개 특성으로 구성되면
    # shape는 (3, 4, 2)에서 (3, 2, 4)로 바뀐다. 첫 window의 첫 특성 값 4개는
    # wins[0, :, 0]에서 nct[0, 0, :]로 위치만 바뀌고 시간 순서는 유지된다.
    # astype(np.float32)는 모델 입력값을 32비트 실수형으로 맞춘다.
    nct = wins.transpose(0, 2, 1).astype(np.float32)
    return nct, ends
