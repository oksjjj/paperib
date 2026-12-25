"""자체 구현 AE 모델의 공통 설정 및 ClusterAE 전용 설정."""

from __future__ import annotations

from dataclasses import dataclass, fields
import argparse

from core.features import PAPER_PLMNS

# 기존 실험에서 사용하던 최소 학습 샘플 수와 clean TRAIN 유지 비율.
MIN_AE_TRAIN_POINTS = 20
MIN_CLEAN_TRAIN_FRACTION = 0.5
# Stage-1과 Final AE가 다른 seed로 초기화되도록 분리한다.
FINAL_AE_SEED_OFFSET = 1000
# score 표준화·분포 추정에서 표준편차가 0에 가까워지는 것을 방지한다.
MIN_SCORE_STD = 1e-12
# context 분할과 silhouette 계산에 필요한 최소 context 개수.
MIN_CONTEXT_COUNT = 2


# @dataclass: 필드를 선언하면 __init__/비교 등을 자동 생성해 주는 데코레이터.
#   예: AEConfig(timezone="UTC") 처럼 인자로 넘기며 설정 객체를 만들 수 있다.
@dataclass
class AEConfig:
    # UTC 시각을 로컬 시각으로 변환해 매일 반복되는 시간대(hour)를 식별한다.
    timezone: str = "Asia/Seoul"
    # 1차 AE의 TRAIN 복원오차 상위 5%를 잠재 이상치로 제외한다(동점에 따라 실제 비율은 달라질 수 있다).
    stage1_remove_pct: float = 5.0
    # 표준화된 복원오차 z의 운영 임계치. 기본 z>3은 해당 모델의 평균+3표준편차와 같다.
    threshold_sigma: float = 3.0
    # Point AE 차원: 입력 F → hidden_dim → latent_dim → hidden_dim → F.
    # LSTM Temporal AE에서는 hidden_dim이 LSTM hidden state 크기, latent_dim이 window 잠재 벡터 크기이다.
    hidden_dim: int = 32
    latent_dim: int = 8
    # Stage-1과 Final AE는 서로 독립적으로 초기화하여 각각 다음 epoch만큼 학습한다.
    stage1_epochs: int = 50
    final_epochs: int = 100
    # 한 번의 gradient 갱신에 사용하는 샘플 수(point 또는 window). 데이터가 적으면 실제 크기를 줄인다.
    batch_size: int = 128
    # Adam 학습률. 한 번 업데이트할 때 가중치를 얼마나 움직일지. threshold와는 별개이다.
    lr: float = 1e-3
    # L2 정규화 계수 λ. 학습률을 줄이는 값이 아니다.
    # 손실을 대략  MSE + λ Σ w²  로 보면, 가중치가 커질수록 벌점이 커진다.
    # pointae.py에서 Adam(..., weight_decay=cfg.weight_decay)로 넘어가
    #   gradient에 λ·w 가 더해지는 방식이다 (AdamW처럼 업데이트 후 따로 줄이지는 않음).
    # 기본값 1e-5는 재구성 MSE에 비해 아주 작은 힘이다.
    weight_decay: float = 1e-5
    # 재현성을 위한 난수 초기값.
    seed: int = 2


@dataclass
class ClusterAEConfig(AEConfig):
    # k=0이면 사용자가 context 개수를 지정하지 않은 것으로 보고,
    # k_min~k_max 후보 중 TRAIN silhouette score가 가장 높은 K를 선택한다.
    # k가 MIN_CONTEXT_COUNT 이상이면 사용자가 지정한 K개로 context 개수를 고정한다.
    # 어느 경우든 각 context의 경계는 Dynamic Programming으로 결정한다.
    k: int = 0
    # 자동 탐색할 K의 하한. 사용자가 더 큰 값으로 설정할 수 있다.
    k_min: int = MIN_CONTEXT_COUNT
    k_max: int = 24
    # 연속 context의 최소 길이: 3 slot이면 15분이다.
    min_segment_slots: int = 3
    # MAD(Median Absolute Deviation, 중앙값 절대편차)는 각 값과 중앙값의 차이의 절댓값을 구한 뒤
    # 그 중앙값을 계산한 것으로, 시간대별 데이터의 변동성을 나타낸다.
    # True이면 각 slot의 feature별 중앙값과 MAD를 모두 profile에 포함하고,
    # False이면 중앙값만 사용하여 context를 분할한다.
    profile_use_mad: bool = True


def add_ae_arguments(parser: argparse.ArgumentParser) -> None:
    """자체 AE 모델의 사업자 선택, 평가 범위 및 공통 학습 인자를 등록한다."""
    # add_mutually_exclusive_group(): 서로 동시에 쓸 수 없는 옵션 묶음을 만든다.
    #   --plmn P0110         → 한 사업자만 실행
    #   --all                → 논문 대상 10개 사업자 전부 실행
    #   --plmn P0110 --all   → argparse가 "not allowed with" 에러를 내고 종료
    # 둘 다 안 주면 논문 대상 목록의 첫 번째 사업자(P0480)를 실행한다.
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--plmn", default=PAPER_PLMNS[0], help="학습할 사업자 (기본값: %(default)s)")
    # action="store_true": 옵션을 지정하지 않으면 False, 지정하면 True가 된다.
    # 별도의 값을 입력하지 않는다. --all을 주면 args.all이 True가 된다.
    scope.add_argument("--all", action="store_true", help="논문 대상 사업자 전체를 학습한다")
    # --eval_test를 주지 않으면 args.eval_test는 False, 주면 True가 된다.
    parser.add_argument(
        "--eval_test",
        action="store_true",
        help="기본은 validation만 평가한다. 이 옵션을 주면 남겨 둔 test 구간까지 평가한다.",
    )

    # HourAE/ClusterAE/TimeAE/DualAE가 --timezone, --lr 같은 공통 옵션을
    # 각자 반복해 적지 않도록, AEConfig 필드를 CLI 인자로 자동 등록한다.
    # fields(AEConfig): dataclass 필드 목록 (timezone, stage1_remove_pct, ...).
    # getattr(defaults, name): 그 필드의 기본값.
    # 결과 예: parser.add_argument("--lr", type=float, default=1e-3)
    defaults = AEConfig()
    for field in fields(AEConfig):
        value = getattr(defaults, field.name)
        parser.add_argument("--" + field.name, type=type(value), default=value)


def ae_target_plmns(args: argparse.Namespace) -> tuple[str, ...]:
    """--all이면 논문 대상 전체, 아니면 선택한 한 사업자를 반환한다."""
    return PAPER_PLMNS if args.all else (args.plmn,)


def ae_config_values(config) -> dict:
    """Namespace 또는 config에서 AE 공통 필드만 추출한다."""
    return {field.name: getattr(config, field.name) for field in fields(AEConfig)}


def validate_ae_arguments(parser: argparse.ArgumentParser, config) -> None:
    """모든 자체 AE 모델에 동일한 공통 학습 설정 검증을 적용한다."""
    max_remove_pct = 100 * (1 - MIN_CLEAN_TRAIN_FRACTION)
    if not 0 < config.stage1_remove_pct < max_remove_pct:
        parser.error(f"--stage1_remove_pct는 (0, {max_remove_pct:g}) 사이여야 합니다")
    if config.threshold_sigma <= 0:
        parser.error("--threshold_sigma는 0보다 커야 합니다")
    if config.hidden_dim < 2:
        parser.error("--hidden_dim은 2 이상이어야 합니다")
    if config.latent_dim < 1 or config.latent_dim >= config.hidden_dim:
        parser.error("--latent_dim은 1 이상이고 hidden_dim보다 작아야 합니다")
    if config.stage1_epochs < 1 or config.final_epochs < 1:
        parser.error("epochs는 1 이상이어야 합니다")
    if config.batch_size < 1:
        parser.error("--batch_size는 1 이상이어야 합니다")
    if config.lr <= 0:
        parser.error("--lr는 0보다 커야 합니다")
