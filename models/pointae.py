"""자체 AE 모델이 공유하는 PointAutoEncoder 및 학습·추론 유틸리티."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
from sklearn.preprocessing import RobustScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from core.features import fit_robust_scaler
from models.config import MIN_AE_TRAIN_POINTS, MIN_CLEAN_TRAIN_FRACTION, FINAL_AE_SEED_OFFSET, MIN_SCORE_STD


class PointAutoEncoder(nn.Module):
    """한 시점의 F개 feature를 잠재공간으로 압축했다가 다시 복원하는 공통 AE."""

    def __init__(self, n_features: int, hidden_dim: int, latent_dim: int, time_dim: int = 0):
        super().__init__()
        # 시간 feature는 조건으로만 사용하고 복원 대상에는 포함하지 않는다.
        self.n_features = n_features
        self.time_dim = time_dim
        self.encoder = nn.Sequential(
            nn.Linear(n_features + time_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + time_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 입력 x는 기존 counter feature 뒤에 시간 feature(sin, cos)를 붙인 형태다.
        z = self.encoder(x)
        if self.time_dim:
            # x[:, self.n_features:]로 기존 feature 뒤의 시간 정보만 추출한다.
            # latent vector z의 마지막 열 뒤에 시간 정보를 붙여 Decoder에 전달한다(dim=1: 열 방향 결합).
            z = torch.cat((z, x[:, self.n_features:]), dim=1)
        return self.decoder(z)


def set_seed(seed: int) -> None:
    """Python/NumPy/PyTorch 난수원을 같은 seed로 맞춘다."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_for_run() -> torch.device:
    """Apple Silicon MPS → CUDA → CPU 순서로 사용할 장치를 선택한다."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_autoencoder(
    x_scaled: np.ndarray,
    *,
    n_features: int,
    cfg: Any,
    epochs: int,
    device: torch.device,
    seed: int,
    model_factory: Callable[..., nn.Module] = PointAutoEncoder,
) -> tuple[nn.Module, list[float]]:
    """정규화된 복원 대상과 조건 배열로 지정된 AE를 학습한다."""
    set_seed(seed)
    # 기본값은 PointAutoEncoder이며, DualAE Temporal은 LSTM 생성 함수를 전달한다.
    # 입력·출력의 공통 형식은 유지하여 optimizer, loss 및 학습 루프를 공유한다.
    model = model_factory(
        n_features=n_features,
        hidden_dim=int(cfg.hidden_dim),
        latent_dim=int(cfg.latent_dim),
        time_dim=x_scaled.shape[1] - n_features,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg.lr),
        weight_decay=float(cfg.weight_decay),
    )
    criterion = nn.MSELoss(reduction="mean")

    tensor = torch.from_numpy(np.asarray(x_scaled, dtype=np.float32))
    if len(tensor) == 0:
        raise ValueError("AutoEncoder 학습 데이터가 비어 있습니다.")
    loader = DataLoader(
        TensorDataset(tensor),
        batch_size=min(int(cfg.batch_size), len(tensor)),
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )

    history: list[float] = []
    for _epoch in range(int(epochs)):
        model.train()
        batch_losses: list[float] = []
        for (xb,) in loader:
            xb = xb.to(device)
            optimizer.zero_grad()
            recon = model(xb)
            loss = criterion(recon, xb[:, :n_features])
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu()))
        history.append(float(np.mean(batch_losses)))

    return model, history


@torch.no_grad()
def reconstruction_mse(
    model: nn.Module,
    x_scaled: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """입력 순서를 유지하며 각 샘플의 전체 복원 대상에 대한 평균 MSE를 계산한다."""
    x = torch.from_numpy(np.asarray(x_scaled, dtype=np.float32))
    # x_scaled가 시간순으로 정렬되어 있다면 배치 내부와 배치 사이에도 시간 순서가 유지된다.
    # shuffle=False: 입력 순서대로 샘플을 배치에 넣는다.
    # drop_last=False: batch_size보다 작은 마지막 배치도 빠짐없이 처리한다.
    # 예: 10개 샘플, batch_size=4 → [0,1,2,3], [4,5,6,7], [8,9].
    # HourAE/ClusterAE의 경우 같은 그룹의 시점만 모으므로 시간순이지만 연속된 시점은 아닐 수 있다.
    # DualAE Temporal의 경우 샘플 하나가 window 하나이며, window 사이에 LSTM 상태를 전달하지 않는다.
    loader = DataLoader(
        TensorDataset(x),
        batch_size=min(int(batch_size), max(len(x), 1)),
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    model.eval()
    out: list[np.ndarray] = []
    for (xb,) in loader:
        xb = xb.to(device)
        recon = model(xb)
        # dim=1: 복원 대상 feature 방향으로 평균하여 샘플마다 MSE 하나를 계산한다.
        # batch가 (B,F)라면 MSE의 shape은 (B,)이다. 배치 전체를 평균내는 것이 아니다.
        mse = torch.mean((recon - xb[:, :recon.shape[1]]) ** 2, dim=1)
        out.append(mse.detach().cpu().numpy().astype(np.float64))
    # 배치별 MSE를 처리한 순서대로 연결하므로 최종 score 배열도 원래 입력 순서와 일치한다.
    return np.concatenate(out) if out else np.empty(0, dtype=np.float64)


def cpu_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """모델 state_dict를 장치와 분리된 CPU 복사본으로 반환한다."""
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def quantile_for_contamination(
    scores: np.ndarray,
    contamination_pct: float,
) -> float:
    """상위 contamination_pct%를 자르는 empirical quantile 경계를 반환한다."""
    q = 1.0 - float(contamination_pct) / 100.0
    # np.clip(q, 0.0, 1.0): q를 [0, 1] 안으로 자른다.
    #   0.0 = 하한(분위수 최소), 1.0 = 상한(분위수 최대).
    #   contamination_pct가 0 미만/100 초과여도 quantile 인자가 범위를 벗어나지 않게 한다.
    q = float(np.clip(q, 0.0, 1.0))
    # np.quantile(scores, q): scores를 작은→큰 순으로 볼 때 하위 q*100% 지점의 값.
    #   예: contamination_pct=5 → q=0.95 → 상위 5%가 시작되는 점수(=경계 임계값).
    #   이 값보다 큰 score를 "제거할 후보"로 본다.
    return float(np.quantile(scores, q))


@dataclass
class DecontaminatedAEArtifacts:
    """한 시간 그룹/context의 2단계 AE 학습 산출물."""

    stage1_scaler: RobustScaler
    final_scaler: RobustScaler
    stage1_state: dict[str, torch.Tensor]
    final_state: dict[str, torch.Tensor]
    stage1_threshold_mse: float
    final_score_mean: float
    final_score_std: float
    n_train: int
    n_removed: int
    stage1_final_loss: float
    final_final_loss: float
    final_clean_scores: np.ndarray | None = None

    def training_summary(self, threshold_sigma: float) -> dict:
        """시간 그룹의 학습 및 threshold 진단 통계."""
        return {
            "n_train": self.n_train,
            "n_removed_stage1": self.n_removed,
            "removed_fraction": self.n_removed / self.n_train,
            "n_final_train": self.n_train - self.n_removed,
            "stage1_threshold_mse": self.stage1_threshold_mse,
            "final_train_mse_mean": self.final_score_mean,
            "final_train_mse_std": self.final_score_std,
            "decision_threshold_sigma": threshold_sigma,
            "decision_threshold_mse": self.final_score_mean + threshold_sigma * self.final_score_std,
            "stage1_final_train_loss": self.stage1_final_loss,
            "final_final_train_loss": self.final_final_loss,
        }

    def checkpoint_payload(self, *, include_losses: bool = False) -> dict:
        """한 그룹의 2단계 AE 학습 결과를, 체크포인트에 넣는 dict로 만든다.

        여기서 말하는 AE는 이 저장소에서 직접 구현한 PointAutoEncoder 또는 LSTM AE이다.
        HourAE, ClusterAE, TimeAE, DualAE가 이 함수를 같이 쓴다.
        (RoCA처럼 외부에서 가져온 모델은 별도 저장 경로를 쓴다.)

        반환하는 payload는 AE 하나의 학습 결과를 담은 딕셔너리이다.
        모델마다 payload의 기본 키는 같지만 가중치와 학습 통계는 각각 다르다.
        아래 예시의 각 *_payload는 해당 AE의 checkpoint_payload() 반환값이다.

        HourAE: 시간대별 payload를 hours에 저장하고 시간 번호를 키로 사용한다.
          {"hours": {"3": hour3_payload, "4": hour4_payload}}

        ClusterAE: context별 payload를 contexts에 저장하고 context 번호를 키로 사용한다.
        각 context에는 clean TRAIN의 복원오차 배열(final_clean_scores)도 추가한다.
          {"contexts": {"1": {**context1_payload, "final_clean_scores": context1_scores}}}

        TimeAE: AE가 하나이므로 artifacts에 해당 payload를 저장한다.
          {"artifacts": time_ae_payload}

        DualAE: Temporal AE와 Point AE의 payload를 각각 별도 키에 저장한다.
          {"temporal_artifacts": temporal_payload, "point_artifacts": point_payload}
        """
        payload = {
            # Stage-1 / Final AE 가중치. 추론은 주로 final_state를 복원한다.
            "final_state": self.final_state,
            "stage1_state": self.stage1_state,
            # 각 단계 학습 때 fit한 RobustScaler. 추론 때 같은 스케일로 변환한다.
            "stage1_scaler": self.stage1_scaler,
            "final_scaler": self.final_scaler,
            # Stage-1 TRAIN MSE에서 상위 stage1_remove_pct%를 자를 때 쓴 경계.
            "stage1_threshold_mse": self.stage1_threshold_mse,
            # Final AE의 clean TRAIN MSE 평균·표준편차. 이상 점수를 z로 바꿀 때 쓴다.
            "final_score_mean": self.final_score_mean,
            "final_score_std": self.final_score_std,
            # n_train = 이 그룹의 원래 TRAIN 행 수
            # n_removed = Stage-1에서 잠재 이상치로 뺀 행 수
            "n_train": self.n_train,
            "n_removed": self.n_removed,
        }
        # include_losses=True이면 마지막 epoch의 학습 loss도 함께 넣는다.
        # TimeAE/DualAE는 True, HourAE/ClusterAE는 기본 False.
        if include_losses:
            payload.update(stage1_final_loss=self.stage1_final_loss,
                           final_final_loss=self.final_final_loss)
        return payload


def fit_decontaminated_group(
    x_raw: np.ndarray,
    *,
    cfg: Any,
    device: torch.device,
    group_seed: int,
    group_name: str,
    min_train_points: int = MIN_AE_TRAIN_POINTS,
    time_features: np.ndarray | None = None,
    model_factory: Callable[..., nn.Module] = PointAutoEncoder,
) -> DecontaminatedAEArtifacts:
    """한 그룹의 contaminated TRAIN으로 Stage-1 제거 후 fresh Final AE를 학습한다."""
    n = len(x_raw)
    if n < min_train_points:
        raise RuntimeError(f"{group_name}: 학습 포인트가 너무 적습니다 ({n})")

    stage1_scaler = fit_robust_scaler(x_raw)
    x1 = stage1_scaler.transform(x_raw).astype(np.float32)
    # 정규화된 기존 counter feature 뒤에 시간 feature(sin, cos) 2개를 열 방향으로 붙인다.
    # TimeAE에서는 11개 counter + 2개 시간 feature = 총 13개 열이며, sin/cos에는 scaler를 적용하지 않는다.
    if time_features is not None:
        x1 = np.column_stack((x1, time_features)).astype(np.float32)
    # Stage-1은 그룹마다 서로 다른 난수 초기화를 사용한다.
    # cfg.seed는 전체 실험의 기준 seed이고, group_seed는 HourAE에서는 hour,
    # ClusterAE에서는 context_id이다. 따라서 서로 다른 그룹의 AE가 우연히
    # 완전히 같은 초기 weight와 DataLoader shuffle 순서에서 시작하지 않도록 한다.
    # 예: cfg.seed=2, hour=5이면 Stage-1 seed는 7이다.
    stage1_seed = int(cfg.seed) + int(group_seed)
    stage1_model, stage1_hist = train_autoencoder(
        x1,
        n_features=x_raw.shape[1],
        cfg=cfg,
        epochs=int(cfg.stage1_epochs),
        device=device,
        seed=stage1_seed,
        model_factory=model_factory,
    )
    stage1_scores = reconstruction_mse(
        stage1_model,
        x1,
        batch_size=int(cfg.batch_size),
        device=device,
    )
    stage1_cut = quantile_for_contamination(
        stage1_scores,
        float(cfg.stage1_remove_pct),
    )
    clean_mask = stage1_scores <= stage1_cut

    if int(clean_mask.sum()) < max(min_train_points, int(MIN_CLEAN_TRAIN_FRACTION * n)):
        raise RuntimeError(
            f"{group_name}: stage1 이후 남은 포인트가 너무 적습니다 "
            f"({int(clean_mask.sum())}/{n})"
        )

    clean_raw = x_raw[clean_mask]
    final_scaler = fit_robust_scaler(clean_raw)
    x2 = final_scaler.transform(clean_raw).astype(np.float32)
    # Stage-1에서 제거된 counter 행과 동일한 시간 feature 행을 제외한 뒤 기존 feature 뒤에 붙인다.
    if time_features is not None:
        x2 = np.column_stack((x2, time_features[clean_mask])).astype(np.float32)
    # Final AE는 Stage-1 가중치를 이어서 학습하는 모델이 아니라,
    # Stage-1이 골라낸 clean candidate TRAIN으로 처음부터 다시 만드는 fresh model이다.
    # 그래서 Final 단계에서도 동일한 구조의 새 AE를 생성하며, seed까지 Stage-1과
    # 다르게 해 초기 weight와 shuffle 순서를 독립적으로 만든다.
    #
    # +1000은 통계적/이론적 의미가 있는 값이 아니다.
    # Stage-1 seed 영역과 Final seed 영역이 겹치지 않도록 분리하기 위한 단순 offset이다.
    # 같은 seed를 다시 써도 새 모델 객체이므로 'fresh model'이긴 하지만,
    # 그 경우 초기 weight가 Stage-1과 동일하게 재현될 수 있다.
    # 현재 구현은 완전히 독립적인 재초기화를 명확히 하기 위해 다른 seed를 사용한다.
    # 예: cfg.seed=2, hour/context=5이면 Final seed는 1007이다.
    final_seed = int(cfg.seed) + FINAL_AE_SEED_OFFSET + int(group_seed)
    final_model, final_hist = train_autoencoder(
        x2,
        n_features=x_raw.shape[1],
        cfg=cfg,
        epochs=int(cfg.final_epochs),
        device=device,
        seed=final_seed,
        model_factory=model_factory,
    )
    final_clean_scores = reconstruction_mse(
        final_model,
        x2,
        batch_size=int(cfg.batch_size),
        device=device,
    )

    score_mean = float(np.mean(final_clean_scores))
    # ddof=0: n으로 나누는 편향 표준편차 (√(Σ(x-mean)²/n)). z-score 분모로 쓴다.
    #   참고: ddof=1이면 n-1로 나누는 불편향(표본) 표준편차.
    score_std = float(np.std(final_clean_scores, ddof=0))
    # std가 0·NaN·inf이면 이후 (score-mean)/std 나눗셈이 깨지므로
    # 아주 작은 양수(1e-12)로 바닥을 깐다.
    if not np.isfinite(score_std) or score_std < MIN_SCORE_STD:
        score_std = MIN_SCORE_STD

    return DecontaminatedAEArtifacts(
        stage1_scaler=stage1_scaler,
        final_scaler=final_scaler,
        stage1_state=cpu_state_dict(stage1_model),
        final_state=cpu_state_dict(final_model),
        stage1_threshold_mse=float(stage1_cut),
        final_score_mean=score_mean,
        final_score_std=score_std,
        n_train=n,
        n_removed=int((~clean_mask).sum()),
        stage1_final_loss=float(stage1_hist[-1]),
        final_final_loss=float(final_hist[-1]),
        final_clean_scores=final_clean_scores,
    )


def score_grouped_models(
    values_raw: np.ndarray,
    group_ids: np.ndarray,
    artifacts: dict[int, DecontaminatedAEArtifacts],
    *,
    n_features: int,
    cfg: Any,
    device: torch.device,
    time_features: np.ndarray | None = None,
    model_cache: dict[int, nn.Module] | None = None,
    model_factory: Callable[..., nn.Module] = PointAutoEncoder,
) -> tuple[np.ndarray, np.ndarray]:
    """각 시점을 자신의 group 모델로 추론해 z-score와 raw MSE를 원래 순서로 반환한다."""
    # 동일한 학습 실행 내 split 간 최종 모델 복원을 재사용한다.
    models = {} if model_cache is None else model_cache
    raw_mse = np.full(len(values_raw), np.nan, dtype=np.float64)
    z_scores = np.full(len(values_raw), np.nan, dtype=np.float64)

    for group_id, art in artifacts.items():
        # flatnonzero: True인 위치의 인덱스를 1차원 배열로 반환.
        #   예: group_ids=[0,2,0,1], group_id=0 → [True,False,True,False] → idx=[0, 2]
        #   즉 "이 그룹에 속하는 시점들의 행 번호"를 모은다.
        idx = np.flatnonzero(group_ids == group_id)
        if idx.size == 0:
            continue

        if group_id not in models:
            models[group_id] = build_autoencoder_from_state(
                art.final_state,
                n_features=n_features,
                hidden_dim=int(cfg.hidden_dim),
                latent_dim=int(cfg.latent_dim),
                device=device,
                time_dim=0 if time_features is None else time_features.shape[1],
                model_factory=model_factory,
            )
        model = models[group_id]
        x = art.final_scaler.transform(values_raw[idx]).astype(np.float32)
        # 추론 시에도 학습과 동일하게 기존 counter feature 뒤에 시간 feature를 붙인다.
        if time_features is not None:
            x = np.column_stack((x, time_features[idx])).astype(np.float32)
        mse = reconstruction_mse(
            model,
            x,
            batch_size=int(cfg.batch_size),
            device=device,
        )
        # idx와 mse는 같은 길이·같은 순서 → 각 idx[i] 자리에 mse[i]를 넣는다.
        #   예: idx=[0,2], mse=[0.1,0.4] → raw_mse[0]=0.1, raw_mse[2]=0.4
        # z_scores도 동일하게, 해당 시점 위치에만 기록해 원래 시계열 순서를 유지한다.
        raw_mse[idx] = mse
        z_scores[idx] = (
            (mse - art.final_score_mean)
            / max(art.final_score_std, MIN_SCORE_STD)
        )

    return z_scores, raw_mse


def build_autoencoder_from_state(
    state: dict[str, torch.Tensor],
    *,
    n_features: int,
    hidden_dim: int,
    latent_dim: int,
    device: torch.device,
    time_dim: int = 0,
    model_factory: Callable[..., nn.Module] = PointAutoEncoder,
) -> nn.Module:
    """학습과 동일한 모델 구조에 state_dict를 복원해 eval 모드로 반환한다."""
    model = model_factory(
        n_features=n_features,
        hidden_dim=hidden_dim,
        latent_dim=latent_dim,
        time_dim=time_dim,
    )
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model
