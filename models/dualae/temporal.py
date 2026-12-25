"""DualAE의 다변량 window를 복원하는 조건부 LSTM AutoEncoder."""

from __future__ import annotations

import torch
from torch import nn


class LSTMWindowAutoEncoder(nn.Module):
    """시간축을 유지한 입력 sequence를 latent vector로 압축하고 전체 window를 복원한다."""

    def __init__(
        self, n_features: int, hidden_dim: int, latent_dim: int,
        time_dim: int = 0, *, window: int,
    ):
        super().__init__()
        # 공통 trainer의 n_features는 복원할 전체 window 열 수(W*K)이다.
        # LSTM의 input_size는 한 시점의 feature 수 K와 조건 수 C의 합이다.
        if window <= 0:
            raise ValueError("window 길이는 양수여야 합니다.")
        if n_features <= 0:
            raise ValueError("복원 대상 feature 차원은 양수여야 합니다.")
        if n_features % window != 0:
            raise ValueError("복원 대상 feature 차원은 window 길이의 배수여야 합니다.")
        self.n_features = n_features
        self.window = window
        self.features_per_step = n_features // window

        # batch_first=True: 입력과 출력의 순서를 (batch, time, feature)로 지정한다.
        self.encoder = nn.LSTM(self.features_per_step + time_dim, hidden_dim, batch_first=True)
        self.to_latent = nn.Sequential(nn.Linear(hidden_dim, latent_dim), nn.ReLU())
        self.decoder = nn.LSTM(latent_dim + time_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, self.features_per_step)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 공통 scaler/trainer는 window를 2차원으로 저장한다.
        # LSTM에는 각 시점의 K개 feature가 묶인 3차원 배열 (B, W, K)을 전달한다.
        sequence = x[:, :self.n_features].reshape(x.shape[0], self.window, self.features_per_step)
        conditions = x[:, self.n_features:]

        # 기존 Temporal AE와 동일하게 window 끝 시점의 sin/cos만 조건으로 사용한다.
        # unsqueeze(1): (B,C) → (B,1,C), expand: 동일한 조건을 W개 시점에 제공한다.
        step_conditions = conditions.unsqueeze(1).expand(-1, self.window, -1)
        encoder_input = torch.cat((sequence, step_conditions), dim=-1)

        # LSTM 반환값: 전체 시점의 출력과 (마지막 hidden state, 마지막 cell state).
        # h_n의 shape은 (layer 수, B, hidden_dim). 마지막 layer의 state를 latent로 압축한다.
        _, (h_n, _) = self.encoder(encoder_input)
        z = self.to_latent(h_n[-1])

        # Decoder는 latent와 조건만 받는다. 원본 복원 대상은 직접 제공하지 않는다.
        # 같은 latent/조건을 W개 시점에 반복 입력하되 LSTM hidden state는 시간순으로 갱신된다.
        decoder_input = torch.cat((z, conditions), dim=1).unsqueeze(1)
        decoder_input = decoder_input.expand(-1, self.window, -1).contiguous()
        decoded, _ = self.decoder(decoder_input)
        recon = self.output(decoded)  # (B, W, K)

        # 공통 MSE 계산 형식 (B, W*K)으로 되돌린다. 시간 순서는 유지된다.
        return recon.reshape(x.shape[0], self.n_features)
