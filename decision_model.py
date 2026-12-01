"""
Lightweight Temporal-Transformer + Mode-Interaction Network for Bow Shot Decisions.

Inputs (from BowDecisionVecEnv / live engine + MTR outputs):
  - mode_feats:   [B, H, 6, 15] per-mode ray-projected predictions & uncertainties
  - step_ctx:     [B, H, 16]    per-snapshot context (dt_ago, behavior_probs, drift, spread)
  - hist_valid:   [B, H]        bool mask (True = valid snapshot)
  - global_state: [B, 14]       current (delta_t, ray_dir, arrow history, cooldown, miss_penalty)
  - action_mask:  [B, 7]        bool mask (True = allowed action; cooldown masks SHOOT actions)

Outputs:
  - action_logits:   [B, 7]  masked logits over {0=WAIT, 1..6=SHOOT Mode 0..5}
  - value:           [B]     state-value estimate V(s)
  - hit_prob_logits: [B, 6]  auxiliary supervised hit-probability logits P(hit | shoot mode k)
"""

from __future__ import annotations

import dataclasses
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical

from decision_env import (
    GLOBAL_STATE_DIM,
    HIST_LEN,
    MODE_FEAT_DIM,
    NUM_ACTIONS,
    NUM_MODES,
    STEP_CTX_DIM,
)


@dataclasses.dataclass
class DecisionConfig:
    hist_len: int = HIST_LEN
    num_modes: int = NUM_MODES
    step_ctx_dim: int = STEP_CTX_DIM
    mode_feat_dim: int = MODE_FEAT_DIM
    global_dim: int = GLOBAL_STATE_DIM
    d_mode: int = 64
    d_model: int = 128
    n_heads: int = 4
    temporal_layers: int = 2
    dropout: float = 0.05


class _ModeInteractionBlock(nn.Module):
    """Pre-LN Self-Attention + FFN across K=6 modes within each snapshot."""

    def __init__(self, d_mode: int, n_heads: int = 4, dropout: float = 0.05):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_mode)
        self.attn = nn.MultiheadAttention(d_mode, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_mode)
        self.ffn = nn.Sequential(
            nn.Linear(d_mode, d_mode * 2),
            nn.GELU(),
            nn.Linear(d_mode * 2, d_mode),
        )

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        h = self.ln1(m)
        a_out, _ = self.attn(h, h, h, need_weights=False)
        m = m + a_out
        m = m + self.ffn(self.ln2(m))
        return m


class BowDecisionNet(nn.Module):
    """~220k-param real-time Actor-Critic + Hit-Probability model for bow shot timing & aim mode."""

    def __init__(self, cfg: Optional[DecisionConfig] = None):
        super().__init__()
        self.cfg = cfg or DecisionConfig()
        dm = self.cfg.d_mode
        d = self.cfg.d_model

        # 1. Per-mode encoder + inter-mode attention
        self.mode_mlp = nn.Sequential(
            nn.Linear(self.cfg.mode_feat_dim, dm),
            nn.LayerNorm(dm),
            nn.GELU(),
            nn.Linear(dm, dm),
        )
        self.mode_id_embed = nn.Parameter(torch.randn(self.cfg.num_modes, dm) * 0.02)
        self.mode_block = _ModeInteractionBlock(dm, n_heads=4, dropout=self.cfg.dropout)

        # 2. Snapshot encoder (pooled modes + step context) -> temporal sequence [B, H, d]
        self.snap_proj = nn.Sequential(
            nn.Linear(2 * dm + self.cfg.step_ctx_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.hist_pos_embed = nn.Parameter(torch.randn(1, self.cfg.hist_len, d) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=self.cfg.n_heads,
            dim_feedforward=d * 2,
            dropout=self.cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(enc_layer, num_layers=self.cfg.temporal_layers)
        self.temporal_ln = nn.LayerNorm(d)

        # 3. Global context encoder + fused latent state z
        self.global_mlp = nn.Sequential(
            nn.Linear(self.cfg.global_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.fusion_mlp = nn.Sequential(
            nn.Linear(d + 64, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )

        # 4. Heads: Wait logit, Per-Mode Shoot logits, Per-Mode Aux Hit-Prob logits, Critic Value
        per_mode_in = d + 2 * dm  # z + m_t0 + temporal delta (m_t0 - m_prev)
        self.mode_head_trunk = nn.Sequential(
            nn.Linear(per_mode_in, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.shoot_head = nn.Linear(d, 1)
        self.hit_prob_head = nn.Sequential(
            nn.Linear(per_mode_in, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.wait_head = nn.Linear(d, 1)
        self.value_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.orthogonal_(mod.weight, gain=2.0 ** 0.5)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
        nn.init.orthogonal_(self.shoot_head.weight, gain=0.01)
        nn.init.orthogonal_(self.wait_head.weight, gain=0.01)
        nn.init.orthogonal_(self.value_head[-1].weight, gain=1.0)

    def forward(self, obs: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mode_feats = obs["mode_feats"]      # [B, H, K, 15]
        step_ctx = obs["step_ctx"]          # [B, H, 16]
        hist_valid = obs["hist_valid"]      # [B, H]
        global_state = obs["global_state"]  # [B, 14]

        B, H, K, _ = mode_feats.shape
        m = self.mode_mlp(mode_feats) + self.mode_id_embed.view(1, 1, K, -1)  # [B, H, K, dm]
        m = self.mode_block(m.reshape(B * H, K, -1)).reshape(B, H, K, -1)

        m_mean = m.mean(dim=2)
        m_max = m.max(dim=2).values
        snap_in = torch.cat([m_mean, m_max, step_ctx], dim=-1)                # [B, H, 2*dm+16]
        seq = self.snap_proj(snap_in) + self.hist_pos_embed[:, -H:, :]

        # Key padding mask: True = ignored
        pad_mask = ~hist_valid
        pad_mask = pad_mask.clone()
        pad_mask[:, -1] = False
        h_seq = self.temporal_ln(self.temporal_encoder(seq, src_key_padding_mask=pad_mask))
        h_t0 = h_seq[:, -1, :]                                                # [B, d]

        # Extract latest mode representation + temporal delta vs previous valid snapshot (if available)
        m_t0 = m[:, -1, :, :]                                                 # [B, K, dm]
        if H >= 2:
            prev_valid = hist_valid[:, -2].view(B, 1, 1).to(m.dtype)
            m_delta = (m_t0 - m[:, -2, :, :]) * prev_valid
        else:
            m_delta = torch.zeros_like(m_t0)

        g_emb = self.global_mlp(global_state)                                 # [B, 64]
        z = self.fusion_mlp(torch.cat([h_t0, g_emb], dim=-1))                 # [B, d]

        z_exp = z.unsqueeze(1).expand(-1, K, -1)
        per_mode_feat = torch.cat([z_exp, m_t0, m_delta], dim=-1)             # [B, K, d+2*dm]
        shoot_logits = self.shoot_head(self.mode_head_trunk(per_mode_feat)).squeeze(-1)  # [B, K]
        hit_prob_logits = self.hit_prob_head(per_mode_feat).squeeze(-1)       # [B, K]
        wait_logit = self.wait_head(z)                                        # [B, 1]

        action_logits = torch.cat([wait_logit, shoot_logits], dim=-1)         # [B, 7]
        value = self.value_head(z).squeeze(-1)                                # [B]
        return action_logits, value, hit_prob_logits

    def get_action_and_value(
        self,
        obs: Dict[str, torch.Tensor],
        action: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value, hit_prob_logits = self.forward(obs)
        action_mask = obs["action_mask"]  # [B, 7] bool, True=allowed
        masked_logits = logits.masked_fill(~action_mask, -1e9)
        dist = Categorical(logits=masked_logits)

        if action is None:
            if deterministic:
                action = masked_logits.argmax(dim=-1)
            else:
                action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value, hit_prob_logits, masked_logits
