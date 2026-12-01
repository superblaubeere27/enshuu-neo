"""
MTR — Motion Transformer for Minecraft PvP Multi-Modal Trajectory & Behavior Prediction

Architecture (per new_spec.md, adapted for current 20 Hz Parquet collector data
with optional 3D-Voxel branch ready for future collector upgrades):
  - Shared 3D Positional Encoding MLP(x_rel, y_rel, z_rel) + learned Modality Embeddings
  - Target History Encoder (66 multi-scale tokens with continuous time encoding)
  - Entity Encoder (up to 16 neighbor players / projectiles with 5-step temporal 1D-CNN)
  - 2.5D-BEV Residual CNN (15x15 current or 41x41 future -> dense bev_feat for grid_sample + 25 tokens)
  - Optional 3D-Voxel Residual CNN (13x9x13 -> dense voxel_feat for 3D grid_sample + 18 tokens)
  - Global Scene Transformer Encoder (Pre-LN, full attention over 107 or 125 tokens)
  - 3-Layer MTR Iterative Refinement Decoder (K=6 modes, fixed k-Means anchors,
    dynamic query PE, differentiable F.grid_sample map lookup, Q/K-only anchor attention)
  - Multi-Label PvP Behavior Head (optional)
  - Deep Supervision + Soft-to-Hard WTA Trajectory Loss + Mode CE + Focal Behavior Loss
"""

from __future__ import annotations

import dataclasses
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# Configuration
# ============================================================================

@dataclasses.dataclass
class MTRConfig:
    # Core dimensions
    d_model: int = 128
    n_heads: int = 8
    encoder_layers: int = 5
    decoder_layers: int = 3
    ffn_dim: int = 512
    dropout: float = 0.1

    # Temporal / Multimodal specs
    num_history_tokens: int = 66
    num_future_waypoints: int = 22
    num_modes: int = 6

    # Target features
    target_cont_dim: int = 18
    time_embed_dim: int = 16
    item_num_classes: int = 16
    item_embed_dim: int = 8
    gamemode_num_classes: int = 8
    gamemode_embed_dim: int = 8
    gamemode_dropout: float = 0.3  # drops gamemode embedding per sample during training

    # Entity features
    max_entities: int = 16
    entity_steps: int = 5
    entity_feat_dim: int = 11
    entity_num_types: int = 4   # 0=pad, 1=player, 2=projectile, 3=other
    entity_type_embed_dim: int = 8
    use_entity_item_embed: bool = False
    entity_input_norm: bool = False

    # 2.5D BEV map (15x15 for current collector, 41x41 for future spec)
    bev_size: int = 15
    bev_radius: float = 7.5     # half-width in blocks (15/2 = 7.5; 41/2 = 20.5)
    poi_num_classes: int = 20
    poi_embed_dim: int = 8
    bev_feat_dim: int = 64
    bev_pool_grid: int = 5      # 5x5 = 25 tokens

    # Optional 3D Voxel grid (future collector spec: 13x9x13)
    use_voxel: bool = False
    voxel_dims: Tuple[int, int, int] = (13, 9, 13)  # (X, Y, Z)
    voxel_radii: Tuple[float, float, float] = (6.5, 4.5, 6.5)
    voxel_num_classes: int = 24
    voxel_embed_dim: int = 8
    voxel_feat_dim: int = 32
    voxel_pool_dims: Tuple[int, int, int] = (3, 2, 3)  # 3*2*3 = 18 tokens

    # MTR Decoder map sampling & uncertainty bounds
    sample_in_layer0: bool = False
    detach_grid_sample: bool = True
    min_sigma: float = 0.05
    max_sigma: float = 20.0

    # Behavior auxiliary head
    use_behavior_head: bool = True
    num_behaviors: int = 5


def get_mtr_config(preset: str = "base", **overrides) -> MTRConfig:
    presets = {
        "base": dict(d_model=128, n_heads=8, encoder_layers=5, decoder_layers=3, ffn_dim=512),
        "medium": dict(d_model=192, n_heads=8, encoder_layers=5, decoder_layers=3, ffn_dim=768),
        "large": dict(d_model=256, n_heads=8, encoder_layers=6, decoder_layers=3, ffn_dim=1024),
    }
    if preset not in presets:
        raise ValueError(f"Unknown preset {preset!r}. Choose from {list(presets)}")
    kwargs = {**presets[preset], **overrides}
    return MTRConfig(**kwargs)


# ============================================================================
# Shared Building Blocks
# ============================================================================

class ContinuousTimeEncoding(nn.Module):
    """Encodes continuous delta-t in [-15.0, 0.0] s via linear + sinusoidal basis."""

    def __init__(self, out_dim: int = 16):
        super().__init__()
        self.out_dim = out_dim
        n_freqs = max(1, (out_dim - 2) // 2)
        freqs = torch.exp(torch.linspace(0.0, math.log(20.0), n_freqs))
        self.register_buffer("freqs", freqs)
        raw_dim = 2 + 2 * n_freqs
        self.proj = nn.Linear(raw_dim, out_dim)

    def forward(self, dt_sec: torch.Tensor) -> torch.Tensor:
        """dt_sec: [..., T] -> [..., T, out_dim]"""
        t_norm = dt_sec / 15.0
        t_log = torch.sign(dt_sec) * torch.log1p(dt_sec.abs())
        angles = dt_sec.unsqueeze(-1) * self.freqs * math.pi  # [..., T, n_freqs]
        feats = torch.cat(
            [t_norm.unsqueeze(-1), t_log.unsqueeze(-1), torch.sin(angles), torch.cos(angles)],
            dim=-1,
        )
        return self.proj(feats)


class ResBlock2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.gelu(h + self.skip(x))


class ResBlock3d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.skip = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.gelu(h + self.skip(x))


# ============================================================================
# Modality Encoders
# ============================================================================

class TargetHistoryEncoder(nn.Module):
    def __init__(self, cfg: MTRConfig):
        super().__init__()
        self.gamemode_dropout = cfg.gamemode_dropout
        self.time_enc = ContinuousTimeEncoding(cfg.time_embed_dim)
        self.item_embed = nn.Embedding(cfg.item_num_classes, cfg.item_embed_dim)
        self.gamemode_embed = nn.Embedding(cfg.gamemode_num_classes, cfg.gamemode_embed_dim)

        in_dim = (
            cfg.target_cont_dim
            + cfg.time_embed_dim
            + 2 * cfg.item_embed_dim
            + cfg.gamemode_embed_dim
        )
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )

    def forward(
        self,
        target_cont: torch.Tensor,       # [B, 66, 18]
        target_main_hand: torch.Tensor,  # [B, 66] long
        target_off_hand: torch.Tensor,   # [B, 66] long
        history_dt_sec: torch.Tensor,    # [B, 66] or [66]
        gamemode: torch.Tensor,          # [B] long
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = target_cont.shape
        if history_dt_sec.ndim == 1:
            dt = history_dt_sec.unsqueeze(0).expand(B, -1)
        else:
            dt = history_dt_sec
        t_feat = self.time_enc(dt)
        main_e = self.item_embed(target_main_hand)
        off_e = self.item_embed(target_off_hand)
        gm_vec = self.gamemode_embed(gamemode)  # [B, E]
        if self.training and self.gamemode_dropout > 0.0:
            keep = (torch.rand(B, 1, device=gm_vec.device) >= self.gamemode_dropout).to(gm_vec.dtype)
            gm_vec = gm_vec * keep
        gm_e = gm_vec.unsqueeze(1).expand(-1, T, -1)

        x = torch.cat([target_cont, t_feat, main_e, off_e, gm_e], dim=-1)
        tokens = self.mlp(x)
        pos_3d = target_cont[..., :3]  # [B, 66, 3] (rel_x, rel_y, rel_z)
        return tokens, pos_3d


class EntityEncoder(nn.Module):
    """Compresses each entity's 5-step history into 1 token via 1D-CNN + MLP."""

    def __init__(self, cfg: MTRConfig):
        super().__init__()
        self.type_embed = nn.Embedding(cfg.entity_num_types, cfg.entity_type_embed_dim)
        self.item_embed = (
            nn.Embedding(cfg.item_num_classes, cfg.item_embed_dim)
            if cfg.use_entity_item_embed
            else None
        )
        conv_in_dim = cfg.entity_feat_dim + (cfg.item_embed_dim if cfg.use_entity_item_embed else 0)
        self.in_norm = nn.LayerNorm(conv_in_dim) if cfg.entity_input_norm else None
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(conv_in_dim, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(64 + cfg.entity_type_embed_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )

    def forward(
        self,
        entity_feats: torch.Tensor,  # [B, N, S, F]
        entity_types: torch.Tensor,  # [B, N] long
        entity_pos_t0: torch.Tensor, # [B, N, 3]
        entity_main_hand: Optional[torch.Tensor] = None,  # [B, N, S] long
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, S, _ = entity_feats.shape
        if self.in_norm is not None:
            x_feat = entity_feats.clone()
            x_feat[..., 0:3] = torch.sign(x_feat[..., 0:3]) * torch.log1p(x_feat[..., 0:3].abs()) / 2.5
            x_feat[..., 3:6] = x_feat[..., 3:6].clamp(-60.0, 60.0) / 10.0
        else:
            x_feat = entity_feats

        if self.item_embed is not None:
            mh = (
                entity_main_hand
                if entity_main_hand is not None
                else torch.zeros(B, N, S, dtype=torch.long, device=entity_feats.device)
            )
            x_feat = torch.cat([x_feat, self.item_embed(mh)], dim=-1)

        if self.in_norm is not None:
            x_feat = self.in_norm(x_feat)

        x = x_feat.reshape(B * N, S, -1).transpose(1, 2)  # [B*N, C_in, S]
        h = self.temporal_conv(x)  # [B*N, 64, S]
        # Combine last step (t_0) and mean over valid temporal window
        h_pool = 0.5 * (h[:, :, -1] + h.mean(dim=-1))  # [B*N, 64]
        h_pool = h_pool.reshape(B, N, 64)
        t_emb = self.type_embed(entity_types)  # [B, N, E]
        tokens = self.proj(torch.cat([h_pool, t_emb], dim=-1))
        return tokens, entity_pos_t0


class BEVEncoder2D(nn.Module):
    """
    2.5D BEV Residual CNN.
    Produces:
      - bev_feat: [B, C_b, H, W] for differentiable F.grid_sample in the MTR decoder
      - bev_tokens: [B, pool*pool, d_model] + bev_pos_3d [B, pool*pool, 3] for the Scene Encoder
    """

    def __init__(self, cfg: MTRConfig):
        super().__init__()
        self.cfg = cfg
        self.poi_embed = nn.Embedding(cfg.poi_num_classes, cfg.poi_embed_dim)
        # floor_norm, ceil_norm, hazard_drop, hazard_water, hazard_lava, blocked_eye + poi_emb
        in_ch = 6 + cfg.poi_embed_dim
        mid_ch = max(32, cfg.bev_feat_dim // 2)
        self.stem = ResBlock2d(in_ch, mid_ch)
        self.block2 = ResBlock2d(mid_ch, cfg.bev_feat_dim)
        self.block3 = ResBlock2d(cfg.bev_feat_dim, cfg.bev_feat_dim)

        self.pool = nn.AdaptiveAvgPool2d((cfg.bev_pool_grid, cfg.bev_pool_grid))
        self.token_proj = nn.Sequential(
            nn.Linear(cfg.bev_feat_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
        )

        # Precompute normalized cell centers in block coordinates for the pooled 5x5 grid
        # Note: BEV layout is [B, C, Z, X] where Z is axis -2 and X is axis -1
        g = cfg.bev_pool_grid
        coords = torch.linspace(
            -cfg.bev_radius * (1.0 - 1.0 / g),
            cfg.bev_radius * (1.0 - 1.0 / g),
            g,
        )
        zz, xx = torch.meshgrid(coords, coords, indexing="ij")  # [g, g]
        self.register_buffer("grid_x", xx.reshape(-1))  # [25]
        self.register_buffer("grid_z", zz.reshape(-1))  # [25]

    def forward(
        self,
        floor_map: torch.Tensor,              # [B, H, W]
        ceil_map: torch.Tensor,               # [B, H, W]
        poi_map: torch.Tensor,                # [B, H, W] long
        bev_flags: Optional[torch.Tensor] = None,  # [B, H, W] uint8/long bitmask (0:water,1:lava,2:eye_blocked)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = floor_map.size(0)
        floor_clamped = floor_map.clamp(-10.0, 14.0)
        ceil_clamped = ceil_map.clamp(0.0, 4.0)

        floor_norm = floor_clamped / 10.0
        ceil_norm = ceil_clamped / 4.0
        hazard_drop = (floor_clamped <= -4.0).float()
        if bev_flags is not None:
            bf = bev_flags.long()
            hazard_water = ((bf & 1) > 0).float()
            hazard_lava = ((bf & 2) > 0).float()
            blocked_eye = (((bf & 4) > 0) | (floor_clamped > 1.5) | (ceil_clamped < 0.2)).float()
        else:
            hazard_water = (poi_map == 11).float()
            hazard_lava = (poi_map == 14).float()
            blocked_eye = ((floor_clamped > 1.5) | (ceil_clamped < 0.2)).float()

        poi_emb = self.poi_embed(poi_map).permute(0, 3, 1, 2)  # [B, E, H, W]
        x = torch.cat(
            [
                floor_norm.unsqueeze(1),
                ceil_norm.unsqueeze(1),
                hazard_drop.unsqueeze(1),
                hazard_water.unsqueeze(1),
                hazard_lava.unsqueeze(1),
                blocked_eye.unsqueeze(1),
                poi_emb,
            ],
            dim=1,
        )

        h = self.stem(x)
        h = self.block2(h)
        bev_feat = self.block3(h)  # [B, C_b, H, W]

        pooled = self.pool(bev_feat)  # [B, C_b, 5, 5]
        tokens = pooled.flatten(2).transpose(1, 2)  # [B, 25, C_b]
        tokens = self.token_proj(tokens)  # [B, 25, d]

        # Estimate cell ground height for 3D positional encoding
        pooled_y = self.pool(floor_clamped.unsqueeze(1)).reshape(B, -1)  # [B, 25]
        pos_3d = torch.stack(
            [
                self.grid_x.unsqueeze(0).expand(B, -1),
                pooled_y,
                self.grid_z.unsqueeze(0).expand(B, -1),
            ],
            dim=-1,
        )  # [B, 25, 3]
        return bev_feat, tokens, pos_3d


class VoxelEncoder3D(nn.Module):
    """
    Optional 3D-Voxel Residual CNN (13x9x13 -> voxel_feat + 3x2x3 = 18 tokens).
    Input voxel_grid: [B, Z, Y, X] long class IDs (or [B, D=Z, H=Y, W=X] for 3D grid_sample).
    """

    def __init__(self, cfg: MTRConfig):
        super().__init__()
        self.cfg = cfg
        self.block_embed = nn.Embedding(cfg.voxel_num_classes, cfg.voxel_embed_dim)
        mid_ch = max(16, cfg.voxel_feat_dim // 2)
        self.block1 = ResBlock3d(cfg.voxel_embed_dim, mid_ch)
        self.block2 = ResBlock3d(mid_ch, cfg.voxel_feat_dim)
        self.block3 = ResBlock3d(cfg.voxel_feat_dim, cfg.voxel_feat_dim)

        px, py, pz = cfg.voxel_pool_dims
        self.pool = nn.AdaptiveAvgPool3d((pz, py, px))
        self.token_proj = nn.Sequential(
            nn.Linear(cfg.voxel_feat_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
        )

        rx, ry, rz = cfg.voxel_radii
        cz = torch.linspace(-rz * (1 - 1 / pz), rz * (1 - 1 / pz), pz)
        cy = torch.linspace(-ry * (1 - 1 / py), ry * (1 - 1 / py), py)
        cx = torch.linspace(-rx * (1 - 1 / px), rx * (1 - 1 / px), px)
        zz, yy, xx = torch.meshgrid(cz, cy, cx, indexing="ij")
        self.register_buffer("vox_pos", torch.stack([xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)], dim=-1))

    def forward(self, voxel_grid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """voxel_grid: [B, Z, Y, X] long"""
        B = voxel_grid.size(0)
        x = self.block_embed(voxel_grid).permute(0, 4, 1, 2, 3)  # [B, E, Z, Y, X]
        h = self.block1(x)
        h = self.block2(h)
        voxel_feat = self.block3(h)  # [B, C_v, Z, Y, X]

        pooled = self.pool(voxel_feat)  # [B, C_v, pz, py, px]
        tokens = pooled.flatten(2).transpose(1, 2)  # [B, 18, C_v]
        tokens = self.token_proj(tokens)  # [B, 18, d]
        pos_3d = self.vox_pos.unsqueeze(0).expand(B, -1, -1)  # [B, 18, 3]
        return voxel_feat, tokens, pos_3d


# ============================================================================
# Scene Transformer Encoder & MTR Decoder Layer
# ============================================================================

class SceneEncoderLayer(nn.Module):
    """Pre-LN Global Self-Attention Transformer Encoder layer."""

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.ln1(x)
        q = h + pos
        k = h + pos
        attn_out, _ = self.attn(q, k, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop1(attn_out)
        x = x + self.ffn(self.ln2(x))
        return x


class MTRDecoderLayer(nn.Module):
    """
    Single MTR Iterative Refinement Decoder layer:
      1. Dynamic Query PE from current trajectory
      2. Optional local map sampling via F.grid_sample (2D BEV + optional 3D Voxel)
      3. Mode Self-Attention (Q = c+p, K = c+p, V = c)
      4. Scene Cross-Attention (Q = c+p, K = memory+memory_pos, V = memory)
      5. Pre-LN FFN
      6. Residual trajectory refinement (delta_mu, log_sigma) + mode score logits
    """

    def __init__(self, cfg: MTRConfig, enable_map_sample: bool = True):
        super().__init__()
        self.cfg = cfg
        self.enable_map_sample = enable_map_sample
        d = cfg.d_model
        T = cfg.num_future_waypoints

        # 1. Dynamic Query PE
        self.pos_mlp = nn.Sequential(
            nn.Linear(T * 3, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        # 2. Local Map Sampling projection
        if enable_map_sample:
            sampled_ch = cfg.bev_feat_dim + (cfg.voxel_feat_dim if cfg.use_voxel else 0)
            self.map_proj = nn.Sequential(
                nn.Linear(T * sampled_ch, d),
                nn.LayerNorm(d),
                nn.GELU(),
                nn.Linear(d, d),
            )

        # 3. Mode Self-Attention (Pre-LN)
        self.ln_self = nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, cfg.n_heads, dropout=cfg.dropout, batch_first=True)
        self.drop_self = nn.Dropout(cfg.dropout)

        # 4. Scene Cross-Attention (Pre-LN)
        self.ln_cross = nn.LayerNorm(d)
        self.cross_attn = nn.MultiheadAttention(d, cfg.n_heads, dropout=cfg.dropout, batch_first=True)
        self.drop_cross = nn.Dropout(cfg.dropout)

        # 5. Pre-LN FFN
        self.ln_ffn = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, cfg.ffn_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.ffn_dim, d),
            nn.Dropout(cfg.dropout),
        )

        # 6. Refinement Heads: delta_mu (3) + log_sigma (3) + raw_rho_xz (1) = 7 per waypoint
        self.traj_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, T * 7),
        )
        self.score_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

        # Small init on trajectory delta head so initial output stays near k-Means anchors
        nn.init.zeros_(self.traj_head[-1].bias)
        nn.init.normal_(self.traj_head[-1].weight, std=1e-3)

    def _sample_maps(
        self,
        traj: torch.Tensor,                  # [B, K, T, 3]
        bev_feat: torch.Tensor,              # [B, C_b, H, W]
        voxel_feat: Optional[torch.Tensor],  # [B, C_v, Z, Y, X] or None
    ) -> torch.Tensor:
        B, K, T, _ = traj.shape
        coords = traj.detach() if self.cfg.detach_grid_sample else traj

        # 2D BEV grid_sample: grid expects (x_norm, y_norm) where y_norm indexes H=Z and x_norm indexes W=X
        bev_grid = torch.stack(
            [coords[..., 0] / self.cfg.bev_radius, coords[..., 2] / self.cfg.bev_radius],
            dim=-1,
        )  # [B, K, T, 2]
        bev_sampled = F.grid_sample(
            bev_feat, bev_grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )  # [B, C_b, K, T]
        bev_sampled = bev_sampled.permute(0, 2, 3, 1)  # [B, K, T, C_b]

        if voxel_feat is not None and self.cfg.use_voxel:
            rx, ry, rz = self.cfg.voxel_radii
            # 3D grid_sample on [B, C, D=Z, H=Y, W=X] expects grid (x, y, z)
            vox_grid = torch.stack(
                [coords[..., 0] / rx, coords[..., 1] / ry, coords[..., 2] / rz],
                dim=-1,
            ).unsqueeze(3)  # [B, K, T, 1, 3]
            vox_sampled = F.grid_sample(
                voxel_feat, vox_grid, mode="bilinear", padding_mode="zeros", align_corners=False
            )  # [B, C_v, K, T, 1]
            vox_sampled = vox_sampled.squeeze(-1).permute(0, 2, 3, 1)  # [B, K, T, C_v]
            sampled = torch.cat([bev_sampled, vox_sampled], dim=-1)
        else:
            sampled = bev_sampled

        return self.map_proj(sampled.reshape(B, K, -1))  # [B, K, d]

    def forward(
        self,
        c: torch.Tensor,
        traj: torch.Tensor,
        memory: torch.Tensor,
        memory_pos: torch.Tensor,
        memory_key_padding_mask: Optional[torch.Tensor],
        bev_feat: torch.Tensor,
        voxel_feat: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, K, T, _ = traj.shape

        # 1. Dynamic query PE
        p = self.pos_mlp(traj.reshape(B, K, T * 3))

        # 2. Local map sampling
        if self.enable_map_sample:
            c = c + self._sample_maps(traj, bev_feat, voxel_feat)

        # 3. Mode Self-Attention (anchor p on Q & K only, NOT on V)
        c_norm = self.ln_self(c)
        sa_out, _ = self.self_attn(c_norm + p, c_norm + p, c_norm, need_weights=False)
        c = c + self.drop_self(sa_out)

        # 4. Scene Cross-Attention
        c_norm2 = self.ln_cross(c)
        ca_out, _ = self.cross_attn(
            c_norm2 + p,
            memory + memory_pos,
            memory,
            key_padding_mask=memory_key_padding_mask,
            need_weights=False,
        )
        c = c + self.drop_cross(ca_out)

        # 5. FFN
        c = c + self.ffn(self.ln_ffn(c))

        # 6. Refinement head
        raw = self.traj_head(c).reshape(B, K, T, 7)
        delta_mu = raw[..., :3]
        log_sigma = raw[..., 3:6]
        raw_rho = raw[..., 6]
        new_traj = traj + delta_mu
        sigma = (F.softplus(log_sigma) + self.cfg.min_sigma).clamp(max=self.cfg.max_sigma)
        rho_xz = 0.95 * torch.tanh(raw_rho)  # strictly in (-0.95, 0.95) for PD covariance
        mode_logits = self.score_head(c).squeeze(-1)  # [B, K]

        return c, new_traj, sigma, rho_xz, mode_logits


# ============================================================================
# Full MTR Model
# ============================================================================

def default_heuristic_anchors(num_modes: int = 6, num_waypoints: int = 22) -> torch.Tensor:
    """
    Reasonable fallback anchors [K, T, 3] before k-Means fitting on real data:
    covers standing, forward sprint, left/right strafe-forward, and backward retreat.
    """
    t = torch.linspace(0.1, 5.0, num_waypoints)  # [T]
    # (vx, vy, vz) templates in blocks/sec
    templates = [
        (0.0, 0.0, 0.0),    # stationary / micro-move
        (0.0, 0.0, 4.5),    # forward sprint
        (-2.8, 0.0, 3.2),   # forward-left strafe
        (2.8, 0.0, 3.2),    # forward-right strafe
        (-2.5, 0.0, -1.5),  # left-back retreat
        (2.5, 0.0, -1.5),   # right-back retreat
    ]
    anchors = torch.zeros(num_modes, num_waypoints, 3)
    for k in range(num_modes):
        vx, vy, vz = templates[k % len(templates)]
        anchors[k, :, 0] = vx * t
        anchors[k, :, 1] = vy * t
        anchors[k, :, 2] = vz * t
    return anchors


class MTRPlayerPredictor(nn.Module):
    def __init__(self, cfg: Optional[MTRConfig] = None, anchors: Optional[torch.Tensor] = None):
        super().__init__()
        self.cfg = cfg or MTRConfig()
        d = self.cfg.d_model

        # Fixed non-trainable k-Means anchors [K, T, 3]
        init_anchors = (
            anchors.clone().float()
            if anchors is not None
            else default_heuristic_anchors(self.cfg.num_modes, self.cfg.num_future_waypoints)
        )
        self.register_buffer("anchors", init_anchors)

        # Learnable per-mode initial content query [K, d] (gives semantic identity & non-zero V in layer 1)
        self.mode_embed = nn.Parameter(torch.randn(self.cfg.num_modes, d) * 0.02)

        # Shared 3D Positional Encoding & Modality Embeddings
        self.pos_3d_mlp = nn.Sequential(
            nn.Linear(3, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.modality_embed = nn.Embedding(4, d)  # 0=target, 1=entity, 2=bev, 3=voxel

        # Input Encoders
        self.target_encoder = TargetHistoryEncoder(self.cfg)
        self.entity_encoder = EntityEncoder(self.cfg)
        self.bev_encoder = BEVEncoder2D(self.cfg)
        self.voxel_encoder = VoxelEncoder3D(self.cfg) if self.cfg.use_voxel else None

        # Scene Transformer Encoder
        self.scene_encoder = nn.ModuleList(
            [
                SceneEncoderLayer(d, self.cfg.n_heads, self.cfg.ffn_dim, self.cfg.dropout)
                for _ in range(self.cfg.encoder_layers)
            ]
        )
        self.encoder_ln = nn.LayerNorm(d)

        # MTR Decoder (L = 3 iterative refinement layers)
        self.decoder_layers = nn.ModuleList(
            [
                MTRDecoderLayer(
                    self.cfg,
                    enable_map_sample=(layer_idx > 0 or self.cfg.sample_in_layer0),
                )
                for layer_idx in range(self.cfg.decoder_layers)
            ]
        )

        # Final Per-Mode PvP Behavior Head: predicts [B, K, num_behaviors] conditioned on each mode k
        if self.cfg.use_behavior_head:
            self.behavior_head = nn.Sequential(
                nn.LayerNorm(d),
                nn.Linear(d, d),
                nn.GELU(),
                nn.Dropout(self.cfg.dropout),
                nn.Linear(d, self.cfg.num_behaviors),
            )
        else:
            self.behavior_head = None

    @torch.no_grad()
    def set_anchors(self, anchors: torch.Tensor) -> None:
        expected = (self.cfg.num_modes, self.cfg.num_future_waypoints, 3)
        if tuple(anchors.shape) != expected:
            raise ValueError(f"Expected anchors shape {expected}, got {tuple(anchors.shape)}")
        self.anchors.copy_(anchors.to(device=self.anchors.device, dtype=self.anchors.dtype))

    def forward(
        self,
        target_cont: torch.Tensor,       # [B, 66, 18]
        target_main_hand: torch.Tensor,  # [B, 66] long
        target_off_hand: torch.Tensor,   # [B, 66] long
        target_mask: torch.Tensor,       # [B, 66] bool (True = padded)
        history_dt_sec: torch.Tensor,    # [B, 66] or [66] float
        entity_feats: torch.Tensor,      # [B, 16, 5, 11]
        entity_types: torch.Tensor,      # [B, 16] long
        entity_pos_t0: torch.Tensor,     # [B, 16, 3]
        entity_mask: torch.Tensor,       # [B, 16] bool (True = padded)
        floor_map: torch.Tensor,         # [B, H, W]
        ceil_map: torch.Tensor,          # [B, H, W]
        poi_map: torch.Tensor,           # [B, H, W] long
        gamemode: torch.Tensor,          # [B] long
        voxel_grid: Optional[torch.Tensor] = None,  # [B, Z, Y, X] long (if use_voxel=True)
        bev_flags: Optional[torch.Tensor] = None,   # [B, H, W] uint8/long optional bitmask
        entity_main_hand: Optional[torch.Tensor] = None,  # [B, 16, 5] long optional
    ) -> Dict[str, object]:
        B = target_cont.size(0)
        device = target_cont.device

        # 1. Encode modalities
        t_tok, t_pos3d = self.target_encoder(
            target_cont, target_main_hand, target_off_hand, history_dt_sec, gamemode
        )
        t_tok = t_tok + self.modality_embed.weight[0]

        e_tok, e_pos3d = self.entity_encoder(
            entity_feats, entity_types, entity_pos_t0, entity_main_hand=entity_main_hand
        )
        e_tok = e_tok + self.modality_embed.weight[1]

        bev_feat, b_tok, b_pos3d = self.bev_encoder(floor_map, ceil_map, poi_map, bev_flags=bev_flags)
        b_tok = b_tok + self.modality_embed.weight[2]
        b_mask = torch.zeros(B, b_tok.size(1), dtype=torch.bool, device=device)

        tok_list = [t_tok, e_tok, b_tok]
        pos_list = [t_pos3d, e_pos3d, b_pos3d]
        mask_list = [target_mask, entity_mask, b_mask]

        voxel_feat = None
        if self.cfg.use_voxel and self.voxel_encoder is not None:
            if voxel_grid is None:
                raise ValueError("cfg.use_voxel=True requires voxel_grid input")
            voxel_feat, v_tok, v_pos3d = self.voxel_encoder(voxel_grid)
            v_tok = v_tok + self.modality_embed.weight[3]
            v_mask = torch.zeros(B, v_tok.size(1), dtype=torch.bool, device=device)
            tok_list.append(v_tok)
            pos_list.append(v_pos3d)
            mask_list.append(v_mask)

        # 2. Concatenate all scene tokens + shared 3D positional encoding
        scene_tokens = torch.cat(tok_list, dim=1)          # [B, N_tok, d]
        scene_pos3d = torch.cat(pos_list, dim=1)           # [B, N_tok, 3]
        scene_pad_mask = torch.cat(mask_list, dim=1)       # [B, N_tok] bool
        memory_pos = self.pos_3d_mlp(scene_pos3d)          # [B, N_tok, d]

        # 3. Global Scene Transformer Encoder
        memory = scene_tokens
        for enc_layer in self.scene_encoder:
            memory = enc_layer(memory, memory_pos, key_padding_mask=scene_pad_mask)
        memory = self.encoder_ln(memory)

        # 4. MTR Iterative Refinement Decoder
        c = self.mode_embed.unsqueeze(0).expand(B, -1, -1).to(dtype=memory.dtype)  # [B, K, d]
        traj = self.anchors.unsqueeze(0).expand(B, -1, -1, -1)  # [B, K, T, 3]

        layer_trajs: List[torch.Tensor] = []
        layer_sigmas: List[torch.Tensor] = []
        layer_rhos: List[torch.Tensor] = []
        layer_mode_logits: List[torch.Tensor] = []

        for dec_layer in self.decoder_layers:
            c, traj, sigma, rho_xz, mode_logits = dec_layer(
                c=c,
                traj=traj,
                memory=memory,
                memory_pos=memory_pos,
                memory_key_padding_mask=scene_pad_mask,
                bev_feat=bev_feat,
                voxel_feat=voxel_feat,
            )
            layer_trajs.append(traj)
            layer_sigmas.append(sigma)
            layer_rhos.append(rho_xz)
            layer_mode_logits.append(mode_logits)

        # 5. Per-Mode Behavior Head (after final decoder layer)
        behavior_logits_per_mode = None
        behavior_probs = None
        if self.behavior_head is not None:
            behavior_logits_per_mode = self.behavior_head(c)  # [B, K, num_behaviors]
            mode_probs = F.softmax(layer_mode_logits[-1], dim=-1).unsqueeze(-1)  # [B, K, 1]
            behavior_probs = (mode_probs * torch.sigmoid(behavior_logits_per_mode)).sum(dim=1)  # [B, num_behaviors]

        return {
            "trajs": layer_trajs[-1],                          # [B, K, T, 3]
            "sigmas": layer_sigmas[-1],                        # [B, K, T, 3]
            "rhos": layer_rhos[-1],                            # [B, K, T]
            "mode_logits": layer_mode_logits[-1],              # [B, K]
            "layer_trajs": layer_trajs,                        # List[L] of [B, K, T, 3]
            "layer_sigmas": layer_sigmas,                      # List[L] of [B, K, T, 3]
            "layer_rhos": layer_rhos,                          # List[L] of [B, K, T]
            "layer_mode_logits": layer_mode_logits,            # List[L] of [B, K]
            "behavior_logits": behavior_logits_per_mode,       # [B, K, num_behaviors] or None
            "behavior_probs": behavior_probs,                  # [B, num_behaviors] or None
        }


# ============================================================================
# Losses (Deep Supervision + Soft/Hard WTA + Mode CE + Focal Behavior Loss)
# ============================================================================

def binary_focal_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma: float = 2.0,
    pos_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none", pos_weight=pos_weight)
    probs = torch.sigmoid(logits)
    p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
    focal_weight = (1.0 - p_t).clamp(min=1e-6) ** gamma
    return (focal_weight * bce).mean()


# Default 22 future waypoint times in seconds (matches data_pipeline.FUTURE_DT_SEC)
DEFAULT_FUTURE_DT_SEC = (
    0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00,
    1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 2.75, 3.00,
    3.50, 4.00, 4.50, 5.00,
)


def mtr_loss(
    outputs: Dict[str, object],
    target_traj: torch.Tensor,                        # [B, T, 3]
    behavior_targets: Optional[torch.Tensor] = None,  # [B, num_behaviors]
    ego_ray_dir: Optional[torch.Tensor] = None,       # [B, 3] optional shooter->target ray direction
    layer_weights: Tuple[float, ...] = (0.25, 0.5, 1.0),
    reg_type: str = "beta_nll",                       # "beta_nll", "gaussian_nll", or "huber"
    beta_nll: float = 0.5,                            # Seitzer et al. (ICLR 2022) beta in [0, 1]
    time_normalize_wta: bool = True,                  # Weight WTA winner by 1 / (dt + 0.5)
    time_weight_reg: bool = True,                     # Weight regression loss by 1 / (dt + 0.5)
    xz_weight: float = 1.3,                           # Hitbox anisotropy: 0.6 wide (XZ) vs 1.6 tall (Y)
    y_weight: float = 0.5,
    soft_cls_temp: Optional[float] = 0.5,             # Soft-target mode CE temp (None/<=0 = hard one-hot CE)
    lambda_ortho: float = 0.5,                        # Orthogonal-to-ray auxiliary loss weight (if ego_ray_dir given)
    ortho_perp_weight: float = 2.0,
    ortho_par_weight: float = 0.5,
    waypoint_dt_sec: Optional[torch.Tensor] = None,
    soft_wta_temp: Optional[float] = None,            # None = hard Min-of-K; float > 0 = soft WTA warmup
    lambda_cls: float = 1.0,
    lambda_beh: float = 0.5,
    focal_gamma: float = 2.0,
    beh_pos_weight: Optional[torch.Tensor] = None,
    sample_reg_weights: Optional[torch.Tensor] = None,  # [B] optional per-sample regression-only weights
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Deep-supervised MTR loss with:
      - Bivariate XZ + Y Beta-NLL (with correlation rho_xz)
      - Hitbox-anisotropic axis weighting (XZ > Y for 0.6 x 1.6 x 0.6 hitbox)
      - Time-weighted regression & time-normalized WTA winner (1 / (dt + 0.5))
      - Soft-target mode classification loss (reduces Top-1 vs Best-of-K gap)
      - Optional orthogonal-to-ray decomposition loss when ego_ray_dir is provided
      - Per-mode winner-supervised Focal Behavior Loss
    """
    layer_trajs: List[torch.Tensor] = outputs["layer_trajs"]
    layer_sigmas: List[torch.Tensor] = outputs["layer_sigmas"]
    layer_rhos: Optional[List[torch.Tensor]] = outputs.get("layer_rhos")
    layer_mode_logits: List[torch.Tensor] = outputs["layer_mode_logits"]
    behavior_logits: Optional[torch.Tensor] = outputs["behavior_logits"]

    num_layers = len(layer_trajs)
    if len(layer_weights) != num_layers:
        layer_weights = tuple(float(i + 1) / num_layers for i in range(num_layers))
    if layer_rhos is None:
        layer_rhos = [torch.zeros_like(s[..., 0]) for s in layer_sigmas]

    T = target_traj.size(1)
    if time_normalize_wta or time_weight_reg:
        if waypoint_dt_sec is not None:
            dt_t = waypoint_dt_sec.to(device=target_traj.device, dtype=target_traj.dtype)
        elif T == len(DEFAULT_FUTURE_DT_SEC):
            dt_t = target_traj.new_tensor(DEFAULT_FUTURE_DT_SEC)
        else:
            dt_t = torch.linspace(0.1, 5.0, T, device=target_traj.device, dtype=target_traj.dtype)
        time_w = 1.0 / (dt_t + 0.5)
        time_w = time_w / time_w.mean()  # [T], mean = 1.0
    else:
        time_w = None

    # Pre-normalize optional ego_ray_dir [B, 3] and mask invalid zero vectors
    ray_unit = None
    ray_valid = None
    if ego_ray_dir is not None and lambda_ortho > 0.0:
        ray_norm = torch.linalg.norm(ego_ray_dir, dim=-1, keepdim=True)  # [B, 1]
        ray_valid = (ray_norm.squeeze(-1) > 1e-4).to(target_traj.dtype)  # [B]
        ray_unit = ego_ray_dir / ray_norm.clamp(min=1e-6)                # [B, 3]

    target_exp = target_traj.unsqueeze(1)  # [B, 1, T, 3]
    total_reg = target_traj.new_tensor(0.0)
    total_cls = target_traj.new_tensor(0.0)
    total_ortho = target_traj.new_tensor(0.0)
    last_winner_idx = None

    axis_norm = (2.0 * xz_weight + y_weight) / 3.0
    w_xz = xz_weight / axis_norm
    w_y = y_weight / axis_norm

    for w, mu, sigma, rho, mode_logits in zip(
        layer_weights, layer_trajs, layer_sigmas, layer_rhos, layer_mode_logits
    ):
        err = target_exp - mu  # [B, K, T, 3]

        # Per-waypoint regression loss [B, K, T]
        if reg_type in ("beta_nll", "gaussian_nll"):
            sx = sigma[..., 0]
            sy = sigma[..., 1]
            sz = sigma[..., 2]
            ux = err[..., 0] / sx
            uy = err[..., 1] / sy
            uz = err[..., 2] / sz

            one_minus_r2 = (1.0 - rho * rho).clamp(min=1e-4)
            # 2D Bivariate Normal NLL for (X, Z) + 1D Normal NLL for Y
            nll_xz = (
                torch.log(sx)
                + torch.log(sz)
                + 0.5 * torch.log(one_minus_r2)
                + (ux * ux - 2.0 * rho * ux * uz + uz * uz) / (2.0 * one_minus_r2)
            )
            nll_y = 0.5 * (2.0 * torch.log(sy) + uy * uy)

            if reg_type == "beta_nll":
                det_xz_sqrt = (sx * sz * torch.sqrt(one_minus_r2)).detach()  # sqrt(det(Sigma_xz))
                nll_xz = (det_xz_sqrt ** beta_nll) * nll_xz
                nll_y = ((sy * sy).detach() ** beta_nll) * nll_y

            per_t_loss = (w_xz * nll_xz + w_y * nll_y) / 3.0  # [B, K, T]
        elif reg_type == "huber":
            h_axes = F.smooth_l1_loss(mu, target_exp.expand_as(mu), reduction="none")  # [B, K, T, 3]
            per_t_loss = (w_xz * (h_axes[..., 0] + h_axes[..., 2]) + w_y * h_axes[..., 1]) / 3.0
        else:
            raise ValueError(f"Unknown reg_type: {reg_type!r}")

        if time_weight_reg and time_w is not None:
            per_mode_loss = (per_t_loss * time_w.view(1, 1, T)).mean(dim=-1)  # [B, K]
        else:
            per_mode_loss = per_t_loss.mean(dim=-1)  # [B, K]

        # Determine winner k* via (time-normalized) Euclidean ADE
        with torch.no_grad():
            dists_t = torch.linalg.norm(err, dim=-1)  # [B, K, T]
            if time_normalize_wta and time_w is not None:
                score_per_mode = (dists_t * time_w.view(1, 1, T)).mean(dim=-1)  # [B, K]
            else:
                score_per_mode = dists_t.mean(dim=-1)  # [B, K]
            winner_idx = score_per_mode.argmin(dim=-1)  # [B]

        if soft_wta_temp is not None and soft_wta_temp > 0.0:
            soft_weights = F.softmax(-score_per_mode / soft_wta_temp, dim=-1)  # [B, K]
            reg_per_sample = (soft_weights * per_mode_loss).sum(dim=-1)
        else:
            reg_per_sample = per_mode_loss.gather(1, winner_idx.unsqueeze(1)).squeeze(1)

        if sample_reg_weights is not None:
            w_reg = sample_reg_weights.to(device=reg_per_sample.device, dtype=reg_per_sample.dtype).clamp(min=0.0)
            reg_l = (reg_per_sample * w_reg).sum() / w_reg.sum().clamp(min=1e-6)
        else:
            reg_l = reg_per_sample.mean()

        # Soft-target or hard one-hot mode classification loss
        if soft_cls_temp is not None and soft_cls_temp > 0.0:
            with torch.no_grad():
                soft_targets = F.softmax(-score_per_mode / soft_cls_temp, dim=-1)
            log_probs = F.log_softmax(mode_logits, dim=-1)
            cls_l = -(soft_targets * log_probs).sum(dim=-1).mean()
        else:
            cls_l = F.cross_entropy(mode_logits, winner_idx)

        total_reg = total_reg + w * reg_l
        total_cls = total_cls + w * cls_l

        # Optional orthogonal-to-ray auxiliary loss on winner mode
        if ray_unit is not None and ray_valid is not None:
            win_gather = winner_idx.view(-1, 1, 1, 1).expand(-1, 1, T, 3)
            e_win = err.gather(1, win_gather).squeeze(1)  # [B, T, 3]
            r_exp = ray_unit.unsqueeze(1)                 # [B, 1, 3]
            proj = (e_win * r_exp).sum(dim=-1, keepdim=True)  # [B, T, 1]
            e_par = proj * r_exp
            e_perp = e_win - e_par
            l_perp = F.smooth_l1_loss(e_perp, torch.zeros_like(e_perp), reduction="none").mean(dim=-1)  # [B, T]
            l_par = F.smooth_l1_loss(e_par, torch.zeros_like(e_par), reduction="none").mean(dim=-1)    # [B, T]
            ortho_t = ortho_perp_weight * l_perp + ortho_par_weight * l_par
            if time_weight_reg and time_w is not None:
                ortho_b = (ortho_t * time_w.view(1, T)).mean(dim=-1)
            else:
                ortho_b = ortho_t.mean(dim=-1)
            denom = ray_valid.sum().clamp(min=1.0)
            total_ortho = total_ortho + w * ((ortho_b * ray_valid).sum() / denom)

        last_winner_idx = winner_idx

    if behavior_logits is not None and behavior_targets is not None:
        if behavior_logits.ndim == 3:
            gather_idx = last_winner_idx.view(-1, 1, 1).expand(-1, 1, behavior_logits.size(-1))
            beh_winner_logits = behavior_logits.gather(1, gather_idx).squeeze(1)
            beh_loss = binary_focal_loss_with_logits(
                beh_winner_logits, behavior_targets, gamma=focal_gamma, pos_weight=beh_pos_weight
            )
        else:
            beh_loss = binary_focal_loss_with_logits(
                behavior_logits, behavior_targets, gamma=focal_gamma, pos_weight=beh_pos_weight
            )
    else:
        beh_loss = target_traj.new_tensor(0.0)

    total = total_reg + lambda_cls * total_cls + lambda_beh * beh_loss + lambda_ortho * total_ortho
    stats = {
        "loss": float(total.detach().item()),
        "reg_loss": float(total_reg.detach().item()),
        "cls_loss": float(total_cls.detach().item()),
        "beh_loss": float(beh_loss.detach().item()),
        "ortho_loss": float(total_ortho.detach().item()),
    }
    return total, stats


@torch.no_grad()
def select_best_aim_for_ray(
    trajs: torch.Tensor,         # [B, K, T, 3]
    sigmas: torch.Tensor,        # [B, K, T, 3]
    rhos: torch.Tensor,          # [B, K, T]
    mode_logits: torch.Tensor,   # [B, K]
    ray_dir: torch.Tensor,       # [3] or [B, 3]
    t_idx: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Project the K bivariate-XZ+Y Gaussian modes onto the 2D plane orthogonal to
    `ray_dir` at waypoint `t_idx`, and select the candidate aim point (among all K
    mode centers + mixture mean) that maximizes projected mixture hit density.

    Returns:
        best_aim:   [B, 3] predicted 3D target position to aim at
        best_score: [B] projected 2D mixture density at `best_aim`
    """
    B, K, _, _ = trajs.shape
    device = trajs.device
    dtype = trajs.dtype

    mu = trajs[:, :, t_idx, :]     # [B, K, 3]
    sig = sigmas[:, :, t_idx, :]   # [B, K, 3]
    rho = rhos[:, :, t_idx]        # [B, K]
    pi = F.softmax(mode_logits, dim=-1)  # [B, K]

    if ray_dir.ndim == 1:
        r = ray_dir.to(device=device, dtype=dtype).unsqueeze(0).expand(B, -1)
    else:
        r = ray_dir.to(device=device, dtype=dtype)
    r = r / torch.linalg.norm(r, dim=-1, keepdim=True).clamp(min=1e-6)  # [B, 3]

    # Build orthonormal basis (u1, u2) for the plane orthogonal to r
    ref = torch.zeros_like(r)
    near_y = r[:, 1].abs() > 0.9
    ref[~near_y, 1] = 1.0
    ref[near_y, 0] = 1.0
    u1 = torch.linalg.cross(r, ref, dim=-1)
    u1 = u1 / torch.linalg.norm(u1, dim=-1, keepdim=True).clamp(min=1e-6)
    u2 = torch.linalg.cross(r, u1, dim=-1)
    P = torch.stack([u1, u2], dim=1)  # [B, 2, 3]

    # Full 3x3 covariance per mode Sigma_k: [B, K, 3, 3]
    Sigma = torch.zeros(B, K, 3, 3, device=device, dtype=dtype)
    Sigma[..., 0, 0] = sig[..., 0] ** 2
    Sigma[..., 1, 1] = sig[..., 1] ** 2
    Sigma[..., 2, 2] = sig[..., 2] ** 2
    cov_xz = rho * sig[..., 0] * sig[..., 2]
    Sigma[..., 0, 2] = cov_xz
    Sigma[..., 2, 0] = cov_xz

    # Project means [B, K, 2] and 2x2 covariances [B, K, 2, 2] onto orthogonal plane
    P_exp = P.unsqueeze(1)  # [B, 1, 2, 3]
    mu_2d = torch.matmul(P_exp, mu.unsqueeze(-1)).squeeze(-1)  # [B, K, 2]
    Sig_2d = torch.matmul(torch.matmul(P_exp, Sigma), P_exp.transpose(-1, -2))  # [B, K, 2, 2]
    Sig_2d = Sig_2d + 1e-4 * torch.eye(2, device=device, dtype=dtype).view(1, 1, 2, 2)

    # Candidates: K mode centers + mixture mean -> [B, K+1, 3]
    mix_mu = (pi.unsqueeze(-1) * mu).sum(dim=1, keepdim=True)  # [B, 1, 3]
    cand_3d = torch.cat([mu, mix_mu], dim=1)                   # [B, K+1, 3]
    cand_2d = torch.matmul(P_exp, cand_3d.unsqueeze(-1)).squeeze(-1)  # [B, K+1, 2]

    # Evaluate projected 2D Gaussian mixture density at each candidate
    det = (Sig_2d[..., 0, 0] * Sig_2d[..., 1, 1] - Sig_2d[..., 0, 1] * Sig_2d[..., 1, 0]).clamp(min=1e-8)
    inv_Sig = torch.empty_like(Sig_2d)
    inv_Sig[..., 0, 0] = Sig_2d[..., 1, 1] / det
    inv_Sig[..., 1, 1] = Sig_2d[..., 0, 0] / det
    inv_Sig[..., 0, 1] = -Sig_2d[..., 0, 1] / det
    inv_Sig[..., 1, 0] = -Sig_2d[..., 1, 0] / det

    # diff: [B, K+1, K, 2]
    diff = cand_2d.unsqueeze(2) - mu_2d.unsqueeze(1)
    quad = torch.einsum("bcki,bkij,bckj->bck", diff, inv_Sig, diff)
    norm_const = 1.0 / (2.0 * math.pi * torch.sqrt(det))  # [B, K]
    comp_pdf = norm_const.unsqueeze(1) * torch.exp(-0.5 * quad)  # [B, K+1, K]
    mix_density = (pi.unsqueeze(1) * comp_pdf).sum(dim=-1)       # [B, K+1]

    best_score, best_c = mix_density.max(dim=-1)                 # [B]
    best_aim = cand_3d[torch.arange(B, device=device), best_c]   # [B, 3]
    return best_aim, best_score


# ============================================================================
# Live Inference Helper: 55-Degree Hysteresis for Discrete 90-Degree Sectors
# ============================================================================

class DiscreteYawHysteresis:
    """
    Stateful helper for live deployment when using discrete 90-degree rotation
    (new_spec.md §2): switches 90-degree sector only when yaw deviates by > 55 deg.
    """

    def __init__(self, threshold_deg: float = 55.0):
        self.threshold_rad = math.radians(threshold_deg)
        self.active_sector: Optional[int] = None  # 0, 1, 2, 3 -> 0, 90, 180, 270 deg

    def update(self, yaw_rad: float) -> float:
        if self.active_sector is None:
            self.active_sector = int(round(yaw_rad / (0.5 * math.pi))) % 4
            return self.active_sector * (0.5 * math.pi)

        sector_angle = self.active_sector * (0.5 * math.pi)
        diff = (yaw_rad - sector_angle + math.pi) % (2.0 * math.pi) - math.pi
        if abs(diff) > self.threshold_rad:
            self.active_sector = int(round(yaw_rad / (0.5 * math.pi))) % 4
        return self.active_sector * (0.5 * math.pi)


if __name__ == "__main__":
    cfg = get_mtr_config("base")
    model = MTRPlayerPredictor(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"MTRPlayerPredictor (base, use_voxel=False): {n_params:,} parameters")
