"""
Player Position Prediction Model — Enshuu-Neo

Architecture:
  - Per-token Feature Encoder: CNN for spatial maps + scalar features -> d_model
  - Transformer Encoder with RoPE and causal masking
  - Prediction Head MLP: outputs mu (3D) + log_sigma (3D) for Gaussian NLL

Total: ~136K parameters
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Hyperparameter config
# ---------------------------------------------------------------------------

import dataclasses

@dataclasses.dataclass
class CNNConfig:
    map_size: int = 15
    poi_num_categories: int = 20
    poi_embed_dim: int = 6
    cnn_channels: list = dataclasses.field(default_factory=lambda: [8, 16, 32, 32])
    cnn_out_dim: int = 32

@dataclasses.dataclass
class EmbedConfig:
    item_num_categories: int = 16
    item_embed_dim: int = 8
    gamemode_num_categories: int = 8
    gamemode_embed_dim: int = 16
    base_scalar_features: int = 25

    @property
    def num_scalar_features(self) -> int:
        # base scalar features + main-hand embedding + off-hand embedding
        return self.base_scalar_features + 2 * self.item_embed_dim

@dataclasses.dataclass
class TransformerConfig:
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 4
    ffn_dim: int = 192
    dropout: float = 0.1
    max_seq_len: int = 64

@dataclasses.dataclass
class HeadConfig:
    horizon_encoding_dim: int = 5
    pred_hidden: int = 128
    output_dim: int = 3
    mixture_components: int = 5

@dataclasses.dataclass
class ModelConfig:
    cnn: CNNConfig = dataclasses.field(default_factory=CNNConfig)
    embed: EmbedConfig = dataclasses.field(default_factory=EmbedConfig)
    tf: TransformerConfig = dataclasses.field(default_factory=TransformerConfig)
    head: HeadConfig = dataclasses.field(default_factory=HeadConfig)
    
    # Aliases for backward compatibility in some places if needed, but we'll update the usages.


CONFIG_SMALL = {
    "cnn": {"cnn_channels": [8, 16, 32, 32], "cnn_out_dim": 32},
    "tf": {"d_model": 64, "n_heads": 4, "n_layers": 4, "ffn_dim": 192},
}

CONFIG_MEDIUM = {
    "cnn": {"cnn_channels": [8, 32, 64, 64], "cnn_out_dim": 64},
    "tf": {"d_model": 128, "n_heads": 8, "n_layers": 6, "ffn_dim": 512},
}

CONFIG_LARGE = {
    "cnn": {"cnn_channels": [8, 64, 128, 128], "cnn_out_dim": 128},
    "tf": {"d_model": 256, "n_heads": 8, "n_layers": 8, "ffn_dim": 1024},
}

def get_config(name="small") -> ModelConfig:
    cfg = ModelConfig()
    mapping = {"small": CONFIG_SMALL, "medium": CONFIG_MEDIUM, "large": CONFIG_LARGE}
    if name.lower() not in mapping:
        return cfg
    d = mapping[name.lower()]
    for k, v in d["cnn"].items():
        setattr(cfg.cnn, k, v)
    for k, v in d["tf"].items():
        setattr(cfg.tf, k, v)
    return cfg

CFG = get_config('small')


# ---------------------------------------------------------------------------
# Rotary Position Embedding (RoPE)
# ---------------------------------------------------------------------------

def build_rope_cache(seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype):
    """Pre-compute sin/cos tables for RoPE.  Returns (sin, cos) each [1, seq_len, 1, head_dim]."""
    assert head_dim % 2 == 0
    theta = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=device, dtype=dtype) / head_dim))
    pos = torch.arange(seq_len, device=device, dtype=dtype)
    freqs = torch.outer(pos, theta)  # [seq_len, head_dim//2]
    freqs = torch.cat([freqs, freqs], dim=-1)  # [seq_len, head_dim]
    return freqs.sin().unsqueeze(0).unsqueeze(2), freqs.cos().unsqueeze(0).unsqueeze(2)


def apply_rope(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor):
    """x: [B, T, H, D]"""
    d2 = x.shape[-1] // 2
    x_rot = torch.cat([-x[..., d2:], x[..., :d2]], dim=-1)
    return x * cos[:, :x.size(1)] + x_rot * sin[:, :x.size(1)]


# ---------------------------------------------------------------------------
# Spatial CNN — processes 15×15 maps (floor, ceil, poi_embed)
# ---------------------------------------------------------------------------

class SpatialCNN(nn.Module):
    def __init__(self, cfg: ModelConfig = CFG):
        super().__init__()
        self.poi_embed = nn.Embedding(cfg.cnn.poi_num_categories, cfg.cnn.poi_embed_dim)
        ch = cfg.cnn.cnn_channels
        # in_channels = 1(floor) + 1(ceil) + 6(poi_embed) = 8
        self.conv1 = nn.Conv2d(ch[0], ch[1], 3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(ch[1])
        self.conv2 = nn.Conv2d(ch[1], ch[2], 3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(ch[2])
        self.conv3 = nn.Conv2d(ch[2], ch[3], 3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(ch[3])
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, floor_map, ceil_map, poi_map):
        """
        floor_map: [B*T, 15, 15]  (float, already decoded from fixed-point)
        ceil_map:  [B*T, 15, 15]
        poi_map:   [B*T, 15, 15]  (long, category indices)
        Returns: [B*T, 32]
        """
        bt = floor_map.size(0)
        # POI embedding: [B*T, 15, 15] -> [B*T, 15, 15, 6] -> [B*T, 6, 15, 15]
        poi_emb = self.poi_embed(poi_map).permute(0, 3, 1, 2)
        # Stack channels
        x = torch.cat([
            floor_map.unsqueeze(1),  # [B*T, 1, 15, 15]
            ceil_map.unsqueeze(1),   # [B*T, 1, 15, 15]
            poi_emb,                 # [B*T, 6, 15, 15]
        ], dim=1)  # [B*T, 8, 15, 15]
        x = F.gelu(self.bn1(self.conv1(x)))  # -> [B*T, 16, 8, 8]
        x = F.gelu(self.bn2(self.conv2(x)))  # -> [B*T, 32, 4, 4]
        x = F.gelu(self.bn3(self.conv3(x)))  # -> [B*T, 32, 4, 4]
        x = self.pool(x).squeeze(-1).squeeze(-1)  # -> [B*T, 32]
        return x


# ---------------------------------------------------------------------------
# Transformer block with RoPE
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig = CFG):
        super().__init__()
        self.d_model = cfg.tf.d_model
        self.n_heads = cfg.tf.n_heads
        self.head_dim = cfg.tf.d_model // cfg.tf.n_heads

        self.ln1 = nn.LayerNorm(cfg.tf.d_model)
        self.qkv = nn.Linear(cfg.tf.d_model, 3 * cfg.tf.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.tf.d_model, cfg.tf.d_model, bias=False)
        self.attn_drop = nn.Dropout(cfg.tf.dropout)

        self.ln2 = nn.LayerNorm(cfg.tf.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.tf.d_model, cfg.tf.ffn_dim),
            nn.GELU(),
            nn.Dropout(cfg.tf.dropout),
            nn.Linear(cfg.tf.ffn_dim, cfg.tf.d_model),
            nn.Dropout(cfg.tf.dropout),
        )

    def forward(self, x, rope_sin, rope_cos, causal_mask, key_padding_mask: Optional[torch.Tensor] = None):
        """
        x: [B, T, D]
        rope_sin, rope_cos: [1, T, 1, head_dim]
        causal_mask: [T, T] bool — True means MASKED (do not attend)
        key_padding_mask: [B, T] bool — True means MASKED key position
        """
        B, T, D = x.shape
        h = self.n_heads
        hd = self.head_dim

        # Pre-norm attention
        normed = self.ln1(x)
        qkv = self.qkv(normed).reshape(B, T, 3, h, hd)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]  # [B, T, H, D]

        # Apply RoPE to Q and K
        q = apply_rope(q, rope_sin, rope_cos)
        k = apply_rope(k, rope_sin, rope_cos)

        # Scaled dot-product attention
        q = q.transpose(1, 2)  # [B, H, T, D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
        attn_mask = causal_mask[:T, :T].unsqueeze(0).unsqueeze(0)
        if key_padding_mask is not None:
            attn_mask = attn_mask | key_padding_mask.unsqueeze(1).unsqueeze(1)

        attn = attn.masked_fill(attn_mask, float('-inf'))
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.out_proj(out)

        # Pre-norm FFN
        x = x + self.ffn(self.ln2(x))
        return x


# ---------------------------------------------------------------------------
# Full Model
# ---------------------------------------------------------------------------

class PlayerPredictionModel(nn.Module):
    def __init__(self, cfg: ModelConfig = CFG):
        super().__init__()
        self.cfg = cfg

        # --- Feature Encoder ---
        self.spatial_cnn = SpatialCNN(cfg)

        # Item embeddings (main + off hand, concatenated)
        self.item_embed = nn.Embedding(cfg.embed.item_num_categories, cfg.embed.item_embed_dim)

        # Input projection: cnn_out + (base_scalars + main_item + off_item)
        self.input_proj = nn.Linear(cfg.cnn.cnn_out_dim + cfg.embed.num_scalar_features, cfg.tf.d_model)

        # --- Transformer ---
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.tf.n_layers)])
        self.ln_final = nn.LayerNorm(cfg.tf.d_model)

        # Pre-compute causal mask (upper-triangular = True -> masked)
        mask = torch.triu(torch.ones(cfg.tf.max_seq_len, cfg.tf.max_seq_len, dtype=torch.bool), diagonal=1)
        self.register_buffer('causal_mask', mask)

        # --- Prediction Head ---
        self.gamemode_embed = nn.Embedding(cfg.embed.gamemode_num_categories, cfg.embed.gamemode_embed_dim)

        pred_in = cfg.tf.d_model + cfg.head.horizon_encoding_dim + cfg.embed.gamemode_embed_dim
        k = cfg.head.mixture_components
        out_dim = cfg.head.output_dim

        self.pred_backbone = nn.Sequential(
            nn.Linear(pred_in, cfg.head.pred_hidden),
            nn.GELU(),
            nn.Dropout(cfg.tf.dropout),
            nn.Linear(cfg.head.pred_hidden, 64),
            nn.GELU(),
        )
        self.pred_head_pi = nn.Linear(64, k)
        self.pred_head_mu = nn.Linear(64, k * out_dim)
        self.pred_head_sigma = nn.Linear(64, k * out_dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode_horizon(self, y_horizon: torch.Tensor) -> torch.Tensor:
        """
        y_horizon: [B, num_labels] int  (1..15)
        Returns: [B, num_labels, 5]
        """
        y_norm = y_horizon.float() / 15.0  # [B, L]

        # sin/cos positional encoding with 2 frequencies
        freq1 = y_horizon.float() * (math.pi / 15.0)
        freq2 = y_horizon.float() * (2.0 * math.pi / 15.0)
        enc = torch.stack([
            y_norm,
            torch.sin(freq1), torch.cos(freq1),
            torch.sin(freq2), torch.cos(freq2),
        ], dim=-1)  # [B, L, 5]
        return enc

    def forward(
        self,
        # Per-token features (all [B, T, ...])
        floor_maps: torch.Tensor,     # [B, T, 15, 15] float
        ceil_maps: torch.Tensor,      # [B, T, 15, 15] float
        poi_maps: torch.Tensor,       # [B, T, 15, 15] long
        scalar_features: torch.Tensor, # [B, T, 25] float
        main_hand: torch.Tensor,      # [B, T] long
        off_hand: torch.Tensor,       # [B, T] long
        # Prediction head inputs
        y_horizon: torch.Tensor,      # [B, num_labels] long (1..15)
        game_mode: torch.Tensor,      # [B] long
        key_padding_mask: Optional[torch.Tensor] = None,  # [B, T] bool
    ):
        """
        Returns:
            pi_logits: [B, num_labels, K]     — mixture logits
            mu:        [B, num_labels, K, 3]  — predicted delta position means
            sigma:     [B, num_labels, K, 3]  — predicted std-devs
        """
        B, T = floor_maps.shape[:2]
        num_labels = y_horizon.shape[1]
        k = self.cfg.head.mixture_components
        out_dim = self.cfg.head.output_dim

        # --- Feature encoding (per token) ---
        fm = floor_maps.reshape(B * T, 15, 15)
        cm = ceil_maps.reshape(B * T, 15, 15)
        pm = poi_maps.reshape(B * T, 15, 15)
        cnn_out = self.spatial_cnn(fm, cm, pm)
        cnn_out = cnn_out.reshape(B, T, -1)

        # Item embeddings (concatenated)
        main_item = self.item_embed(main_hand)
        off_item = self.item_embed(off_hand)
        item_feat = torch.cat([main_item, off_item], dim=-1)

        scalars = torch.cat([scalar_features, item_feat], dim=-1)

        token_feat = torch.cat([cnn_out, scalars], dim=-1)
        token_feat = self.input_proj(token_feat)

        # --- Transformer ---
        head_dim = self.cfg.tf.d_model // self.cfg.tf.n_heads
        rope_sin, rope_cos = build_rope_cache(T, head_dim, token_feat.device, token_feat.dtype)

        x = token_feat
        for block in self.blocks:
            x = block(x, rope_sin, rope_cos, self.causal_mask, key_padding_mask)
        x = self.ln_final(x)

        # Take the last token representation (for non-padded input path)
        last_token = x[:, -1, :]

        # --- Prediction Head (run for each label) ---
        h_enc = self.encode_horizon(y_horizon)

        gm_emb = self.gamemode_embed(game_mode)
        gm_emb = gm_emb.unsqueeze(1).expand(-1, num_labels, -1)

        lt = last_token.unsqueeze(1).expand(-1, num_labels, -1)

        pred_input = torch.cat([lt, h_enc, gm_emb], dim=-1)
        pred_hidden = self.pred_backbone(pred_input.reshape(B * num_labels, -1))

        pi_logits = self.pred_head_pi(pred_hidden).reshape(B, num_labels, k)
        mu = self.pred_head_mu(pred_hidden).reshape(B, num_labels, k, out_dim)
        log_sigma = self.pred_head_sigma(pred_hidden).reshape(B, num_labels, k, out_dim)
        sigma = F.softplus(log_sigma) + 1e-4

        return pi_logits, mu, sigma


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------


def beta_nll_loss(mu, sigma, target, beta=0.5):
    """
    Beta-NLL loss.
    mu, sigma, target: [B, L, 3]
    """
    var = sigma ** 2
    nll = 0.5 * (torch.log(var) + (target - mu) ** 2 / var)
    # Stop gradient for scaling factor
    loss = (var.detach() ** beta) * nll
    return loss.mean()


def gaussian_nll_loss(mu, sigma, target):
    """
    mu, sigma, target: [B, L, 3]
    Returns scalar loss (mean over batch, labels, axes).
    """
    var = sigma ** 2
    nll = 0.5 * (torch.log(var) + (target - mu) ** 2 / var)
    return nll.mean()


def mdn_nll_loss(pi_logits, mu, sigma, target):
    """
    Mixture Density Network negative log-likelihood.

    pi_logits: [B, L, K]
    mu:        [B, L, K, 3]
    sigma:     [B, L, K, 3]
    target:    [B, L, 3]
    """
    target_expanded = target.unsqueeze(2)  # [B, L, 1, 3]
    var = sigma ** 2

    comp_log_prob = -0.5 * (
        torch.log(2 * torch.pi * var) + (target_expanded - mu) ** 2 / var
    ).sum(dim=-1)  # [B, L, K]

    log_mix = F.log_softmax(pi_logits, dim=-1)
    log_prob = torch.logsumexp(log_mix + comp_log_prob, dim=-1)  # [B, L]
    return (-log_prob).mean()


def mdn_beta_nll_loss(pi_logits, mu, sigma, target, beta=0.5):
    """
    Beta-weighted MDN loss (beta-NLL style).

    This applies variance-based beta scaling to each component's per-axis NLL,
    then aggregates components with mixture log-sum-exp.
    """
    target_expanded = target.unsqueeze(2)  # [B, L, 1, 3]
    var = sigma ** 2

    nll_axes = 0.5 * (torch.log(var) + (target_expanded - mu) ** 2 / var)  # [B, L, K, 3]
    comp_beta_nll = ((var.detach() ** beta) * nll_axes).sum(dim=-1)  # [B, L, K]

    log_mix = F.log_softmax(pi_logits, dim=-1)
    log_prob = torch.logsumexp(log_mix - comp_beta_nll, dim=-1)  # [B, L]
    return (-log_prob).mean()


def mdn_mixture_mean(pi_logits, mu):
    """Return E[x] under mixture; shape [B, L, 3]."""
    weights = F.softmax(pi_logits, dim=-1).unsqueeze(-1)  # [B, L, K, 1]
    return (weights * mu).sum(dim=2)


def mdn_total_uncertainty(pi_logits, mu, sigma):
    """
    Total predictive std-dev per axis from MDN.
    Returns [B, L, 3].
    """
    weights = F.softmax(pi_logits, dim=-1).unsqueeze(-1)  # [B, L, K, 1]
    mean = (weights * mu).sum(dim=2, keepdim=True)  # [B, L, 1, 3]
    second_moment = (weights * (sigma ** 2 + mu ** 2)).sum(dim=2)
    var = torch.clamp(second_moment - mean.squeeze(2) ** 2, min=1e-8)
    return torch.sqrt(var)


def mdn_best_mode_prediction(pi_logits, mu):
    """Pick mean of max-pi component; returns [B, L, 3]."""
    best_idx = pi_logits.argmax(dim=-1)  # [B, L]
    gather_idx = best_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, mu.size(-1))
    best_mu = mu.gather(dim=2, index=gather_idx).squeeze(2)
    return best_mu


def mdn_pi_entropy(pi_logits):
    """Shannon entropy of mixture weights per prediction; returns [B, L]."""
    pi = F.softmax(pi_logits, dim=-1)
    return -(pi * torch.log(pi + 1e-8)).sum(dim=-1)


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    cfg = ModelConfig()
    model = PlayerPredictionModel(cfg)
    total = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total:,}")

    # Dummy forward pass
    B, T, L = 4, 20, 4
    pi, mu, sigma = model(
        floor_maps=torch.randn(B, T, 15, 15),
        ceil_maps=torch.randn(B, T, 15, 15),
        poi_maps=torch.randint(0, 20, (B, T, 15, 15)),
        scalar_features=torch.randn(B, T, 25),
        main_hand=torch.randint(0, 16, (B, T)),
        off_hand=torch.randint(0, 16, (B, T)),
        y_horizon=torch.randint(1, 16, (B, L)),
        game_mode=torch.randint(0, 8, (B,)),
    )
    print(f"pi shape: {pi.shape}, mu shape: {mu.shape}, sigma shape: {sigma.shape}")

    target = torch.randn(B, L, 3)
    loss = mdn_nll_loss(pi, mu, sigma, target)
    print(f"Loss: {loss.item():.4f}")
