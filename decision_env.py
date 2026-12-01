"""
Offline RL Bow-Shot Decision Environment & Solver-Agnostic Ballistic Geometry.

Implements:
  - Exact Minecraft vanilla full-bow ballistics (v0=3.0 b/tick, drag=0.99, g=0.05 b/tick^2)
    yielding realistic solver-agnostic (delta_t_impact, ray_dir) pairs from static neighbor shooters
  - Exact local->world inverse rotation of MTR trajectories and (sigma_x, sigma_z, rho_xz) covariances
  - Canonical yaw-invariant ray frame (u_h, u_v, r_hat) + analytical 6-mode Gaussian hitbox integral
  - Exact Kay-Kajiya 3D AABB ray-hitbox evaluation against interpolated 20 Hz Ground Truth
  - Vectorized RL environment (`BowDecisionVecEnv`) with:
      * 4 Hz (0.25 s/step) decision cadence & sliding window of H=8 prediction snapshots (2.0 s)
      * Auto-Draw 1.0 s cooldown (4 steps) with hard action masking
      * Regime-switch simulation after 1st shot (unaware -> real post-arrow dodging sequence)
      * >= 35% episodes starting directly inside post-arrow sequences (flying arrow <= 6 bl within 5 s)
      * Preference-conditioned reward: +1.0 hit, -miss_penalty miss (varied in [0.0, 0.3]), 0.0 wait
"""

from __future__ import annotations

import dataclasses
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from data_pipeline import FUTURE_DT_SEC, rotate_xz


# ============================================================================
# Constants
# ============================================================================

STEP_DT_SEC = 0.25
STEP_TICKS = 5
TICK_RATE = 20
COOLDOWN_STEPS = 4          # 1.00 s full bow draw at 4 Hz
HIST_LEN = 8                # last 8 prediction snapshots (2.0 s)
NUM_MODES = 6
HITBOX_HALF_EXTENTS = (0.3, 0.8, 0.3)  # 0.6 x 1.6 x 0.6 blocks centered at feet + (0, 0.8, 0)

STEP_CTX_DIM = 16
MODE_FEAT_DIM = 15
GLOBAL_STATE_DIM = 14
NUM_ACTIONS = 7             # 0=WAIT, 1..6=SHOOT(Mode 0..5)

# Vanilla full-charge bow physics: v0 = 3.0 b/tick = 60 b/s, drag = 0.99, gravity = -0.05 b/tick^2
BOW_V0_TICK = 3.0
BOW_DRAG = 0.99
BOW_GRAVITY_TICK = 0.05
MIN_IMPACT_DT = 0.10        # 2 ticks
MAX_IMPACT_DT = 4.00        # 80 ticks
SHORT_IMPACT_DT_MAX = 1.30
_MAX_BOW_TICKS = 85

_S_TABLE = np.zeros(_MAX_BOW_TICKS + 1, dtype=np.float64)
_G_TABLE = np.zeros(_MAX_BOW_TICKS + 1, dtype=np.float64)
_DRAG_POW = np.ones(_MAX_BOW_TICKS + 1, dtype=np.float64)
for _n in range(1, _MAX_BOW_TICKS + 1):
    _S_TABLE[_n] = _S_TABLE[_n - 1] + _DRAG_POW[_n - 1]
    _G_TABLE[_n] = _G_TABLE[_n - 1] + BOW_GRAVITY_TICK * _S_TABLE[_n - 1]
    _DRAG_POW[_n] = _DRAG_POW[_n - 1] * BOW_DRAG

_INV_SQRT2 = 1.0 / math.sqrt(2.0)


# ============================================================================
# Physics, Coordinate Transforms & Analytic Hitbox Integral
# ============================================================================

def solve_full_bow_ray_and_dt(
    shooter_pos: np.ndarray,
    target_pos: np.ndarray,
    min_dt: float = MIN_IMPACT_DT,
    max_dt: float = MAX_IMPACT_DT,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Solve vanilla Minecraft full-bow flight time and impact ray direction for arbitrary
    [..., 3] shooter/target feet coordinates (eye at +1.62, hitbox center at +0.80).

    Returns:
        delta_t: [...] float32 impact flight time in seconds
        ray_dir: [..., 3] float32 unit impact ray direction (pointing from shooter toward target)
        valid:   [...] bool mask (reachable with v0=3.0 b/tick inside [min_dt, max_dt])
    """
    sp = np.asarray(shooter_pos, dtype=np.float64)
    tp = np.asarray(target_pos, dtype=np.float64)
    lead_shape = np.broadcast_shapes(sp.shape[:-1], tp.shape[:-1])
    sp = np.broadcast_to(sp, lead_shape + (3,))
    tp = np.broadcast_to(tp, lead_shape + (3,))

    dx = tp[..., 0] - sp[..., 0]
    dy = (tp[..., 1] + 0.80) - (sp[..., 1] + 1.62)
    dz = tp[..., 2] - sp[..., 2]

    n_min = max(1, int(math.floor(min_dt * TICK_RATE)))
    n_max = min(_MAX_BOW_TICKS, int(math.ceil(max_dt * TICK_RATE)))
    n_grid = np.arange(1, n_max + 1, dtype=np.int64)  # 1 .. n_max
    s_vals = _S_TABLE[n_grid]                         # [M]
    g_vals = _G_TABLE[n_grid]                         # [M]

    bshape = (1,) * len(lead_shape) + (len(n_grid),)
    s_b = s_vals.reshape(bshape)
    g_b = g_vals.reshape(bshape)

    vx0 = dx[..., None] / s_b
    vy0 = (dy[..., None] + g_b) / s_b
    vz0 = dz[..., None] / s_b
    spd = np.sqrt(vx0 * vx0 + vy0 * vy0 + vz0 * vz0)  # [..., M]

    # Restrict search to n >= n_min
    min_idx = n_min - 1
    feasible = np.zeros_like(spd, dtype=bool)
    feasible[..., min_idx:] = spd[..., min_idx:] <= BOW_V0_TICK
    has_hit = np.any(feasible, axis=-1)
    first_idx = np.argmax(feasible, axis=-1)  # index in 0..M-1

    # Linear interpolation between first_idx - 1 and first_idx when speed crosses BOW_V0_TICK
    flat_n = int(np.prod(lead_shape)) if lead_shape else 1
    spd_flat = spd.reshape(flat_n, len(n_grid))
    dx_flat = dx.reshape(flat_n)
    dy_flat = dy.reshape(flat_n)
    dz_flat = dz.reshape(flat_n)
    fi_flat = first_idx.reshape(flat_n)
    hit_flat = has_hit.reshape(flat_n)

    delta_t_out = np.zeros(flat_n, dtype=np.float32)
    ray_out = np.zeros((flat_n, 3), dtype=np.float32)
    valid_out = np.zeros(flat_n, dtype=bool)

    idx_ar = np.flatnonzero(hit_flat)
    if len(idx_ar) > 0:
        fi = fi_flat[idx_ar]
        n_exact = n_grid[fi].astype(np.float64)
        can_interp = fi > 0
        if np.any(can_interp):
            ii = idx_ar[can_interp]
            f1 = fi[can_interp]
            s_hi = spd_flat[ii, f1]
            s_lo = spd_flat[ii, f1 - 1]
            denom = s_lo - s_hi
            alpha = np.where(denom > 1e-9, (s_lo - BOW_V0_TICK) / np.maximum(denom, 1e-9), 1.0)
            alpha = np.clip(alpha, 0.0, 1.0)
            n_exact[can_interp] = (n_grid[f1 - 1] + alpha)

        dt_sec = n_exact / float(TICK_RATE)
        n0 = np.clip(np.floor(n_exact).astype(np.int64), 1, n_max - 1)
        frac = np.clip(n_exact - n0, 0.0, 1.0)
        s_ex = (1.0 - frac) * _S_TABLE[n0] + frac * _S_TABLE[n0 + 1]
        g_ex = (1.0 - frac) * _G_TABLE[n0] + frac * _G_TABLE[n0 + 1]
        dp_ex = (1.0 - frac) * _DRAG_POW[n0] + frac * _DRAG_POW[n0 + 1]

        vx_s = dx_flat[idx_ar] / s_ex
        vy_s = (dy_flat[idx_ar] + g_ex) / s_ex
        vz_s = dz_flat[idx_ar] / s_ex

        vix = dp_ex * vx_s
        viy = dp_ex * vy_s - BOW_GRAVITY_TICK * s_ex
        viz = dp_ex * vz_s
        vnorm = np.sqrt(vix * vix + viy * viy + viz * viz).clip(min=1e-8)

        in_range = (dt_sec >= min_dt - 1e-4) & (dt_sec <= max_dt + 1e-4)
        delta_t_out[idx_ar] = np.clip(dt_sec, min_dt, max_dt).astype(np.float32)
        ray_out[idx_ar, 0] = (vix / vnorm).astype(np.float32)
        ray_out[idx_ar, 1] = (viy / vnorm).astype(np.float32)
        ray_out[idx_ar, 2] = (viz / vnorm).astype(np.float32)
        valid_out[idx_ar] = in_range

    return (
        delta_t_out.reshape(lead_shape),
        ray_out.reshape(lead_shape + (3,)),
        valid_out.reshape(lead_shape),
    )


def rotate_mtr_to_world(
    trajs_local: np.ndarray,
    sigmas_local: np.ndarray,
    rhos_local: np.ndarray,
    anchor_yaw: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact inverse rotation from anchor-yaw local coordinates to world coordinates
    for predicted trajectories and bivariate-XZ+Y Gaussian parameters.

    Args:
        trajs_local:  [..., K, T, 3]
        sigmas_local: [..., K, T, 3]
        rhos_local:   [..., K, T]
        anchor_yaw:   [...] radians (broadcastable to leading dims)
    """
    ay = np.asarray(anchor_yaw, dtype=np.float64)
    lead = np.asarray(trajs_local).shape[:-3]
    ay_b = np.broadcast_to(ay, lead)[..., None, None]

    lx = trajs_local[..., 0].astype(np.float64)
    ly = trajs_local[..., 1].astype(np.float64)
    lz = trajs_local[..., 2].astype(np.float64)
    wx, wz = rotate_xz(lx, lz, -ay_b)
    trajs_world = np.stack([wx, ly, wz], axis=-1).astype(np.float32)

    # Rotate 2x2 XZ covariance: Sigma_w = R(+ay) @ Sigma_l @ R(+ay)^T
    c = np.cos(ay_b)
    s = np.sin(ay_b)
    sx = np.maximum(sigmas_local[..., 0].astype(np.float64), 1e-4)
    sy = np.maximum(sigmas_local[..., 1].astype(np.float64), 1e-4)
    sz = np.maximum(sigmas_local[..., 2].astype(np.float64), 1e-4)
    rho = np.clip(rhos_local.astype(np.float64), -0.999, 0.999)

    a = sx * sx
    d = sz * sz
    b = rho * sx * sz
    var_wx = c * c * a - 2.0 * c * s * b + s * s * d
    var_wz = s * s * a + 2.0 * c * s * b + c * c * d
    cov_wxz = c * s * (a - d) + (c * c - s * s) * b

    sx_w = np.sqrt(np.maximum(var_wx, 1e-8))
    sz_w = np.sqrt(np.maximum(var_wz, 1e-8))
    rho_w = np.clip(cov_wxz / (sx_w * sz_w), -0.999, 0.999)
    sigmas_world = np.stack([sx_w, sy, sz_w], axis=-1).astype(np.float32)
    return trajs_world, sigmas_world, rho_w.astype(np.float32)


def interp_mtr_at_dt(
    trajs: np.ndarray,    # [..., K, 22, 3]
    sigmas: np.ndarray,   # [..., K, 22, 3]
    rhos: np.ndarray,     # [..., K, 22]
    dt_sec: np.ndarray,   # [...] scalar or matching leading dims
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Linearly interpolate 22-waypoint MTR outputs at continuous impact horizon `dt_sec`."""
    dt_arr = np.clip(np.asarray(dt_sec, dtype=np.float32), float(FUTURE_DT_SEC[0]), float(FUTURE_DT_SEC[-1]))
    lead = trajs.shape[:-3]
    dt_b = np.broadcast_to(dt_arr, lead)
    flat_n = int(np.prod(lead)) if lead else 1

    tr_f = trajs.reshape(flat_n, NUM_MODES, len(FUTURE_DT_SEC), 3)
    sg_f = sigmas.reshape(flat_n, NUM_MODES, len(FUTURE_DT_SEC), 3)
    rh_f = rhos.reshape(flat_n, NUM_MODES, len(FUTURE_DT_SEC))
    dt_f = dt_b.reshape(flat_n)

    hi = np.searchsorted(FUTURE_DT_SEC, dt_f, side="right")
    hi = np.clip(hi, 1, len(FUTURE_DT_SEC) - 1)
    lo = hi - 1
    t_lo = FUTURE_DT_SEC[lo]
    t_hi = FUTURE_DT_SEC[hi]
    alpha = ((dt_f - t_lo) / np.maximum(t_hi - t_lo, 1e-6)).reshape(flat_n, 1, 1)

    ar = np.arange(flat_n)
    mu = (1.0 - alpha) * tr_f[ar, :, lo, :] + alpha * tr_f[ar, :, hi, :]
    sig = (1.0 - alpha) * sg_f[ar, :, lo, :] + alpha * sg_f[ar, :, hi, :]
    rho = (1.0 - alpha[..., 0]) * rh_f[ar, :, lo] + alpha[..., 0] * rh_f[ar, :, hi]

    return (
        mu.reshape(lead + (NUM_MODES, 3)).astype(np.float32),
        sig.reshape(lead + (NUM_MODES, 3)).astype(np.float32),
        rho.reshape(lead + (NUM_MODES,)).astype(np.float32),
    )


def build_ray_basis_torch(ray_dir: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Canonical yaw-invariant orthonormal basis (u_h, u_v, r_hat) for `ray_dir` [..., 3].
      - u_h: horizontal lateral axis (zero Y except when ray is nearly vertical)
      - u_v: vertical-plane axis orthogonal to u_h and r_hat (oriented with u_v.y >= 0)
    """
    r_hat = ray_dir / torch.linalg.norm(ray_dir, dim=-1, keepdim=True).clamp(min=1e-6)
    up = torch.zeros_like(r_hat)
    up[..., 1] = 1.0
    alt = torch.zeros_like(r_hat)
    alt[..., 0] = 1.0
    near_vert = r_hat[..., 1].abs().unsqueeze(-1) > 0.99
    ref = torch.where(near_vert, alt, up)

    u_h = torch.linalg.cross(r_hat, ref, dim=-1)
    u_h = u_h / torch.linalg.norm(u_h, dim=-1, keepdim=True).clamp(min=1e-6)
    u_v = torch.linalg.cross(u_h, r_hat, dim=-1)
    u_v = u_v / torch.linalg.norm(u_v, dim=-1, keepdim=True).clamp(min=1e-6)
    return u_h, u_v, r_hat


def project_modes_to_ray_frame_torch(
    mu_rel: torch.Tensor,   # [B, H, K, 3]
    sig: torch.Tensor,      # [B, H, K, 3]
    rho: torch.Tensor,      # [B, H, K]
    pi: torch.Tensor,       # [B, H, K]
    ray_dir: torch.Tensor,  # [B, 3]
) -> Dict[str, torch.Tensor]:
    """
    Project K Gaussian modes across H history snapshots onto canonical ray plane (u_h, u_v, r_hat)
    and compute analytical 6-mode Gaussian mixture hit probabilities over a hitbox aimed at each mode.
    """
    B, H, K, _ = mu_rel.shape
    u_h, u_v, r_hat = build_ray_basis_torch(ray_dir)  # [B, 3]
    P = torch.stack([u_h, u_v, r_hat], dim=1)         # [B, 3, 3] (rows = basis axes)
    P_exp = P.unsqueeze(1).unsqueeze(1)               # [B, 1, 1, 3, 3]

    c_all = torch.matmul(P_exp, mu_rel.unsqueeze(-1)).squeeze(-1)  # [B, H, K, 3] -> (c_h, c_v, c_r)
    c_h = c_all[..., 0]
    c_v = c_all[..., 1]
    c_r = c_all[..., 2]

    sx = sig[..., 0].clamp(min=0.05)
    sy = sig[..., 1].clamp(min=0.05)
    sz = sig[..., 2].clamp(min=0.05)
    rho_c = rho.clamp(-0.98, 0.98)

    Sigma = torch.zeros(B, H, K, 3, 3, device=mu_rel.device, dtype=mu_rel.dtype)
    Sigma[..., 0, 0] = sx * sx
    Sigma[..., 1, 1] = sy * sy
    Sigma[..., 2, 2] = sz * sz
    cov_xz = rho_c * sx * sz
    Sigma[..., 0, 2] = cov_xz
    Sigma[..., 2, 0] = cov_xz

    Sig_ray = torch.matmul(torch.matmul(P_exp, Sigma), P_exp.transpose(-1, -2))  # [B, H, K, 3, 3]
    sig_h = Sig_ray[..., 0, 0].clamp(min=2.5e-3).sqrt()
    sig_v = Sig_ray[..., 1, 1].clamp(min=2.5e-3).sqrt()
    sig_r = Sig_ray[..., 2, 2].clamp(min=2.5e-3).sqrt()
    rho_hv = (Sig_ray[..., 0, 1] / (sig_h * sig_v).clamp(min=1e-6)).clamp(-0.98, 0.98)

    # Effective hitbox half-height seen along ray elevation r_y
    half_h = 0.30
    horiz_c = (1.0 - r_hat[:, 1] * r_hat[:, 1]).clamp(min=0.0).sqrt()
    half_v = (0.80 * horiz_c + 0.30 * r_hat[:, 1].abs()).view(B, 1, 1, 1)

    # Evaluate exact separable 2D rectangle integral for candidate k under all K components m
    dh = c_h.unsqueeze(3) - c_h.unsqueeze(2)  # [B, H, K_cand, K_comp]
    dv = c_v.unsqueeze(3) - c_v.unsqueeze(2)
    inv_sh = (_INV_SQRT2 / sig_h).unsqueeze(2)
    inv_sv = (_INV_SQRT2 / sig_v).unsqueeze(2)

    p_h = 0.5 * (torch.erf((dh + half_h) * inv_sh) - torch.erf((dh - half_h) * inv_sh))
    p_v = 0.5 * (torch.erf((dv + half_v) * inv_sv) - torch.erf((dv - half_v) * inv_sv))
    comp_hit = p_h * p_v  # [B, H, K_cand, K_comp]
    analytic_p_hit = (pi.unsqueeze(2) * comp_hit).sum(dim=-1).clamp(0.0, 1.0)  # [B, H, K]

    return {
        "c_h": c_h,
        "c_v": c_v,
        "c_r": c_r,
        "sig_h": sig_h,
        "sig_v": sig_v,
        "sig_r": sig_r,
        "rho_hv": rho_hv,
        "analytic_p_hit": analytic_p_hit,
    }


def ray_hits_hitbox_batch_np(
    gt_feet: np.ndarray,    # [B, 3]
    pred_feet: np.ndarray,  # [B, K, 3]
    ray_dir: np.ndarray,    # [B, 3]
    half_extents: Tuple[float, float, float] = HITBOX_HALF_EXTENTS,
) -> np.ndarray:
    """Vectorized Kay-Kajiya 3D slab AABB hit test across [B, K] mode candidates."""
    r = ray_dir.astype(np.float64)
    norm = np.linalg.norm(r, axis=-1, keepdims=True).clip(min=1e-12)
    r = r / norm  # [B, 3]

    d = (gt_feet[:, None, :] - pred_feet).astype(np.float64)  # [B, K, 3]
    B, K, _ = d.shape
    tmin = np.full((B, K), -np.inf, dtype=np.float64)
    tmax = np.full((B, K), np.inf, dtype=np.float64)
    valid = np.ones((B, K), dtype=bool)

    for axis in range(3):
        ri = r[:, axis][:, None]  # [B, 1]
        di = d[:, :, axis]        # [B, K]
        hi = half_extents[axis]
        zero_r = np.abs(ri) < 1e-9
        valid &= np.where(zero_r, np.abs(di) <= hi, True)
        safe_r = np.where(zero_r, 1.0, ri)
        t1 = (di - hi) / safe_r
        t2 = (di + hi) / safe_r
        lo = np.minimum(t1, t2)
        hi_t = np.maximum(t1, t2)
        tmin = np.where(zero_r, tmin, np.maximum(tmin, lo))
        tmax = np.where(zero_r, tmax, np.minimum(tmax, hi_t))

    return valid & (tmin <= tmax)


# ============================================================================
# Vectorized Offline-RL Environment
# ============================================================================

@dataclasses.dataclass
class EnvConfig:
    hist_len: int = HIST_LEN
    cooldown_steps: int = COOLDOWN_STEPS
    max_ep_steps: int = 48                 # 12.0 s @ 4 Hz
    min_ep_steps_left: int = 12            # >= 3.0 s remaining frames on start/switch
    post_arrow_ep_frac: float = 0.35       # >= 30% direct post-arrow episodes (target 35%)
    short_dt_prob: float = 0.80            # ~80% in [0.1, 1.3] s, ~20% in (1.3, 4.0] s
    miss_penalty_min: float = 0.0
    miss_penalty_max: float = 0.3
    zero_penalty_prob: float = 0.15        # ensure crisp coverage of exact 0.0 during training
    fixed_miss_penalty: Optional[float] = None
    switch_window_ticks: int = 15          # <= 0.75 s after real arrow for post-shot regime switch
    start_post_arrow_max_ticks: int = 100  # <= 5.0 s after real arrow for direct post-arrow start


class BowDecisionVecEnv:
    """
    Fast vectorized Offline-RL environment running `num_envs` parallel Minecraft bow
    decision episodes backed by `precompute_decision_data.py` cache `.npz`.
    """

    def __init__(
        self,
        cache_path: str,
        num_envs: int = 256,
        cfg: Optional[EnvConfig] = None,
        seed: int = 42,
    ):
        self.cfg = cfg or EnvConfig()
        self.num_envs = int(num_envs)
        self.rng = np.random.default_rng(seed)

        raw = np.load(cache_path)
        self.frame_pos = np.asarray(raw["frame_pos"], dtype=np.float32)               # [N_f, 3]
        self.frame_tick = np.asarray(raw["frame_tick"], dtype=np.int64)               # [N_f]
        self.frame_trajs = np.asarray(raw["frame_trajs"], dtype=np.float16)           # [N_f, 6, 22, 3]
        self.frame_sigmas = np.asarray(raw["frame_sigmas"], dtype=np.float16)         # [N_f, 6, 22, 3]
        self.frame_rhos = np.asarray(raw["frame_rhos"], dtype=np.float16)             # [N_f, 6, 22]
        self.frame_probs = np.asarray(raw["frame_probs"], dtype=np.float16)           # [N_f, 6]
        self.frame_beh = np.asarray(raw["frame_beh"], dtype=np.float16)               # [N_f, 6]
        self.frame_last_arrow_ticks = np.asarray(raw["frame_last_arrow_ticks"], dtype=np.int16)
        self.frame_arrows_10s = np.asarray(raw["frame_arrows_10s"], dtype=np.uint8)
        self.track_frame_starts = np.asarray(raw["track_frame_starts"], dtype=np.int64)

        self.gt_pos = np.asarray(raw["gt_pos"], dtype=np.float32)                     # [N_gt, 3]
        self.gt_tick = np.asarray(raw["gt_tick"], dtype=np.int64)                     # [N_gt]
        self.track_gt_starts = np.asarray(raw["track_gt_starts"], dtype=np.int64)

        self.shooter_pos_pool = np.asarray(raw["shooter_pos"], dtype=np.float32)      # [N_sh, 3]
        self.shooter_frame_idx = np.asarray(raw["shooter_frame_idx"], dtype=np.int32)
        self.shooter_dt_bucket = np.asarray(raw["shooter_dt_bucket"], dtype=np.uint8)
        self.track_shooter_starts = np.asarray(raw["track_shooter_starts"], dtype=np.int64)
        raw.close()

        self.num_tracks = len(self.track_frame_starts) - 1
        # Map every global frame idx -> its track index in O(1)
        track_lens = np.diff(self.track_frame_starts)
        self.frame_to_track = np.repeat(np.arange(self.num_tracks, dtype=np.int32), track_lens)

        self._build_sampling_pools()
        self._init_env_state()

    def _build_sampling_pools(self) -> None:
        """Index candidate (track_id, start_frame, shooter_pos, bucket) tuples per regime & range."""
        n_sh = len(self.shooter_frame_idx)
        sh_tracks = self.frame_to_track[self.shooter_frame_idx]
        tr_ends = self.track_frame_starts[sh_tracks + 1]
        rem_frames = tr_ends - self.shooter_frame_idx
        last_arr = self.frame_last_arrow_ticks[self.shooter_frame_idx]
        arr_10s = self.frame_arrows_10s[self.shooter_frame_idx]

        enough_len = rem_frames >= self.cfg.min_ep_steps_left
        unaware_mask = enough_len & (arr_10s == 0) & (last_arr >= 200)
        post_mask = enough_len & (last_arr <= self.cfg.start_post_arrow_max_ticks)
        switch_mask = enough_len & (last_arr <= self.cfg.switch_window_ticks)
        if not np.any(switch_mask):
            switch_mask = enough_len & (last_arr <= 40)
        if not np.any(switch_mask):
            switch_mask = post_mask

        self.pools: Dict[Tuple[str, int], np.ndarray] = {}
        for bucket in (0, 1):
            b_mask = self.shooter_dt_bucket == bucket
            self.pools[("unaware", bucket)] = np.flatnonzero(unaware_mask & b_mask)
            self.pools[("post", bucket)] = np.flatnonzero(post_mask & b_mask)
            self.pools[("switch", bucket)] = np.flatnonzero(switch_mask & b_mask)

        # Safe fallbacks if any bucket in small caches (e.g. unit tests or sparse test slice) is empty
        all_valid = np.flatnonzero(enough_len)
        if len(all_valid) == 0:
            all_valid = np.arange(n_sh, dtype=np.int64)
        for regime, mask in (("unaware", unaware_mask), ("post", post_mask), ("switch", switch_mask)):
            any_reg = np.flatnonzero(mask)
            if len(any_reg) == 0:
                any_reg = all_valid
            for bucket in (0, 1):
                if len(self.pools[(regime, bucket)]) == 0:
                    b_only = np.flatnonzero((self.shooter_dt_bucket == bucket) & enough_len)
                    self.pools[(regime, bucket)] = b_only if len(b_only) > 0 else any_reg

    def _init_env_state(self) -> None:
        B = self.num_envs
        self.env_track = np.zeros(B, dtype=np.int32)
        self.env_frame = np.zeros(B, dtype=np.int64)
        self.env_shooter_pos = np.zeros((B, 3), dtype=np.float32)
        self.env_bucket = np.zeros(B, dtype=np.int8)
        self.env_step = np.zeros(B, dtype=np.int32)
        self.env_cooldown = np.zeros(B, dtype=np.int32)
        self.env_in_post_arrow = np.zeros(B, dtype=bool)
        self.env_started_post = np.zeros(B, dtype=bool)
        self.env_switched = np.zeros(B, dtype=bool)
        self.env_base_replay_arr = np.zeros(B, dtype=np.int32)
        self.env_switch_ep_time = np.zeros(B, dtype=np.float32)
        self.env_miss_penalty = np.zeros(B, dtype=np.float32)

        # Up to 32 own-shot timestamps (seconds since episode start), initialized with -1e6
        self.max_own_shots = 32
        self.env_own_shot_times = np.full((B, self.max_own_shots), -1e6, dtype=np.float32)
        self.env_own_shot_cnt = np.zeros(B, dtype=np.int32)

        # Episode summary accumulators
        self.ep_hits = np.zeros(B, dtype=np.int32)
        self.ep_shots = np.zeros(B, dtype=np.int32)
        self.ep_reward = np.zeros(B, dtype=np.float32)
        self.ep_first_shot_done = np.zeros(B, dtype=bool)
        self.ep_first_shot_hit = np.zeros(B, dtype=bool)
        self.ep_first_shot_unaware = np.zeros(B, dtype=bool)

        # Cache per-step ground-truth mode hits and analytic p_hit so step() matches get_obs() identically
        self._cur_gt_hits = np.zeros((B, NUM_MODES), dtype=np.float32)
        self._cur_valid = np.ones(B, dtype=bool)
        self._cur_delta_t = np.zeros(B, dtype=np.float32)
        self._cur_ray_dir = np.zeros((B, 3), dtype=np.float32)
        self._cur_analytic_p = np.zeros((B, NUM_MODES), dtype=np.float32)

        self.reset_all()

    def _sample_miss_penalty(self, n: int) -> np.ndarray:
        if self.cfg.fixed_miss_penalty is not None:
            return np.full(n, float(self.cfg.fixed_miss_penalty), dtype=np.float32)
        u = self.rng.random(n)
        vals = self.rng.uniform(self.cfg.miss_penalty_min, self.cfg.miss_penalty_max, size=n).astype(np.float32)
        vals[u < self.cfg.zero_penalty_prob] = 0.0
        return vals

    def _reset_indices(self, env_ids: np.ndarray) -> None:
        m = len(env_ids)
        if m == 0:
            return
        buckets = (self.rng.random(m) >= self.cfg.short_dt_prob).astype(np.int8)
        start_post = self.rng.random(m) < self.cfg.post_arrow_ep_frac
        penalties = self._sample_miss_penalty(m)

        for idx_i, eid in enumerate(env_ids):
            b = int(buckets[idx_i])
            is_pa = bool(start_post[idx_i])
            pool = self.pools[("post" if is_pa else "unaware", b)]
            sh_idx = int(pool[int(self.rng.integers(0, len(pool)))])

            f0 = int(self.shooter_frame_idx[sh_idx])
            tr_id = int(self.frame_to_track[f0])
            self.env_track[eid] = tr_id
            self.env_frame[eid] = f0
            self.env_shooter_pos[eid] = self.shooter_pos_pool[sh_idx]
            self.env_bucket[eid] = b
            self.env_step[eid] = 0
            self.env_cooldown[eid] = 0
            self.env_in_post_arrow[eid] = is_pa
            self.env_started_post[eid] = is_pa
            self.env_switched[eid] = False
            self.env_base_replay_arr[eid] = 0
            self.env_switch_ep_time[eid] = 0.0
            self.env_miss_penalty[eid] = penalties[idx_i]

            self.env_own_shot_times[eid] = -1e6
            self.env_own_shot_cnt[eid] = 0
            self.ep_hits[eid] = 0
            self.ep_shots[eid] = 0
            self.ep_reward[eid] = 0.0
            self.ep_first_shot_done[eid] = False
            self.ep_first_shot_hit[eid] = False
            self.ep_first_shot_unaware[eid] = not is_pa

    def reset_all(self, fixed_miss_penalty: Optional[float] = None) -> Dict[str, torch.Tensor]:
        if fixed_miss_penalty is not None:
            self.cfg.fixed_miss_penalty = float(fixed_miss_penalty)
        self._reset_indices(np.arange(self.num_envs, dtype=np.int64))
        return self.get_obs()

    def _switch_to_post_arrow(self, eid: int) -> None:
        b = int(self.env_bucket[eid])
        pool = self.pools[("switch", b)]
        sh_idx = int(pool[int(self.rng.integers(0, len(pool)))])
        f_pa = int(self.shooter_frame_idx[sh_idx])
        tr_id = int(self.frame_to_track[f_pa])

        self.env_track[eid] = tr_id
        self.env_frame[eid] = f_pa
        self.env_shooter_pos[eid] = self.shooter_pos_pool[sh_idx]
        self.env_in_post_arrow[eid] = True
        self.env_switched[eid] = True
        self.env_base_replay_arr[eid] = int(self.frame_arrows_10s[f_pa])
        self.env_switch_ep_time[eid] = float(self.env_step[eid]) * STEP_DT_SEC

    def _lookup_gt_pos_at_tick(self, track_ids: np.ndarray, target_ticks: np.ndarray) -> np.ndarray:
        """Linearly interpolate exact 20 Hz GT feet pos at fractional `target_ticks`."""
        gt_starts = self.track_gt_starts[track_ids]
        gt_ends = self.track_gt_starts[track_ids + 1]
        t0_gt = self.gt_tick[gt_starts].astype(np.float64)
        rel = np.clip(target_ticks - t0_gt, 0.0, (gt_ends - gt_starts - 1).astype(np.float64))
        idx0 = gt_starts + np.floor(rel).astype(np.int64)
        idx1 = np.minimum(idx0 + 1, gt_ends - 1)
        frac = (rel - np.floor(rel)).astype(np.float32)[:, None]
        return (1.0 - frac) * self.gt_pos[idx0] + frac * self.gt_pos[idx1]

    def get_obs(self) -> Dict[str, torch.Tensor]:
        B = self.num_envs
        H = self.cfg.hist_len
        K = NUM_MODES

        f_cur = self.env_frame                             # [B]
        tr_starts = self.track_frame_starts[self.env_track]
        pos_cur = self.frame_pos[f_cur]                    # [B, 3]
        tick_cur = self.frame_tick[f_cur]                  # [B]

        # Current geometry (delta_t, ray_dir) from static shooter to target at t_0
        dt_now, ray_now, valid_now = solve_full_bow_ray_and_dt(self.env_shooter_pos, pos_cur)
        self._cur_delta_t = dt_now
        self._cur_ray_dir = ray_now
        self._cur_valid = valid_now

        # Gather H historical snapshot frame indices per env
        offs = np.arange(-(H - 1), 1, dtype=np.int64)[None, :]  # [1, H] = [-7..0]
        raw_hist = f_cur[:, None] + offs                        # [B, H]
        hist_valid_np = raw_hist >= tr_starts[:, None]
        # Only retain contiguous trailing snapshots matching ~4Hz steps
        safe_hist = np.maximum(raw_hist, tr_starts[:, None])
        hist_ticks = self.frame_tick[safe_hist]                 # [B, H]
        dt_ago_np = ((tick_cur[:, None] - hist_ticks).astype(np.float32)) / float(TICK_RATE)
        # Invalidate snapshots separated by gaps (> 2.6 s) so jumps don't pollute temporal window
        hist_valid_np &= (dt_ago_np >= -1e-4) & (dt_ago_np <= 2.6)
        hist_valid_np[:, -1] = True
        dt_ago_np = np.clip(dt_ago_np, 0.0, 2.6)

        # Anchor relative world pos of each snapshot to pos(t0)
        hist_pos = self.frame_pos[safe_hist]                    # [B, H, 3]
        pos_shift = hist_pos - pos_cur[:, None, :]              # [B, H, 3]

        # Query MTR snapshots at dt_query = min(dt_ago + delta_t_now, 5.0)
        dt_sum = dt_ago_np + dt_now[:, None]                    # [B, H]
        in_horizon = (dt_sum <= float(FUTURE_DT_SEC[-1]) + 1e-4).astype(np.float32)

        tr_h = self.frame_trajs[safe_hist].astype(np.float32)   # [B, H, K, 22, 3]
        sg_h = self.frame_sigmas[safe_hist].astype(np.float32)  # [B, H, K, 22, 3]
        rh_h = self.frame_rhos[safe_hist].astype(np.float32)    # [B, H, K, 22]
        mu_w, sig_w, rho_w = interp_mtr_at_dt(tr_h, sg_h, rh_h, dt_sum)  # [B, H, K, ...]

        # Predicted world impact pos relative to pos(t0)
        mu_rel_t0 = pos_shift[:, :, None, :] + mu_w             # [B, H, K, 3]
        pi_h = self.frame_probs[safe_hist].astype(np.float32)   # [B, H, K]
        beh_h = self.frame_beh[safe_hist].astype(np.float32)    # [B, H, 6]

        # Project modes onto canonical ray frame & compute exact analytical hitbox integrals
        mu_rel_t = torch.from_numpy(mu_rel_t0)
        sig_t = torch.from_numpy(sig_w)
        rho_t = torch.from_numpy(rho_w)
        pi_t = torch.from_numpy(pi_h)
        ray_t = torch.from_numpy(ray_now)
        proj = project_modes_to_ray_frame_torch(mu_rel_t, sig_t, rho_t, pi_t, ray_t)

        c_h = proj["c_h"]
        c_v = proj["c_v"]
        c_r = proj["c_r"]
        sig_h = proj["sig_h"]
        sig_v = proj["sig_v"]
        sig_r = proj["sig_r"]
        rho_hv = proj["rho_hv"]
        p_hit_a = proj["analytic_p_hit"]                        # [B, H, K]
        self._cur_analytic_p = p_hit_a[:, -1, :].numpy().copy()

        # Mixture centers per snapshot & at t0
        mix_ch = (pi_t * c_h).sum(dim=-1)                       # [B, H]
        mix_cv = (pi_t * c_v).sum(dim=-1)                       # [B, H]
        mix_mu_rel = (pi_t.unsqueeze(-1) * mu_rel_t).sum(dim=-2)  # [B, H, 3]
        drift_t0 = torch.linalg.norm(mix_mu_rel[:, -1:, :] - mix_mu_rel, dim=-1)  # [B, H]

        # Build mode_feats [B, H, K, 15]
        mix_ch_t0 = mix_ch[:, -1:].unsqueeze(-1)                # [B, 1, 1]
        mix_cv_t0 = mix_cv[:, -1:].unsqueeze(-1)
        hit_ratio_h = (0.30 / sig_h.clamp(min=0.05)).clamp(0.0, 3.0) / 3.0
        hit_ratio_v = (0.80 / sig_v.clamp(min=0.05)).clamp(0.0, 3.0) / 3.0
        off_ch = ((c_h - mix_ch.unsqueeze(-1)).abs() / sig_h.clamp(min=0.10)).clamp(0.0, 5.0) / 5.0
        off_cv = ((c_v - mix_cv.unsqueeze(-1)).abs() / sig_v.clamp(min=0.10)).clamp(0.0, 5.0) / 5.0

        mode_feats = torch.stack(
            [
                pi_t,
                (c_h / 5.0).clamp(-4.0, 4.0),
                (c_v / 5.0).clamp(-4.0, 4.0),
                (c_r / 5.0).clamp(-4.0, 4.0),
                (sig_h.clamp(0.05, 20.0) / 5.0),
                (sig_v.clamp(0.05, 20.0) / 5.0),
                rho_hv,
                p_hit_a,
                hit_ratio_h,
                hit_ratio_v,
                off_ch,
                off_cv,
                (sig_r.clamp(0.05, 20.0) / 5.0),
                ((c_h - mix_ch_t0) / 5.0).clamp(-4.0, 4.0),
                ((c_v - mix_cv_t0) / 5.0).clamp(-4.0, 4.0),
            ],
            dim=-1,
        )  # [B, H, 6, 15]

        # Build step_ctx [B, H, 16]
        u_h, u_v, r_hat = build_ray_basis_torch(ray_t)
        P = torch.stack([u_h, u_v, r_hat], dim=1)               # [B, 3, 3]
        pos_shift_ray = torch.matmul(P.unsqueeze(1), torch.from_numpy(pos_shift).unsqueeze(-1)).squeeze(-1) / 10.0

        ent = -(pi_t * torch.log(pi_t.clamp(min=1e-7))).sum(dim=-1) / math.log(float(K))
        p_hit_max_h = p_hit_a.max(dim=-1).values
        var_h = (pi_t * ((c_h - mix_ch.unsqueeze(-1)) ** 2)).sum(dim=-1).clamp(min=0.0).sqrt() / 5.0
        var_v = (pi_t * ((c_v - mix_cv.unsqueeze(-1)) ** 2)).sum(dim=-1).clamp(min=0.0).sqrt() / 5.0

        step_ctx = torch.cat(
            [
                torch.from_numpy(dt_ago_np / 2.0).unsqueeze(-1),
                torch.from_numpy(in_horizon).unsqueeze(-1),
                pos_shift_ray.clamp(-4.0, 4.0),
                torch.from_numpy(beh_h),
                ent.unsqueeze(-1),
                p_hit_max_h.unsqueeze(-1),
                var_h.unsqueeze(-1).clamp(0.0, 4.0),
                var_v.unsqueeze(-1).clamp(0.0, 4.0),
                (drift_t0 / 5.0).unsqueeze(-1).clamp(0.0, 4.0),
            ],
            dim=-1,
        )  # [B, H, 16]

        # Zero out padded snapshot slots cleanly
        hv_t = torch.from_numpy(hist_valid_np)
        mode_feats = torch.where(hv_t[:, :, None, None], mode_feats, torch.zeros_like(mode_feats))
        step_ctx = torch.where(hv_t[:, :, None], step_ctx, torch.zeros_like(step_ctx))

        # Arrow recency & count over last 10s (strictly live-observable quantities)
        ep_t_now = self.env_step.astype(np.float32) * STEP_DT_SEC
        age_own = ep_t_now[:, None] - self.env_own_shot_times
        own_arr_10s = np.sum((age_own > 1e-4) & (age_own <= 10.0), axis=1).astype(np.int32)
        has_own = self.env_own_shot_cnt > 0
        last_own_idx = np.clip(self.env_own_shot_cnt - 1, 0, self.max_own_shots - 1)
        t_since_own = np.where(
            has_own,
            np.clip(ep_t_now - self.env_own_shot_times[np.arange(B), last_own_idx], 0.0, 10.0),
            10.0,
        )

        replay_last_sec = np.clip(self.frame_last_arrow_ticks[f_cur].astype(np.float32) / float(TICK_RATE), 0.0, 10.0)
        replay_arr = self.frame_arrows_10s[f_cur].astype(np.int32)

        t_last_arr = np.full(B, 10.0, dtype=np.float32)
        arr_10s = np.zeros(B, dtype=np.float32)

        # Case 1: Unaware before first shot -> no arrows
        # Case 2: Started post-arrow -> combine replay arrows + own shots
        m_start_pa = self.env_started_post
        if np.any(m_start_pa):
            t_last_arr[m_start_pa] = np.minimum(replay_last_sec[m_start_pa], t_since_own[m_start_pa])
            arr_10s[m_start_pa] = (replay_arr[m_start_pa] + own_arr_10s[m_start_pa]).astype(np.float32)

        # Case 3: Switched after shot 1 -> shot 1 is the triggering arrow (avoid double-counting)
        m_sw = self.env_switched
        if np.any(m_sw):
            dt_since_sw = ep_t_now[m_sw] - self.env_switch_ep_time[m_sw]
            extra_r = np.where(
                dt_since_sw < 10.0,
                np.maximum(0, replay_arr[m_sw] - self.env_base_replay_arr[m_sw]),
                replay_arr[m_sw],
            )
            arr_10s[m_sw] = (own_arr_10s[m_sw] + extra_r).astype(np.float32)
            t_last_arr[m_sw] = np.where(
                extra_r > 0,
                np.minimum(t_since_own[m_sw], replay_last_sec[m_sw]),
                t_since_own[m_sw],
            )

        t_last_norm = np.log1p(t_last_arr / 0.5) / math.log1p(10.0 / 0.5)
        arr_10s_norm = np.minimum(arr_10s, 10.0) / 10.0
        has_been_shot = ((arr_10s > 0.0) | (t_last_arr < 9.99)).astype(np.float32)
        cd_norm = self.env_cooldown.astype(np.float32) / float(self.cfg.cooldown_steps)
        mp_raw = self.env_miss_penalty
        mp_scaled = mp_raw / 0.30
        dt_log = np.log1p(dt_now / 0.30) / math.log1p(MAX_IMPACT_DT / 0.30)
        horiz_r = np.sqrt(np.maximum(0.0, 1.0 - ray_now[:, 1] ** 2))
        max_p_t0 = self._cur_analytic_p.max(axis=-1)
        breakeven = mp_raw / (1.0 + mp_raw)
        be_margin = max_p_t0 - breakeven

        global_np = np.stack(
            [
                dt_now / MAX_IMPACT_DT,
                dt_log.astype(np.float32),
                ray_now[:, 0],
                ray_now[:, 1],
                ray_now[:, 2],
                horiz_r.astype(np.float32),
                t_last_norm.astype(np.float32),
                arr_10s_norm.astype(np.float32),
                has_been_shot,
                cd_norm,
                mp_scaled.astype(np.float32),
                mp_raw.astype(np.float32),
                max_p_t0.astype(np.float32),
                be_margin.astype(np.float32),
            ],
            axis=1,
        ).astype(np.float32)  # [B, 14]

        # Action mask: WAIT always allowed; SHOOT(0..5) allowed iff cooldown == 0 and valid shot
        can_shoot = (self.env_cooldown == 0) & valid_now
        action_mask_np = np.zeros((B, NUM_ACTIONS), dtype=bool)
        action_mask_np[:, 0] = True
        action_mask_np[:, 1:] = can_shoot[:, None]

        # Compute exact Kay-Kajiya GT hitbox hits for all 6 modes at t0 + delta_t
        pred_world_feet = pos_cur[:, None, :] + mu_w[:, -1, :, :]  # [B, 6, 3]
        gt_impact_tick = tick_cur.astype(np.float64) + dt_now.astype(np.float64) * float(TICK_RATE)
        gt_impact_feet = self._lookup_gt_pos_at_tick(self.env_track, gt_impact_tick)  # [B, 3]
        gt_hits = ray_hits_hitbox_batch_np(gt_impact_feet, pred_world_feet, ray_now)   # [B, 6]
        self._cur_gt_hits = gt_hits.astype(np.float32)

        return {
            "step_ctx": step_ctx,
            "mode_feats": mode_feats,
            "hist_valid": hv_t,
            "global_state": torch.from_numpy(global_np),
            "action_mask": torch.from_numpy(action_mask_np),
            "gt_mode_hits": torch.from_numpy(self._cur_gt_hits),
            "analytic_p_hit": torch.from_numpy(self._cur_analytic_p),
        }

    def step(
        self, actions: np.ndarray | torch.Tensor
    ) -> Tuple[Dict[str, torch.Tensor], np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
        """
        Advance all B parallel environments by 1 step (0.25 s).
        Returns: (next_obs, rewards [B], terminated [B], truncated [B], info)
        """
        if isinstance(actions, torch.Tensor):
            act = actions.detach().cpu().numpy().astype(np.int64)
        else:
            act = np.asarray(actions, dtype=np.int64)

        B = self.num_envs
        can_shoot = (self.env_cooldown == 0) & self._cur_valid
        act = np.where((act > 0) & (~can_shoot), 0, act)
        is_shoot = act > 0

        rewards = np.zeros(B, dtype=np.float32)
        shot_hits = np.zeros(B, dtype=bool)
        unaware_switch_ids: List[int] = []

        if np.any(is_shoot):
            sh_ids = np.flatnonzero(is_shoot)
            modes = act[sh_ids] - 1
            hits = self._cur_gt_hits[sh_ids, modes] > 0.5
            shot_hits[sh_ids] = hits
            rewards[sh_ids] = np.where(hits, 1.0, -self.env_miss_penalty[sh_ids]).astype(np.float32)

            ep_t_now = self.env_step[sh_ids].astype(np.float32) * STEP_DT_SEC
            for loc_i, eid in enumerate(sh_ids.tolist()):
                idx_s = min(int(self.env_own_shot_cnt[eid]), self.max_own_shots - 1)
                if self.env_own_shot_cnt[eid] >= self.max_own_shots:
                    self.env_own_shot_times[eid, :-1] = self.env_own_shot_times[eid, 1:]
                self.env_own_shot_times[eid, idx_s] = ep_t_now[loc_i]
                self.env_own_shot_cnt[eid] += 1

                self.ep_shots[eid] += 1
                self.ep_hits[eid] += int(hits[loc_i])
                self.ep_reward[eid] += float(rewards[sh_ids[loc_i]])
                if not self.ep_first_shot_done[eid]:
                    self.ep_first_shot_done[eid] = True
                    self.ep_first_shot_hit[eid] = bool(hits[loc_i])

                self.env_cooldown[eid] = self.cfg.cooldown_steps
                if not self.env_in_post_arrow[eid]:
                    unaware_switch_ids.append(eid)

        # Regime switch for episodes that just took their 1st shot while target was unaware
        for eid in unaware_switch_ids:
            self._switch_to_post_arrow(eid)

        # Advance time & bow draw cooldown
        self.env_step += 1
        self.env_cooldown = np.maximum(0, self.env_cooldown - 1)
        # Switched envs already landed cleanly on f_pa; others advance +1 frame along their track
        sw_mask = np.zeros(B, dtype=bool)
        if unaware_switch_ids:
            sw_mask[unaware_switch_ids] = True
        self.env_frame[~sw_mask] += 1

        # Check end-of-track, out-of-bow-range termination, and max_ep_steps truncation
        tr_ends = self.track_frame_starts[self.env_track + 1]
        at_track_end = self.env_frame >= tr_ends
        safe_f = np.minimum(self.env_frame, tr_ends - 1)
        _, _, next_valid = solve_full_bow_ray_and_dt(self.env_shooter_pos, self.frame_pos[safe_f])
        terminated = at_track_end | (~next_valid)
        truncated = (~terminated) & (self.env_step >= self.cfg.max_ep_steps)
        done = terminated | truncated

        finished_episodes: List[Dict[str, float]] = []
        if np.any(done):
            done_ids = np.flatnonzero(done)
            for eid in done_ids.tolist():
                ep_dur = max(STEP_DT_SEC, float(self.env_step[eid]) * STEP_DT_SEC)
                finished_episodes.append({
                    "hits": float(self.ep_hits[eid]),
                    "shots": float(self.ep_shots[eid]),
                    "reward": float(self.ep_reward[eid]),
                    "duration_sec": ep_dur,
                    "hits_per_sec": float(self.ep_hits[eid]) / ep_dur,
                    "shots_per_sec": float(self.ep_shots[eid]) / ep_dur,
                    "reward_per_sec": float(self.ep_reward[eid]) / ep_dur,
                    "miss_penalty": float(self.env_miss_penalty[eid]),
                    "started_post": float(self.env_started_post[eid]),
                    "bucket": float(self.env_bucket[eid]),
                    "first_shot_done": float(self.ep_first_shot_done[eid]),
                    "first_shot_hit": float(self.ep_first_shot_hit[eid]),
                    "first_shot_unaware": float(self.ep_first_shot_unaware[eid]),
                })
            # Clamp invalid frames before get_obs() only after saving finished stats -> auto-reset!
            self._reset_indices(done_ids)

        next_obs = self.get_obs()
        info = {
            "finished_episodes": finished_episodes,
            "shot_fired": is_shoot,
            "shot_hits": shot_hits,
        }
        return next_obs, rewards, terminated, truncated, info
