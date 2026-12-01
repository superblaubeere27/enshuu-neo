"""
20 Hz Multi-Scale Data Pipeline & k-Means Anchor Generator — Enshuu-Neo MTR

Consumes raw 20 Hz Parquet files produced by the Train Data Collector
(see TrainDataCollectorSpec.md) and produces sharded NPZ datasets matching
the MTR specification (new_spec.md), adapted for current collector data:

  - Input History (15 s -> 66 tokens):
      * Far range:  -15.0 s .. -2.5 s @ 2 Hz (every 10 ticks, 26 tokens)
      * Near range: -1.95 s ..  0.0 s @ 20 Hz (every 1 tick, 40 tokens)
      * Supports shorter histories (>= min_history_ticks) via padding mask.
  - Output Horizon (+5.0 s -> T = 22 waypoints):
      * 0.1 s .. 1.0 s: every 2 ticks (10 points)
      * 1.25 s .. 3.0 s: every 5 ticks (8 points)
      * 3.5 s .. 5.0 s: every 10 ticks (4 points)
  - Coordinate Frame:
      * Anchor origin at target's (posX, posY, posZ) at t_0, gravity = -Y.
      * Default: continuous ego-yaw frame at t_0 (matches collector's
        yaw-aligned 15x15 floor/ceil/poi maps).
      * Optional: discrete 90-degree rotation mode (--rotation-mode discrete_90)
        for future axis-aligned collector data.
  - Entities (up to N = 16):
      * Other players observed at the same tick + closest projectile/arrow
        (filtered to <= 64 blocks to eliminate sentinel/outlier distances),
        each with a 5-step (1.0 s @ 5 Hz) history.
  - Behavior Labels (5 derivable multi-label PvP events):
      * [jump_0.5s, strafe_flip_1s, attack_swing_1s, use_item_1s, retreat_1s]
  - k-Means Anchor Computation:
      * Fits K = 6 trajectory anchors [6, 22, 3] on the training split and
        saves them to `<output>/anchors.npy`.

Usage:
  python data_pipeline.py --data-dir ./train-data --gamemode 0 --output ./processed_mtr
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyarrow.dataset as ds
from tqdm import tqdm


# ============================================================================
# Spec Constants (20 Hz base)
# ============================================================================

TICK_RATE = 20

# Input history offsets in ticks relative to t_0 (chronological: oldest -> t_0)
# Far: -300, -290, ..., -50 (26 tokens: -15.0s .. -2.5s @ 2 Hz)
# Near: -39, -38, ..., -1, 0 (40 tokens: -1.95s .. 0.0s @ 20 Hz)
FAR_OFFSETS_TICKS = np.arange(-300, -40, 10, dtype=np.int32)   # 26
NEAR_OFFSETS_TICKS = np.arange(-39, 1, 1, dtype=np.int32)      # 40
HISTORY_OFFSETS_TICKS = np.concatenate([FAR_OFFSETS_TICKS, NEAR_OFFSETS_TICKS])  # 66
HISTORY_DT_SEC = (HISTORY_OFFSETS_TICKS / float(TICK_RATE)).astype(np.float32)   # [-15.0 .. 0.0]
NUM_HISTORY_TOKENS = len(HISTORY_OFFSETS_TICKS)  # 66

# Output future waypoint offsets in ticks relative to t_0 (T = 22, up to +5.0 s)
FUTURE_OFFSETS_TICKS = np.array(
    [2, 4, 6, 8, 10, 12, 14, 16, 18, 20,      # 0.10s .. 1.00s (10 pts @ 10 Hz)
     25, 30, 35, 40, 45, 50, 55, 60,          # 1.25s .. 3.00s (8 pts @ 4 Hz)
     70, 80, 90, 100],                        # 3.50s .. 5.00s (4 pts @ 2 Hz)
    dtype=np.int32,
)
FUTURE_DT_SEC = (FUTURE_OFFSETS_TICKS / float(TICK_RATE)).astype(np.float32)
NUM_FUTURE_WAYPOINTS = len(FUTURE_OFFSETS_TICKS)  # 22
MAX_FUTURE_TICK = int(FUTURE_OFFSETS_TICKS[-1])   # 100 ticks = 5.0 s

# Entity history offsets in ticks relative to t_0 (1.0 s @ 5 Hz = 5 steps)
ENTITY_OFFSETS_TICKS = np.array([-20, -15, -10, -5, 0], dtype=np.int32)
NUM_ENTITY_STEPS = len(ENTITY_OFFSETS_TICKS)  # 5
MAX_ENTITIES = 16
MAX_ENTITY_DIST = 64.0
MIN_ARROW_DIST = 0.01

# Feature dimensions (v1 legacy)
TARGET_CONT_DIM = 18   # rel_pos(3), vel(3), sincos_yaw(2), sincos_pitch(2), flags(5), sub_block(3)
ENTITY_FEAT_DIM = 11   # rel_pos(3), vel(3), sincos_yaw(2), sincos_pitch(2), valid_step(1)
NUM_BEHAVIORS = 5      # jump_0.5s, strafe_flip_1s, attack_swing_1s, use_item_1s, retreat_1s
BEHAVIOR_NAMES = ("jump_0.5s", "strafe_flip_1s", "attack_swing_1s", "use_item_1s", "retreat_1s")

# Map constants (v1 collector: 15x15)
MAP_SIZE = 15
FIXED_POINT_SCALE = 256.0
POI_PLAYER_RAW_ID = 100
POI_PLAYER_MAPPED_ID = 19
POI_NUM_CLASSES = 20  # 0=none, 1..18=block POIs, 19=other player
ITEM_NUM_CLASSES = 16

# v2 Schema Constants (Unified Collector + new_spec.md + Resource/Item POIs)
BEV_SIZE_V2 = 41
BEV_CELLS_V2 = BEV_SIZE_V2 * BEV_SIZE_V2  # 1681
VOXEL_SHAPE_ZYX_V2 = (13, 9, 13)
VOXEL_CELLS_V2 = 13 * 9 * 13              # 1521
TARGET_CONT_DIM_V2 = 33
ENTITY_FEAT_DIM_V2 = 31
ENTITY_NUM_TYPES_V2 = 8
POI_NUM_CLASSES_V2 = 25
VOXEL_NUM_CLASSES_V2 = 25
ITEM_NUM_CLASSES_V2 = 18
NUM_BEHAVIORS_V2 = 6
BEHAVIOR_NAMES_V2 = (
    "jump_0.5s",
    "strafe_flip_1s",
    "block_place_1s",
    "attack_swing_1s",
    "use_item_1s",
    "retreat_1s",
)
GAMEMODE_NAMES = {0: "PvP", 1: "SkyWars", 2: "MurderMystery", 3: "BedWars"}
MAX_ITEM_DIST_V2 = 24.0
MIN_ENTITY_TRACK_TICKS = 25
ACTION_TIME_CAP_SEC = 10.0
ACTION_TIME_TAU_SEC = 0.2
PLAYER_VEL_WINDOW_TICKS = 5
ENTITY_VEL_WINDOW_TICKS = 2

# Sequence & filtering constants
MAX_TELEPORT_PER_TICK = 2.5     # blocks per 20Hz tick (~50 b/s)
MIN_HISTORY_TICKS = 40          # require at least 2.0 s history before t_0
DEFAULT_STRIDE_TICKS = 10       # sample every 0.5 s along valid sequences
MAX_SAMPLES_PER_SHARD = 12_000


# ============================================================================
# Coordinate Transforms
# ============================================================================

def quantize_yaw_90(yaw_rad: float) -> float:
    """Round yaw (radians) to the nearest multiple of pi/2 (90 degrees)."""
    quarter = 0.5 * np.pi
    return float(np.round(yaw_rad / quarter) * quarter)


def rotate_xz(dx: np.ndarray, dz: np.ndarray, anchor_yaw: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Rotate world-frame XZ offsets into the anchor frame where +Z aligns with anchor_yaw.
    Matches the existing collector convention: rotate by -anchor_yaw.
    """
    cos_y = np.cos(-anchor_yaw)
    sin_y = np.sin(-anchor_yaw)
    rx = dx * cos_y - dz * sin_y
    rz = dx * sin_y + dz * cos_y
    return rx, rz


def get_anchor_yaw(raw_yaw: float, rotation_mode: str = "continuous") -> float:
    if rotation_mode == "discrete_90":
        return quantize_yaw_90(raw_yaw)
    if rotation_mode == "continuous":
        return float(raw_yaw)
    raise ValueError(f"Unknown rotation_mode: {rotation_mode!r}")


def map_poi_values(raw_poi: np.ndarray) -> np.ndarray:
    """
    Map raw POI IDs cleanly without silently erasing other players (ID 100):
      - 100 -> POI_PLAYER_MAPPED_ID (19)
      - 0..18 -> unchanged
      - anything else > 18 -> clamped to 18
    """
    out = raw_poi.astype(np.int32, copy=True)
    player_mask = out == POI_PLAYER_RAW_ID
    out = np.clip(out, 0, POI_PLAYER_MAPPED_ID - 1)
    out[player_mask] = POI_PLAYER_MAPPED_ID
    return out.astype(np.int16)


# ============================================================================
# Stage 1: Load Raw 20 Hz Parquets (PyArrow -> NumPy columns)
# ============================================================================

REQUIRED_COLUMNS = [
    "timestamp", "playerId",
    "posX", "posY", "posZ", "yaw", "pitch",
    "isSneaking", "isOnGround", "isUsingItem", "isSwinging", "wasHit",
    "closestArrowX", "closestArrowY", "closestArrowZ",
    "mainHandCategory", "offHandCategory",
    "floorMap", "ceilMap", "poiMap",
]


def list_parquet_files(data_dir: str) -> List[Path]:
    """Return sorted non-hidden .parquet files under data_dir."""
    paths = sorted(
        p for p in Path(data_dir).rglob("*.parquet") if not p.name.startswith(".")
    )
    if not paths:
        raise FileNotFoundError(f"No .parquet files found in {data_dir}")
    return paths


def load_parquet_table(data_dir: str) -> Dict[str, np.ndarray]:
    """Load all .parquet files recursively from data_dir into a dict of NumPy arrays."""
    paths = list_parquet_files(data_dir)
    print(f"Found {len(paths)} parquet file(s) in {data_dir}")

    dataset = ds.dataset([str(p) for p in paths], format="parquet")
    available = set(dataset.schema.names)
    missing = [c for c in REQUIRED_COLUMNS if c not in available]
    if missing:
        raise ValueError(f"Parquet files missing required columns: {missing}")

    table = dataset.to_table(columns=REQUIRED_COLUMNS)
    n_rows = table.num_rows
    print(f"Loaded {n_rows:,} raw 20 Hz rows")

    data: Dict[str, np.ndarray] = {}
    for col in REQUIRED_COLUMNS:
        arr = table[col].to_numpy(zero_copy_only=False)
        data[col] = arr
    return data


def load_single_parquet(path: Path) -> Dict[str, np.ndarray]:
    """Load a single .parquet file into a dict of NumPy arrays."""
    dataset = ds.dataset([str(path)], format="parquet")
    available = set(dataset.schema.names)
    missing = [c for c in REQUIRED_COLUMNS if c not in available]
    if missing:
        raise ValueError(f"{path} missing required columns: {missing}")
    table = dataset.to_table(columns=REQUIRED_COLUMNS)
    return {col: table[col].to_numpy(zero_copy_only=False) for col in REQUIRED_COLUMNS}


# ============================================================================
# Stage 2: Train/Test Split by Contiguous Time Chunks
# ============================================================================

def split_by_time_chunks(
    timestamps: np.ndarray,
    test_ratio: float = 0.15,
    chunk_seconds: int = 60,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return boolean masks (train_mask, test_mask) using contiguous time chunks."""
    if len(timestamps) == 0:
        empty = np.zeros(0, dtype=bool)
        return empty, empty

    chunk_ticks = chunk_seconds * TICK_RATE
    min_ts = int(timestamps.min())
    chunk_ids = (timestamps - min_ts) // chunk_ticks
    unique_chunks = np.unique(chunk_ids)

    n_chunks = len(unique_chunks)
    if n_chunks <= 1 or test_ratio <= 0.0:
        return np.ones(len(timestamps), dtype=bool), np.zeros(len(timestamps), dtype=bool)

    n_test = max(1, int(round(n_chunks * test_ratio)))
    n_test = min(n_test, n_chunks - 1)
    rng = np.random.default_rng(seed)
    test_chunks = set(rng.choice(unique_chunks, size=n_test, replace=False).tolist())

    test_mask = np.isin(chunk_ids, list(test_chunks))
    train_mask = ~test_mask
    return train_mask, test_mask


def slice_table(data: Dict[str, np.ndarray], mask: np.ndarray) -> Dict[str, np.ndarray]:
    return {k: v[mask] for k, v in data.items()}


# ============================================================================
# Stage 3: Build Per-Player Sequences & Timestamp Index for Entities
# ============================================================================

def _decode_map_column(col: np.ndarray, map_size: int = MAP_SIZE) -> np.ndarray:
    """Convert object array of 225-element lists/arrays into [N, 15, 15]."""
    n = len(col)
    if n == 0:
        return np.zeros((0, map_size, map_size), dtype=np.int32)
    stacked = np.stack([np.asarray(x, dtype=np.int32) for x in col], axis=0)
    return stacked.reshape(n, map_size, map_size)


def build_player_tracks(
    data: Dict[str, np.ndarray],
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[int, List[Tuple[str, int]]]]:
    """
    Organize rows into sorted, deduplicated per-player tracks and build
    a lookup `ts_index[timestamp] -> list of (player_id, track_row_idx)`
    for fast O(1) neighbor-player entity lookup.
    """
    player_ids = data["playerId"]
    timestamps = data["timestamp"].astype(np.int64)

    # Group row indices by playerId
    unique_pids, inv = np.unique(player_ids, return_inverse=True)
    order = np.argsort(inv, kind="mergesort")
    sorted_inv = inv[order]
    boundaries = np.flatnonzero(np.diff(sorted_inv)) + 1
    splits = np.split(order, boundaries) if len(order) > 0 else []

    tracks: Dict[str, Dict[str, np.ndarray]] = {}
    ts_index: Dict[int, List[Tuple[str, int]]] = {}

    for pid_idx, row_indices in enumerate(splits):
        pid = str(unique_pids[pid_idx])
        ts_p = timestamps[row_indices]
        # Sort by timestamp and deduplicate (keep last)
        sort_idx = np.argsort(ts_p, kind="mergesort")
        row_indices = row_indices[sort_idx]
        ts_p = ts_p[sort_idx]

        # Keep last occurrence of duplicate timestamps
        _, rev_unique_idx = np.unique(ts_p[::-1], return_index=True)
        keep_idx = np.sort(len(ts_p) - 1 - rev_unique_idx)
        row_indices = row_indices[keep_idx]
        ts_p = ts_p[keep_idx]

        px = data["posX"][row_indices].astype(np.float64)
        py = data["posY"][row_indices].astype(np.float64)
        pz = data["posZ"][row_indices].astype(np.float64)
        yaw = data["yaw"][row_indices].astype(np.float32)
        pitch = data["pitch"][row_indices].astype(np.float32)

        # Compute per-tick world velocity (blocks/sec), zeroed on non-contiguous ticks
        n = len(ts_p)
        vx = np.zeros(n, dtype=np.float32)
        vy = np.zeros(n, dtype=np.float32)
        vz = np.zeros(n, dtype=np.float32)
        if n > 1:
            dt = np.diff(ts_p)
            dx = np.diff(px)
            dy = np.diff(py)
            dz = np.diff(pz)
            step_dist = np.sqrt(dx * dx + dy * dy + dz * dz)
            contiguous = (dt == 1) & (step_dist <= MAX_TELEPORT_PER_TICK)
            vx[1:] = np.where(contiguous, dx * TICK_RATE, 0.0).astype(np.float32)
            vy[1:] = np.where(contiguous, dy * TICK_RATE, 0.0).astype(np.float32)
            vz[1:] = np.where(contiguous, dz * TICK_RATE, 0.0).astype(np.float32)

        # Map timestamp -> local index for O(1) entity history lookup
        ts_to_local = {int(t): i for i, t in enumerate(ts_p)}

        tracks[pid] = {
            "timestamp": ts_p,
            "ts_to_local": ts_to_local,
            "posX": px,
            "posY": py,
            "posZ": pz,
            "vx": vx,
            "vy": vy,
            "vz": vz,
            "yaw": yaw,
            "pitch": pitch,
            "isSneaking": data["isSneaking"][row_indices].astype(np.float32),
            "isOnGround": data["isOnGround"][row_indices].astype(np.float32),
            "isUsingItem": data["isUsingItem"][row_indices].astype(np.float32),
            "isSwinging": data["isSwinging"][row_indices].astype(np.float32),
            "wasHit": data["wasHit"][row_indices].astype(np.float32),
            "closestArrowX": data["closestArrowX"][row_indices].astype(np.float32),
            "closestArrowY": data["closestArrowY"][row_indices].astype(np.float32),
            "closestArrowZ": data["closestArrowZ"][row_indices].astype(np.float32),
            "mainHandCategory": np.clip(data["mainHandCategory"][row_indices].astype(np.int16), 0, ITEM_NUM_CLASSES - 1),
            "offHandCategory": np.clip(data["offHandCategory"][row_indices].astype(np.int16), 0, ITEM_NUM_CLASSES - 1),
            "floorMap": data["floorMap"][row_indices],
            "ceilMap": data["ceilMap"][row_indices],
            "poiMap": data["poiMap"][row_indices],
        }

        for local_i, t in enumerate(ts_p):
            ts_index.setdefault(int(t), []).append((pid, local_i))

    return tracks, ts_index


def find_contiguous_segments(track: Dict[str, np.ndarray]) -> List[Tuple[int, int]]:
    """Split a player track on timestamp gaps (!= 1 tick) or teleports (> MAX_TELEPORT_PER_TICK)."""
    ts = track["timestamp"]
    n = len(ts)
    if n == 0:
        return []
    if n == 1:
        return [(0, 1)]

    dt = np.diff(ts)
    dx = np.diff(track["posX"])
    dy = np.diff(track["posY"])
    dz = np.diff(track["posZ"])
    dist = np.sqrt(dx * dx + dy * dy + dz * dz)

    breaks = np.flatnonzero((dt != 1) | (dist > MAX_TELEPORT_PER_TICK)) + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [n]])
    return list(zip(starts.tolist(), ends.tolist()))


# ============================================================================
# Stage 4: Sample Extraction (Multi-Scale History, 22 Waypoints, Entities, Behaviors)
# ============================================================================

def compute_behavior_labels(
    track: Dict[str, np.ndarray],
    t0_idx: int,
    anchor_yaw: float,
    x0: float,
    y0: float,
    z0: float,
) -> np.ndarray:
    """
    Derive 5 binary PvP behavior labels from future 20 Hz ticks:
      0: jump_0.5s      - leaves ground with upward delta > 0.15 within +10 ticks
      1: strafe_flip_1s - lateral velocity vx reverses sign (|vx| > 1.0 b/s) within +20 ticks
      2: attack_swing_1s - isSwinging True within +20 ticks
      3: use_item_1s    - isUsingItem True within +20 ticks
      4: retreat_1s     - net backward displacement (rel_z < -1.5) within +20 ticks
    """
    labels = np.zeros(NUM_BEHAVIORS, dtype=np.float32)

    # 0: jump within +0.5 s (10 ticks)
    sl_half = slice(t0_idx, t0_idx + 11)
    on_ground = track["isOnGround"][sl_half]
    py_half = track["posY"][sl_half]
    left_ground = np.any((on_ground[:-1] > 0.5) & (on_ground[1:] < 0.5))
    if left_ground and (py_half.max() - y0 > 0.15):
        labels[0] = 1.0

    # 1..4: within +1.0 s (20 ticks)
    sl_1s = slice(t0_idx + 1, t0_idx + 21)
    vx_f, vz_f = rotate_xz(track["vx"][sl_1s], track["vz"][sl_1s], anchor_yaw)
    pos_x = vx_f > 1.0
    neg_x = vx_f < -1.0
    if np.any(pos_x) and np.any(neg_x):
        labels[1] = 1.0

    if np.any(track["isSwinging"][sl_1s] > 0.5):
        labels[2] = 1.0

    if np.any(track["isUsingItem"][sl_1s] > 0.5):
        labels[3] = 1.0

    dx_1s = track["posX"][sl_1s] - x0
    dz_1s = track["posZ"][sl_1s] - z0
    _, rz_1s = rotate_xz(dx_1s, dz_1s, anchor_yaw)
    if rz_1s.min() < -1.5:
        labels[4] = 1.0

    return labels


def extract_entities(
    target_pid: str,
    target_track: Dict[str, np.ndarray],
    t0_idx: int,
    tracks: Dict[str, Dict[str, np.ndarray]],
    ts_index: Dict[int, List[Tuple[str, int]]],
    anchor_yaw: float,
    x0: float,
    y0: float,
    z0: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract up to MAX_ENTITIES nearest entities at t_0:
      - Other players present at timestamp(t_0), sorted by distance
      - Closest flying projectile/arrow (if within [MIN_ARROW_DIST, MAX_ENTITY_DIST])

    Returns:
      ent_feats:   [MAX_ENTITIES, NUM_ENTITY_STEPS, ENTITY_FEAT_DIM] float32
      ent_types:   [MAX_ENTITIES] int8  (0=pad, 1=player, 2=projectile)
      ent_pos_t0:  [MAX_ENTITIES, 3] float32  (3D position at t_0 in anchor frame)
      ent_mask:    [MAX_ENTITIES] bool  (True = padded / invalid)
    """
    ent_feats = np.zeros((MAX_ENTITIES, NUM_ENTITY_STEPS, ENTITY_FEAT_DIM), dtype=np.float32)
    ent_types = np.zeros(MAX_ENTITIES, dtype=np.int8)
    ent_pos_t0 = np.zeros((MAX_ENTITIES, 3), dtype=np.float32)
    ent_mask = np.ones(MAX_ENTITIES, dtype=bool)

    t0_ts = int(target_track["timestamp"][t0_idx])
    candidates: List[Tuple[float, str, int]] = []

    for other_pid, other_local_idx in ts_index.get(t0_ts, ()):
        if other_pid == target_pid:
            continue
        ot = tracks[other_pid]
        dx = ot["posX"][other_local_idx] - x0
        dy = ot["posY"][other_local_idx] - y0
        dz = ot["posZ"][other_local_idx] - z0
        dist = float(np.sqrt(dx * dx + dy * dy + dz * dz))
        if dist <= MAX_ENTITY_DIST:
            candidates.append((dist, other_pid, other_local_idx))

    candidates.sort(key=lambda item: item[0])

    # Check if a valid arrow exists at t_0
    ax0 = float(target_track["closestArrowX"][t0_idx])
    ay0 = float(target_track["closestArrowY"][t0_idx])
    az0 = float(target_track["closestArrowZ"][t0_idx])
    arrow_dist0 = float(np.sqrt(ax0 * ax0 + ay0 * ay0 + az0 * az0))
    has_arrow = MIN_ARROW_DIST < arrow_dist0 <= MAX_ENTITY_DIST

    max_players = MAX_ENTITIES - (1 if has_arrow else 0)
    slot = 0

    for _, other_pid, _ in candidates[:max_players]:
        ot = tracks[other_pid]
        ts_map = ot["ts_to_local"]
        for s_i, tick_off in enumerate(ENTITY_OFFSETS_TICKS):
            loc = ts_map.get(t0_ts + int(tick_off))
            if loc is None:
                continue
            dx = ot["posX"][loc] - x0
            dy = ot["posY"][loc] - y0
            dz = ot["posZ"][loc] - z0
            rx, rz = rotate_xz(dx, dz, anchor_yaw)
            rvx, rvz = rotate_xz(ot["vx"][loc], ot["vz"][loc], anchor_yaw)
            rel_yaw = float(ot["yaw"][loc]) - anchor_yaw
            pitch = float(ot["pitch"][loc])
            ent_feats[slot, s_i] = [
                rx, dy, rz,
                rvx, float(ot["vy"][loc]), rvz,
                np.sin(rel_yaw), np.cos(rel_yaw),
                np.sin(pitch), np.cos(pitch),
                1.0,
            ]
        # Position at t_0 is the last step (offset 0)
        ent_pos_t0[slot] = ent_feats[slot, -1, :3]
        ent_types[slot] = 1
        ent_mask[slot] = False
        slot += 1

    if has_arrow and slot < MAX_ENTITIES:
        prev_pos = None
        for s_i, tick_off in enumerate(ENTITY_OFFSETS_TICKS):
            idx = t0_idx + int(tick_off)
            if idx < 0 or idx >= len(target_track["timestamp"]):
                continue
            if int(target_track["timestamp"][idx]) != t0_ts + int(tick_off):
                continue
            ax = float(target_track["closestArrowX"][idx])
            ay = float(target_track["closestArrowY"][idx])
            az = float(target_track["closestArrowZ"][idx])
            adist = float(np.sqrt(ax * ax + ay * ay + az * az))
            if not (MIN_ARROW_DIST < adist <= MAX_ENTITY_DIST):
                continue
            # closestArrow is relative to target at tick `idx`; convert to t_0 anchor origin
            wx = target_track["posX"][idx] + ax - x0
            wy = target_track["posY"][idx] + ay - y0
            wz = target_track["posZ"][idx] + az - z0
            rx, rz = rotate_xz(wx, wz, anchor_yaw)
            if prev_pos is not None:
                dt_sec = 5.0 / float(TICK_RATE)  # 0.25 s between entity steps
                rvx = (rx - prev_pos[0]) / dt_sec
                rvy = (wy - prev_pos[1]) / dt_sec
                rvz = (rz - prev_pos[2]) / dt_sec
            else:
                rvx, rvy, rvz = 0.0, 0.0, 0.0
            prev_pos = (rx, wy, rz)
            ent_feats[slot, s_i] = [rx, wy, rz, rvx, rvy, rvz, 0.0, 0.0, 0.0, 0.0, 1.0]
        ent_pos_t0[slot] = ent_feats[slot, -1, :3]
        ent_types[slot] = 2
        ent_mask[slot] = False

    return ent_feats, ent_types, ent_pos_t0, ent_mask


def generate_samples_from_split(
    data: Dict[str, np.ndarray],
    rotation_mode: str = "continuous",
    stride_ticks: int = DEFAULT_STRIDE_TICKS,
    min_history_ticks: int = MIN_HISTORY_TICKS,
    max_stationary_ratio: float = 0.10,
    stationary_extent: float = 1.5,
    seed: int = 42,
) -> List[Dict[str, np.ndarray]]:
    """
    Build MTR training/test samples from a raw 20 Hz split.
    """
    tracks, ts_index = build_player_tracks(data)
    samples: List[Dict[str, np.ndarray]] = []
    stationary_samples: List[Dict[str, np.ndarray]] = []

    for pid, track in tqdm(tracks.items(), desc="Extracting MTR samples"):
        segments = find_contiguous_segments(track)
        for seg_start, seg_end in segments:
            seg_len = seg_end - seg_start
            if seg_len < min_history_ticks + MAX_FUTURE_TICK + 1:
                continue

            # Iterate valid t_0 indices inside this contiguous segment
            first_t0 = seg_start + min_history_ticks
            last_t0 = seg_end - 1 - MAX_FUTURE_TICK
            for t0 in range(first_t0, last_t0 + 1, stride_ticks):
                x0 = float(track["posX"][t0])
                y0 = float(track["posY"][t0])
                z0 = float(track["posZ"][t0])
                anchor_yaw = get_anchor_yaw(float(track["yaw"][t0]), rotation_mode=rotation_mode)

                # --- Target History (66 tokens) ---
                hist_cont = np.zeros((NUM_HISTORY_TOKENS, TARGET_CONT_DIM), dtype=np.float32)
                hist_main = np.zeros(NUM_HISTORY_TOKENS, dtype=np.int8)
                hist_off = np.zeros(NUM_HISTORY_TOKENS, dtype=np.int8)
                hist_mask = np.ones(NUM_HISTORY_TOKENS, dtype=bool)  # True = padded

                hist_indices = t0 + HISTORY_OFFSETS_TICKS
                valid_h = hist_indices >= seg_start
                valid_idx = hist_indices[valid_h]
                valid_pos = np.flatnonzero(valid_h)

                dx = track["posX"][valid_idx] - x0
                dy = track["posY"][valid_idx] - y0
                dz = track["posZ"][valid_idx] - z0
                rx, rz = rotate_xz(dx, dz, anchor_yaw)
                rvx, rvz = rotate_xz(track["vx"][valid_idx], track["vz"][valid_idx], anchor_yaw)
                rel_yaw = track["yaw"][valid_idx] - anchor_yaw
                pitch = track["pitch"][valid_idx]

                sub_x = np.mod(track["posX"][valid_idx], 1.0).astype(np.float32)
                sub_y = np.mod(track["posY"][valid_idx], 1.0).astype(np.float32)
                sub_z = np.mod(track["posZ"][valid_idx], 1.0).astype(np.float32)

                hist_cont[valid_pos, 0] = rx.astype(np.float32)
                hist_cont[valid_pos, 1] = dy.astype(np.float32)
                hist_cont[valid_pos, 2] = rz.astype(np.float32)
                hist_cont[valid_pos, 3] = rvx.astype(np.float32)
                hist_cont[valid_pos, 4] = track["vy"][valid_idx]
                hist_cont[valid_pos, 5] = rvz.astype(np.float32)
                hist_cont[valid_pos, 6] = np.sin(rel_yaw).astype(np.float32)
                hist_cont[valid_pos, 7] = np.cos(rel_yaw).astype(np.float32)
                hist_cont[valid_pos, 8] = np.sin(pitch).astype(np.float32)
                hist_cont[valid_pos, 9] = np.cos(pitch).astype(np.float32)
                hist_cont[valid_pos, 10] = track["isOnGround"][valid_idx]
                hist_cont[valid_pos, 11] = track["isSneaking"][valid_idx]
                hist_cont[valid_pos, 12] = track["isUsingItem"][valid_idx]
                hist_cont[valid_pos, 13] = track["isSwinging"][valid_idx]
                hist_cont[valid_pos, 14] = track["wasHit"][valid_idx]
                hist_cont[valid_pos, 15] = sub_x
                hist_cont[valid_pos, 16] = sub_y
                hist_cont[valid_pos, 17] = sub_z

                hist_main[valid_pos] = track["mainHandCategory"][valid_idx].astype(np.int8)
                hist_off[valid_pos] = track["offHandCategory"][valid_idx].astype(np.int8)
                hist_mask[valid_pos] = False

                # --- Future Trajectory (T = 22 waypoints up to +5.0 s) ---
                fut_idx = t0 + FUTURE_OFFSETS_TICKS
                fdx = track["posX"][fut_idx] - x0
                fdy = track["posY"][fut_idx] - y0
                fdz = track["posZ"][fut_idx] - z0
                frx, frz = rotate_xz(fdx, fdz, anchor_yaw)
                future_traj = np.stack([frx, fdy, frz], axis=-1).astype(np.float32)  # [22, 3]

                # --- 2.5D BEV Maps at t_0 (15x15) ---
                floor_map = (
                    np.asarray(track["floorMap"][t0], dtype=np.float32).reshape(MAP_SIZE, MAP_SIZE)
                    / FIXED_POINT_SCALE
                )
                ceil_map = (
                    np.asarray(track["ceilMap"][t0], dtype=np.float32).reshape(MAP_SIZE, MAP_SIZE)
                    / FIXED_POINT_SCALE
                )
                poi_map = map_poi_values(
                    np.asarray(track["poiMap"][t0], dtype=np.int32).reshape(MAP_SIZE, MAP_SIZE)
                )

                # --- Entities (up to 16) ---
                ent_feats, ent_types, ent_pos_t0, ent_mask = extract_entities(
                    pid, track, t0, tracks, ts_index, anchor_yaw, x0, y0, z0
                )

                # --- Behavior Labels (5 multi-label events) ---
                behavior_labels = compute_behavior_labels(track, t0, anchor_yaw, x0, y0, z0)

                sample = {
                    "target_cont": hist_cont,           # [66, 18]
                    "target_main_hand": hist_main,      # [66]
                    "target_off_hand": hist_off,        # [66]
                    "target_mask": hist_mask,           # [66]
                    "entity_feats": ent_feats,          # [16, 5, 11]
                    "entity_types": ent_types,          # [16]
                    "entity_pos_t0": ent_pos_t0,        # [16, 3]
                    "entity_mask": ent_mask,            # [16]
                    "floor_map": floor_map,             # [15, 15]
                    "ceil_map": ceil_map,               # [15, 15]
                    "poi_map": poi_map,                 # [15, 15]
                    "future_traj": future_traj,         # [22, 3]
                    "behavior_labels": behavior_labels, # [5]
                }

                # Check if player is stationary around t_0 ([-2s, +2s] window, not full 20s)
                near_hist_start = len(FAR_OFFSETS_TICKS)  # last 40 tokens = [-1.95s .. 0s]
                near_hist_mask = ~hist_mask[near_hist_start:]
                near_hist_x = hist_cont[near_hist_start:][near_hist_mask, 0]
                near_hist_z = hist_cont[near_hist_start:][near_hist_mask, 2]
                near_fut_x = future_traj[:14, 0]  # 0.1s .. 2.0s
                near_fut_z = future_traj[:14, 2]
                win_x = np.concatenate([near_hist_x, near_fut_x])
                win_z = np.concatenate([near_hist_z, near_fut_z])
                near_xy_extent = float(max(np.ptp(win_x), np.ptp(win_z)))
                speed0 = float(np.linalg.norm(hist_cont[-1, 3:6]))
                disp_1s = float(np.linalg.norm(future_traj[9]))
                if near_xy_extent <= stationary_extent or (speed0 < 0.25 and disp_1s < 0.5):
                    stationary_samples.append(sample)
                else:
                    samples.append(sample)

    rng = np.random.default_rng(seed)
    total_raw = len(samples) + len(stationary_samples)
    if total_raw > 0 and max_stationary_ratio < 1.0:
        max_stat = max(1, int(total_raw * max_stationary_ratio)) if stationary_samples else 0
        if len(stationary_samples) > max_stat:
            chosen = rng.choice(len(stationary_samples), size=max_stat, replace=False)
            stationary_samples = [stationary_samples[i] for i in chosen]

    all_samples = samples + stationary_samples
    rng.shuffle(all_samples)
    print(f"Generated {len(all_samples):,} samples ({len(samples):,} active, {len(stationary_samples):,} stationary)")
    return all_samples


# ============================================================================
# Stage 5: Save Sharded NPZ & Compute k-Means Anchors
# ============================================================================

def save_mtr_shards(
    samples: List[Dict[str, np.ndarray]],
    gamemode: int,
    output_dir: str,
    split_name: str,
    rotation_mode: str = "continuous",
    compress: bool = False,
) -> List[str]:
    """Save MTR samples into sharded NPZ files."""
    split_dir = os.path.join(output_dir, split_name)
    os.makedirs(split_dir, exist_ok=True)
    if not samples:
        print(f"WARNING: 0 samples for split '{split_name}', skipping write.")
        return []

    save_fn = np.savez_compressed if compress else np.savez
    n_total = len(samples)
    n_shards = (n_total + MAX_SAMPLES_PER_SHARD - 1) // MAX_SAMPLES_PER_SHARD
    written_paths: List[str] = []

    for shard_idx in range(n_shards):
        start = shard_idx * MAX_SAMPLES_PER_SHARD
        end = min(start + MAX_SAMPLES_PER_SHARD, n_total)
        chunk = samples[start:end]

        arrays = {
            "target_cont": np.stack([s["target_cont"] for s in chunk], axis=0),
            "target_main_hand": np.stack([s["target_main_hand"] for s in chunk], axis=0),
            "target_off_hand": np.stack([s["target_off_hand"] for s in chunk], axis=0),
            "target_mask": np.stack([s["target_mask"] for s in chunk], axis=0),
            "entity_feats": np.stack([s["entity_feats"] for s in chunk], axis=0),
            "entity_types": np.stack([s["entity_types"] for s in chunk], axis=0),
            "entity_pos_t0": np.stack([s["entity_pos_t0"] for s in chunk], axis=0),
            "entity_mask": np.stack([s["entity_mask"] for s in chunk], axis=0),
            "floor_map": np.stack([s["floor_map"] for s in chunk], axis=0),
            "ceil_map": np.stack([s["ceil_map"] for s in chunk], axis=0),
            "poi_map": np.stack([s["poi_map"] for s in chunk], axis=0),
            "future_traj": np.stack([s["future_traj"] for s in chunk], axis=0),
            "behavior_labels": np.stack([s["behavior_labels"] for s in chunk], axis=0),
            "history_dt_sec": HISTORY_DT_SEC,
            "future_dt_sec": FUTURE_DT_SEC,
            "gamemode": np.array(gamemode, dtype=np.int8),
            "rotation_mode": np.array(rotation_mode),
        }

        shard_path = os.path.join(split_dir, f"shard_{shard_idx}.npz")
        save_fn(shard_path, **arrays)
        written_paths.append(shard_path)
        size_mb = os.path.getsize(shard_path) / (1024 * 1024)
        print(f"  [{split_name}] shard_{shard_idx}.npz: {len(chunk):,} samples ({size_mb:.1f} MB)")

    return written_paths


ITEM_BLOCK_V2 = 5


def detect_bridging_mask_v2(
    target_cont: np.ndarray,
    target_main_hand: np.ndarray,
    floor_map: np.ndarray,
    future_traj: np.ndarray,
) -> np.ndarray:
    """
    Detect active bridging samples in v2 coordinates:
      - Holding a block (mainHandCategory == 5) at t_0
      - Looking downward (pitch > 40 deg)
      - Near void (>= 20% of central 13x13 floor_map cells <= -9.5 blocks)
      - Moving backward relative to look direction (> 0.8 blocks XZ at +1.0 s, dot < -0.35)
    """
    n = len(target_cont)
    if n == 0 or floor_map.ndim != 3 or floor_map.shape[-1] < 27 or target_cont.shape[-1] < 10:
        return np.zeros(n, dtype=bool)

    t0 = target_cont[:, -1, :]
    sin_ry, cos_ry = t0[:, 6], t0[:, 7]
    pitch_deg = np.degrees(np.arctan2(t0[:, 8], t0[:, 9]))
    look_x, look_z = -sin_ry, cos_ry

    gt1 = future_traj[:, 9, :] if future_traj.shape[1] > 9 else future_traj[:, -1, :]
    gt1_xz = np.sqrt(gt1[:, 0] ** 2 + gt1[:, 2] ** 2)
    gt1_dot_look = (gt1[:, 0] * look_x + gt1[:, 2] * look_z) / np.maximum(gt1_xz, 1e-4)

    c = floor_map.shape[-1] // 2
    lo, hi = max(0, c - 6), min(floor_map.shape[-1], c + 7)
    void_frac = (floor_map[:, lo:hi, lo:hi] <= -9.5).mean(axis=(1, 2))
    held_block = target_main_hand[:, -1] == ITEM_BLOCK_V2

    return held_block & (pitch_deg > 40.0) & (void_frac >= 0.20) & (gt1_xz > 0.8) & (gt1_dot_look < -0.35)


def compute_anchor_sample_weights(
    gamemodes: np.ndarray,
    bridging_mask: Optional[np.ndarray] = None,
    balance_gamemodes: bool = True,
    bridging_weight: float = 3.0,
) -> np.ndarray:
    """Compute inverse-sqrt gamemode weights multiplied by bridging_weight on active bridging samples."""
    n = len(gamemodes)
    w = np.ones(n, dtype=np.float64)
    if balance_gamemodes and n > 0:
        uniq, cnts = np.unique(gamemodes, return_counts=True)
        gm_map = {int(u): 1.0 / math.sqrt(float(c)) for u, c in zip(uniq, cnts)}
        w = np.array([gm_map[int(g)] for g in gamemodes], dtype=np.float64)
    if bridging_mask is not None and bridging_weight != 1.0:
        w[np.asarray(bridging_mask, dtype=bool)] *= float(bridging_weight)
    return w


def compute_kmeans_anchors(
    trajectories: np.ndarray,
    num_modes: int = 8,
    num_iters: int = 100,
    seed: int = 42,
    include_x_flip: bool = True,
    time_normalize: bool = True,
    weights: Optional[np.ndarray] = None,
    max_samples: int = 120_000,
) -> np.ndarray:
    """
    Compute K trajectory anchors [K, T, 3] using k-Means++ initialization + Lloyd's algorithm.
    Pure NumPy (no scikit-learn required).

    Args:
        trajectories:   [N, T, 3] float32 ground-truth future trajectories.
        num_modes:      K (default 8).
        include_x_flip: Mirror trajectories along X so anchors are symmetric left/right.
        time_normalize: Weight each waypoint by sqrt(1 / (dt + 0.5)) during clustering so
                        near-horizon precision and far-horizon paths are balanced and rare
                        deep-fall outliers do not hijack an entire cluster.
        weights:        Optional per-sample positive weights [N] for weighted subsampling
                        (e.g., gamemode balancing + bridging emphasis).
        max_samples:    Maximum trajectories drawn before x-flip mirroring when weights are used.
    """
    if trajectories.ndim != 3 or trajectories.shape[-1] != 3:
        raise ValueError(f"Expected trajectories shape [N, T, 3], got {trajectories.shape}")

    rng = np.random.default_rng(seed)

    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        if len(w) != len(trajectories):
            raise ValueError(f"weights length {len(w)} != trajectories length {len(trajectories)}")
        w = np.clip(w, 0.0, None)
        w_sum = float(w.sum())
        if w_sum > 0.0:
            probs = w / w_sum
            n_draw = min(len(trajectories), max_samples)
            draw_idx = rng.choice(len(trajectories), size=n_draw, replace=(n_draw > len(trajectories)), p=probs)
            base_trajs = trajectories[draw_idx]
        else:
            base_trajs = trajectories
    else:
        base_trajs = trajectories

    if include_x_flip:
        flipped = base_trajs.copy()
        flipped[..., 0] = -flipped[..., 0]
        data = np.concatenate([base_trajs, flipped], axis=0)
    else:
        data = base_trajs

    n, t_steps, _ = data.shape
    if time_normalize:
        dt = FUTURE_DT_SEC if t_steps == len(FUTURE_DT_SEC) else np.linspace(0.1, 5.0, t_steps, dtype=np.float32)
        w_t = 1.0 / (dt + 0.5)
        w_t = w_t / w_t.mean()
        sqrt_w = np.sqrt(w_t).astype(np.float64)[None, :, None]  # [1, T, 1]
    else:
        sqrt_w = np.ones((1, t_steps, 1), dtype=np.float64)

    flat = (data.astype(np.float64) * sqrt_w).reshape(n, t_steps * 3)

    if n < num_modes:
        indices = rng.choice(n, size=num_modes, replace=True)
        return (flat[indices].reshape(num_modes, t_steps, 3) / sqrt_w).astype(np.float32)

    # k-Means++ initialization
    centers = np.empty((num_modes, t_steps * 3), dtype=np.float64)
    centers[0] = flat[rng.integers(0, n)]
    min_sq_dist = np.sum((flat - centers[0]) ** 2, axis=1)

    for k in range(1, num_modes):
        total = min_sq_dist.sum()
        if total <= 1e-12:
            centers[k] = flat[rng.integers(0, n)]
        else:
            probs = min_sq_dist / total
            centers[k] = flat[rng.choice(n, p=probs)]
        sq_dist = np.sum((flat - centers[k]) ** 2, axis=1)
        min_sq_dist = np.minimum(min_sq_dist, sq_dist)

    # Lloyd iterations
    for _ in range(num_iters):
        dists = (
            np.sum(flat ** 2, axis=1, keepdims=True)
            + np.sum(centers ** 2, axis=1)[None, :]
            - 2.0 * (flat @ centers.T)
        )
        assign = np.argmin(dists, axis=1)
        new_centers = centers.copy()
        for k in range(num_modes):
            members = flat[assign == k]
            if len(members) > 0:
                new_centers[k] = members.mean(axis=0)
        shift = np.max(np.linalg.norm(new_centers - centers, axis=1))
        centers = new_centers
        if shift < 1e-5:
            break

    # Unscale back to world-block units and sort deterministically by @5s (z, x)
    anchors = (centers.reshape(num_modes, t_steps, 3) / sqrt_w).astype(np.float32)
    order = np.lexsort((anchors[:, -1, 0], anchors[:, -1, 2]))
    return anchors[order]


def compute_anchors_from_shards(
    train_dir: str,
    output_path: str,
    num_modes: int = 8,
    seed: int = 42,
    balance_gamemodes: bool = True,
    bridging_weight: float = 3.0,
    include_x_flip: bool = True,
) -> np.ndarray:
    """Load future_traj (and optional gamemode/bridging metadata) from train shards, fit weighted K k-Means anchors, and save .npy."""
    shard_paths = sorted(Path(train_dir).glob("shard_*.npz"))
    if not shard_paths:
        raise FileNotFoundError(f"No shard_*.npz found in {train_dir}")

    trajs = []
    gms = []
    br_masks = []
    for sp in shard_paths:
        raw = np.load(sp)
        ft = raw["future_traj"]
        n = len(ft)
        trajs.append(ft)
        gm = raw["gamemode"]
        if gm.ndim == 0:
            gm = np.full(n, int(gm), dtype=np.int8)
        gms.append(gm.astype(np.int8))
        if bridging_weight != 1.0 and "floor_map" in raw and "target_cont" in raw and "target_main_hand" in raw:
            br_masks.append(detect_bridging_mask_v2(raw["target_cont"], raw["target_main_hand"], raw["floor_map"], ft))
        else:
            br_masks.append(np.zeros(n, dtype=bool))

    all_trajs = np.concatenate(trajs, axis=0)
    all_gms = np.concatenate(gms, axis=0)
    all_br = np.concatenate(br_masks, axis=0)
    weights = compute_anchor_sample_weights(
        all_gms,
        bridging_mask=all_br,
        balance_gamemodes=balance_gamemodes,
        bridging_weight=bridging_weight,
    )
    anchors = compute_kmeans_anchors(
        all_trajs,
        num_modes=num_modes,
        seed=seed,
        include_x_flip=include_x_flip,
        weights=weights,
    )
    np.save(output_path, anchors)
    print(
        f"Saved {num_modes} weighted k-Means anchors {anchors.shape} "
        f"(x_flip={include_x_flip}, gm_bal={balance_gamemodes}, br_w={bridging_weight}, "
        f"br_samples={int(all_br.sum()):,}/{len(all_br):,}) -> {output_path}"
    )
    return anchors


# ============================================================================
# CLI
# ============================================================================

def _write_single_shard(
    chunk: List[Dict[str, np.ndarray]],
    gamemode: int,
    split_dir: str,
    shard_idx: int,
    rotation_mode: str,
    compress: bool,
) -> str:
    os.makedirs(split_dir, exist_ok=True)
    save_fn = np.savez_compressed if compress else np.savez
    arrays = {
        "target_cont": np.stack([s["target_cont"] for s in chunk], axis=0),
        "target_main_hand": np.stack([s["target_main_hand"] for s in chunk], axis=0),
        "target_off_hand": np.stack([s["target_off_hand"] for s in chunk], axis=0),
        "target_mask": np.stack([s["target_mask"] for s in chunk], axis=0),
        "entity_feats": np.stack([s["entity_feats"] for s in chunk], axis=0),
        "entity_types": np.stack([s["entity_types"] for s in chunk], axis=0),
        "entity_pos_t0": np.stack([s["entity_pos_t0"] for s in chunk], axis=0),
        "entity_mask": np.stack([s["entity_mask"] for s in chunk], axis=0),
        "floor_map": np.stack([s["floor_map"] for s in chunk], axis=0),
        "ceil_map": np.stack([s["ceil_map"] for s in chunk], axis=0),
        "poi_map": np.stack([s["poi_map"] for s in chunk], axis=0),
        "future_traj": np.stack([s["future_traj"] for s in chunk], axis=0),
        "behavior_labels": np.stack([s["behavior_labels"] for s in chunk], axis=0),
        "history_dt_sec": HISTORY_DT_SEC,
        "future_dt_sec": FUTURE_DT_SEC,
        "gamemode": np.array(gamemode, dtype=np.int8),
        "rotation_mode": np.array(rotation_mode),
    }
    shard_path = os.path.join(split_dir, f"shard_{shard_idx}.npz")
    save_fn(shard_path, **arrays)
    size_mb = os.path.getsize(shard_path) / (1024 * 1024)
    print(f"  [{os.path.basename(split_dir)}] shard_{shard_idx}.npz: {len(chunk):,} samples ({size_mb:.1f} MB)")
    return shard_path


# ============================================================================
# v2 Pipeline (Unified Collector + Replay Extractor -> 41x41 BEV + 13x9x13 Voxel)
# ============================================================================

V2_PLAYER_COLUMNS = [
    "tick", "gamemode", "playerId", "isRecordingPlayer",
    "posX", "posY", "posZ", "yaw", "pitch",
    "isOnGround", "isSneaking", "isSprinting", "isUsingItem",
    "isSwinging", "wasHit", "didPlaceBlock", "hasMaps",
    "swingProgress", "hurtTime", "armorPoints",
    "effectSpeed", "effectSlowness", "effectJumpBoost",
    "mainHandCategory", "offHandCategory", "yawSector",
    "floorMap", "ceilMap", "poiMap", "bevFlags", "voxelGrid",
]

V2_ENTITY_COLUMNS = [
    "tick", "entityId", "entityType",
    "posX", "posY", "posZ", "vx", "vy", "vz", "yaw", "pitch",
]


def _decode_v2_i16_map(raw_val, shape: Tuple[int, ...]) -> np.ndarray:
    if isinstance(raw_val, (bytes, bytearray, memoryview)):
        arr = np.frombuffer(raw_val, dtype="<i2").astype(np.float32)
    else:
        arr = np.asarray(raw_val, dtype=np.float32)
    return (arr / FIXED_POINT_SCALE).reshape(shape)


def _decode_v2_u8_map(raw_val, shape: Tuple[int, ...]) -> np.ndarray:
    if isinstance(raw_val, (bytes, bytearray, memoryview)):
        arr = np.frombuffer(raw_val, dtype=np.uint8).copy()
    else:
        arr = np.asarray(raw_val, dtype=np.uint8)
    return arr.reshape(shape)


def _find_contiguous_segments_raw(
    ticks: np.ndarray, pos_x: np.ndarray, pos_y: np.ndarray, pos_z: np.ndarray
) -> List[Tuple[int, int]]:
    n = len(ticks)
    if n == 0:
        return []
    if n == 1:
        return [(0, 1)]
    dt = np.diff(ticks)
    dx = np.diff(pos_x)
    dy = np.diff(pos_y)
    dz = np.diff(pos_z)
    dist = np.sqrt(dx * dx + dy * dy + dz * dz)
    breaks = np.flatnonzero((dt != 1) | (dist > MAX_TELEPORT_PER_TICK)) + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [n]])
    return list(zip(starts.tolist(), ends.tolist()))


def load_v2_match_tables(
    player_parquet: Path, entity_parquet: Optional[Path] = None
) -> Tuple[Dict[str, np.ndarray], Optional[Dict[str, np.ndarray]]]:
    p_ds = ds.dataset([str(player_parquet)], format="parquet")
    p_tbl = p_ds.to_table(columns=V2_PLAYER_COLUMNS)
    p_data = {col: p_tbl[col].to_numpy(zero_copy_only=False) for col in V2_PLAYER_COLUMNS}

    e_data: Optional[Dict[str, np.ndarray]] = None
    if entity_parquet is not None and entity_parquet.exists():
        e_ds = ds.dataset([str(entity_parquet)], format="parquet")
        e_tbl = e_ds.to_table(columns=V2_ENTITY_COLUMNS)
        if e_tbl.num_rows > 0:
            e_data = {col: e_tbl[col].to_numpy(zero_copy_only=False) for col in V2_ENTITY_COLUMNS}
    return p_data, e_data


def compute_action_duration_and_recency(
    flag: np.ndarray,
    timestamps: np.ndarray,
    cap_sec: float = ACTION_TIME_CAP_SEC,
    tau_sec: float = ACTION_TIME_TAU_SEC,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal (uses only ticks <= t) transformation of a binary flag into:
      - actionDuration: log-compressed [0, 1] duration since current active streak started (0 if inactive)
      - lastActionTime: log-compressed [0, 1] elapsed time since last active tick (0 if active; 1 if never seen / >= cap)
    """
    a = np.asarray(flag, dtype=bool)
    ts = np.asarray(timestamps, dtype=np.int64)
    n = len(a)
    if n == 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty.copy()

    cap_ticks = max(1, int(round(cap_sec * TICK_RATE)))
    gap = np.ones(n, dtype=bool)
    if n > 1:
        gap[1:] = np.diff(ts) != 1

    idx = np.arange(n, dtype=np.int32)
    start_on = gap.copy()
    if n > 1:
        start_on[1:] |= ~a[:-1]
    last_start_on = np.maximum.accumulate(np.where(start_on, idx, 0))
    dur_ticks = np.where(a, np.minimum(cap_ticks, idx - last_start_on + 1), 0)

    sentinel = np.int64(-10**12)
    last_on_ts = np.maximum.accumulate(np.where(a, ts, sentinel))
    idle_ticks = np.where(a, 0, np.minimum(cap_ticks, ts - last_on_ts))

    scale = math.log1p(cap_sec / tau_sec)
    dur_feat = np.where(
        dur_ticks > 0,
        np.log1p((dur_ticks.astype(np.float64) / float(TICK_RATE)) / tau_sec) / scale,
        0.0,
    ).astype(np.float32)
    last_feat = np.where(
        idle_ticks > 0,
        np.log1p((idle_ticks.astype(np.float64) / float(TICK_RATE)) / tau_sec) / scale,
        0.0,
    ).astype(np.float32)
    return dur_feat, last_feat


def compute_smoothed_velocity(
    timestamps: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    pz: np.ndarray,
    window_ticks: int = PLAYER_VEL_WINDOW_TICKS,
    max_step_dist: float = MAX_TELEPORT_PER_TICK,
    fallback_vel: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    max_speed: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Causal trailing-window finite-difference velocity in blocks/sec over contiguous ticks
    (respecting tick gaps and teleport discontinuities). Smooths out MC packet cadence jitter.
    """
    n = len(timestamps)
    if n == 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty.copy(), empty.copy()

    if fallback_vel is not None:
        vx = fallback_vel[0].astype(np.float32).copy()
        vy = fallback_vel[1].astype(np.float32).copy()
        vz = fallback_vel[2].astype(np.float32).copy()
    else:
        vx = np.zeros(n, dtype=np.float32)
        vy = np.zeros(n, dtype=np.float32)
        vz = np.zeros(n, dtype=np.float32)

    if n > 1:
        dt = np.diff(timestamps)
        dx = np.diff(px)
        dy = np.diff(py)
        dz = np.diff(pz)
        step_dist = np.sqrt(dx * dx + dy * dy + dz * dz)
        contig_edge = np.zeros(n, dtype=bool)
        contig_edge[1:] = (dt == 1) & (step_dist <= max_step_dist)

        idx = np.arange(n, dtype=np.int32)
        seg_start = np.maximum.accumulate(np.where(~contig_edge, idx, 0))
        k = np.minimum(window_ticks, idx - seg_start)
        prev = idx - k
        valid = k > 0
        inv_dt = np.where(valid, float(TICK_RATE) / np.maximum(k, 1), 0.0)
        vx = np.where(valid, (px - px[prev]) * inv_dt, vx).astype(np.float32)
        vy = np.where(valid, (py - py[prev]) * inv_dt, vy).astype(np.float32)
        vz = np.where(valid, (pz - pz[prev]) * inv_dt, vz).astype(np.float32)

    vx = np.clip(vx, -max_speed, max_speed).astype(np.float32)
    vy = np.clip(vy, -max_speed, max_speed).astype(np.float32)
    vz = np.clip(vz, -max_speed, max_speed).astype(np.float32)
    return vx, vy, vz


def build_v2_player_tracks(
    data: Dict[str, np.ndarray],
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[int, List[Tuple[str, int]]]]:
    player_ids = data["playerId"]
    ticks_all = data["tick"].astype(np.int64)

    unique_pids, inv = np.unique(player_ids, return_inverse=True)
    order = np.argsort(inv, kind="mergesort")
    sorted_inv = inv[order]
    boundaries = np.flatnonzero(np.diff(sorted_inv)) + 1
    splits = np.split(order, boundaries) if len(order) > 0 else []

    tracks: Dict[str, Dict[str, np.ndarray]] = {}
    ts_index: Dict[int, List[Tuple[str, int]]] = {}

    for pid_idx, row_indices in enumerate(splits):
        pid = str(unique_pids[pid_idx])
        ts_p = ticks_all[row_indices]
        sort_idx = np.argsort(ts_p, kind="mergesort")
        row_indices = row_indices[sort_idx]
        ts_p = ts_p[sort_idx]

        _, rev_unique_idx = np.unique(ts_p[::-1], return_index=True)
        keep_idx = np.sort(len(ts_p) - 1 - rev_unique_idx)
        row_indices = row_indices[keep_idx]
        ts_p = ts_p[keep_idx]

        px = data["posX"][row_indices].astype(np.float64)
        py = data["posY"][row_indices].astype(np.float64)
        pz = data["posZ"][row_indices].astype(np.float64)
        n = len(ts_p)
        vx, vy, vz = compute_smoothed_velocity(
            ts_p,
            px,
            py,
            pz,
            window_ticks=PLAYER_VEL_WINDOW_TICKS,
            max_step_dist=MAX_TELEPORT_PER_TICK,
            max_speed=30.0,
        )

        on_ground = data["isOnGround"][row_indices].astype(np.float32)
        sneaking = data["isSneaking"][row_indices].astype(np.float32)
        sprinting = data["isSprinting"][row_indices].astype(np.float32)
        using_item = data["isUsingItem"][row_indices].astype(np.float32)
        swinging = data["isSwinging"][row_indices].astype(np.float32)
        was_hit = data["wasHit"][row_indices].astype(np.float32)
        placed = data["didPlaceBlock"][row_indices].astype(np.float32)
        swing_prog = data["swingProgress"][row_indices].astype(np.float32)
        hurt_t = data["hurtTime"][row_indices].astype(np.float32)

        og_dur, og_last = compute_action_duration_and_recency(on_ground > 0.5, ts_p)
        sn_dur, sn_last = compute_action_duration_and_recency(sneaking > 0.5, ts_p)
        sp_dur, sp_last = compute_action_duration_and_recency(sprinting > 0.5, ts_p)
        ui_dur, ui_last = compute_action_duration_and_recency(using_item > 0.5, ts_p)
        sw_dur, sw_last = compute_action_duration_and_recency((swinging > 0.5) | (swing_prog > 0.0), ts_p)
        ht_dur, ht_last = compute_action_duration_and_recency((was_hit > 0.5) | (hurt_t > 0.0), ts_p)
        bp_dur, bp_last = compute_action_duration_and_recency(placed > 0.5, ts_p)

        ts_to_local = {int(t): i for i, t in enumerate(ts_p)}
        tracks[pid] = {
            "timestamp": ts_p,
            "ts_to_local": ts_to_local,
            "gamemode": data["gamemode"][row_indices].astype(np.int8),
            "isRecordingPlayer": data["isRecordingPlayer"][row_indices].astype(np.float32),
            "posX": px,
            "posY": py,
            "posZ": pz,
            "vx": vx,
            "vy": vy,
            "vz": vz,
            "yaw": data["yaw"][row_indices].astype(np.float32),
            "pitch": data["pitch"][row_indices].astype(np.float32),
            "isOnGround": on_ground,
            "isSneaking": sneaking,
            "isSprinting": sprinting,
            "isUsingItem": using_item,
            "isSwinging": swinging,
            "wasHit": was_hit,
            "didPlaceBlock": placed,
            "hasMaps": data["hasMaps"][row_indices].astype(bool),
            "swingProgress": swing_prog,
            "hurtTime": hurt_t,
            "onGround_dur": og_dur,
            "onGround_last": og_last,
            "sneaking_dur": sn_dur,
            "sneaking_last": sn_last,
            "sprinting_dur": sp_dur,
            "sprinting_last": sp_last,
            "usingItem_dur": ui_dur,
            "usingItem_last": ui_last,
            "swinging_dur": sw_dur,
            "swinging_last": sw_last,
            "hurt_dur": ht_dur,
            "hurt_last": ht_last,
            "placeBlock_dur": bp_dur,
            "placeBlock_last": bp_last,
            "armorPoints": data["armorPoints"][row_indices].astype(np.float32),
            "effectSpeed": data["effectSpeed"][row_indices].astype(np.float32),
            "effectSlowness": data["effectSlowness"][row_indices].astype(np.float32),
            "effectJumpBoost": data["effectJumpBoost"][row_indices].astype(np.float32),
            "mainHandCategory": np.clip(data["mainHandCategory"][row_indices].astype(np.int16), 0, ITEM_NUM_CLASSES_V2 - 1),
            "offHandCategory": np.clip(data["offHandCategory"][row_indices].astype(np.int16), 0, ITEM_NUM_CLASSES_V2 - 1),
            "yawSector": data["yawSector"][row_indices].astype(np.uint8),
            "floorMap": data["floorMap"][row_indices],
            "ceilMap": data["ceilMap"][row_indices],
            "poiMap": data["poiMap"][row_indices],
            "bevFlags": data["bevFlags"][row_indices],
            "voxelGrid": data["voxelGrid"][row_indices],
        }

        # Filter out short-lived anti-cheat bots (< 25 ticks = 1.25s) from neighbor index
        if n >= MIN_ENTITY_TRACK_TICKS:
            for local_i, t in enumerate(ts_p):
                ts_index.setdefault(int(t), []).append((pid, local_i))

    return tracks, ts_index


def build_v2_entity_tracks(
    e_data: Optional[Dict[str, np.ndarray]],
) -> Tuple[Dict[int, Dict[str, np.ndarray]], Dict[int, List[Tuple[int, int]]]]:
    if e_data is None or len(e_data["tick"]) == 0:
        return {}, {}

    eids = e_data["entityId"].astype(np.int64)
    ticks_all = e_data["tick"].astype(np.int64)
    unique_eids, inv = np.unique(eids, return_inverse=True)
    order = np.argsort(inv, kind="mergesort")
    sorted_inv = inv[order]
    boundaries = np.flatnonzero(np.diff(sorted_inv)) + 1
    splits = np.split(order, boundaries) if len(order) > 0 else []

    etracks: Dict[int, Dict[str, np.ndarray]] = {}
    ent_ts_index: Dict[int, List[Tuple[int, int]]] = {}

    for idx_i, row_indices in enumerate(splits):
        eid = int(unique_eids[idx_i])
        ts_e = ticks_all[row_indices]
        sort_idx = np.argsort(ts_e, kind="mergesort")
        row_indices = row_indices[sort_idx]
        ts_e = ts_e[sort_idx]

        _, rev_unique_idx = np.unique(ts_e[::-1], return_index=True)
        keep_idx = np.sort(len(ts_e) - 1 - rev_unique_idx)
        row_indices = row_indices[keep_idx]
        ts_e = ts_e[keep_idx]

        px = e_data["posX"][row_indices].astype(np.float64)
        py = e_data["posY"][row_indices].astype(np.float64)
        pz = e_data["posZ"][row_indices].astype(np.float64)
        vx_raw = e_data["vx"][row_indices].astype(np.float32)
        vy_raw = e_data["vy"][row_indices].astype(np.float32)
        vz_raw = e_data["vz"][row_indices].astype(np.float32)
        vx, vy, vz = compute_smoothed_velocity(
            ts_e,
            px,
            py,
            pz,
            window_ticks=ENTITY_VEL_WINDOW_TICKS,
            max_step_dist=8.0,
            fallback_vel=(vx_raw, vy_raw, vz_raw),
            max_speed=60.0,
        )

        ts_to_local = {int(t): i for i, t in enumerate(ts_e)}
        etracks[eid] = {
            "timestamp": ts_e,
            "ts_to_local": ts_to_local,
            "entityType": np.clip(e_data["entityType"][row_indices].astype(np.int8), 0, ENTITY_NUM_TYPES_V2 - 1),
            "posX": px,
            "posY": py,
            "posZ": pz,
            "vx": vx,
            "vy": vy,
            "vz": vz,
            "yaw": e_data["yaw"][row_indices].astype(np.float32),
            "pitch": e_data["pitch"][row_indices].astype(np.float32),
        }
        for local_i, t in enumerate(ts_e):
            ent_ts_index.setdefault(int(t), []).append((eid, local_i))

    return etracks, ent_ts_index


def compute_behavior_labels_v2(
    track: Dict[str, np.ndarray],
    t0_idx: int,
    anchor_yaw: float,
    x0: float,
    y0: float,
    z0: float,
) -> np.ndarray:
    """
    Derive 6 binary PvP behavior labels from future 20 Hz ticks:
      0: jump_0.5s
      1: strafe_flip_1s
      2: block_place_1s
      3: attack_swing_1s (swing without block placement)
      4: use_item_1s
      5: retreat_1s
    """
    labels = np.zeros(NUM_BEHAVIORS_V2, dtype=np.float32)

    sl_half = slice(t0_idx, t0_idx + 11)
    on_ground = track["isOnGround"][sl_half]
    py_half = track["posY"][sl_half]
    left_ground = np.any((on_ground[:-1] > 0.5) & (on_ground[1:] < 0.5))
    if left_ground and (py_half.max() - y0 > 0.15):
        labels[0] = 1.0

    sl_1s = slice(t0_idx + 1, t0_idx + 21)
    vx_f, _ = rotate_xz(track["vx"][sl_1s], track["vz"][sl_1s], anchor_yaw)
    if np.any(vx_f > 1.0) and np.any(vx_f < -1.0):
        labels[1] = 1.0

    placed = track["didPlaceBlock"][sl_1s] > 0.5
    if np.any(placed):
        labels[2] = 1.0

    swung_attack = (track["isSwinging"][sl_1s] > 0.5) & (~placed)
    if np.any(swung_attack):
        labels[3] = 1.0

    if np.any(track["isUsingItem"][sl_1s] > 0.5):
        labels[4] = 1.0

    dx_1s = track["posX"][sl_1s] - x0
    dz_1s = track["posZ"][sl_1s] - z0
    _, rz_1s = rotate_xz(dx_1s, dz_1s, anchor_yaw)
    if rz_1s.min() < -1.5:
        labels[5] = 1.0

    return labels


def extract_entities_v2(
    target_pid: str,
    target_track: Dict[str, np.ndarray],
    t0_idx: int,
    tracks: Dict[str, Dict[str, np.ndarray]],
    ts_index: Dict[int, List[Tuple[str, int]]],
    etracks: Dict[int, Dict[str, np.ndarray]],
    ent_ts_index: Dict[int, List[Tuple[int, int]]],
    anchor_yaw: float,
    x0: float,
    y0: float,
    z0: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract up to N=16 nearest entities at t_0:
      - Pool A: other living players (<= 64 bl) + active projectiles (<= 64 bl; stuck arrows dropped)
      - Pool B: dropped items (resource/equip, <= 24 bl)
    Reserves up to 12 slots for Pool A and up to 4 for Pool B, filling leftovers.
    Returns (ent_feats [16, 5, 31], ent_types [16], ent_pos_t0 [16, 3], ent_mask [16], ent_main_hand [16, 5]).
    """
    ent_feats = np.zeros((MAX_ENTITIES, NUM_ENTITY_STEPS, ENTITY_FEAT_DIM_V2), dtype=np.float32)
    ent_types = np.zeros(MAX_ENTITIES, dtype=np.int8)
    ent_pos_t0 = np.zeros((MAX_ENTITIES, 3), dtype=np.float32)
    ent_mask = np.ones(MAX_ENTITIES, dtype=bool)
    ent_main_hand = np.zeros((MAX_ENTITIES, NUM_ENTITY_STEPS), dtype=np.int8)

    t0_ts = int(target_track["timestamp"][t0_idx])
    pool_a: List[Tuple[float, str, object, int]] = []  # (sort_key, "player"|"ent", key, ent_type)
    pool_b: List[Tuple[float, str, object, int]] = []  # items

    for other_pid, other_local_idx in ts_index.get(t0_ts, ()):
        if other_pid == target_pid:
            continue
        ot = tracks[other_pid]
        dx = ot["posX"][other_local_idx] - x0
        dy = ot["posY"][other_local_idx] - y0
        dz = ot["posZ"][other_local_idx] - z0
        dist = float(np.sqrt(dx * dx + dy * dy + dz * dz))
        if dist <= MAX_ENTITY_DIST:
            pool_a.append((dist, "player", other_pid, 1))

    for eid, ent_local_idx in ent_ts_index.get(t0_ts, ()):
        et = etracks[eid]
        etype = int(et["entityType"][ent_local_idx])
        if etype == 2:
            # Skip stationary arrows stuck in ground/walls so they do not consume combat slots
            spd0 = float(np.sqrt(
                et["vx"][ent_local_idx] ** 2
                + et["vy"][ent_local_idx] ** 2
                + et["vz"][ent_local_idx] ** 2
            ))
            loc_p = None
            for off in (-20, -15, -10, -5):
                loc_p = et["ts_to_local"].get(t0_ts + off)
                if loc_p is not None:
                    break
            if loc_p is not None:
                disp = float(np.sqrt(
                    (et["posX"][ent_local_idx] - et["posX"][loc_p]) ** 2
                    + (et["posY"][ent_local_idx] - et["posY"][loc_p]) ** 2
                    + (et["posZ"][ent_local_idx] - et["posZ"][loc_p]) ** 2
                ))
            else:
                disp = 0.0
            if spd0 < 0.5 and (loc_p is None or disp < 0.15):
                continue

        dx = et["posX"][ent_local_idx] - x0
        dy = et["posY"][ent_local_idx] - y0
        dz = et["posZ"][ent_local_idx] - z0
        dist = float(np.sqrt(dx * dx + dy * dy + dz * dz))
        if etype in (6, 7):
            if dist <= MAX_ITEM_DIST_V2:
                # Slight priority boost for resource ingots/gems (type 6)
                sort_d = dist - 3.0 if etype == 6 else dist
                pool_b.append((sort_d, "ent", eid, etype))
        elif etype in (2, 3, 4, 5) and dist <= MAX_ENTITY_DIST:
            pool_a.append((dist, "ent", eid, etype))

    pool_a.sort(key=lambda item: item[0])
    pool_b.sort(key=lambda item: item[0])

    n_a = min(len(pool_a), 12)
    n_b = min(len(pool_b), 4)
    chosen = pool_a[:n_a] + pool_b[:n_b]
    rem = MAX_ENTITIES - len(chosen)
    if rem > 0:
        leftover_a = pool_a[n_a:]
        leftover_b = pool_b[n_b:]
        take_a = leftover_a[:rem]
        chosen.extend(take_a)
        rem -= len(take_a)
        if rem > 0:
            chosen.extend(leftover_b[:rem])

    if chosen:
        # Target kinematics & look direction at each of the 5 entity steps in anchor frame
        t_step_ref = []
        t_ts_map = target_track["ts_to_local"]
        for tick_off in ENTITY_OFFSETS_TICKS:
            t_loc = t_ts_map.get(t0_ts + int(tick_off), t0_idx)
            tx_r, tz_r = rotate_xz(target_track["posX"][t_loc] - x0, target_track["posZ"][t_loc] - z0, anchor_yaw)
            ty_r = float(target_track["posY"][t_loc] - y0)
            tvx_r, tvz_r = rotate_xz(target_track["vx"][t_loc], target_track["vz"][t_loc], anchor_yaw)
            tvy_r = float(target_track["vy"][t_loc])
            t_ry = float(target_track["yaw"][t_loc]) - anchor_yaw
            t_p = float(target_track["pitch"][t_loc])
            tlx = float(-np.sin(t_ry) * np.cos(t_p))
            tly = float(-np.sin(t_p))
            tlz = float(np.cos(t_ry) * np.cos(t_p))
            t_step_ref.append((float(tx_r), ty_r, float(tz_r), float(tvx_r), tvy_r, float(tvz_r), tlx, tly, tlz))

        for slot, (_, kind, key, etype) in enumerate(chosen[:MAX_ENTITIES]):
            if kind == "player":
                ot = tracks[key]  # type: ignore[index]
                ts_map = ot["ts_to_local"]
                for s_i, tick_off in enumerate(ENTITY_OFFSETS_TICKS):
                    loc = ts_map.get(t0_ts + int(tick_off))
                    if loc is None:
                        continue
                    dx = ot["posX"][loc] - x0
                    dy = float(np.clip(ot["posY"][loc] - y0, -64.0, 64.0))
                    dz = ot["posZ"][loc] - z0
                    rx, rz = rotate_xz(dx, dz, anchor_yaw)
                    rx = float(np.clip(rx, -64.0, 64.0))
                    rz = float(np.clip(rz, -64.0, 64.0))
                    rvx, rvz = rotate_xz(ot["vx"][loc], ot["vz"][loc], anchor_yaw)
                    rvx = float(rvx)
                    vy = float(ot["vy"][loc])
                    rvz = float(rvz)
                    rel_yaw = float(ot["yaw"][loc]) - anchor_yaw
                    pitch = float(ot["pitch"][loc])
                    is_ego = float(ot["isRecordingPlayer"][loc])

                    tx_r, ty_r, tz_r, tvx_r, tvy_r, tvz_r, tlx, tly, tlz = t_step_ref[s_i]
                    ddx = rx - tx_r
                    ddy = dy - ty_r
                    ddz = rz - tz_r
                    dist = float(np.sqrt(ddx * ddx + ddy * ddy + ddz * ddz))
                    prox = 1.0 / (1.0 + dist / 4.0)
                    closing = float(
                        np.clip(
                            -((rvx - tvx_r) * ddx + (vy - tvy_r) * ddy + (rvz - tvz_r) * ddz) / (dist + 1e-4),
                            -30.0,
                            30.0,
                        )
                        / 10.0
                    )
                    t_look_ent = float((tlx * ddx + tly * ddy + tlz * ddz) / (dist + 1e-4)) if dist > 1e-4 else 0.0
                    elx = float(-np.sin(rel_yaw) * np.cos(pitch))
                    ely = float(-np.sin(pitch))
                    elz = float(np.cos(rel_yaw) * np.cos(pitch))
                    e_look_t = float((elx * (-ddx) + ely * (-ddy) + elz * (-ddz)) / (dist + 1e-4)) if dist > 1e-4 else 0.0

                    ent_feats[slot, s_i] = [
                        rx, dy, rz,
                        rvx, vy, rvz,
                        float(np.sin(rel_yaw)), float(np.cos(rel_yaw)),
                        float(np.sin(pitch)), float(np.cos(pitch)),
                        is_ego, 1.0,
                        prox, closing, e_look_t, t_look_ent,
                        float(ot["onGround_dur"][loc]), float(ot["onGround_last"][loc]),
                        float(ot["sneaking_dur"][loc]), float(ot["sneaking_last"][loc]),
                        float(ot["sprinting_dur"][loc]), float(ot["sprinting_last"][loc]),
                        float(ot["usingItem_dur"][loc]), float(ot["usingItem_last"][loc]),
                        float(ot["swinging_dur"][loc]), float(ot["swinging_last"][loc]),
                        float(ot["hurt_dur"][loc]), float(ot["hurt_last"][loc]),
                        float(ot["placeBlock_dur"][loc]), float(ot["placeBlock_last"][loc]),
                        float(ot["armorPoints"][loc]),
                    ]
                    ent_main_hand[slot, s_i] = int(ot["mainHandCategory"][loc])
            else:
                et = etracks[key]  # type: ignore[index]
                ts_map = et["ts_to_local"]
                for s_i, tick_off in enumerate(ENTITY_OFFSETS_TICKS):
                    loc = ts_map.get(t0_ts + int(tick_off))
                    if loc is None:
                        continue
                    dx = et["posX"][loc] - x0
                    dy = float(np.clip(et["posY"][loc] - y0, -64.0, 64.0))
                    dz = et["posZ"][loc] - z0
                    rx, rz = rotate_xz(dx, dz, anchor_yaw)
                    rx = float(np.clip(rx, -64.0, 64.0))
                    rz = float(np.clip(rz, -64.0, 64.0))
                    rvx, rvz = rotate_xz(et["vx"][loc], et["vz"][loc], anchor_yaw)
                    rvx = float(rvx)
                    vy = float(et["vy"][loc])
                    rvz = float(rvz)
                    rel_yaw = float(et["yaw"][loc]) - anchor_yaw
                    pitch = float(et["pitch"][loc])

                    tx_r, ty_r, tz_r, tvx_r, tvy_r, tvz_r, tlx, tly, tlz = t_step_ref[s_i]
                    ddx = rx - tx_r
                    ddy = dy - ty_r
                    ddz = rz - tz_r
                    dist = float(np.sqrt(ddx * ddx + ddy * ddy + ddz * ddz))
                    prox = 1.0 / (1.0 + dist / 4.0)
                    closing = float(
                        np.clip(
                            -((rvx - tvx_r) * ddx + (vy - tvy_r) * ddy + (rvz - tvz_r) * ddz) / (dist + 1e-4),
                            -30.0,
                            30.0,
                        )
                        / 10.0
                    )
                    t_look_ent = float((tlx * ddx + tly * ddy + tlz * ddz) / (dist + 1e-4)) if dist > 1e-4 else 0.0
                    if etype in (2, 3, 4, 5):
                        v_norm = float(np.sqrt(rvx * rvx + vy * vy + rvz * rvz))
                        e_look_t = (
                            float((rvx * (-ddx) + vy * (-ddy) + rvz * (-ddz)) / (v_norm * dist + 1e-4))
                            if (v_norm > 0.1 and dist > 1e-4)
                            else 0.0
                        )
                    else:
                        e_look_t = 0.0

                    ent_feats[slot, s_i, :16] = [
                        rx, dy, rz,
                        rvx, vy, rvz,
                        float(np.sin(rel_yaw)), float(np.cos(rel_yaw)),
                        float(np.sin(pitch)), float(np.cos(pitch)),
                        0.0, 1.0,
                        prox, closing, e_look_t, t_look_ent,
                    ]
                    ent_main_hand[slot, s_i] = 0

            ent_pos_t0[slot] = ent_feats[slot, -1, :3]
            ent_types[slot] = etype
            ent_mask[slot] = False

    return ent_feats, ent_types, ent_pos_t0, ent_mask, ent_main_hand


def generate_v2_samples_from_match(
    p_data: Dict[str, np.ndarray],
    e_data: Optional[Dict[str, np.ndarray]] = None,
    stride_ticks: int = DEFAULT_STRIDE_TICKS,
    min_history_ticks: int = MIN_HISTORY_TICKS,
    max_stationary_ratio: float = 0.10,
    stationary_extent: float = 1.5,
    seed: int = 42,
) -> List[Dict[str, np.ndarray]]:
    tracks, ts_index = build_v2_player_tracks(p_data)
    etracks, ent_ts_index = build_v2_entity_tracks(e_data)

    active_samples: List[Dict[str, np.ndarray]] = []
    stationary_samples: List[Dict[str, np.ndarray]] = []

    for pid, track in tracks.items():
        segments = _find_contiguous_segments_raw(
            track["timestamp"], track["posX"], track["posY"], track["posZ"]
        )
        for seg_start, seg_end in segments:
            if (seg_end - seg_start) < min_history_ticks + MAX_FUTURE_TICK + 1:
                continue

            first_t0 = seg_start + min_history_ticks
            last_t0 = seg_end - 1 - MAX_FUTURE_TICK
            map_candidates = np.flatnonzero(track["hasMaps"][first_t0 : last_t0 + 1]) + first_t0
            if len(map_candidates) == 0:
                continue

            # Step by at least stride_ticks between sampled ticks while hitting hasMaps=True frames
            last_kept_tick = -10**12
            for t0 in map_candidates.tolist():
                cur_tick = int(track["timestamp"][t0])
                if cur_tick - last_kept_tick < stride_ticks:
                    continue
                last_kept_tick = cur_tick

                x0 = float(track["posX"][t0])
                y0 = float(track["posY"][t0])
                z0 = float(track["posZ"][t0])
                if "yawSector" in track:
                    anchor_yaw = float(track["yawSector"][t0]) * (0.5 * np.pi)
                else:
                    anchor_yaw = quantize_yaw_90(float(track["yaw"][t0]))

                hist_cont = np.zeros((NUM_HISTORY_TOKENS, TARGET_CONT_DIM_V2), dtype=np.float32)
                hist_main = np.zeros(NUM_HISTORY_TOKENS, dtype=np.int8)
                hist_off = np.zeros(NUM_HISTORY_TOKENS, dtype=np.int8)
                hist_mask = np.ones(NUM_HISTORY_TOKENS, dtype=bool)

                hist_indices = t0 + HISTORY_OFFSETS_TICKS
                valid_h = hist_indices >= seg_start
                valid_idx = hist_indices[valid_h]
                valid_pos = np.flatnonzero(valid_h)

                dx = track["posX"][valid_idx] - x0
                dy = track["posY"][valid_idx] - y0
                dz = track["posZ"][valid_idx] - z0
                rx, rz = rotate_xz(dx, dz, anchor_yaw)
                rvx, rvz = rotate_xz(track["vx"][valid_idx], track["vz"][valid_idx], anchor_yaw)
                rel_yaw = track["yaw"][valid_idx] - anchor_yaw
                pitch = track["pitch"][valid_idx]

                fx = np.mod(track["posX"][valid_idx], 1.0)
                fy = np.mod(track["posY"][valid_idx], 1.0).astype(np.float32)
                fz = np.mod(track["posZ"][valid_idx], 1.0)
                srx, srz = rotate_xz(fx - 0.5, fz - 0.5, anchor_yaw)
                sub_x = np.mod(srx + 0.5, 1.0).astype(np.float32)
                sub_z = np.mod(srz + 0.5, 1.0).astype(np.float32)

                hist_cont[valid_pos, 0] = rx.astype(np.float32)
                hist_cont[valid_pos, 1] = dy.astype(np.float32)
                hist_cont[valid_pos, 2] = rz.astype(np.float32)
                hist_cont[valid_pos, 3] = rvx.astype(np.float32)
                hist_cont[valid_pos, 4] = track["vy"][valid_idx]
                hist_cont[valid_pos, 5] = rvz.astype(np.float32)
                hist_cont[valid_pos, 6] = np.sin(rel_yaw).astype(np.float32)
                hist_cont[valid_pos, 7] = np.cos(rel_yaw).astype(np.float32)
                hist_cont[valid_pos, 8] = np.sin(pitch).astype(np.float32)
                hist_cont[valid_pos, 9] = np.cos(pitch).astype(np.float32)
                hist_cont[valid_pos, 10] = track["onGround_dur"][valid_idx]
                hist_cont[valid_pos, 11] = track["onGround_last"][valid_idx]
                hist_cont[valid_pos, 12] = track["sneaking_dur"][valid_idx]
                hist_cont[valid_pos, 13] = track["sneaking_last"][valid_idx]
                hist_cont[valid_pos, 14] = track["sprinting_dur"][valid_idx]
                hist_cont[valid_pos, 15] = track["sprinting_last"][valid_idx]
                hist_cont[valid_pos, 16] = track["usingItem_dur"][valid_idx]
                hist_cont[valid_pos, 17] = track["usingItem_last"][valid_idx]
                hist_cont[valid_pos, 18] = track["swinging_dur"][valid_idx]
                hist_cont[valid_pos, 19] = track["swinging_last"][valid_idx]
                hist_cont[valid_pos, 20] = track["hurt_dur"][valid_idx]
                hist_cont[valid_pos, 21] = track["hurt_last"][valid_idx]
                hist_cont[valid_pos, 22] = track["placeBlock_dur"][valid_idx]
                hist_cont[valid_pos, 23] = track["placeBlock_last"][valid_idx]
                hist_cont[valid_pos, 24] = track["swingProgress"][valid_idx]
                hist_cont[valid_pos, 25] = track["hurtTime"][valid_idx]
                hist_cont[valid_pos, 26] = track["armorPoints"][valid_idx]
                hist_cont[valid_pos, 27] = track["effectSpeed"][valid_idx]
                hist_cont[valid_pos, 28] = track["effectSlowness"][valid_idx]
                hist_cont[valid_pos, 29] = track["effectJumpBoost"][valid_idx]
                hist_cont[valid_pos, 30] = sub_x
                hist_cont[valid_pos, 31] = fy
                hist_cont[valid_pos, 32] = sub_z

                hist_main[valid_pos] = track["mainHandCategory"][valid_idx].astype(np.int8)
                hist_off[valid_pos] = track["offHandCategory"][valid_idx].astype(np.int8)
                hist_mask[valid_pos] = False

                fut_idx = t0 + FUTURE_OFFSETS_TICKS
                fdx = track["posX"][fut_idx] - x0
                fdy = track["posY"][fut_idx] - y0
                fdz = track["posZ"][fut_idx] - z0
                frx, frz = rotate_xz(fdx, fdz, anchor_yaw)
                future_traj = np.stack([frx, fdy, frz], axis=-1).astype(np.float32)

                floor_map = _decode_v2_i16_map(track["floorMap"][t0], (BEV_SIZE_V2, BEV_SIZE_V2)).astype(np.float16)
                ceil_map = _decode_v2_i16_map(track["ceilMap"][t0], (BEV_SIZE_V2, BEV_SIZE_V2)).astype(np.float16)
                poi_map = _decode_v2_u8_map(track["poiMap"][t0], (BEV_SIZE_V2, BEV_SIZE_V2))
                bev_flags = _decode_v2_u8_map(track["bevFlags"][t0], (BEV_SIZE_V2, BEV_SIZE_V2))
                voxel_grid = _decode_v2_u8_map(track["voxelGrid"][t0], VOXEL_SHAPE_ZYX_V2)

                ent_feats, ent_types, ent_pos_t0, ent_mask, ent_main_hand = extract_entities_v2(
                    pid, track, t0, tracks, ts_index, etracks, ent_ts_index,
                    anchor_yaw, x0, y0, z0,
                )
                behavior_labels = compute_behavior_labels_v2(track, t0, anchor_yaw, x0, y0, z0)

                sample = {
                    "target_cont": hist_cont,
                    "target_main_hand": hist_main,
                    "target_off_hand": hist_off,
                    "target_mask": hist_mask,
                    "entity_feats": ent_feats,
                    "entity_types": ent_types,
                    "entity_pos_t0": ent_pos_t0,
                    "entity_mask": ent_mask,
                    "entity_main_hand": ent_main_hand,
                    "floor_map": floor_map,
                    "ceil_map": ceil_map,
                    "poi_map": poi_map,
                    "bev_flags": bev_flags,
                    "voxel_grid": voxel_grid,
                    "future_traj": future_traj,
                    "behavior_labels": behavior_labels,
                    "gamemode": np.int8(track["gamemode"][t0]),
                }

                near_hist_start = len(FAR_OFFSETS_TICKS)
                near_hist_mask = ~hist_mask[near_hist_start:]
                near_hist_x = hist_cont[near_hist_start:][near_hist_mask, 0]
                near_hist_z = hist_cont[near_hist_start:][near_hist_mask, 2]
                near_fut_x = future_traj[:14, 0]
                near_fut_z = future_traj[:14, 2]
                win_x = np.concatenate([near_hist_x, near_fut_x])
                win_z = np.concatenate([near_hist_z, near_fut_z])
                near_xy_extent = float(max(np.ptp(win_x), np.ptp(win_z)))
                speed0 = float(np.linalg.norm(hist_cont[-1, 3:6]))
                disp_1s = float(np.linalg.norm(future_traj[9]))
                if near_xy_extent <= stationary_extent or (speed0 < 0.25 and disp_1s < 0.5):
                    stationary_samples.append(sample)
                else:
                    active_samples.append(sample)

    rng = np.random.default_rng(seed)
    total_raw = len(active_samples) + len(stationary_samples)
    if total_raw > 0 and max_stationary_ratio < 1.0:
        max_stat = max(1, int(total_raw * max_stationary_ratio)) if stationary_samples else 0
        if len(stationary_samples) > max_stat:
            chosen = rng.choice(len(stationary_samples), size=max_stat, replace=False)
            stationary_samples = [stationary_samples[i] for i in chosen]

    all_samples = active_samples + stationary_samples
    rng.shuffle(all_samples)
    return all_samples


def _write_v2_shard(
    chunk: List[Dict[str, np.ndarray]],
    split_dir: str,
    shard_idx: int,
    compress: bool,
) -> str:
    os.makedirs(split_dir, exist_ok=True)
    save_fn = np.savez_compressed if compress else np.savez
    arrays = {
        "target_cont": np.stack([s["target_cont"] for s in chunk], axis=0),
        "target_main_hand": np.stack([s["target_main_hand"] for s in chunk], axis=0),
        "target_off_hand": np.stack([s["target_off_hand"] for s in chunk], axis=0),
        "target_mask": np.stack([s["target_mask"] for s in chunk], axis=0),
        "entity_feats": np.stack([s["entity_feats"] for s in chunk], axis=0),
        "entity_types": np.stack([s["entity_types"] for s in chunk], axis=0),
        "entity_pos_t0": np.stack([s["entity_pos_t0"] for s in chunk], axis=0),
        "entity_mask": np.stack([s["entity_mask"] for s in chunk], axis=0),
        "entity_main_hand": np.stack([s["entity_main_hand"] for s in chunk], axis=0),
        "floor_map": np.stack([s["floor_map"] for s in chunk], axis=0),
        "ceil_map": np.stack([s["ceil_map"] for s in chunk], axis=0),
        "poi_map": np.stack([s["poi_map"] for s in chunk], axis=0),
        "bev_flags": np.stack([s["bev_flags"] for s in chunk], axis=0),
        "voxel_grid": np.stack([s["voxel_grid"] for s in chunk], axis=0),
        "future_traj": np.stack([s["future_traj"] for s in chunk], axis=0),
        "behavior_labels": np.stack([s["behavior_labels"] for s in chunk], axis=0),
        "history_dt_sec": HISTORY_DT_SEC,
        "future_dt_sec": FUTURE_DT_SEC,
        "gamemode": np.array([int(s["gamemode"]) for s in chunk], dtype=np.int8),
        "rotation_mode": np.array("discrete_90"),
        "schema_version": np.array(2, dtype=np.int8),
    }
    shard_path = os.path.join(split_dir, f"shard_{shard_idx}.npz")
    save_fn(shard_path, **arrays)
    size_mb = os.path.getsize(shard_path) / (1024 * 1024)
    print(f"  [{os.path.basename(split_dir)}] shard_{shard_idx}.npz: {len(chunk):,} samples ({size_mb:.1f} MB)")
    return shard_path


def _discover_v2_matches(data_dir: Path) -> List[Tuple[Path, Optional[Path], int]]:
    players_dir = data_dir / "players"
    entities_dir = data_dir / "entities"
    p_files = sorted(players_dir.glob("players_*.parquet")) if players_dir.is_dir() else sorted(data_dir.rglob("players_*.parquet"))
    if not p_files:
        raise FileNotFoundError(f"No v2 players_*.parquet files found under {data_dir}")

    matches: List[Tuple[Path, Optional[Path], int]] = []
    for pf in p_files:
        suffix = pf.name[len("players_") :]
        ef_cand = entities_dir / f"entities_{suffix}"
        if not ef_cand.exists():
            ef_cand = pf.parent / f"entities_{suffix}"
        ef = ef_cand if ef_cand.exists() else None
        # Read 1-row gamemode column quickly
        gm_col = pq_gm = ds.dataset([str(pf)], format="parquet").to_table(columns=["gamemode"])["gamemode"]
        gm = int(pq_gm[0].as_py()) if len(pq_gm) > 0 else 0
        matches.append((pf, ef, gm))
    return matches


def process_v2_dataset(
    data_dir: str,
    output_dir: str,
    test_ratio: float = 0.15,
    chunk_seconds: int = 60,
    stride_ticks: int = DEFAULT_STRIDE_TICKS,
    min_history_ticks: int = MIN_HISTORY_TICKS,
    max_stationary_ratio: float = 0.10,
    stationary_extent: float = 1.5,
    num_modes: int = 8,
    anchor_bridging_weight: float = 3.0,
    anchor_x_flip: bool = True,
    compress: bool = False,
    seed: int = 42,
) -> Dict[str, object]:
    """End-to-end v2 Parquet -> stratified match-level train/test NPZ shards + k-Means anchors."""
    matches = _discover_v2_matches(Path(data_dir))
    print(f"Discovered {len(matches)} v2 match file(s) in {data_dir}")
    os.makedirs(output_dir, exist_ok=True)

    rng = np.random.default_rng(seed)
    by_gm: Dict[int, List[int]] = {}
    for idx, (_, _, gm) in enumerate(matches):
        by_gm.setdefault(gm, []).append(idx)

    test_match_indices = set()
    single_match_splits = set()
    for gm, idxs in sorted(by_gm.items()):
        if len(idxs) >= 2 and test_ratio > 0.0:
            n_test = max(1, min(len(idxs) - 1, int(round(len(idxs) * test_ratio))))
            chosen = rng.choice(idxs, size=n_test, replace=False).tolist()
            test_match_indices.update(chosen)
        elif len(idxs) == 1 and test_ratio > 0.0:
            single_match_splits.add(idxs[0])

    train_buf: List[Dict[str, np.ndarray]] = []
    test_buf: List[Dict[str, np.ndarray]] = []
    train_shard_idx = 0
    test_shard_idx = 0
    train_trajs_for_kmeans: List[np.ndarray] = []
    train_gms_for_kmeans: List[np.ndarray] = []
    train_br_for_kmeans: List[np.ndarray] = []

    # Dataset audit accumulators
    split_counts: Dict[str, Dict[int, int]] = {"train": {}, "test": {}}
    beh_pos_counts = np.zeros(NUM_BEHAVIORS_V2, dtype=np.int64)
    total_train = 0
    total_test = 0
    poi_counts = np.zeros(POI_NUM_CLASSES_V2, dtype=np.int64)
    vox_counts = np.zeros(VOXEL_NUM_CLASSES_V2, dtype=np.int64)
    ent_type_counts = np.zeros(ENTITY_NUM_TYPES_V2, dtype=np.int64)
    sprint_sum = 0.0
    armor_nz = 0
    eff_any = 0

    def flush(buf: List[Dict[str, np.ndarray]], split_name: str, s_idx: int) -> int:
        rng.shuffle(buf)
        _write_v2_shard(buf, os.path.join(output_dir, split_name), s_idx, compress)
        return s_idx + 1

    def record_audit(samples: List[Dict[str, np.ndarray]], split_name: str) -> None:
        nonlocal beh_pos_counts, sprint_sum, armor_nz, eff_any
        for s in samples:
            gm = int(s["gamemode"])
            split_counts[split_name][gm] = split_counts[split_name].get(gm, 0) + 1
            beh_pos_counts += (s["behavior_labels"] > 0.5).astype(np.int64)
            poi_counts[:] += np.bincount(s["poi_map"].ravel(), minlength=POI_NUM_CLASSES_V2)[:POI_NUM_CLASSES_V2]
            vox_counts[:] += np.bincount(s["voxel_grid"].ravel(), minlength=VOXEL_NUM_CLASSES_V2)[:VOXEL_NUM_CLASSES_V2]
            valid_e = s["entity_types"][~s["entity_mask"]]
            if len(valid_e) > 0:
                ent_type_counts[:] += np.bincount(valid_e, minlength=ENTITY_NUM_TYPES_V2)[:ENTITY_NUM_TYPES_V2]
            tc_last = s["target_cont"][-1]
            if tc_last.shape[-1] >= 33:
                sprint_sum += float(tc_last[14] > 0.0)
                armor_nz += int(tc_last[26] > 0.0)
                eff_any += int(np.any(tc_last[27:30] > 0.5))
            else:
                sprint_sum += float(tc_last[12] > 0.5)
                armor_nz += int(tc_last[16] > 0.0)
                eff_any += int(np.any(tc_last[17:20] > 0.5))

    for m_idx, (p_path, e_path, gm) in enumerate(matches):
        p_data, e_data = load_v2_match_tables(p_path, e_path)
        if m_idx in single_match_splits:
            tr_mask, te_mask = split_by_time_chunks(
                p_data["tick"].astype(np.int64),
                test_ratio=test_ratio,
                chunk_seconds=chunk_seconds,
                seed=seed + m_idx,
            )
            tr_samples = generate_v2_samples_from_match(
                slice_table(p_data, tr_mask), e_data,
                stride_ticks=stride_ticks, min_history_ticks=min_history_ticks,
                max_stationary_ratio=max_stationary_ratio, stationary_extent=stationary_extent,
                seed=seed + m_idx,
            )
            te_samples = generate_v2_samples_from_match(
                slice_table(p_data, te_mask), e_data,
                stride_ticks=stride_ticks, min_history_ticks=min_history_ticks,
                max_stationary_ratio=max_stationary_ratio, stationary_extent=stationary_extent,
                seed=seed + 1000 + m_idx,
            )
        else:
            samples = generate_v2_samples_from_match(
                p_data, e_data,
                stride_ticks=stride_ticks, min_history_ticks=min_history_ticks,
                max_stationary_ratio=max_stationary_ratio, stationary_extent=stationary_extent,
                seed=seed + m_idx,
            )
            if m_idx in test_match_indices:
                tr_samples, te_samples = [], samples
            else:
                tr_samples, te_samples = samples, []

        if tr_samples:
            record_audit(tr_samples, "train")
            train_buf.extend(tr_samples)
            total_train += len(tr_samples)
            tr_ft = np.stack([s["future_traj"] for s in tr_samples], axis=0)
            tr_tc = np.stack([s["target_cont"] for s in tr_samples], axis=0)
            tr_tm = np.stack([s["target_main_hand"] for s in tr_samples], axis=0)
            tr_fm = np.stack([s["floor_map"] for s in tr_samples], axis=0)
            train_trajs_for_kmeans.append(tr_ft)
            train_gms_for_kmeans.append(np.array([int(s["gamemode"]) for s in tr_samples], dtype=np.int8))
            train_br_for_kmeans.append(detect_bridging_mask_v2(tr_tc, tr_tm, tr_fm, tr_ft))
        if te_samples:
            record_audit(te_samples, "test")
            test_buf.extend(te_samples)
            total_test += len(te_samples)

        print(
            f"  [{m_idx + 1}/{len(matches)}] {p_path.name} ({GAMEMODE_NAMES.get(gm, gm)}): "
            f"+{len(tr_samples):,} train, +{len(te_samples):,} test"
        )

        while len(train_buf) >= MAX_SAMPLES_PER_SHARD:
            chunk = train_buf[:MAX_SAMPLES_PER_SHARD]
            train_buf = train_buf[MAX_SAMPLES_PER_SHARD:]
            train_shard_idx = flush(chunk, "train", train_shard_idx)
        while len(test_buf) >= MAX_SAMPLES_PER_SHARD:
            chunk = test_buf[:MAX_SAMPLES_PER_SHARD]
            test_buf = test_buf[MAX_SAMPLES_PER_SHARD:]
            test_shard_idx = flush(chunk, "test", test_shard_idx)

    if train_buf:
        train_shard_idx = flush(train_buf, "train", train_shard_idx)
    if test_buf:
        test_shard_idx = flush(test_buf, "test", test_shard_idx)

    anchors_shape = None
    if train_trajs_for_kmeans:
        all_trajs = np.concatenate(train_trajs_for_kmeans, axis=0)
        all_gms = np.concatenate(train_gms_for_kmeans, axis=0)
        all_br = np.concatenate(train_br_for_kmeans, axis=0)
        anchor_w = compute_anchor_sample_weights(
            all_gms,
            bridging_mask=all_br,
            balance_gamemodes=True,
            bridging_weight=anchor_bridging_weight,
        )
        anchors = compute_kmeans_anchors(
            all_trajs,
            num_modes=num_modes,
            seed=seed,
            include_x_flip=anchor_x_flip,
            weights=anchor_w,
        )
        anchors_path = os.path.join(output_dir, "anchors.npy")
        np.save(anchors_path, anchors)
        anchors_shape = tuple(anchors.shape)
        print(
            f"Saved weighted k-Means anchors {anchors_shape} "
            f"(x_flip={anchor_x_flip}, br_w={anchor_bridging_weight}, br={int(all_br.sum()):,}/{len(all_br):,}) -> {anchors_path}"
        )

    tot_samples = max(1, total_train + total_test)
    print("\n" + "=" * 80)
    print(f"v2 PIPELINE SUMMARY: {total_train:,} train ({train_shard_idx} shards), {total_test:,} test ({test_shard_idx} shards)")
    print("-" * 80)
    for gm_id in sorted(set(split_counts["train"]) | set(split_counts["test"])):
        tr_c = split_counts["train"].get(gm_id, 0)
        te_c = split_counts["test"].get(gm_id, 0)
        print(f"  Gamemode {gm_id} ({GAMEMODE_NAMES.get(gm_id, '?'):14s}): train={tr_c:7,d} | test={te_c:7,d}")
    print("  Behavior positive rates:")
    for i, bname in enumerate(BEHAVIOR_NAMES_V2):
        print(f"    {bname:18s}: {100.0 * beh_pos_counts[i] / tot_samples:5.2f}%")
    print(
        f"  Target stats @ t0: sprint={100*sprint_sum/tot_samples:.1f}%, "
        f"armor>0={100*armor_nz/tot_samples:.1f}%, effects>0={100*eff_any/tot_samples:.2f}%"
    )
    print("  BEV POI nonzero counts:", {i: int(c) for i, c in enumerate(poi_counts) if i > 0 and c > 0})
    print("  Voxel class nonzero counts:", {i: int(c) for i, c in enumerate(vox_counts) if i > 0 and c > 0})
    print("  Entity type counts:", {i: int(c) for i, c in enumerate(ent_type_counts) if i > 0 and c > 0})
    print("=" * 80)

    return {
        "total_train": total_train,
        "total_test": total_test,
        "split_counts": split_counts,
        "beh_pos_counts": beh_pos_counts.tolist(),
        "poi_counts": poi_counts.tolist(),
        "vox_counts": vox_counts.tolist(),
        "ent_type_counts": ent_type_counts.tolist(),
        "anchors_shape": anchors_shape,
    }


def main():
    parser = argparse.ArgumentParser(description="20 Hz Multi-Scale MTR Data Pipeline (v1 & v2)")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory with raw .parquet files (v1 or v2)")
    parser.add_argument("--output", type=str, required=True, help="Output directory for MTR shards & anchors")
    parser.add_argument("--gamemode", type=int, default=0, help="Gamemode integer ID (v1 fallback only)")
    parser.add_argument("--rotation-mode", choices=["continuous", "discrete_90"], default="continuous")
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--chunk-seconds", type=int, default=60)
    parser.add_argument("--stride-ticks", type=int, default=DEFAULT_STRIDE_TICKS)
    parser.add_argument("--min-history-ticks", type=int, default=MIN_HISTORY_TICKS)
    parser.add_argument("--max-stationary-ratio", type=float, default=0.10)
    parser.add_argument("--stationary-extent", type=float, default=1.5)
    parser.add_argument("--num-modes", type=int, default=8, help="Number of k-Means anchors K")
    parser.add_argument("--anchor-bridging-weight", type=float, default=3.0, help="Bridging sample weight multiplier for k-Means anchors")
    parser.add_argument("--no-anchor-x-flip", action="store_true", help="Disable X-flip symmetry mirroring during k-Means anchor fitting")
    parser.add_argument("--compress", action="store_true", help="Use np.savez_compressed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_path = Path(args.data_dir)
    is_v2 = (data_path / "players").is_dir() or any(data_path.rglob("players_*.parquet"))
    if is_v2:
        process_v2_dataset(
            data_dir=args.data_dir,
            output_dir=args.output,
            test_ratio=args.test_ratio,
            chunk_seconds=args.chunk_seconds,
            stride_ticks=args.stride_ticks,
            min_history_ticks=args.min_history_ticks,
            max_stationary_ratio=args.max_stationary_ratio,
            stationary_extent=args.stationary_extent,
            num_modes=args.num_modes,
            anchor_bridging_weight=args.anchor_bridging_weight,
            anchor_x_flip=not args.no_anchor_x_flip,
            compress=args.compress,
            seed=args.seed,
        )
        return

    paths = list_parquet_files(args.data_dir)
    print(f"Found {len(paths)} v1 parquet file(s) in {args.data_dir}")
    os.makedirs(args.output, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    train_buf: List[Dict[str, np.ndarray]] = []
    test_buf: List[Dict[str, np.ndarray]] = []
    train_shard_idx = 0
    test_shard_idx = 0
    train_trajs_for_kmeans: List[np.ndarray] = []
    train_gms_for_kmeans: List[np.ndarray] = []
    train_br_for_kmeans: List[np.ndarray] = []
    total_train = 0
    total_test = 0

    def flush(buf, split_name, shard_idx):
        rng.shuffle(buf)
        _write_single_shard(
            buf, args.gamemode, os.path.join(args.output, split_name),
            shard_idx, args.rotation_mode, args.compress,
        )
        return shard_idx + 1

    if len(paths) >= 4 and args.test_ratio > 0.0:
        n_test_files = max(1, int(round(len(paths) * args.test_ratio)))
        test_file_indices = set(rng.choice(len(paths), size=n_test_files, replace=False).tolist())
    else:
        test_file_indices = None

    for f_idx, pq_path in enumerate(paths):
        print(f"\n[{f_idx + 1}/{len(paths)}] Reading {pq_path.name} ...")
        raw = load_single_parquet(pq_path)

        if test_file_indices is not None:
            is_test = f_idx in test_file_indices
            samples = generate_samples_from_split(
                raw,
                rotation_mode=args.rotation_mode,
                stride_ticks=args.stride_ticks,
                min_history_ticks=args.min_history_ticks,
                max_stationary_ratio=args.max_stationary_ratio,
                stationary_extent=args.stationary_extent,
                seed=args.seed + f_idx,
            )
            if is_test:
                test_buf.extend(samples)
                total_test += len(samples)
            else:
                train_buf.extend(samples)
                total_train += len(samples)
                if samples:
                    train_trajs_for_kmeans.append(np.stack([s["future_traj"] for s in samples], axis=0))
        else:
            tr_mask, te_mask = split_by_time_chunks(
                raw["timestamp"].astype(np.int64),
                test_ratio=args.test_ratio,
                chunk_seconds=args.chunk_seconds,
                seed=args.seed + f_idx,
            )
            tr_samples = generate_samples_from_split(
                slice_table(raw, tr_mask),
                rotation_mode=args.rotation_mode,
                stride_ticks=args.stride_ticks,
                min_history_ticks=args.min_history_ticks,
                max_stationary_ratio=args.max_stationary_ratio,
                stationary_extent=args.stationary_extent,
                seed=args.seed + f_idx,
            )
            te_samples = generate_samples_from_split(
                slice_table(raw, te_mask),
                rotation_mode=args.rotation_mode,
                stride_ticks=args.stride_ticks,
                min_history_ticks=args.min_history_ticks,
                max_stationary_ratio=args.max_stationary_ratio,
                stationary_extent=args.stationary_extent,
                seed=args.seed + 1000 + f_idx,
            )
            train_buf.extend(tr_samples)
            test_buf.extend(te_samples)
            total_train += len(tr_samples)
            total_test += len(te_samples)
            if tr_samples:
                train_trajs_for_kmeans.append(np.stack([s["future_traj"] for s in tr_samples], axis=0))

        while len(train_buf) >= MAX_SAMPLES_PER_SHARD:
            chunk = train_buf[:MAX_SAMPLES_PER_SHARD]
            train_buf = train_buf[MAX_SAMPLES_PER_SHARD:]
            train_shard_idx = flush(chunk, "train", train_shard_idx)
        while len(test_buf) >= MAX_SAMPLES_PER_SHARD:
            chunk = test_buf[:MAX_SAMPLES_PER_SHARD]
            test_buf = test_buf[MAX_SAMPLES_PER_SHARD:]
            test_shard_idx = flush(chunk, "test", test_shard_idx)

    if train_buf:
        train_shard_idx = flush(train_buf, "train", train_shard_idx)
    if test_buf:
        test_shard_idx = flush(test_buf, "test", test_shard_idx)

    print(f"\nDone! Total samples: {total_train:,} train ({train_shard_idx} shards), {total_test:,} test ({test_shard_idx} shards)")

    if train_trajs_for_kmeans:
        all_trajs = np.concatenate(train_trajs_for_kmeans, axis=0)
        anchors = compute_kmeans_anchors(all_trajs, num_modes=args.num_modes, seed=args.seed)
        anchors_path = os.path.join(args.output, "anchors.npy")
        np.save(anchors_path, anchors)
        print(f"Saved k-Means anchors {anchors.shape} -> {anchors_path}")


if __name__ == "__main__":
    main()
