"""
Enshuu-Neo Real-Time Local Inference Service (4 Hz / 250 ms)

Stateful, low-latency binary TCP / Unix-Socket inference service serving both:
  1. MTR Trajectory & Behavior Prediction (`MTRPlayerPredictor`)
  2. RL Bow-Shot Timing & Mode Selection (`BowDecisionNet`)

Design highlights for real Minecraft PvP combat (20 Hz ticks -> 4 Hz 5-tick bundles):
  - Java client buffers 5 raw 20-Hz ticks of nearby players/entities + 1x current
    41x41 BEV & 13x9x13 Voxel map per target and sends one compact binary request
    every 250 ms.
  - Python owns the rolling 520-tick (26 s) player history, 60-tick entity history,
    5-tick smoothed velocities, 7x2 action duration/recency features, stuck-arrow
    filtering, near-arrow tracking (<= 6 bl over 10 s), and 8-snapshot world-frame
    prediction buffers -> 0% feature skew between training and live inference.
  - Strict training-conformant discrete 90-degree quantization (`quantize_yaw_90`,
    no hysteresis) and exact `WorldState.java` <-> `np.rot90` rotation.
  - Zero external Python runtime dependencies beyond PyTorch, NumPy, and stdlib.

Usage:
  python inference_service.py \\
      --mtr-checkpoint checkpoints_mtr_v2_feat_5ep/best_model.pt \\
      --decision-checkpoint checkpoints_decision_v2/best_decision.pt \\
      --transport tcp --host 127.0.0.1 --port 19420
"""

from __future__ import annotations

import argparse
from collections import deque
import logging
import math
import os
import signal
import socket
import struct
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from data_pipeline import (
    BEV_SIZE_V2,
    ENTITY_FEAT_DIM_V2,
    ENTITY_NUM_TYPES_V2,
    ENTITY_VEL_WINDOW_TICKS,
    FIXED_POINT_SCALE,
    FUTURE_DT_SEC,
    HISTORY_DT_SEC,
    HISTORY_OFFSETS_TICKS,
    ITEM_NUM_CLASSES_V2,
    MAX_ENTITIES,
    MAX_TELEPORT_PER_TICK,
    MIN_ENTITY_TRACK_TICKS,
    MIN_HISTORY_TICKS,
    NUM_FUTURE_WAYPOINTS,
    NUM_HISTORY_TOKENS,
    PLAYER_VEL_WINDOW_TICKS,
    TARGET_CONT_DIM_V2,
    TICK_RATE,
    VOXEL_SHAPE_ZYX_V2,
    compute_action_duration_and_recency,
    compute_smoothed_velocity,
    extract_entities_v2,
    quantize_yaw_90,
    rotate_xz,
)
from decision_env import (
    COOLDOWN_STEPS,
    GLOBAL_STATE_DIM,
    HIST_LEN,
    MAX_IMPACT_DT,
    MODE_FEAT_DIM,
    NUM_ACTIONS,
    NUM_MODES,
    STEP_CTX_DIM,
    build_ray_basis_torch,
    interp_mtr_at_dt,
    project_modes_to_ray_frame_torch,
    rotate_mtr_to_world,
)
from decision_model import BowDecisionNet, DecisionConfig
from eval_mtr import load_model_from_checkpoint


LOGGER = logging.getLogger("enshuu.inference")

# ============================================================================
# Binary Wire Protocol Constants (v1, Little-Endian)
# ============================================================================

PROTO_MAGIC = b"ENSH"
PROTO_VERSION = 1

MSG_PING = 1
MSG_RESET = 2
MSG_NOTIFY_SHOT = 3
MSG_PREDICT = 4
MSG_DECIDE = 5
MSG_PREDICT_AND_DECIDE = 6

RESP_PONG = 0x81
RESP_ACK = 0x82
RESP_PREDICT = 0x84
RESP_DECIDE = 0x85
RESP_PREDICT_AND_DECIDE = 0x86
RESP_ERROR = 0xFF

FLAG_MAPS_PRE_ROTATED = 0x0001

# PlayerTickRecord state_bits
BIT_ON_GROUND = 1 << 0
BIT_SNEAKING = 1 << 1
BIT_SPRINTING = 1 << 2
BIT_USING_ITEM = 1 << 3
BIT_SWINGING = 1 << 4
BIT_WAS_HIT = 1 << 5
BIT_DID_PLACE_BLOCK = 1 << 6
BIT_RECORDING_PLAYER = 1 << 7
BIT_EFFECT_SPEED = 1 << 8
BIT_EFFECT_SLOWNESS = 1 << 9
BIT_EFFECT_JUMP_BOOST = 1 << 10

BEV_CELLS = BEV_SIZE_V2 * BEV_SIZE_V2  # 1681
VOXEL_CELLS = int(np.prod(VOXEL_SHAPE_ZYX_V2))  # 1521

HEADER_STRUCT = struct.Struct("<4sBBHII")        # 16 B
PLAYER_TICK_STRUCT = struct.Struct("<idddfffffHBB")  # 52 B
ENTITY_TICK_STRUCT = struct.Struct("<iBdddfffff")    # 49 B
TARGET_MAP_HDR_STRUCT = struct.Struct("<iB3x")       # 8 B
DECISION_QUERY_STRUCT = struct.Struct("<iffffffB3x") # 32 B
PRED_OUT_HDR_STRUCT = struct.Struct("<iBBHfddd")     # 36 B
DEC_OUT_HDR_STRUCT = struct.Struct("<iBBBBfddd")     # 36 B
PONG_STRUCT = struct.Struct("<BBBBBBHII")            # 16 B
ACK_STRUCT = struct.Struct("<II")                    # 8 B

TARGET_MAP_BODY_BYTES = BEV_CELLS * 2 + BEV_CELLS * 2 + BEV_CELLS + BEV_CELLS + VOXEL_CELLS  # 11607 B
TARGET_MAP_TOTAL_BYTES = TARGET_MAP_HDR_STRUCT.size + TARGET_MAP_BODY_BYTES  # 11615 B

ARROW_NEAR_RADIUS = 6.0
ARROW_LOOKBACK_TICKS = 200  # 10.0 s @ 20 Hz
MAX_PLAYER_TICKS = 520      # 26.0 s (> 15s history + 10s action duration lookback)
MAX_ENTITY_TICKS = 60       # 3.0 s entity rolling window
STALE_EVICT_TICKS = 400     # 20.0 s inactivity timeout


# ============================================================================
# Discrete 90-degree World Map Rotation (matches WorldState.java bit-for-bit)
# ============================================================================

def yaw_rad_to_sector(yaw_rad: float) -> Tuple[int, float]:
    """
    Strictly causal discrete 90-degree quantization matching WorldState.java
    and `data_pipeline.quantize_yaw_90` (NO hysteresis):
      sector = floorMod(round(yaw_rad / (pi / 2)), 4) in {0, 1, 2, 3}
      anchor_yaw = sector * (pi / 2)
    """
    anchor_yaw = quantize_yaw_90(float(yaw_rad))
    sector = int(round(anchor_yaw / (0.5 * math.pi))) % 4
    return sector, float(sector * (0.5 * math.pi))


def rotate_world_maps_to_sector(
    floor_map: np.ndarray,
    ceil_map: np.ndarray,
    poi_map: np.ndarray,
    bev_flags: np.ndarray,
    voxel_grid: np.ndarray,
    sector: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Rotate world-axis-aligned BEV [Z=41, X=41] and Voxel [Z=13, Y=9, X=13] maps
    into the discrete target sector frame matching `WorldState.sampleMapsForPlayer`:
      - BEV:   np.rot90(W, k=sector, axes=(0, 1))
      - Voxel: np.rot90(W, k=sector, axes=(0, 2))
    """
    k = int(sector) % 4
    if k == 0:
        return floor_map, ceil_map, poi_map, bev_flags, voxel_grid
    return (
        np.ascontiguousarray(np.rot90(floor_map, k=k, axes=(0, 1))),
        np.ascontiguousarray(np.rot90(ceil_map, k=k, axes=(0, 1))),
        np.ascontiguousarray(np.rot90(poi_map, k=k, axes=(0, 1))),
        np.ascontiguousarray(np.rot90(bev_flags, k=k, axes=(0, 1))),
        np.ascontiguousarray(np.rot90(voxel_grid, k=k, axes=(0, 2))),
    )


# ============================================================================
# Data Classes for Parsed Wire Requests & Structured Python Client Results
# ============================================================================

@dataclass
class PlayerTickData:
    player_id: int
    pos_x: float
    pos_y: float
    pos_z: float
    yaw_deg: float
    pitch_deg: float
    swing_progress: float
    hurt_time: float
    armor_points: float
    state_bits: int
    main_hand_cat: int
    off_hand_cat: int


@dataclass
class EntityTickData:
    entity_id: int
    entity_type: int
    pos_x: float
    pos_y: float
    pos_z: float
    vel_x: float
    vel_y: float
    vel_z: float
    yaw_deg: float
    pitch_deg: float


@dataclass
class TickFrameData:
    tick: int
    players: List[PlayerTickData]
    entities: List[EntityTickData]


@dataclass
class TargetMapData:
    target_id: int
    gamemode: int
    floor_i16: np.ndarray     # [41, 41] int16
    ceil_i16: np.ndarray      # [41, 41] int16
    poi_u8: np.ndarray        # [41, 41] uint8
    bev_flags_u8: np.ndarray  # [41, 41] uint8
    voxel_u8: np.ndarray      # [13, 9, 13] uint8


@dataclass
class DecisionQueryData:
    target_id: int
    delta_t_impact: float
    ray_dir_x: float
    ray_dir_y: float
    ray_dir_z: float
    bow_cooldown_sec: float
    miss_penalty: float
    deterministic: bool


@dataclass
class PredictionSnapshot:
    tick: int
    anchor_pos: np.ndarray    # [3] float64
    trajs_world: np.ndarray   # [6, 22, 3] float32 (world-aligned offset from anchor_pos)
    sigmas_world: np.ndarray  # [6, 22, 3] float32
    rhos_world: np.ndarray    # [6, 22] float32
    mode_probs: np.ndarray    # [6] float32
    beh_probs: np.ndarray     # [6] float32


@dataclass
class PredictionOutputData:
    target_id: int
    valid: bool
    yaw_sector: int
    history_ticks: int
    anchor_yaw_rad: float
    anchor_pos: np.ndarray        # [3] float64
    trajs_world: np.ndarray       # [6, 22, 3] float32 (offsets from anchor_pos)
    sigmas_world: np.ndarray      # [6, 22, 3] float32
    rhos_world: np.ndarray        # [6, 22] float32
    mode_probs: np.ndarray        # [6] float32
    behavior_probs: np.ndarray    # [6] float32


@dataclass
class DecisionOutputData:
    target_id: int
    valid: bool
    action: int                   # 0=WAIT, 1..6=SHOOT mode k-1
    best_mode: int                # 0..5
    hist_snapshots: int
    value: float
    aim_pos_world: np.ndarray     # [3] float64
    mode_aim_offsets: np.ndarray  # [6, 3] float32
    p_hit: np.ndarray             # [6] float32
    analytic_p_hit: np.ndarray    # [6] float32
    action_probs: np.ndarray      # [7] float32


# ============================================================================
# Stateful Rolling World & Target Tracker
# ============================================================================

@dataclass
class _PlayerRollingBuffer:
    ticks: Deque[int] = field(default_factory=lambda: deque(maxlen=MAX_PLAYER_TICKS))
    pos_x: Deque[float] = field(default_factory=lambda: deque(maxlen=MAX_PLAYER_TICKS))
    pos_y: Deque[float] = field(default_factory=lambda: deque(maxlen=MAX_PLAYER_TICKS))
    pos_z: Deque[float] = field(default_factory=lambda: deque(maxlen=MAX_PLAYER_TICKS))
    yaw_rad: Deque[float] = field(default_factory=lambda: deque(maxlen=MAX_PLAYER_TICKS))
    pitch_rad: Deque[float] = field(default_factory=lambda: deque(maxlen=MAX_PLAYER_TICKS))
    swing_progress: Deque[float] = field(default_factory=lambda: deque(maxlen=MAX_PLAYER_TICKS))
    hurt_time: Deque[float] = field(default_factory=lambda: deque(maxlen=MAX_PLAYER_TICKS))
    armor_points: Deque[float] = field(default_factory=lambda: deque(maxlen=MAX_PLAYER_TICKS))
    state_bits: Deque[int] = field(default_factory=lambda: deque(maxlen=MAX_PLAYER_TICKS))
    main_hand: Deque[int] = field(default_factory=lambda: deque(maxlen=MAX_PLAYER_TICKS))
    off_hand: Deque[int] = field(default_factory=lambda: deque(maxlen=MAX_PLAYER_TICKS))
    cached_track: Optional[Dict[str, np.ndarray]] = None
    dirty: bool = True

    def append_tick(self, tick: int, p: PlayerTickData) -> None:
        if self.ticks and tick <= self.ticks[-1]:
            if tick == self.ticks[-1]:
                # Replace duplicate tick cleanly
                self.pos_x[-1] = p.pos_x
                self.pos_y[-1] = p.pos_y
                self.pos_z[-1] = p.pos_z
                self.yaw_rad[-1] = math.radians(p.yaw_deg)
                self.pitch_rad[-1] = math.radians(p.pitch_deg)
                self.swing_progress[-1] = p.swing_progress
                self.hurt_time[-1] = p.hurt_time
                self.armor_points[-1] = p.armor_points
                self.state_bits[-1] = int(p.state_bits)
                self.main_hand[-1] = int(p.main_hand_cat)
                self.off_hand[-1] = int(p.off_hand_cat)
                self.dirty = True
                return
            # Backwards tick (world reset / replay restart): clear player history
            self.clear()
        self.ticks.append(int(tick))
        self.pos_x.append(float(p.pos_x))
        self.pos_y.append(float(p.pos_y))
        self.pos_z.append(float(p.pos_z))
        self.yaw_rad.append(math.radians(float(p.yaw_deg)))
        self.pitch_rad.append(math.radians(float(p.pitch_deg)))
        self.swing_progress.append(float(p.swing_progress))
        self.hurt_time.append(float(p.hurt_time))
        self.armor_points.append(float(p.armor_points))
        self.state_bits.append(int(p.state_bits))
        self.main_hand.append(int(p.main_hand_cat))
        self.off_hand.append(int(p.off_hand_cat))
        self.dirty = True

    def clear(self) -> None:
        self.ticks.clear()
        self.pos_x.clear()
        self.pos_y.clear()
        self.pos_z.clear()
        self.yaw_rad.clear()
        self.pitch_rad.clear()
        self.swing_progress.clear()
        self.hurt_time.clear()
        self.armor_points.clear()
        self.state_bits.clear()
        self.main_hand.clear()
        self.off_hand.clear()
        self.cached_track = None
        self.dirty = True

    def get_track(self) -> Dict[str, np.ndarray]:
        if not self.dirty and self.cached_track is not None:
            return self.cached_track

        ts_p = np.asarray(self.ticks, dtype=np.int64)
        px = np.asarray(self.pos_x, dtype=np.float64)
        py = np.asarray(self.pos_y, dtype=np.float64)
        pz = np.asarray(self.pos_z, dtype=np.float64)
        vx, vy, vz = compute_smoothed_velocity(
            ts_p,
            px,
            py,
            pz,
            window_ticks=PLAYER_VEL_WINDOW_TICKS,
            max_step_dist=MAX_TELEPORT_PER_TICK,
            max_speed=30.0,
        )

        bits = np.asarray(self.state_bits, dtype=np.uint16)
        on_ground = ((bits & BIT_ON_GROUND) != 0)
        sneaking = ((bits & BIT_SNEAKING) != 0)
        sprinting = ((bits & BIT_SPRINTING) != 0)
        using_item = ((bits & BIT_USING_ITEM) != 0)
        swinging = ((bits & BIT_SWINGING) != 0)
        was_hit = ((bits & BIT_WAS_HIT) != 0)
        placed = ((bits & BIT_DID_PLACE_BLOCK) != 0)
        is_rec = ((bits & BIT_RECORDING_PLAYER) != 0).astype(np.float32)
        eff_speed = ((bits & BIT_EFFECT_SPEED) != 0).astype(np.float32)
        eff_slow = ((bits & BIT_EFFECT_SLOWNESS) != 0).astype(np.float32)
        eff_jump = ((bits & BIT_EFFECT_JUMP_BOOST) != 0).astype(np.float32)

        swing_prog = np.asarray(self.swing_progress, dtype=np.float32)
        hurt_t = np.asarray(self.hurt_time, dtype=np.float32)

        og_dur, og_last = compute_action_duration_and_recency(on_ground, ts_p)
        sn_dur, sn_last = compute_action_duration_and_recency(sneaking, ts_p)
        sp_dur, sp_last = compute_action_duration_and_recency(sprinting, ts_p)
        ui_dur, ui_last = compute_action_duration_and_recency(using_item, ts_p)
        sw_dur, sw_last = compute_action_duration_and_recency(swinging | (swing_prog > 0.0), ts_p)
        ht_dur, ht_last = compute_action_duration_and_recency(was_hit | (hurt_t > 0.0), ts_p)
        bp_dur, bp_last = compute_action_duration_and_recency(placed, ts_p)

        ts_to_local = {int(t): i for i, t in enumerate(ts_p.tolist())}
        track = {
            "timestamp": ts_p,
            "ts_to_local": ts_to_local,
            "isRecordingPlayer": is_rec,
            "posX": px,
            "posY": py,
            "posZ": pz,
            "vx": vx,
            "vy": vy,
            "vz": vz,
            "yaw": np.asarray(self.yaw_rad, dtype=np.float32),
            "pitch": np.asarray(self.pitch_rad, dtype=np.float32),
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
            "armorPoints": np.asarray(self.armor_points, dtype=np.float32),
            "effectSpeed": eff_speed,
            "effectSlowness": eff_slow,
            "effectJumpBoost": eff_jump,
            "mainHandCategory": np.clip(np.asarray(self.main_hand, dtype=np.int16), 0, ITEM_NUM_CLASSES_V2 - 1),
            "offHandCategory": np.clip(np.asarray(self.off_hand, dtype=np.int16), 0, ITEM_NUM_CLASSES_V2 - 1),
        }
        self.cached_track = track
        self.dirty = False
        return track


@dataclass
class _EntityRollingBuffer:
    ticks: Deque[int] = field(default_factory=lambda: deque(maxlen=MAX_ENTITY_TICKS))
    etypes: Deque[int] = field(default_factory=lambda: deque(maxlen=MAX_ENTITY_TICKS))
    pos_x: Deque[float] = field(default_factory=lambda: deque(maxlen=MAX_ENTITY_TICKS))
    pos_y: Deque[float] = field(default_factory=lambda: deque(maxlen=MAX_ENTITY_TICKS))
    pos_z: Deque[float] = field(default_factory=lambda: deque(maxlen=MAX_ENTITY_TICKS))
    vel_x: Deque[float] = field(default_factory=lambda: deque(maxlen=MAX_ENTITY_TICKS))
    vel_y: Deque[float] = field(default_factory=lambda: deque(maxlen=MAX_ENTITY_TICKS))
    vel_z: Deque[float] = field(default_factory=lambda: deque(maxlen=MAX_ENTITY_TICKS))
    yaw_rad: Deque[float] = field(default_factory=lambda: deque(maxlen=MAX_ENTITY_TICKS))
    pitch_rad: Deque[float] = field(default_factory=lambda: deque(maxlen=MAX_ENTITY_TICKS))
    cached_track: Optional[Dict[str, np.ndarray]] = None
    dirty: bool = True

    def append_tick(self, tick: int, e: EntityTickData) -> None:
        if self.ticks and tick <= self.ticks[-1]:
            if tick == self.ticks[-1]:
                self.etypes[-1] = int(e.entity_type)
                self.pos_x[-1] = float(e.pos_x)
                self.pos_y[-1] = float(e.pos_y)
                self.pos_z[-1] = float(e.pos_z)
                self.vel_x[-1] = float(e.vel_x)
                self.vel_y[-1] = float(e.vel_y)
                self.vel_z[-1] = float(e.vel_z)
                self.yaw_rad[-1] = math.radians(float(e.yaw_deg))
                self.pitch_rad[-1] = math.radians(float(e.pitch_deg))
                self.dirty = True
                return
            self.clear()
        self.ticks.append(int(tick))
        self.etypes.append(int(e.entity_type))
        self.pos_x.append(float(e.pos_x))
        self.pos_y.append(float(e.pos_y))
        self.pos_z.append(float(e.pos_z))
        self.vel_x.append(float(e.vel_x))
        self.vel_y.append(float(e.vel_y))
        self.vel_z.append(float(e.vel_z))
        self.yaw_rad.append(math.radians(float(e.yaw_deg)))
        self.pitch_rad.append(math.radians(float(e.pitch_deg)))
        self.dirty = True

    def clear(self) -> None:
        self.ticks.clear()
        self.etypes.clear()
        self.pos_x.clear()
        self.pos_y.clear()
        self.pos_z.clear()
        self.vel_x.clear()
        self.vel_y.clear()
        self.vel_z.clear()
        self.yaw_rad.clear()
        self.pitch_rad.clear()
        self.cached_track = None
        self.dirty = True

    def get_track(self) -> Dict[str, np.ndarray]:
        if not self.dirty and self.cached_track is not None:
            return self.cached_track

        ts_e = np.asarray(self.ticks, dtype=np.int64)
        px = np.asarray(self.pos_x, dtype=np.float64)
        py = np.asarray(self.pos_y, dtype=np.float64)
        pz = np.asarray(self.pos_z, dtype=np.float64)
        vx_raw = np.asarray(self.vel_x, dtype=np.float32)
        vy_raw = np.asarray(self.vel_y, dtype=np.float32)
        vz_raw = np.asarray(self.vel_z, dtype=np.float32)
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
        ts_to_local = {int(t): i for i, t in enumerate(ts_e.tolist())}
        track = {
            "timestamp": ts_e,
            "ts_to_local": ts_to_local,
            "entityType": np.clip(np.asarray(self.etypes, dtype=np.int8), 0, ENTITY_NUM_TYPES_V2 - 1),
            "posX": px,
            "posY": py,
            "posZ": pz,
            "vx": vx,
            "vy": vy,
            "vz": vz,
            "yaw": np.asarray(self.yaw_rad, dtype=np.float32),
            "pitch": np.asarray(self.pitch_rad, dtype=np.float32),
        }
        self.cached_track = track
        self.dirty = False
        return track


class WorldStateTracker:
    """
    Maintains rolling world histories per player/entity, computes training-identical
    MTR input tensors, near-arrow & own-shot memory, and 8-snapshot Decision buffers.
    """

    def __init__(self, stale_evict_ticks: int = STALE_EVICT_TICKS) -> None:
        self.stale_evict_ticks = int(stale_evict_ticks)
        self.latest_tick: int = -10**9
        self.players: Dict[int, _PlayerRollingBuffer] = {}
        self.entities: Dict[int, _EntityRollingBuffer] = {}
        self.snapshots: Dict[int, Deque[PredictionSnapshot]] = {}
        # Near moving arrow sightings per player: list of (tick, entity_id)
        self.near_arrows: Dict[int, Deque[Tuple[int, int]]] = {}
        # Own shots per player (matching target_id or -1 broadcast): [shot_tick, matched_eid_or_None]
        self.own_shots: Dict[int, Deque[List[Optional[int]]]] = {}

    def reset(self, target_id: int = -1) -> None:
        if target_id < 0:
            self.latest_tick = -10**9
            self.players.clear()
            self.entities.clear()
            self.snapshots.clear()
            self.near_arrows.clear()
            self.own_shots.clear()
            return
        self.players.pop(target_id, None)
        self.snapshots.pop(target_id, None)
        self.near_arrows.pop(target_id, None)
        self.own_shots.pop(target_id, None)

    def notify_shot(self, tick: int, target_id: int = -1) -> None:
        if target_id < 0:
            if not self.players and not self.snapshots:
                self.own_shots.setdefault(-1, deque(maxlen=64)).append([int(tick), None])
                return
            for pid in set(self.players.keys()) | set(self.snapshots.keys()):
                dq = self.own_shots.setdefault(pid, deque(maxlen=64))
                dq.append([int(tick), None])
            return
        dq = self.own_shots.setdefault(int(target_id), deque(maxlen=64))
        dq.append([int(tick), None])

    def ingest_bundle(self, frames: Sequence[TickFrameData]) -> None:
        if not frames:
            return
        frames_sorted = sorted(frames, key=lambda f: f.tick)
        for frame in frames_sorted:
            t = int(frame.tick)
            if self.latest_tick > -10**8 and t < self.latest_tick - 40:
                # Server/match tick clock restarted -> full state reset
                self.reset(-1)
            self.latest_tick = max(self.latest_tick, t)

            for p in frame.players:
                buf = self.players.get(p.player_id)
                if buf is None:
                    buf = _PlayerRollingBuffer()
                    self.players[p.player_id] = buf
                    # Copy global unscoped notifications if any existed prior to tracking
                    if -1 in self.own_shots and p.player_id not in self.own_shots:
                        self.own_shots[p.player_id] = deque([item[:] for item in self.own_shots[-1]], maxlen=64)
                buf.append_tick(t, p)

            for e in frame.entities:
                ebuf = self.entities.get(e.entity_id)
                if ebuf is None:
                    ebuf = _EntityRollingBuffer()
                    self.entities[e.entity_id] = ebuf
                ebuf.append_tick(t, e)

            # Check moving arrows within ARROW_NEAR_RADIUS of active players on this tick
            for e in frame.entities:
                if int(e.entity_type) != 2:
                    continue
                ebuf = self.entities[e.entity_id]
                is_moving = False
                if len(ebuf.ticks) >= 2:
                    dt_e = int(ebuf.ticks[-1]) - int(ebuf.ticks[-2])
                    if 0 < dt_e <= 3:
                        disp = math.sqrt(
                            (ebuf.pos_x[-1] - ebuf.pos_x[-2]) ** 2
                            + (ebuf.pos_y[-1] - ebuf.pos_y[-2]) ** 2
                            + (ebuf.pos_z[-1] - ebuf.pos_z[-2]) ** 2
                        )
                        if disp > 0.1:
                            is_moving = True
                if not is_moving:
                    spd = math.sqrt(e.vel_x ** 2 + e.vel_y ** 2 + e.vel_z ** 2)
                    if spd > 0.5:
                        is_moving = True
                if not is_moving:
                    continue

                for p in frame.players:
                    dx = e.pos_x - p.pos_x
                    dy = e.pos_y - p.pos_y
                    dz = e.pos_z - p.pos_z
                    if dx * dx + dy * dy + dz * dz <= ARROW_NEAR_RADIUS * ARROW_NEAR_RADIUS:
                        self.near_arrows.setdefault(p.player_id, deque(maxlen=512)).append((t, int(e.entity_id)))

        self._evict_stale()

    def _evict_stale(self) -> None:
        cutoff = self.latest_tick - self.stale_evict_ticks
        stale_players = [pid for pid, b in self.players.items() if not b.ticks or b.ticks[-1] < cutoff]
        for pid in stale_players:
            self.reset(pid)
        stale_ents = [eid for eid, b in self.entities.items() if not b.ticks or b.ticks[-1] < cutoff]
        for eid in stale_ents:
            self.entities.pop(eid, None)

    def _build_scene_indices(self) -> Tuple[
        Dict[str, Dict[str, np.ndarray]],
        Dict[int, List[Tuple[str, int]]],
        Dict[int, Dict[str, np.ndarray]],
        Dict[int, List[Tuple[int, int]]],
    ]:
        tracks: Dict[str, Dict[str, np.ndarray]] = {}
        ts_index: Dict[int, List[Tuple[str, int]]] = {}
        for pid, pbuf in self.players.items():
            if not pbuf.ticks:
                continue
            key = str(pid)
            tr = pbuf.get_track()
            tracks[key] = tr
            if len(tr["timestamp"]) >= MIN_ENTITY_TRACK_TICKS:
                for local_i, tick_val in enumerate(tr["timestamp"].tolist()):
                    ts_index.setdefault(int(tick_val), []).append((key, local_i))

        etracks: Dict[int, Dict[str, np.ndarray]] = {}
        ent_ts_index: Dict[int, List[Tuple[int, int]]] = {}
        for eid, ebuf in self.entities.items():
            if not ebuf.ticks:
                continue
            etr = ebuf.get_track()
            etracks[eid] = etr
            for local_i, tick_val in enumerate(etr["timestamp"].tolist()):
                ent_ts_index.setdefault(int(tick_val), []).append((eid, local_i))

        return tracks, ts_index, etracks, ent_ts_index

    def build_mtr_target_features(
        self,
        tmap: TargetMapData,
        maps_pre_rotated: bool,
        scene_indices: Optional[Tuple] = None,
    ) -> Optional[Dict[str, object]]:
        pbuf = self.players.get(tmap.target_id)
        if pbuf is None or not pbuf.ticks:
            return None

        if scene_indices is None:
            tracks, ts_index, etracks, ent_ts_index = self._build_scene_indices()
        else:
            tracks, ts_index, etracks, ent_ts_index = scene_indices

        pid_key = str(tmap.target_id)
        track = tracks[pid_key]
        ts = track["timestamp"]
        t0 = len(ts) - 1

        # Identify start of current contiguous segment ending at t0 (teleport / tick-gap boundary)
        seg_start = 0
        if len(ts) > 1:
            dt = np.diff(ts)
            dx = np.diff(track["posX"])
            dy = np.diff(track["posY"])
            dz = np.diff(track["posZ"])
            dist = np.sqrt(dx * dx + dy * dy + dz * dz)
            breaks = np.flatnonzero((dt != 1) | (dist > MAX_TELEPORT_PER_TICK)) + 1
            if len(breaks) > 0:
                seg_start = int(breaks[-1])

        x0 = float(track["posX"][t0])
        y0 = float(track["posY"][t0])
        z0 = float(track["posZ"][t0])
        sector, anchor_yaw = yaw_rad_to_sector(float(track["yaw"][t0]))

        hist_cont = np.zeros((NUM_HISTORY_TOKENS, TARGET_CONT_DIM_V2), dtype=np.float32)
        hist_main = np.zeros(NUM_HISTORY_TOKENS, dtype=np.int64)
        hist_off = np.zeros(NUM_HISTORY_TOKENS, dtype=np.int64)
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

        hist_main[valid_pos] = track["mainHandCategory"][valid_idx].astype(np.int64)
        hist_off[valid_pos] = track["offHandCategory"][valid_idx].astype(np.int64)
        hist_mask[valid_pos] = False

        floor_f = tmap.floor_i16.astype(np.float32) / float(FIXED_POINT_SCALE)
        ceil_f = tmap.ceil_i16.astype(np.float32) / float(FIXED_POINT_SCALE)
        poi_i = tmap.poi_u8.astype(np.int64)
        bev_flags = tmap.bev_flags_u8
        vox_i = tmap.voxel_u8.astype(np.int64)

        if not maps_pre_rotated:
            floor_f, ceil_f, poi_i, bev_flags, vox_i = rotate_world_maps_to_sector(
                floor_f, ceil_f, poi_i, bev_flags, vox_i, sector
            )

        ent_feats, ent_types, ent_pos_t0, ent_mask, ent_main_hand = extract_entities_v2(
            pid_key, track, t0, tracks, ts_index, etracks, ent_ts_index,
            anchor_yaw, x0, y0, z0,
        )

        return {
            "target_id": tmap.target_id,
            "tick": int(ts[t0]),
            "history_ticks": int(len(ts) - seg_start),
            "yaw_sector": sector,
            "anchor_yaw": anchor_yaw,
            "anchor_pos": np.array([x0, y0, z0], dtype=np.float64),
            "target_cont": hist_cont,
            "target_main_hand": hist_main,
            "target_off_hand": hist_off,
            "target_mask": hist_mask,
            "entity_feats": ent_feats,
            "entity_types": ent_types.astype(np.int64),
            "entity_pos_t0": ent_pos_t0,
            "entity_mask": ent_mask,
            "entity_main_hand": ent_main_hand.astype(np.int64),
            "floor_map": floor_f,
            "ceil_map": ceil_f,
            "poi_map": poi_i,
            "bev_flags": bev_flags,
            "voxel_grid": vox_i,
            "gamemode": int(np.clip(tmap.gamemode, 0, 3)),
        }

    def push_prediction_snapshot(self, target_id: int, snap: PredictionSnapshot) -> None:
        dq = self.snapshots.get(target_id)
        if dq is None:
            dq = deque(maxlen=HIST_LEN)
            self.snapshots[target_id] = dq
        if dq:
            if snap.tick == dq[-1].tick:
                dq[-1] = snap
                return
            if snap.tick < dq[-1].tick - 40:
                dq.clear()
        dq.append(snap)

    def get_arrow_stats_10s(self, target_id: int, current_tick: int) -> Tuple[float, float]:
        """
        Compute live `(t_last_arr_sec, arr_10s)` matching `decision_env.py` & `precompute_decision_data.py`,
        linking any moving arrow arriving within <= 6 bl of target after our `NOTIFY_SHOT` to avoid double-counting.
        """
        win_start = int(current_tick) - ARROW_LOOKBACK_TICKS

        own_dq = self.own_shots.get(target_id)
        if own_dq is not None:
            while own_dq and int(own_dq[0][0]) <= win_start:
                own_dq.popleft()

        near_dq = self.near_arrows.get(target_id)
        if near_dq is not None:
            while near_dq and int(near_dq[0][0]) <= win_start:
                near_dq.popleft()

        own_list = list(own_dq) if own_dq is not None else []
        near_list = list(near_dq) if near_dq is not None else []

        # Link previously matched eids and attempt greedy FIFO match for newly arrived moving arrows
        linked_eids = {int(entry[1]) for entry in own_list if entry[1] is not None}
        for hit_t, eid in near_list:
            if eid in linked_eids:
                continue
            for entry in own_list:
                shot_t = int(entry[0])
                if entry[1] is None and shot_t <= hit_t <= shot_t + 100:
                    entry[1] = int(eid)
                    linked_eids.add(int(eid))
                    break

        unique_unlinked_eids = {eid for _, eid in near_list if eid not in linked_eids}
        arr_count = len(own_list) + len(unique_unlinked_eids)

        last_event_tick: Optional[int] = None
        for entry in own_list:
            st = int(entry[0])
            if st <= current_tick and (last_event_tick is None or st > last_event_tick):
                last_event_tick = st
        for hit_t, eid in near_list:
            if eid not in linked_eids and hit_t <= current_tick:
                if last_event_tick is None or hit_t > last_event_tick:
                    last_event_tick = int(hit_t)

        if last_event_tick is None:
            return 10.0, float(arr_count)
        dt_sec = max(0.0, min(10.0, float(current_tick - last_event_tick) / float(TICK_RATE)))
        return dt_sec, float(arr_count)


# ============================================================================
# GPU Inference Engine (MTR + BowDecisionNet)
# ============================================================================

class EnshuuInferenceEngine:
    """Thread-safe batched GPU inference engine with preallocated staging buffers."""

    def __init__(
        self,
        mtr_ckpt_path: str,
        decision_ckpt_path: Optional[str] = None,
        device_str: str = "auto",
        max_batch: int = 16,
    ) -> None:
        if device_str == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device_str)
        self.max_batch = max(1, int(max_batch))
        self.gpu_lock = threading.Lock()

        LOGGER.info("Loading MTR checkpoint %s onto %s...", mtr_ckpt_path, self.device)
        self.mtr_model, _ = load_model_from_checkpoint(mtr_ckpt_path, self.device)
        self.mtr_model.eval()
        self.num_modes = int(self.mtr_model.cfg.num_modes)
        self.history_dt_sec_dev = torch.from_numpy(HISTORY_DT_SEC).to(self.device)

        self.decision_model: Optional[BowDecisionNet] = None
        if decision_ckpt_path is not None and os.path.exists(decision_ckpt_path):
            LOGGER.info("Loading Decision checkpoint %s onto %s...", decision_ckpt_path, self.device)
            d_ckpt = torch.load(decision_ckpt_path, map_location=self.device, weights_only=False)
            d_cfg = DecisionConfig(**d_ckpt["config"])
            d_modes = int(getattr(d_cfg, "num_modes", NUM_MODES))
            if d_modes != self.num_modes:
                LOGGER.warning(
                    "Decision checkpoint %s has num_modes=%d != MTR num_modes=%d; skipping Decision model.",
                    decision_ckpt_path, d_modes, self.num_modes,
                )
            else:
                self.decision_model = BowDecisionNet(d_cfg).to(self.device)
                self.decision_model.load_state_dict(d_ckpt["model_state_dict"])
                self.decision_model.eval()
        elif decision_ckpt_path is not None:
            LOGGER.warning("Decision checkpoint %s not found; DECIDE requests will error.", decision_ckpt_path)

        # Preallocated pinned CPU staging buffers up to `max_batch` for fast H2D transfer
        use_pin = self.device.type == "cuda"
        B = self.max_batch
        self._buf_target_cont = torch.zeros((B, NUM_HISTORY_TOKENS, TARGET_CONT_DIM_V2), dtype=torch.float32, pin_memory=use_pin)
        self._buf_target_main = torch.zeros((B, NUM_HISTORY_TOKENS), dtype=torch.int64, pin_memory=use_pin)
        self._buf_target_off = torch.zeros((B, NUM_HISTORY_TOKENS), dtype=torch.int64, pin_memory=use_pin)
        self._buf_target_mask = torch.zeros((B, NUM_HISTORY_TOKENS), dtype=torch.bool, pin_memory=use_pin)
        self._buf_ent_feats = torch.zeros((B, MAX_ENTITIES, 5, ENTITY_FEAT_DIM_V2), dtype=torch.float32, pin_memory=use_pin)
        self._buf_ent_types = torch.zeros((B, MAX_ENTITIES), dtype=torch.int64, pin_memory=use_pin)
        self._buf_ent_pos = torch.zeros((B, MAX_ENTITIES, 3), dtype=torch.float32, pin_memory=use_pin)
        self._buf_ent_mask = torch.zeros((B, MAX_ENTITIES), dtype=torch.bool, pin_memory=use_pin)
        self._buf_ent_main = torch.zeros((B, MAX_ENTITIES, 5), dtype=torch.int64, pin_memory=use_pin)
        self._buf_floor = torch.zeros((B, BEV_SIZE_V2, BEV_SIZE_V2), dtype=torch.float32, pin_memory=use_pin)
        self._buf_ceil = torch.zeros((B, BEV_SIZE_V2, BEV_SIZE_V2), dtype=torch.float32, pin_memory=use_pin)
        self._buf_poi = torch.zeros((B, BEV_SIZE_V2, BEV_SIZE_V2), dtype=torch.int64, pin_memory=use_pin)
        self._buf_bev_flags = torch.zeros((B, BEV_SIZE_V2, BEV_SIZE_V2), dtype=torch.uint8, pin_memory=use_pin)
        self._buf_voxel = torch.zeros((B, *VOXEL_SHAPE_ZYX_V2), dtype=torch.int64, pin_memory=use_pin)
        self._buf_gamemode = torch.zeros((B,), dtype=torch.int64, pin_memory=use_pin)

        self._warmup()

    def _warmup(self) -> None:
        batch_sizes = [1] if self.max_batch < 4 else [1, 4]
        with self.gpu_lock, torch.inference_mode():
            for b in batch_sizes:
                self.mtr_model(
                    target_cont=self._buf_target_cont[:b].to(self.device),
                    target_main_hand=self._buf_target_main[:b].to(self.device),
                    target_off_hand=self._buf_target_off[:b].to(self.device),
                    target_mask=self._buf_target_mask[:b].to(self.device),
                    history_dt_sec=self.history_dt_sec_dev,
                    entity_feats=self._buf_ent_feats[:b].to(self.device),
                    entity_types=self._buf_ent_types[:b].to(self.device),
                    entity_pos_t0=self._buf_ent_pos[:b].to(self.device),
                    entity_mask=self._buf_ent_mask[:b].to(self.device),
                    floor_map=self._buf_floor[:b].to(self.device),
                    ceil_map=self._buf_ceil[:b].to(self.device),
                    poi_map=self._buf_poi[:b].to(self.device),
                    gamemode=self._buf_gamemode[:b].to(self.device),
                    voxel_grid=self._buf_voxel[:b].to(self.device),
                    bev_flags=self._buf_bev_flags[:b].to(self.device),
                    entity_main_hand=self._buf_ent_main[:b].to(self.device),
                )
                if self.decision_model is not None:
                    obs = {
                        "step_ctx": torch.zeros((b, HIST_LEN, STEP_CTX_DIM), device=self.device, dtype=torch.float32),
                        "mode_feats": torch.zeros((b, HIST_LEN, self.num_modes, MODE_FEAT_DIM), device=self.device, dtype=torch.float32),
                        "hist_valid": torch.ones((b, HIST_LEN), device=self.device, dtype=torch.bool),
                        "global_state": torch.zeros((b, GLOBAL_STATE_DIM), device=self.device, dtype=torch.float32),
                        "action_mask": torch.ones((b, self.num_modes + 1), device=self.device, dtype=torch.bool),
                    }
                    self.decision_model.get_action_and_value(obs, deterministic=True)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
        LOGGER.info("Warmup completed for batches=%s on %s.", batch_sizes, self.device)

    def predict_batch(
        self,
        tracker: WorldStateTracker,
        target_maps: Sequence[TargetMapData],
        maps_pre_rotated: bool,
    ) -> List[PredictionOutputData]:
        if not target_maps:
            return []

        scene_indices = tracker._build_scene_indices()
        feats_per_idx: List[Optional[Dict[str, object]]] = []
        valid_indices: List[int] = []
        for idx, tmap in enumerate(target_maps):
            feat = tracker.build_mtr_target_features(tmap, maps_pre_rotated, scene_indices=scene_indices)
            feats_per_idx.append(feat)
            if feat is not None:
                valid_indices.append(idx)

        results: List[Optional[PredictionOutputData]] = [None] * len(target_maps)

        if valid_indices:
            with self.gpu_lock, torch.inference_mode():
                for start in range(0, len(valid_indices), self.max_batch):
                    chunk_indices = valid_indices[start : start + self.max_batch]
                    b = len(chunk_indices)
                    for row_i, orig_idx in enumerate(chunk_indices):
                        f = feats_per_idx[orig_idx]
                        assert f is not None
                        self._buf_target_cont[row_i].copy_(torch.from_numpy(f["target_cont"]))  # type: ignore[arg-type]
                        self._buf_target_main[row_i].copy_(torch.from_numpy(f["target_main_hand"]))  # type: ignore[arg-type]
                        self._buf_target_off[row_i].copy_(torch.from_numpy(f["target_off_hand"]))  # type: ignore[arg-type]
                        self._buf_target_mask[row_i].copy_(torch.from_numpy(f["target_mask"]))  # type: ignore[arg-type]
                        self._buf_ent_feats[row_i].copy_(torch.from_numpy(f["entity_feats"]))  # type: ignore[arg-type]
                        self._buf_ent_types[row_i].copy_(torch.from_numpy(f["entity_types"]))  # type: ignore[arg-type]
                        self._buf_ent_pos[row_i].copy_(torch.from_numpy(f["entity_pos_t0"]))  # type: ignore[arg-type]
                        self._buf_ent_mask[row_i].copy_(torch.from_numpy(f["entity_mask"]))  # type: ignore[arg-type]
                        self._buf_ent_main[row_i].copy_(torch.from_numpy(f["entity_main_hand"]))  # type: ignore[arg-type]
                        self._buf_floor[row_i].copy_(torch.from_numpy(f["floor_map"]))  # type: ignore[arg-type]
                        self._buf_ceil[row_i].copy_(torch.from_numpy(f["ceil_map"]))  # type: ignore[arg-type]
                        self._buf_poi[row_i].copy_(torch.from_numpy(f["poi_map"]))  # type: ignore[arg-type]
                        self._buf_bev_flags[row_i].copy_(torch.from_numpy(np.array(f["bev_flags"], dtype=np.uint8, copy=True)))
                        self._buf_voxel[row_i].copy_(torch.from_numpy(f["voxel_grid"]))  # type: ignore[arg-type]
                        self._buf_gamemode[row_i] = int(f["gamemode"])  # type: ignore[arg-type]

                    nb = self.device.type == "cuda"
                    out = self.mtr_model(
                        target_cont=self._buf_target_cont[:b].to(self.device, non_blocking=nb),
                        target_main_hand=self._buf_target_main[:b].to(self.device, non_blocking=nb),
                        target_off_hand=self._buf_target_off[:b].to(self.device, non_blocking=nb),
                        target_mask=self._buf_target_mask[:b].to(self.device, non_blocking=nb),
                        history_dt_sec=self.history_dt_sec_dev,
                        entity_feats=self._buf_ent_feats[:b].to(self.device, non_blocking=nb),
                        entity_types=self._buf_ent_types[:b].to(self.device, non_blocking=nb),
                        entity_pos_t0=self._buf_ent_pos[:b].to(self.device, non_blocking=nb),
                        entity_mask=self._buf_ent_mask[:b].to(self.device, non_blocking=nb),
                        floor_map=self._buf_floor[:b].to(self.device, non_blocking=nb),
                        ceil_map=self._buf_ceil[:b].to(self.device, non_blocking=nb),
                        poi_map=self._buf_poi[:b].to(self.device, non_blocking=nb),
                        gamemode=self._buf_gamemode[:b].to(self.device, non_blocking=nb),
                        voxel_grid=self._buf_voxel[:b].to(self.device, non_blocking=nb),
                        bev_flags=self._buf_bev_flags[:b].to(self.device, non_blocking=nb),
                        entity_main_hand=self._buf_ent_main[:b].to(self.device, non_blocking=nb),
                    )
                    tr_loc = out["trajs"].cpu().numpy()
                    sg_loc = out["sigmas"].cpu().numpy()
                    rh_loc = out["rhos"].cpu().numpy()
                    probs = F.softmax(out["mode_logits"], dim=-1).cpu().numpy().astype(np.float32)
                    beh_t = out.get("behavior_probs")
                    if beh_t is not None:
                        beh_probs = beh_t.cpu().numpy().astype(np.float32)
                    else:
                        beh_probs = np.zeros((b, 6), dtype=np.float32)

                    anchor_yaws = np.array([float(feats_per_idx[i]["anchor_yaw"]) for i in chunk_indices], dtype=np.float64)  # type: ignore[index]
                    tr_w, sg_w, rh_w = rotate_mtr_to_world(tr_loc, sg_loc, rh_loc, anchor_yaws)

                    for row_i, orig_idx in enumerate(chunk_indices):
                        f = feats_per_idx[orig_idx]
                        assert f is not None
                        tid = int(f["target_id"])  # type: ignore[arg-type]
                        anchor_pos = f["anchor_pos"]  # type: ignore[assignment]
                        snap = PredictionSnapshot(
                            tick=int(f["tick"]),  # type: ignore[arg-type]
                            anchor_pos=anchor_pos.copy(),
                            trajs_world=tr_w[row_i].astype(np.float32),
                            sigmas_world=sg_w[row_i].astype(np.float32),
                            rhos_world=rh_w[row_i].astype(np.float32),
                            mode_probs=probs[row_i],
                            beh_probs=beh_probs[row_i],
                        )
                        tracker.push_prediction_snapshot(tid, snap)
                        results[orig_idx] = PredictionOutputData(
                            target_id=tid,
                            valid=True,
                            yaw_sector=int(f["yaw_sector"]),  # type: ignore[arg-type]
                            history_ticks=int(f["history_ticks"]),  # type: ignore[arg-type]
                            anchor_yaw_rad=float(f["anchor_yaw"]),  # type: ignore[arg-type]
                            anchor_pos=anchor_pos,
                            trajs_world=snap.trajs_world,
                            sigmas_world=snap.sigmas_world,
                            rhos_world=snap.rhos_world,
                            mode_probs=snap.mode_probs,
                            behavior_probs=snap.beh_probs,
                        )

        # Fill missing / unknown targets cleanly with valid=False
        for idx, tmap in enumerate(target_maps):
            if results[idx] is None:
                results[idx] = PredictionOutputData(
                    target_id=tmap.target_id,
                    valid=False,
                    yaw_sector=0,
                    history_ticks=0,
                    anchor_yaw_rad=0.0,
                    anchor_pos=np.zeros(3, dtype=np.float64),
                    trajs_world=np.zeros((self.num_modes, NUM_FUTURE_WAYPOINTS, 3), dtype=np.float32),
                    sigmas_world=np.zeros((self.num_modes, NUM_FUTURE_WAYPOINTS, 3), dtype=np.float32),
                    rhos_world=np.zeros((self.num_modes, NUM_FUTURE_WAYPOINTS), dtype=np.float32),
                    mode_probs=np.full((self.num_modes,), 1.0 / self.num_modes, dtype=np.float32),
                    behavior_probs=np.zeros((6,), dtype=np.float32),
                )

        return [r for r in results if r is not None]

    def decide_batch(
        self,
        tracker: WorldStateTracker,
        queries: Sequence[DecisionQueryData],
        current_tick: int,
    ) -> List[DecisionOutputData]:
        if not queries:
            return []
        if self.decision_model is None:
            raise RuntimeError("Decision model is not loaded on this server.")

        N = len(queries)
        H = HIST_LEN
        K = self.num_modes

        valid_indices: List[int] = []
        snap_lists: List[List[PredictionSnapshot]] = []
        pos_curs: List[np.ndarray] = []
        cur_ticks: List[int] = []

        for idx, q in enumerate(queries):
            dq = tracker.snapshots.get(q.target_id)
            if dq is None or len(dq) == 0:
                snap_lists.append([])
                pos_curs.append(np.zeros(3, dtype=np.float64))
                cur_ticks.append(current_tick)
                continue
            snaps = list(dq)
            latest_snap = snaps[-1]
            t_use = int(current_tick) if current_tick > -10**8 else latest_snap.tick
            if t_use < latest_snap.tick:
                t_use = latest_snap.tick

            pbuf = tracker.players.get(q.target_id)
            if pbuf is not None and pbuf.ticks:
                pos_cur = np.array([pbuf.pos_x[-1], pbuf.pos_y[-1], pbuf.pos_z[-1]], dtype=np.float64)
            else:
                pos_cur = latest_snap.anchor_pos.copy()

            valid_indices.append(idx)
            snap_lists.append(snaps)
            pos_curs.append(pos_cur)
            cur_ticks.append(t_use)

        results: List[Optional[DecisionOutputData]] = [None] * N
        if valid_indices:
            B = len(valid_indices)
            tr_h = np.zeros((B, H, K, NUM_FUTURE_WAYPOINTS, 3), dtype=np.float32)
            sg_h = np.zeros((B, H, K, NUM_FUTURE_WAYPOINTS, 3), dtype=np.float32)
            rh_h = np.zeros((B, H, K, NUM_FUTURE_WAYPOINTS), dtype=np.float32)
            pi_h = np.full((B, H, K), 1.0 / K, dtype=np.float32)
            beh_h = np.zeros((B, H, 6), dtype=np.float32)
            pos_shift = np.zeros((B, H, 3), dtype=np.float32)
            dt_ago_np = np.zeros((B, H), dtype=np.float32)
            hist_valid_np = np.zeros((B, H), dtype=bool)
            hist_cnt = np.zeros((B,), dtype=np.int32)

            dt_now_np = np.zeros((B,), dtype=np.float32)
            ray_now_np = np.zeros((B, 3), dtype=np.float32)
            valid_shot_np = np.zeros((B,), dtype=bool)
            t_last_arr_np = np.zeros((B,), dtype=np.float32)
            arr_10s_np = np.zeros((B,), dtype=np.float32)
            cd_sec_np = np.zeros((B,), dtype=np.float32)
            mp_np = np.zeros((B,), dtype=np.float32)
            det_list: List[bool] = []

            for b_i, orig_idx in enumerate(valid_indices):
                q = queries[orig_idx]
                snaps = snap_lists[orig_idx]
                m = len(snaps)
                t_use = cur_ticks[orig_idx]
                pos_cur = pos_curs[orig_idx]
                hist_cnt[b_i] = m

                offset = H - m
                for s_i, sn in enumerate(snaps):
                    slot = offset + s_i
                    dt_ago = float(t_use - sn.tick) / float(TICK_RATE)
                    is_ok = (-1e-4 <= dt_ago <= 2.6)
                    hist_valid_np[b_i, slot] = is_ok
                    dt_ago_np[b_i, slot] = float(np.clip(dt_ago, 0.0, 2.6))
                    pos_shift[b_i, slot] = (sn.anchor_pos - pos_cur).astype(np.float32)
                    tr_h[b_i, slot] = sn.trajs_world
                    sg_h[b_i, slot] = sn.sigmas_world
                    rh_h[b_i, slot] = sn.rhos_world
                    pi_h[b_i, slot] = sn.mode_probs
                    beh_h[b_i, slot] = sn.beh_probs
                hist_valid_np[b_i, -1] = True

                ray_vec = np.array([q.ray_dir_x, q.ray_dir_y, q.ray_dir_z], dtype=np.float32)
                ray_norm = float(np.linalg.norm(ray_vec))
                dt_val = float(q.delta_t_impact)
                shot_ok = (ray_norm > 1e-3) and (0.0 < dt_val <= MAX_IMPACT_DT + 1e-4) and math.isfinite(dt_val)
                valid_shot_np[b_i] = shot_ok
                if ray_norm > 1e-6:
                    ray_now_np[b_i] = ray_vec / ray_norm
                else:
                    ray_now_np[b_i] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                dt_now_np[b_i] = float(np.clip(dt_val, 0.05, MAX_IMPACT_DT)) if math.isfinite(dt_val) else 0.5

                t_last, arr_cnt = tracker.get_arrow_stats_10s(q.target_id, t_use)
                t_last_arr_np[b_i] = t_last
                arr_10s_np[b_i] = arr_cnt
                cd_sec_np[b_i] = float(max(0.0, min(1.0, q.bow_cooldown_sec)))
                mp_np[b_i] = float(max(0.0, min(0.5, q.miss_penalty)))
                det_list.append(bool(q.deterministic))

            # Build exact Decision features matching `BowDecisionEnv.get_obs()`
            dt_sum = dt_ago_np + dt_now_np[:, None]
            in_horizon = (dt_sum <= float(FUTURE_DT_SEC[-1]) + 1e-4).astype(np.float32)
            mu_w, sig_w, rho_w = interp_mtr_at_dt(tr_h, sg_h, rh_h, dt_sum)  # [B, H, K, ...]
            mu_rel_t0 = pos_shift[:, :, None, :] + mu_w                      # [B, H, K, 3]

            mu_rel_t = torch.from_numpy(mu_rel_t0)
            sig_t = torch.from_numpy(sig_w)
            rho_t = torch.from_numpy(rho_w)
            pi_t = torch.from_numpy(pi_h)
            ray_t = torch.from_numpy(ray_now_np)
            proj = project_modes_to_ray_frame_torch(mu_rel_t, sig_t, rho_t, pi_t, ray_t)

            c_h = proj["c_h"]
            c_v = proj["c_v"]
            c_r = proj["c_r"]
            sig_h = proj["sig_h"]
            sig_v = proj["sig_v"]
            sig_r = proj["sig_r"]
            rho_hv = proj["rho_hv"]
            p_hit_a = proj["analytic_p_hit"]

            mix_ch = (pi_t * c_h).sum(dim=-1)
            mix_cv = (pi_t * c_v).sum(dim=-1)
            mix_mu_rel = (pi_t.unsqueeze(-1) * mu_rel_t).sum(dim=-2)
            drift_t0 = torch.linalg.norm(mix_mu_rel[:, -1:, :] - mix_mu_rel, dim=-1)

            mix_ch_t0 = mix_ch[:, -1:].unsqueeze(-1)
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
            )

            u_h, u_v, r_hat = build_ray_basis_torch(ray_t)
            P = torch.stack([u_h, u_v, r_hat], dim=1)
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
            )

            hv_t = torch.from_numpy(hist_valid_np)
            mode_feats = torch.where(hv_t[:, :, None, None], mode_feats, torch.zeros_like(mode_feats))
            step_ctx = torch.where(hv_t[:, :, None], step_ctx, torch.zeros_like(step_ctx))

            t_last_norm = np.log1p(t_last_arr_np / 0.5) / math.log1p(10.0 / 0.5)
            arr_10s_norm = np.minimum(arr_10s_np, 10.0) / 10.0
            has_been_shot = ((arr_10s_np > 0.0) | (t_last_arr_np < 9.99)).astype(np.float32)
            cd_steps_approx = np.clip(np.round(cd_sec_np * float(COOLDOWN_STEPS)), 0.0, float(COOLDOWN_STEPS))
            cd_norm = np.where(cd_sec_np > 1e-5, np.maximum(cd_sec_np, cd_steps_approx / float(COOLDOWN_STEPS)), 0.0).astype(np.float32)
            mp_scaled = mp_np / 0.30
            dt_log = np.log1p(dt_now_np / 0.30) / math.log1p(MAX_IMPACT_DT / 0.30)
            horiz_r = np.sqrt(np.maximum(0.0, 1.0 - ray_now_np[:, 1] ** 2))
            max_p_t0 = p_hit_a[:, -1, :].numpy().max(axis=-1)
            breakeven = mp_np / (1.0 + mp_np)
            be_margin = max_p_t0 - breakeven

            global_np = np.stack(
                [
                    dt_now_np / MAX_IMPACT_DT,
                    dt_log.astype(np.float32),
                    ray_now_np[:, 0],
                    ray_now_np[:, 1],
                    ray_now_np[:, 2],
                    horiz_r.astype(np.float32),
                    t_last_norm.astype(np.float32),
                    arr_10s_norm.astype(np.float32),
                    has_been_shot,
                    cd_norm,
                    mp_scaled.astype(np.float32),
                    mp_np.astype(np.float32),
                    max_p_t0.astype(np.float32),
                    be_margin.astype(np.float32),
                ],
                axis=1,
            ).astype(np.float32)

            can_shoot = (cd_sec_np <= 1e-5) & valid_shot_np
            action_mask_np = np.zeros((B, NUM_ACTIONS), dtype=bool)
            action_mask_np[:, 0] = True
            action_mask_np[:, 1:] = can_shoot[:, None]

            with self.gpu_lock, torch.inference_mode():
                obs_dev = {
                    "step_ctx": step_ctx.to(self.device),
                    "mode_feats": mode_feats.to(self.device),
                    "hist_valid": hv_t.to(self.device),
                    "global_state": torch.from_numpy(global_np).to(self.device),
                    "action_mask": torch.from_numpy(action_mask_np).to(self.device),
                }
                logits, values, hit_prob_logits = self.decision_model(obs_dev)
                masked_logits = logits.masked_fill(~obs_dev["action_mask"], -1e9)
                act_probs_t = F.softmax(masked_logits, dim=-1)
                det_actions = masked_logits.argmax(dim=-1).cpu().numpy()
                if all(det_list):
                    chosen_actions = det_actions
                else:
                    sampled_actions = torch.distributions.Categorical(probs=act_probs_t).sample().cpu().numpy()
                    chosen_actions = np.where(np.asarray(det_list), det_actions, sampled_actions)

                # Unmasked shoot preference for debug/pre-aim when WAIT is chosen
                raw_shoot_best = logits[:, 1:].argmax(dim=-1).cpu().numpy()
                act_probs_np = act_probs_t.cpu().numpy().astype(np.float32)
                p_hit_np = torch.sigmoid(hit_prob_logits).cpu().numpy().astype(np.float32)
                values_np = values.cpu().numpy().astype(np.float32)

            analytic_t0_np = p_hit_a[:, -1, :].numpy().astype(np.float32)
            mu_t0_offsets = mu_rel_t0[:, -1, :, :].astype(np.float32)  # [B, 6, 3]

            for b_i, orig_idx in enumerate(valid_indices):
                q = queries[orig_idx]
                act = int(chosen_actions[b_i])
                best_m = (act - 1) if act > 0 else int(raw_shoot_best[b_i])
                aim_world = pos_curs[orig_idx] + mu_t0_offsets[b_i, best_m].astype(np.float64)
                results[orig_idx] = DecisionOutputData(
                    target_id=q.target_id,
                    valid=True,
                    action=act,
                    best_mode=best_m,
                    hist_snapshots=int(hist_cnt[b_i]),
                    value=float(values_np[b_i]),
                    aim_pos_world=aim_world,
                    mode_aim_offsets=mu_t0_offsets[b_i],
                    p_hit=p_hit_np[b_i],
                    analytic_p_hit=analytic_t0_np[b_i],
                    action_probs=act_probs_np[b_i],
                )

        # Unknown / cold targets with 0 MTR snapshots -> safe valid=False, action=0 (WAIT)
        for idx, q in enumerate(queries):
            if results[idx] is None:
                results[idx] = DecisionOutputData(
                    target_id=q.target_id,
                    valid=False,
                    action=0,
                    best_mode=0,
                    hist_snapshots=0,
                    value=0.0,
                    aim_pos_world=np.zeros(3, dtype=np.float64),
                    mode_aim_offsets=np.zeros((self.num_modes, 3), dtype=np.float32),
                    p_hit=np.zeros((self.num_modes,), dtype=np.float32),
                    analytic_p_hit=np.zeros((self.num_modes,), dtype=np.float32),
                    action_probs=np.array([1.0] + [0.0] * self.num_modes, dtype=np.float32),
                )

        return [r for r in results if r is not None]


# ============================================================================
# Binary Protocol Serialization & Deserialization Helpers
# ============================================================================

def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("Socket closed while reading frame")
        buf.extend(chunk)
    return bytes(buf)


def send_frame(sock: socket.socket, msg_type: int, flags: int, req_id: int, payload: bytes) -> None:
    hdr = HEADER_STRUCT.pack(PROTO_MAGIC, PROTO_VERSION, msg_type & 0xFF, flags & 0xFFFF, req_id & 0xFFFFFFFF, len(payload))
    sock.sendall(hdr + payload)


def recv_frame(sock: socket.socket) -> Tuple[int, int, int, bytes]:
    raw_hdr = recv_exact(sock, HEADER_STRUCT.size)
    magic, version, msg_type, flags, req_id, payload_len = HEADER_STRUCT.unpack(raw_hdr)
    if magic != PROTO_MAGIC:
        raise ValueError(f"Invalid magic header: {magic!r}")
    if version != PROTO_VERSION:
        raise ValueError(f"Unsupported protocol version: {version}")
    if payload_len > 64 * 1024 * 1024:
        raise ValueError(f"Payload too large: {payload_len}")
    payload = recv_exact(sock, payload_len) if payload_len > 0 else b""
    return msg_type, flags, req_id, payload


def _parse_tick_bundle(mv: memoryview, off: int) -> Tuple[List[TickFrameData], int]:
    num_ticks, _ = struct.unpack_from("<HH", mv, off)
    off += 4
    frames: List[TickFrameData] = []
    for _ in range(num_ticks):
        tick, n_p, n_e = struct.unpack_from("<iHH", mv, off)
        off += 8
        players: List[PlayerTickData] = []
        for _ in range(n_p):
            vals = PLAYER_TICK_STRUCT.unpack_from(mv, off)
            off += PLAYER_TICK_STRUCT.size
            players.append(PlayerTickData(*vals))
        entities: List[EntityTickData] = []
        for _ in range(n_e):
            evals = ENTITY_TICK_STRUCT.unpack_from(mv, off)
            off += ENTITY_TICK_STRUCT.size
            entities.append(EntityTickData(*evals))
        frames.append(TickFrameData(tick=tick, players=players, entities=entities))
    return frames, off


def _pack_tick_bundle(frames: Sequence[TickFrameData]) -> bytes:
    parts: List[bytes] = [struct.pack("<HH", len(frames), 0)]
    for fr in frames:
        parts.append(struct.pack("<iHH", fr.tick, len(fr.players), len(fr.entities)))
        for p in fr.players:
            parts.append(PLAYER_TICK_STRUCT.pack(
                p.player_id, p.pos_x, p.pos_y, p.pos_z,
                p.yaw_deg, p.pitch_deg, p.swing_progress, p.hurt_time, p.armor_points,
                p.state_bits, p.main_hand_cat, p.off_hand_cat,
            ))
        for e in fr.entities:
            parts.append(ENTITY_TICK_STRUCT.pack(
                e.entity_id, e.entity_type, e.pos_x, e.pos_y, e.pos_z,
                e.vel_x, e.vel_y, e.vel_z, e.yaw_deg, e.pitch_deg,
            ))
    return b"".join(parts)


def _parse_target_maps(mv: memoryview, off: int, count: int) -> Tuple[List[TargetMapData], int]:
    targets: List[TargetMapData] = []
    for _ in range(count):
        target_id, gamemode = TARGET_MAP_HDR_STRUCT.unpack_from(mv, off)
        off += TARGET_MAP_HDR_STRUCT.size

        floor_i16 = np.frombuffer(mv, dtype="<i2", count=BEV_CELLS, offset=off).reshape(BEV_SIZE_V2, BEV_SIZE_V2)
        off += BEV_CELLS * 2
        ceil_i16 = np.frombuffer(mv, dtype="<i2", count=BEV_CELLS, offset=off).reshape(BEV_SIZE_V2, BEV_SIZE_V2)
        off += BEV_CELLS * 2
        poi_u8 = np.frombuffer(mv, dtype=np.uint8, count=BEV_CELLS, offset=off).reshape(BEV_SIZE_V2, BEV_SIZE_V2)
        off += BEV_CELLS
        bev_u8 = np.frombuffer(mv, dtype=np.uint8, count=BEV_CELLS, offset=off).reshape(BEV_SIZE_V2, BEV_SIZE_V2)
        off += BEV_CELLS
        vox_u8 = np.frombuffer(mv, dtype=np.uint8, count=VOXEL_CELLS, offset=off).reshape(VOXEL_SHAPE_ZYX_V2)
        off += VOXEL_CELLS

        targets.append(TargetMapData(
            target_id=target_id,
            gamemode=gamemode,
            floor_i16=floor_i16,
            ceil_i16=ceil_i16,
            poi_u8=poi_u8,
            bev_flags_u8=bev_u8,
            voxel_u8=vox_u8,
        ))
    return targets, off


def _pack_target_map(t: TargetMapData) -> bytes:
    return b"".join([
        TARGET_MAP_HDR_STRUCT.pack(t.target_id, t.gamemode & 0xFF),
        np.ascontiguousarray(t.floor_i16, dtype="<i2").tobytes(),
        np.ascontiguousarray(t.ceil_i16, dtype="<i2").tobytes(),
        np.ascontiguousarray(t.poi_u8, dtype=np.uint8).tobytes(),
        np.ascontiguousarray(t.bev_flags_u8, dtype=np.uint8).tobytes(),
        np.ascontiguousarray(t.voxel_u8, dtype=np.uint8).tobytes(),
    ])


def _parse_decision_queries(mv: memoryview, off: int, count: int) -> Tuple[List[DecisionQueryData], int]:
    queries: List[DecisionQueryData] = []
    for _ in range(count):
        tid, dt, rx, ry, rz, cd, mp, det = DECISION_QUERY_STRUCT.unpack_from(mv, off)
        off += DECISION_QUERY_STRUCT.size
        queries.append(DecisionQueryData(
            target_id=tid,
            delta_t_impact=dt,
            ray_dir_x=rx,
            ray_dir_y=ry,
            ray_dir_z=rz,
            bow_cooldown_sec=cd,
            miss_penalty=mp,
            deterministic=bool(det),
        ))
    return queries, off


def _pack_prediction_outputs(preds: Sequence[PredictionOutputData], infer_us: int) -> bytes:
    parts: List[bytes] = [struct.pack("<IHH", int(infer_us), len(preds), 0)]
    for p in preds:
        parts.append(PRED_OUT_HDR_STRUCT.pack(
            p.target_id,
            1 if p.valid else 0,
            p.yaw_sector & 0xFF,
            min(65535, max(0, p.history_ticks)),
            float(p.anchor_yaw_rad),
            float(p.anchor_pos[0]),
            float(p.anchor_pos[1]),
            float(p.anchor_pos[2]),
        ))
        parts.append(np.ascontiguousarray(p.trajs_world, dtype="<f4").tobytes())
        parts.append(np.ascontiguousarray(p.sigmas_world, dtype="<f4").tobytes())
        parts.append(np.ascontiguousarray(p.rhos_world, dtype="<f4").tobytes())
        parts.append(np.ascontiguousarray(p.mode_probs, dtype="<f4").tobytes())
        parts.append(np.ascontiguousarray(p.behavior_probs, dtype="<f4").tobytes())
    return b"".join(parts)


def _pack_decision_outputs(decs: Sequence[DecisionOutputData], infer_us: int, include_header: bool = True) -> bytes:
    parts: List[bytes] = []
    if include_header:
        parts.append(struct.pack("<IHH", int(infer_us), len(decs), 0))
    for d in decs:
        parts.append(DEC_OUT_HDR_STRUCT.pack(
            d.target_id,
            1 if d.valid else 0,
            d.action & 0xFF,
            d.best_mode & 0xFF,
            min(255, max(0, d.hist_snapshots)),
            float(d.value),
            float(d.aim_pos_world[0]),
            float(d.aim_pos_world[1]),
            float(d.aim_pos_world[2]),
        ))
        parts.append(np.ascontiguousarray(d.mode_aim_offsets, dtype="<f4").tobytes())
        parts.append(np.ascontiguousarray(d.p_hit, dtype="<f4").tobytes())
        parts.append(np.ascontiguousarray(d.analytic_p_hit, dtype="<f4").tobytes())
        parts.append(np.ascontiguousarray(d.action_probs, dtype="<f4").tobytes())
    return b"".join(parts)


# ============================================================================
# Socket Server (TCP Localhost default + optional Unix Domain Socket)
# ============================================================================

class InferenceServer:
    """Multi-client socket server delegating per-connection `WorldStateTracker` state."""

    def __init__(
        self,
        engine: EnshuuInferenceEngine,
        transport: str = "tcp",
        host: str = "127.0.0.1",
        port: int = 19420,
        socket_path: str = "/tmp/enshuu_infer.sock",
        shared_tracker: bool = True,
        stats_every: int = 0,
    ) -> None:
        self.engine = engine
        self.transport = transport
        self.host = host
        self.port = int(port)
        self.socket_path = socket_path
        self.shared_tracker = shared_tracker
        self.stats_every = int(stats_every)

        self._tracker = WorldStateTracker()
        self._tracker_lock = threading.Lock()
        self._sock: Optional[socket.socket] = None
        self._stop_event = threading.Event()
        self._threads: List[threading.Thread] = []
        self._req_count = 0
        self._lat_accum_ms = 0.0

    @property
    def bound_address(self):
        if self._sock is None:
            return None
        return self._sock.getsockname()

    def start(self) -> None:
        if self.transport == "unix":
            if not hasattr(socket, "AF_UNIX"):
                raise RuntimeError("Unix domain sockets not supported on this OS.")
            if os.path.exists(self.socket_path):
                os.unlink(self.socket_path)
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(self.socket_path)
            srv.listen(16)
            LOGGER.info("Listening on Unix socket %s", self.socket_path)
        elif self.transport == "tcp":
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((self.host, self.port))
            srv.listen(16)
            addr = srv.getsockname()
            self.port = int(addr[1])
            LOGGER.info("Listening on TCP %s:%d (TCP_NODELAY)", addr[0], addr[1])
        else:
            raise ValueError(f"Unsupported transport: {self.transport!r}")

        srv.settimeout(0.5)
        self._sock = srv

    def serve_forever(self) -> None:
        if self._sock is None:
            self.start()
        assert self._sock is not None
        while not self._stop_event.is_set():
            try:
                conn, peer = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break

            if self.transport == "tcp":
                try:
                    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass

            th = threading.Thread(target=self._handle_client, args=(conn, peer), daemon=True)
            th.start()
            self._threads = [t for t in self._threads if t.is_alive()] + [th]

    def stop(self) -> None:
        self._stop_event.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self.transport == "unix" and os.path.exists(self.socket_path):
            try:
                os.unlink(self.socket_path)
            except OSError:
                pass
        for t in self._threads:
            t.join(timeout=2.0)

    def _get_tracker(self, conn_tracker: WorldStateTracker) -> WorldStateTracker:
        return self._tracker if self.shared_tracker else conn_tracker

    def _handle_client(self, conn: socket.socket, peer) -> None:
        conn.settimeout(None)
        local_tracker = WorldStateTracker()
        tracker = self._get_tracker(local_tracker)
        try:
            while not self._stop_event.is_set():
                try:
                    msg_type, flags, req_id, payload = recv_frame(conn)
                except EOFError:
                    break
                try:
                    resp_type, resp_payload = self._dispatch(tracker, msg_type, flags, payload)
                    send_frame(conn, resp_type, 0, req_id, resp_payload)
                except Exception as exc:
                    LOGGER.exception("Request msg_type=%d failed", msg_type)
                    send_frame(conn, RESP_ERROR, 0, req_id, str(exc).encode("utf-8", errors="replace"))
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _dispatch(
        self,
        tracker: WorldStateTracker,
        msg_type: int,
        flags: int,
        payload: bytes,
    ) -> Tuple[int, bytes]:
        t0 = time.perf_counter()
        mv = memoryview(payload)

        if msg_type == MSG_PING:
            with self._tracker_lock:
                n_p = len(tracker.players)
                n_e = len(tracker.entities)
            body = PONG_STRUCT.pack(
                PROTO_VERSION,
                1 if self.engine.device.type == "cuda" else 0,
                1 if self.engine.decision_model is not None else 0,
                NUM_HISTORY_TOKENS,
                NUM_FUTURE_WAYPOINTS,
                self.engine.num_modes,
                self.engine.max_batch,
                n_p,
                n_e,
            )
            return RESP_PONG, body

        if msg_type == MSG_RESET:
            tid = struct.unpack_from("<i", mv, 0)[0] if len(mv) >= 4 else -1
            with self._tracker_lock:
                tracker.reset(tid)
                n_p = len(tracker.players)
                n_e = len(tracker.entities)
            return RESP_ACK, ACK_STRUCT.pack(n_p, n_e)

        if msg_type == MSG_NOTIFY_SHOT:
            tick, tid = struct.unpack_from("<ii", mv, 0)
            with self._tracker_lock:
                tracker.notify_shot(tick, tid)
                n_p = len(tracker.players)
                n_e = len(tracker.entities)
            return RESP_ACK, ACK_STRUCT.pack(n_p, n_e)

        maps_pre_rotated = bool(flags & FLAG_MAPS_PRE_ROTATED)

        if msg_type == MSG_PREDICT:
            frames, off = _parse_tick_bundle(mv, 0)
            n_targets, _ = struct.unpack_from("<HH", mv, off)
            off += 4
            target_maps, off = _parse_target_maps(mv, off, n_targets)
            with self._tracker_lock:
                tracker.ingest_bundle(frames)
                preds = self.engine.predict_batch(tracker, target_maps, maps_pre_rotated)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._record_stat(elapsed_ms)
            return RESP_PREDICT, _pack_prediction_outputs(preds, int(elapsed_ms * 1000.0))

        if msg_type == MSG_DECIDE:
            cur_tick, n_targets, _ = struct.unpack_from("<iHH", mv, 0)
            queries, _ = _parse_decision_queries(mv, 8, n_targets)
            with self._tracker_lock:
                decs = self.engine.decide_batch(tracker, queries, cur_tick)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._record_stat(elapsed_ms)
            return RESP_DECIDE, _pack_decision_outputs(decs, int(elapsed_ms * 1000.0), include_header=True)

        if msg_type == MSG_PREDICT_AND_DECIDE:
            frames, off = _parse_tick_bundle(mv, 0)
            n_targets, _ = struct.unpack_from("<HH", mv, off)
            off += 4
            target_maps, off = _parse_target_maps(mv, off, n_targets)
            queries, off = _parse_decision_queries(mv, off, n_targets)
            cur_tick = frames[-1].tick if frames else tracker.latest_tick
            with self._tracker_lock:
                tracker.ingest_bundle(frames)
                preds = self.engine.predict_batch(tracker, target_maps, maps_pre_rotated)
                decs = self.engine.decide_batch(tracker, queries, cur_tick)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._record_stat(elapsed_ms)
            combined = _pack_prediction_outputs(preds, int(elapsed_ms * 1000.0)) + _pack_decision_outputs(
                decs, int(elapsed_ms * 1000.0), include_header=False
            )
            return RESP_PREDICT_AND_DECIDE, combined

        raise ValueError(f"Unknown message type: {msg_type}")

    def _record_stat(self, elapsed_ms: float) -> None:
        if self.stats_every <= 0:
            return
        self._req_count += 1
        self._lat_accum_ms += elapsed_ms
        if self._req_count % self.stats_every == 0:
            avg = self._lat_accum_ms / self.stats_every
            LOGGER.info("[stats] requests=%d avg_server_ms=%.2f", self._req_count, avg)
            self._lat_accum_ms = 0.0


# ============================================================================
# Reference Python Client (used for automated tests & quick verification)
# ============================================================================

class EnshuuPythonClient:
    """Blocking binary client speaking the Enshuu v1 inference protocol."""

    def __init__(self, host: str = "127.0.0.1", port: int = 19420, unix_path: Optional[str] = None, timeout: float = 10.0) -> None:
        if unix_path is not None:
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.sock.settimeout(timeout)
            self.sock.connect(unix_path)
        else:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.sock.settimeout(timeout)
            self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.sock.connect((host, port))
        self._req_id = 0
        self.num_modes = NUM_MODES

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass

    def __enter__(self) -> "EnshuuPythonClient":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _next_req_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _rpc(self, msg_type: int, flags: int, payload: bytes) -> Tuple[int, bytes]:
        rid = self._next_req_id()
        send_frame(self.sock, msg_type, flags, rid, payload)
        rtype, _, r_rid, r_payload = recv_frame(self.sock)
        if r_rid != rid:
            raise RuntimeError(f"Mismatched req_id: expected {rid}, got {r_rid}")
        if rtype == RESP_ERROR:
            raise RuntimeError(f"Server error: {r_payload.decode('utf-8', errors='replace')}")
        return rtype, r_payload

    def ping(self) -> Dict[str, int]:
        _, pay = self._rpc(MSG_PING, 0, b"")
        vals = PONG_STRUCT.unpack(pay)
        if int(vals[5]) > 0:
            self.num_modes = int(vals[5])
        return {
            "protocol_version": vals[0],
            "cuda_active": vals[1],
            "decision_loaded": vals[2],
            "history_tokens": vals[3],
            "future_waypoints": vals[4],
            "num_modes": vals[5],
            "max_batch": vals[6],
            "tracked_players": vals[7],
            "tracked_entities": vals[8],
        }

    def reset(self, target_id: int = -1) -> Tuple[int, int]:
        _, pay = self._rpc(MSG_RESET, 0, struct.pack("<i", target_id))
        return ACK_STRUCT.unpack(pay)

    def notify_shot(self, tick: int, target_id: int = -1) -> Tuple[int, int]:
        _, pay = self._rpc(MSG_NOTIFY_SHOT, 0, struct.pack("<ii", tick, target_id))
        return ACK_STRUCT.unpack(pay)

    @staticmethod
    def _unpack_predictions(mv: memoryview, off: int, count: int, num_modes: int = NUM_MODES) -> Tuple[List[PredictionOutputData], int]:
        preds: List[PredictionOutputData] = []
        for _ in range(count):
            tid, valid, sector, h_ticks, ayaw, ax, ay, az = PRED_OUT_HDR_STRUCT.unpack_from(mv, off)
            off += PRED_OUT_HDR_STRUCT.size
            trajs = np.frombuffer(mv, dtype="<f4", count=num_modes * NUM_FUTURE_WAYPOINTS * 3, offset=off).reshape(
                num_modes, NUM_FUTURE_WAYPOINTS, 3
            ).copy()
            off += num_modes * NUM_FUTURE_WAYPOINTS * 3 * 4
            sigmas = np.frombuffer(mv, dtype="<f4", count=num_modes * NUM_FUTURE_WAYPOINTS * 3, offset=off).reshape(
                num_modes, NUM_FUTURE_WAYPOINTS, 3
            ).copy()
            off += num_modes * NUM_FUTURE_WAYPOINTS * 3 * 4
            rhos = np.frombuffer(mv, dtype="<f4", count=num_modes * NUM_FUTURE_WAYPOINTS, offset=off).reshape(
                num_modes, NUM_FUTURE_WAYPOINTS
            ).copy()
            off += num_modes * NUM_FUTURE_WAYPOINTS * 4
            mprobs = np.frombuffer(mv, dtype="<f4", count=num_modes, offset=off).copy()
            off += num_modes * 4
            bprobs = np.frombuffer(mv, dtype="<f4", count=6, offset=off).copy()
            off += 6 * 4
            preds.append(PredictionOutputData(
                target_id=tid,
                valid=bool(valid),
                yaw_sector=sector,
                history_ticks=h_ticks,
                anchor_yaw_rad=ayaw,
                anchor_pos=np.array([ax, ay, az], dtype=np.float64),
                trajs_world=trajs,
                sigmas_world=sigmas,
                rhos_world=rhos,
                mode_probs=mprobs,
                behavior_probs=bprobs,
            ))
        return preds, off

    @staticmethod
    def _unpack_decisions(mv: memoryview, off: int, count: int, num_modes: int = NUM_MODES) -> Tuple[List[DecisionOutputData], int]:
        decs: List[DecisionOutputData] = []
        num_actions = num_modes + 1
        for _ in range(count):
            tid, valid, action, best_m, h_snaps, val, ax, ay, az = DEC_OUT_HDR_STRUCT.unpack_from(mv, off)
            off += DEC_OUT_HDR_STRUCT.size
            aim_offs = np.frombuffer(mv, dtype="<f4", count=num_modes * 3, offset=off).reshape(num_modes, 3).copy()
            off += num_modes * 3 * 4
            p_hit = np.frombuffer(mv, dtype="<f4", count=num_modes, offset=off).copy()
            off += num_modes * 4
            a_p_hit = np.frombuffer(mv, dtype="<f4", count=num_modes, offset=off).copy()
            off += num_modes * 4
            act_probs = np.frombuffer(mv, dtype="<f4", count=num_actions, offset=off).copy()
            off += num_actions * 4
            decs.append(DecisionOutputData(
                target_id=tid,
                valid=bool(valid),
                action=action,
                best_mode=best_m,
                hist_snapshots=h_snaps,
                value=val,
                aim_pos_world=np.array([ax, ay, az], dtype=np.float64),
                mode_aim_offsets=aim_offs,
                p_hit=p_hit,
                analytic_p_hit=a_p_hit,
                action_probs=act_probs,
            ))
        return decs, off

    def predict(
        self,
        frames: Sequence[TickFrameData],
        target_maps: Sequence[TargetMapData],
        maps_pre_rotated: bool = False,
    ) -> Tuple[int, List[PredictionOutputData]]:
        flags = FLAG_MAPS_PRE_ROTATED if maps_pre_rotated else 0
        pay = b"".join(
            [_pack_tick_bundle(frames), struct.pack("<HH", len(target_maps), 0)]
            + [_pack_target_map(t) for t in target_maps]
        )
        _, resp = self._rpc(MSG_PREDICT, flags, pay)
        mv = memoryview(resp)
        infer_us, count, _ = struct.unpack_from("<IHH", mv, 0)
        preds, _ = self._unpack_predictions(mv, 8, count, self.num_modes)
        return infer_us, preds

    def decide(
        self,
        current_tick: int,
        queries: Sequence[DecisionQueryData],
    ) -> Tuple[int, List[DecisionOutputData]]:
        parts = [struct.pack("<iHH", current_tick, len(queries), 0)]
        for q in queries:
            parts.append(DECISION_QUERY_STRUCT.pack(
                q.target_id, q.delta_t_impact, q.ray_dir_x, q.ray_dir_y, q.ray_dir_z,
                q.bow_cooldown_sec, q.miss_penalty, 1 if q.deterministic else 0,
            ))
        _, resp = self._rpc(MSG_DECIDE, 0, b"".join(parts))
        mv = memoryview(resp)
        infer_us, count, _ = struct.unpack_from("<IHH", mv, 0)
        decs, _ = self._unpack_decisions(mv, 8, count, self.num_modes)
        return infer_us, decs

    def predict_and_decide(
        self,
        frames: Sequence[TickFrameData],
        target_maps: Sequence[TargetMapData],
        queries: Sequence[DecisionQueryData],
        maps_pre_rotated: bool = False,
    ) -> Tuple[int, List[PredictionOutputData], List[DecisionOutputData]]:
        if len(target_maps) != len(queries):
            raise ValueError("target_maps and queries must match in length")
        flags = FLAG_MAPS_PRE_ROTATED if maps_pre_rotated else 0
        parts = [_pack_tick_bundle(frames), struct.pack("<HH", len(target_maps), 0)]
        parts.extend(_pack_target_map(t) for t in target_maps)
        for q in queries:
            parts.append(DECISION_QUERY_STRUCT.pack(
                q.target_id, q.delta_t_impact, q.ray_dir_x, q.ray_dir_y, q.ray_dir_z,
                q.bow_cooldown_sec, q.miss_penalty, 1 if q.deterministic else 0,
            ))
        _, resp = self._rpc(MSG_PREDICT_AND_DECIDE, flags, b"".join(parts))
        mv = memoryview(resp)
        infer_us, count, _ = struct.unpack_from("<IHH", mv, 0)
        preds, off = self._unpack_predictions(mv, 8, count, self.num_modes)
        decs, _ = self._unpack_decisions(mv, off, count, self.num_modes)
        return infer_us, preds, decs


# ============================================================================
# CLI Entrypoint
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Enshuu-Neo Real-Time Local Inference Service (4 Hz)")
    parser.add_argument("--mtr-checkpoint", type=str, default="checkpoints_mtr_v2_feat_5ep/best_model.pt")
    parser.add_argument("--decision-checkpoint", type=str, default="checkpoints_decision_v2/best_decision.pt")
    parser.add_argument("--transport", choices=["tcp", "unix"], default="tcp")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=19420)
    parser.add_argument("--socket-path", type=str, default="/tmp/enshuu_infer.sock")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-batch", type=int, default=16)
    parser.add_argument("--per-connection-state", action="store_true",
                        help="Isolate WorldStateTracker per client socket instead of shared global world state")
    parser.add_argument("--stats-every", type=int, default=200, help="Log latency summary every N requests (0=off)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    engine = EnshuuInferenceEngine(
        mtr_ckpt_path=args.mtr_checkpoint,
        decision_ckpt_path=args.decision_checkpoint,
        device_str=args.device,
        max_batch=args.max_batch,
    )
    server = InferenceServer(
        engine=engine,
        transport=args.transport,
        host=args.host,
        port=args.port,
        socket_path=args.socket_path,
        shared_tracker=not args.per_connection_state,
        stats_every=args.stats_every,
    )
    server.start()

    def _shutdown(signum, frame):
        LOGGER.info("Signal %s received; shutting down.", signum)
        server.stop()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        server.serve_forever()
    finally:
        server.stop()


if __name__ == "__main__":
    main()
