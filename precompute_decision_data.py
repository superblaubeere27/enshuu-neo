"""
Precompute Frozen MTR World-Frame Predictions & Shooter/Post-Arrow Cache for RL Training.

Reads raw 20 Hz Parquet matches in ./replay_parquet_v2 using the exact same stratified
54-train / 10-test match split as data_pipeline.py, runs the frozen v2 MTR model across all
valid 4 Hz (`hasMaps=True`) frames with >= 4.0 s future Ground Truth, rotates predictions into
world coordinates, extracts static real neighbor shooters across [0.1, 4.0] s bow range, and
saves compact NPZ caches to ./decision_cache_v2/{train,test}_cache.npz.

Usage:
  python precompute_decision_data.py \
      --data-dir ./replay_parquet_v2 \
      --checkpoint ./checkpoints_mtr_v2_feat_5ep/best_model.pt \
      --output ./decision_cache_v2
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from data_pipeline import (
    BEV_SIZE_V2,
    ENTITY_OFFSETS_TICKS,
    FAR_OFFSETS_TICKS,
    HISTORY_DT_SEC,
    HISTORY_OFFSETS_TICKS,
    MAX_FUTURE_TICK,
    MIN_ENTITY_TRACK_TICKS,
    MIN_HISTORY_TICKS,
    NUM_HISTORY_TOKENS,
    TARGET_CONT_DIM_V2,
    TICK_RATE,
    VOXEL_SHAPE_ZYX_V2,
    _decode_v2_i16_map,
    _decode_v2_u8_map,
    _discover_v2_matches,
    _find_contiguous_segments_raw,
    build_v2_entity_tracks,
    build_v2_player_tracks,
    extract_entities_v2,
    load_v2_match_tables,
    quantize_yaw_90,
    rotate_xz,
)
from decision_env import (
    MAX_IMPACT_DT,
    MIN_IMPACT_DT,
    SHORT_IMPACT_DT_MAX,
    rotate_mtr_to_world,
    solve_full_bow_ray_and_dt,
)
from eval_mtr import load_model_from_checkpoint


MAX_FUTURE_DECISION_TICKS = int(round(MAX_IMPACT_DT * TICK_RATE))  # 80 ticks = 4.0 s
MIN_FRAMES_PER_TRACK = 12                                          # >= 3.0 s @ 4 Hz
ARROW_NEAR_RADIUS = 6.0
ARROW_LOOKBACK_TICKS = 200                                         # 10.0 s
MAX_BATCH_BUILD = 4096


def _extract_moving_arrows(
    e_data: Optional[Dict[str, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return sorted moving arrow events (tick, eid, x, y, z) sorted by tick."""
    if e_data is None or len(e_data["tick"]) == 0:
        empty_i = np.zeros(0, dtype=np.int64)
        empty_f = np.zeros(0, dtype=np.float64)
        return empty_i, empty_i, empty_f, empty_f, empty_f

    m_arr = e_data["entityType"] == 2
    if not np.any(m_arr):
        empty_i = np.zeros(0, dtype=np.int64)
        empty_f = np.zeros(0, dtype=np.float64)
        return empty_i, empty_i, empty_f, empty_f, empty_f

    at = e_data["tick"][m_arr].astype(np.int64)
    ae = e_data["entityId"][m_arr].astype(np.int64)
    ax = e_data["posX"][m_arr].astype(np.float64)
    ay = e_data["posY"][m_arr].astype(np.float64)
    az = e_data["posZ"][m_arr].astype(np.float64)

    order = np.lexsort((at, ae))
    at, ae, ax, ay, az = at[order], ae[order], ax[order], ay[order], az[order]
    mv = np.zeros(len(at), dtype=bool)
    if len(at) > 1:
        same = (ae[1:] == ae[:-1]) & ((at[1:] - at[:-1]) <= 3)
        dist = np.sqrt(np.diff(ax) ** 2 + np.diff(ay) ** 2 + np.diff(az) ** 2)
        mv[1:] = same & (dist > 0.1)
        mv[:-1] |= mv[1:]

    at, ae, ax, ay, az = at[mv], ae[mv], ax[mv], ay[mv], az[mv]
    t_ord = np.argsort(at, kind="mergesort")
    return at[t_ord], ae[t_ord], ax[t_ord], ay[t_ord], az[t_ord]


def _compute_arrow_history_for_frames(
    frame_ticks: np.ndarray,
    frame_pos: np.ndarray,
    arr_ticks: np.ndarray,
    arr_eids: np.ndarray,
    arr_x: np.ndarray,
    arr_y: np.ndarray,
    arr_z: np.ndarray,
    seg_ticks: np.ndarray,
    seg_px: np.ndarray,
    seg_py: np.ndarray,
    seg_pz: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    For each decision frame tick, find:
      - last_arrow_ticks: ticks since last near moving arrow (<= 6 bl), capped at 200
      - arrows_10s: unique moving arrow entityIds passing <= 6 bl of player in (t-200, t]
    """
    n_f = len(frame_ticks)
    last_ticks = np.full(n_f, ARROW_LOOKBACK_TICKS, dtype=np.int16)
    arr_10s = np.zeros(n_f, dtype=np.uint8)
    if len(arr_ticks) == 0 or len(seg_ticks) == 0:
        return last_ticks, arr_10s

    t_min = int(seg_ticks[0]) - ARROW_LOOKBACK_TICKS
    t_max = int(seg_ticks[-1])
    i_lo = int(np.searchsorted(arr_ticks, t_min, side="left"))
    i_hi = int(np.searchsorted(arr_ticks, t_max, side="right"))
    if i_hi <= i_lo:
        return last_ticks, arr_10s

    # Map arrow ticks onto segment positions and collect near arrow (tick, eid) hits
    sub_t = arr_ticks[i_lo:i_hi]
    sub_e = arr_eids[i_lo:i_hi]
    sub_x, sub_y, sub_z = arr_x[i_lo:i_hi], arr_y[i_lo:i_hi], arr_z[i_lo:i_hi]

    seg_pos = np.searchsorted(seg_ticks, sub_t)
    in_seg = (seg_pos < len(seg_ticks))
    seg_pos_safe = np.minimum(seg_pos, len(seg_ticks) - 1)
    exact_tick = in_seg & (seg_ticks[seg_pos_safe] == sub_t)
    if not np.any(exact_tick):
        return last_ticks, arr_10s

    idx_hit = seg_pos_safe[exact_tick]
    dx = sub_x[exact_tick] - seg_px[idx_hit]
    dy = sub_y[exact_tick] - seg_py[idx_hit]
    dz = sub_z[exact_tick] - seg_pz[idx_hit]
    near = (dx * dx + dy * dy + dz * dz) <= (ARROW_NEAR_RADIUS ** 2)
    if not np.any(near):
        return last_ticks, arr_10s

    hit_ticks = sub_t[exact_tick][near]
    hit_eids = sub_e[exact_tick][near]

    for fi, ft in enumerate(frame_ticks.tolist()):
        r_hi = int(np.searchsorted(hit_ticks, ft, side="right"))
        if r_hi == 0:
            continue
        dt_last = ft - int(hit_ticks[r_hi - 1])
        if dt_last <= ARROW_LOOKBACK_TICKS:
            last_ticks[fi] = np.int16(dt_last)
        r_lo = int(np.searchsorted(hit_ticks, ft - ARROW_LOOKBACK_TICKS, side="right"))
        if r_hi > r_lo:
            n_uniq = len(np.unique(hit_eids[r_lo:r_hi]))
            arr_10s[fi] = np.uint8(min(255, n_uniq))

    return last_ticks, arr_10s


def _build_frame_features(
    pid: str,
    track: Dict[str, np.ndarray],
    t0: int,
    seg_start: int,
    tracks: Dict[str, Dict[str, np.ndarray]],
    ts_index: Dict[int, List[Tuple[str, int]]],
    etracks: Dict[int, Dict[str, np.ndarray]],
    ent_ts_index: Dict[int, List[Tuple[int, int]]],
) -> Tuple[Dict[str, np.ndarray], float]:
    """Extract single-frame MTR v2 inputs matching data_pipeline.py bit-for-bit."""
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

    floor_map = _decode_v2_i16_map(track["floorMap"][t0], (BEV_SIZE_V2, BEV_SIZE_V2)).astype(np.float16)
    ceil_map = _decode_v2_i16_map(track["ceilMap"][t0], (BEV_SIZE_V2, BEV_SIZE_V2)).astype(np.float16)
    poi_map = _decode_v2_u8_map(track["poiMap"][t0], (BEV_SIZE_V2, BEV_SIZE_V2))
    bev_flags = _decode_v2_u8_map(track["bevFlags"][t0], (BEV_SIZE_V2, BEV_SIZE_V2))
    voxel_grid = _decode_v2_u8_map(track["voxelGrid"][t0], VOXEL_SHAPE_ZYX_V2)

    ent_feats, ent_types, ent_pos_t0, ent_mask, ent_main_hand = extract_entities_v2(
        pid, track, t0, tracks, ts_index, etracks, ent_ts_index,
        anchor_yaw, x0, y0, z0,
    )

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
        "gamemode": np.int8(track["gamemode"][t0]),
    }
    return sample, anchor_yaw


def _worker_prepare_match(task: Tuple[int, Path, Optional[Path]]) -> Dict[str, object]:
    """
    Worker process: parses one match, extracts contiguous 4 Hz playable tracks,
    near-arrow history, neighbor shooter candidates, GT tracks, and MTR input batches.
    """
    m_idx, p_path, e_path = task
    p_data, e_data = load_v2_match_tables(p_path, e_path)
    tracks, ts_index = build_v2_player_tracks(p_data)
    etracks, ent_ts_index = build_v2_entity_tracks(e_data)
    arr_ticks, arr_eids, arr_x, arr_y, arr_z = _extract_moving_arrows(e_data)

    samples_all: List[Dict[str, np.ndarray]] = []
    anchor_yaws: List[float] = []
    frame_pos_l: List[np.ndarray] = []
    frame_tick_l: List[np.ndarray] = []
    frame_last_arr_l: List[np.ndarray] = []
    frame_arr10_l: List[np.ndarray] = []
    track_frame_counts: List[int] = []
    gt_pos_l: List[np.ndarray] = []
    gt_tick_l: List[np.ndarray] = []
    track_gt_counts: List[int] = []

    shooter_pos_l: List[np.ndarray] = []
    shooter_local_f_l: List[int] = []
    shooter_bucket_l: List[int] = []
    track_shooter_counts: List[int] = []
    # Track shooter frame offset relative to global match frames built here
    cur_match_frame_base = 0

    for pid, track in tracks.items():
        segments = _find_contiguous_segments_raw(
            track["timestamp"], track["posX"], track["posY"], track["posZ"]
        )
        for seg_start, seg_end in segments:
            if (seg_end - seg_start) < MIN_HISTORY_TICKS + MAX_FUTURE_DECISION_TICKS + 12:
                continue

            first_t0 = seg_start + MIN_HISTORY_TICKS
            last_t0 = seg_end - 1 - MAX_FUTURE_DECISION_TICKS
            hm_local = np.flatnonzero(track["hasMaps"][first_t0 : last_t0 + 1]) + first_t0
            if len(hm_local) < MIN_FRAMES_PER_TRACK:
                continue

            # Split into sub-tracks wherever map tick interval != 5 (keeps clean 4 Hz episodes)
            hm_ticks = track["timestamp"][hm_local]
            gap_breaks = np.flatnonzero(np.diff(hm_ticks) > 10) + 1
            sub_starts = np.concatenate([[0], gap_breaks])
            sub_ends = np.concatenate([gap_breaks, [len(hm_local)]])

            for ss, se in zip(sub_starts.tolist(), sub_ends.tolist()):
                if se - ss < MIN_FRAMES_PER_TRACK:
                    continue
                sub_hm = hm_local[ss:se]
                sub_ticks = hm_ticks[ss:se]
                t_gt_start = int(sub_hm[0])
                t_gt_end = min(seg_end, int(sub_hm[-1]) + MAX_FUTURE_DECISION_TICKS + 2)
                gt_ticks = track["timestamp"][t_gt_start:t_gt_end]
                gt_xyz = np.stack(
                    [
                        track["posX"][t_gt_start:t_gt_end],
                        track["posY"][t_gt_start:t_gt_end],
                        track["posZ"][t_gt_start:t_gt_end],
                    ],
                    axis=-1,
                ).astype(np.float32)

                seg_t_arr = track["timestamp"][seg_start:seg_end]
                seg_px = track["posX"][seg_start:seg_end]
                seg_py = track["posY"][seg_start:seg_end]
                seg_pz = track["posZ"][seg_start:seg_end]

                f_pos = np.stack(
                    [track["posX"][sub_hm], track["posY"][sub_hm], track["posZ"][sub_hm]],
                    axis=-1,
                ).astype(np.float32)
                last_arr, arr10 = _compute_arrow_history_for_frames(
                    sub_ticks, f_pos, arr_ticks, arr_eids, arr_x, arr_y, arr_z,
                    seg_t_arr, seg_px, seg_py, seg_pz,
                )

                # Gather real static neighbor shooter candidates along sub_hm
                sh_cnt = 0
                for local_fi, t0_idx in enumerate(sub_hm.tolist()):
                    t0_ts = int(track["timestamp"][t0_idx])
                    neighbors = ts_index.get(t0_ts, ())
                    cand_coords = []
                    for other_pid, o_loc in neighbors:
                        if other_pid == pid:
                            continue
                        ot = tracks[other_pid]
                        cand_coords.append([ot["posX"][o_loc], ot["posY"][o_loc], ot["posZ"][o_loc]])
                    if not cand_coords:
                        continue
                    c_arr = np.asarray(cand_coords, dtype=np.float32)
                    t_arr = np.broadcast_to(f_pos[local_fi][None, :], c_arr.shape)
                    dts, _, valid_b = solve_full_bow_ray_and_dt(c_arr, t_arr)
                    valid_idx_sh = np.flatnonzero(valid_b)
                    if len(valid_idx_sh) == 0:
                        continue
                    # Pick up to 1 short (0.1-1.3s) and 1 long (1.3-4.0s) shooter candidate per frame
                    dts_v = dts[valid_idx_sh]
                    short_i = valid_idx_sh[dts_v <= SHORT_IMPACT_DT_MAX]
                    long_i = valid_idx_sh[dts_v > SHORT_IMPACT_DT_MAX]
                    if len(short_i) > 0:
                        pick = int(short_i[(local_fi + m_idx) % len(short_i)])
                        shooter_pos_l.append(c_arr[pick])
                        shooter_local_f_l.append(cur_match_frame_base + local_fi)
                        shooter_bucket_l.append(0)
                        sh_cnt += 1
                    if len(long_i) > 0:
                        pick = int(long_i[(local_fi + m_idx) % len(long_i)])
                        shooter_pos_l.append(c_arr[pick])
                        shooter_local_f_l.append(cur_match_frame_base + local_fi)
                        shooter_bucket_l.append(1)
                        sh_cnt += 1

                if sh_cnt == 0:
                    continue

                for t0_idx in sub_hm.tolist():
                    s_dict, ay = _build_frame_features(
                        pid, track, t0_idx, seg_start, tracks, ts_index, etracks, ent_ts_index
                    )
                    samples_all.append(s_dict)
                    anchor_yaws.append(ay)

                frame_pos_l.append(f_pos)
                frame_tick_l.append(sub_ticks.astype(np.int64))
                frame_last_arr_l.append(last_arr)
                frame_arr10_l.append(arr10)
                track_frame_counts.append(len(sub_hm))
                gt_pos_l.append(gt_xyz)
                gt_tick_l.append(gt_ticks.astype(np.int64))
                track_gt_counts.append(len(gt_ticks))
                track_shooter_counts.append(sh_cnt)
                cur_match_frame_base += len(sub_hm)

    if not samples_all:
        return {"empty": True, "m_idx": m_idx}

    stacked_inputs = {
        k: np.stack([s[k] for s in samples_all], axis=0)
        for k in samples_all[0].keys()
    }
    return {
        "empty": False,
        "m_idx": m_idx,
        "inputs": stacked_inputs,
        "anchor_yaws": np.asarray(anchor_yaws, dtype=np.float32),
        "frame_pos": np.concatenate(frame_pos_l, axis=0),
        "frame_tick": np.concatenate(frame_tick_l, axis=0),
        "frame_last_arrow_ticks": np.concatenate(frame_last_arr_l, axis=0),
        "frame_arrows_10s": np.concatenate(frame_arr10_l, axis=0),
        "track_frame_counts": np.asarray(track_frame_counts, dtype=np.int64),
        "gt_pos": np.concatenate(gt_pos_l, axis=0),
        "gt_tick": np.concatenate(gt_tick_l, axis=0),
        "track_gt_counts": np.asarray(track_gt_counts, dtype=np.int64),
        "shooter_pos": np.stack(shooter_pos_l, axis=0).astype(np.float32),
        "shooter_local_f": np.asarray(shooter_local_f_l, dtype=np.int64),
        "shooter_bucket": np.asarray(shooter_bucket_l, dtype=np.uint8),
        "track_shooter_counts": np.asarray(track_shooter_counts, dtype=np.int64),
    }


@torch.no_grad()
def _infer_match_inputs(
    model: torch.nn.Module,
    device: torch.device,
    inputs: Dict[str, np.ndarray],
    anchor_yaws: np.ndarray,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(anchor_yaws)
    dt_sec = torch.from_numpy(HISTORY_DT_SEC).to(device)
    trajs_l, sigs_l, rhos_l, probs_l, beh_l = [], [], [], [], []

    for i0 in range(0, n, batch_size):
        i1 = min(n, i0 + batch_size)
        out = model(
            target_cont=torch.from_numpy(inputs["target_cont"][i0:i1]).float().to(device),
            target_main_hand=torch.from_numpy(inputs["target_main_hand"][i0:i1]).long().to(device),
            target_off_hand=torch.from_numpy(inputs["target_off_hand"][i0:i1]).long().to(device),
            target_mask=torch.from_numpy(inputs["target_mask"][i0:i1]).bool().to(device),
            history_dt_sec=dt_sec,
            entity_feats=torch.from_numpy(inputs["entity_feats"][i0:i1]).float().to(device),
            entity_types=torch.from_numpy(inputs["entity_types"][i0:i1]).long().to(device),
            entity_pos_t0=torch.from_numpy(inputs["entity_pos_t0"][i0:i1]).float().to(device),
            entity_mask=torch.from_numpy(inputs["entity_mask"][i0:i1]).bool().to(device),
            floor_map=torch.from_numpy(inputs["floor_map"][i0:i1]).float().to(device),
            ceil_map=torch.from_numpy(inputs["ceil_map"][i0:i1]).float().to(device),
            poi_map=torch.from_numpy(inputs["poi_map"][i0:i1]).long().to(device),
            gamemode=torch.from_numpy(inputs["gamemode"][i0:i1]).long().to(device),
            voxel_grid=torch.from_numpy(inputs["voxel_grid"][i0:i1]).long().to(device),
            bev_flags=torch.from_numpy(inputs["bev_flags"][i0:i1]).to(torch.uint8).to(device),
            entity_main_hand=torch.from_numpy(inputs["entity_main_hand"][i0:i1]).long().to(device),
        )
        tr_loc = out["trajs"].cpu().numpy()
        sg_loc = out["sigmas"].cpu().numpy()
        rh_loc = out["rhos"].cpu().numpy()
        tr_w, sg_w, rh_w = rotate_mtr_to_world(tr_loc, sg_loc, rh_loc, anchor_yaws[i0:i1])

        trajs_l.append(tr_w.astype(np.float16))
        sigs_l.append(sg_w.astype(np.float16))
        rhos_l.append(rh_w.astype(np.float16))
        probs_l.append(F.softmax(out["mode_logits"], dim=-1).cpu().numpy().astype(np.float16))
        if out.get("behavior_probs") is not None:
            beh_l.append(out["behavior_probs"].cpu().numpy().astype(np.float16))
        else:
            beh_l.append(np.zeros((i1 - i0, 6), dtype=np.float16))

    return (
        np.concatenate(trajs_l, axis=0),
        np.concatenate(sigs_l, axis=0),
        np.concatenate(rhos_l, axis=0),
        np.concatenate(probs_l, axis=0),
        np.concatenate(beh_l, axis=0),
    )


def _save_split_cache(split_name: str, items: List[Dict[str, object]], out_path: str) -> None:
    if not items:
        raise RuntimeError(f"No usable RL tracks collected for split={split_name}")

    frame_offset = 0
    sh_frame_idx_all = []
    tr_f_counts, tr_gt_counts, tr_sh_counts = [], [], []

    for it in items:
        sh_local = it["shooter_local_f"] + frame_offset
        sh_frame_idx_all.append(sh_local.astype(np.int32))
        frame_offset += len(it["frame_pos"])
        tr_f_counts.append(it["track_frame_counts"])
        tr_gt_counts.append(it["track_gt_counts"])
        tr_sh_counts.append(it["track_shooter_counts"])

    def _to_starts(counts_list):
        c = np.concatenate(counts_list, axis=0)
        return np.concatenate([[0], np.cumsum(c)]).astype(np.int64)

    frame_starts = _to_starts(tr_f_counts)
    gt_starts = _to_starts(tr_gt_counts)
    sh_starts = _to_starts(tr_sh_counts)

    frame_last_arr = np.concatenate([it["frame_last_arrow_ticks"] for it in items], axis=0)
    frame_arr10 = np.concatenate([it["frame_arrows_10s"] for it in items], axis=0)
    sh_bucket = np.concatenate([it["shooter_bucket"] for it in items], axis=0)

    arrays = {
        "frame_pos": np.concatenate([it["frame_pos"] for it in items], axis=0),
        "frame_tick": np.concatenate([it["frame_tick"] for it in items], axis=0),
        "frame_trajs": np.concatenate([it["frame_trajs"] for it in items], axis=0),
        "frame_sigmas": np.concatenate([it["frame_sigmas"] for it in items], axis=0),
        "frame_rhos": np.concatenate([it["frame_rhos"] for it in items], axis=0),
        "frame_probs": np.concatenate([it["frame_probs"] for it in items], axis=0),
        "frame_beh": np.concatenate([it["frame_beh"] for it in items], axis=0),
        "frame_last_arrow_ticks": frame_last_arr,
        "frame_arrows_10s": frame_arr10,
        "track_frame_starts": frame_starts,
        "gt_pos": np.concatenate([it["gt_pos"] for it in items], axis=0),
        "gt_tick": np.concatenate([it["gt_tick"] for it in items], axis=0),
        "track_gt_starts": gt_starts,
        "shooter_pos": np.concatenate([it["shooter_pos"] for it in items], axis=0),
        "shooter_frame_idx": np.concatenate(sh_frame_idx_all, axis=0),
        "shooter_dt_bucket": sh_bucket,
        "track_shooter_starts": sh_starts,
    }
    np.savez(out_path, **arrays)
    mb = os.path.getsize(out_path) / (1024 * 1024)
    n_t = len(frame_starts) - 1
    n_f = len(arrays["frame_pos"])
    n_pa = int((frame_last_arr <= 100).sum())
    n_short = int((sh_bucket == 0).sum())
    n_long = int((sh_bucket == 1).sum())
    print(
        f"[{split_name}] Saved {out_path} ({mb:.1f} MB): tracks={n_t:,} | 4Hz_frames={n_f:,} "
        f"| post_arrow_frames(<=5s)={n_pa:,} ({100*n_pa/max(1,n_f):.1f}%) "
        f"| shooters: short={n_short:,}, long={n_long:,}"
    )


def main():
    parser = argparse.ArgumentParser(description="Precompute MTR predictions & RL cache")
    parser.add_argument("--data-dir", type=str, default="./replay_parquet_v2")
    parser.add_argument("--checkpoint", type=str, default="./checkpoints_mtr_v2_feat_5ep/best_model.pt")
    parser.add_argument("--output", type=str, default="./decision_cache_v2")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    os.makedirs(args.output, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model_from_checkpoint(args.checkpoint, device)
    model.eval()
    print(f"Loaded frozen MTR checkpoint {args.checkpoint} on {device}")

    matches = _discover_v2_matches(Path(args.data_dir))
    rng = np.random.default_rng(args.seed)
    by_gm: Dict[int, List[int]] = {}
    for idx, (_, _, gm) in enumerate(matches):
        by_gm.setdefault(gm, []).append(idx)
    test_match_indices = set()
    for gm, idxs in sorted(by_gm.items()):
        if len(idxs) >= 2 and args.test_ratio > 0.0:
            n_test = max(1, min(len(idxs) - 1, int(round(len(idxs) * args.test_ratio))))
            test_match_indices.update(rng.choice(idxs, size=n_test, replace=False).tolist())

    print(
        f"Discovered {len(matches)} matches: {len(matches)-len(test_match_indices)} train / "
        f"{len(test_match_indices)} test (matching data_pipeline.py seed={args.seed})"
    )

    train_items: List[Dict[str, object]] = []
    test_items: List[Dict[str, object]] = []

    # Separate small vs huge matches so multiprocessing never buffers multiple multi-GB matches in RAM
    small_tasks = []
    big_tasks = []
    for idx, (pf, ef, _) in enumerate(matches):
        if pf.stat().st_size > 15 * 1024 * 1024:
            big_tasks.append((idx, pf, ef))
        else:
            small_tasks.append((idx, pf, ef))

    def _consume_prepared(prep: Dict[str, object]) -> None:
        if prep["empty"]:
            return
        m_idx = int(prep["m_idx"])
        tr_w, sg_w, rh_w, pr, beh = _infer_match_inputs(
            model, device, prep["inputs"], prep["anchor_yaws"], batch_size=args.batch_size
        )
        del prep["inputs"]
        out_item = {
            "frame_pos": prep["frame_pos"],
            "frame_tick": prep["frame_tick"],
            "frame_trajs": tr_w,
            "frame_sigmas": sg_w,
            "frame_rhos": rh_w,
            "frame_probs": pr,
            "frame_beh": beh,
            "frame_last_arrow_ticks": prep["frame_last_arrow_ticks"],
            "frame_arrows_10s": prep["frame_arrows_10s"],
            "track_frame_counts": prep["track_frame_counts"],
            "gt_pos": prep["gt_pos"],
            "gt_tick": prep["gt_tick"],
            "track_gt_counts": prep["track_gt_counts"],
            "shooter_pos": prep["shooter_pos"],
            "shooter_local_f": prep["shooter_local_f"],
            "shooter_bucket": prep["shooter_bucket"],
            "track_shooter_counts": prep["track_shooter_counts"],
        }
        split = "test" if m_idx in test_match_indices else "train"
        (test_items if split == "test" else train_items).append(out_item)
        print(
            f"  [{m_idx + 1:2d}/{len(matches)}] ({split:5s}) {matches[m_idx][0].name}: "
            f"{len(out_item['frame_pos']):6,d} frames, {len(out_item['track_frame_counts']):3d} tracks, "
            f"{len(out_item['shooter_pos']):6,d} shooter pts"
        )

    def _stream_large_match(task: Tuple[int, Path, Optional[Path]]) -> None:
        """Stream giant matches in 4,096-frame inference chunks to keep RAM usage < 1 GB."""
        m_idx, p_path, e_path = task
        p_data, e_data = load_v2_match_tables(p_path, e_path)
        tracks, ts_index = build_v2_player_tracks(p_data)
        etracks, ent_ts_index = build_v2_entity_tracks(e_data)
        del p_data
        arr_ticks, arr_eids, arr_x, arr_y, arr_z = _extract_moving_arrows(e_data)
        del e_data

        buf_samples: List[Dict[str, np.ndarray]] = []
        buf_yaws: List[float] = []
        tr_w_l, sg_w_l, rh_w_l, pr_l, beh_l = [], [], [], [], []
        frame_pos_l, frame_tick_l, frame_last_arr_l, frame_arr10_l = [], [], [], []
        track_frame_counts, gt_pos_l, gt_tick_l, track_gt_counts = [], [], [], []
        shooter_pos_l, shooter_local_f_l, shooter_bucket_l, track_shooter_counts = [], [], [], []
        cur_base = 0

        def _flush_infer():
            nonlocal buf_samples, buf_yaws
            if not buf_samples:
                return
            stacked = {k: np.stack([s[k] for s in buf_samples], axis=0) for k in buf_samples[0].keys()}
            tr_w, sg_w, rh_w, pr, beh = _infer_match_inputs(
                model, device, stacked, np.asarray(buf_yaws, dtype=np.float32), batch_size=args.batch_size
            )
            tr_w_l.append(tr_w); sg_w_l.append(sg_w); rh_w_l.append(rh_w); pr_l.append(pr); beh_l.append(beh)
            buf_samples.clear()
            buf_yaws.clear()

        for pid, track in tracks.items():
            segments = _find_contiguous_segments_raw(
                track["timestamp"], track["posX"], track["posY"], track["posZ"]
            )
            for seg_start, seg_end in segments:
                if (seg_end - seg_start) < MIN_HISTORY_TICKS + MAX_FUTURE_DECISION_TICKS + 12:
                    continue
                first_t0 = seg_start + MIN_HISTORY_TICKS
                last_t0 = seg_end - 1 - MAX_FUTURE_DECISION_TICKS
                hm_local = np.flatnonzero(track["hasMaps"][first_t0 : last_t0 + 1]) + first_t0
                if len(hm_local) < MIN_FRAMES_PER_TRACK:
                    continue
                hm_ticks = track["timestamp"][hm_local]
                gap_breaks = np.flatnonzero(np.diff(hm_ticks) > 10) + 1
                sub_starts = np.concatenate([[0], gap_breaks])
                sub_ends = np.concatenate([gap_breaks, [len(hm_local)]])

                for ss, se in zip(sub_starts.tolist(), sub_ends.tolist()):
                    if se - ss < MIN_FRAMES_PER_TRACK:
                        continue
                    sub_hm = hm_local[ss:se]
                    sub_ticks = hm_ticks[ss:se]
                    t_gt_start = int(sub_hm[0])
                    t_gt_end = min(seg_end, int(sub_hm[-1]) + MAX_FUTURE_DECISION_TICKS + 2)
                    gt_ticks = track["timestamp"][t_gt_start:t_gt_end]
                    gt_xyz = np.stack(
                        [track["posX"][t_gt_start:t_gt_end], track["posY"][t_gt_start:t_gt_end], track["posZ"][t_gt_start:t_gt_end]],
                        axis=-1,
                    ).astype(np.float32)

                    f_pos = np.stack([track["posX"][sub_hm], track["posY"][sub_hm], track["posZ"][sub_hm]], axis=-1).astype(np.float32)
                    last_arr, arr10 = _compute_arrow_history_for_frames(
                        sub_ticks, f_pos, arr_ticks, arr_eids, arr_x, arr_y, arr_z,
                        track["timestamp"][seg_start:seg_end], track["posX"][seg_start:seg_end], track["posY"][seg_start:seg_end], track["posZ"][seg_start:seg_end],
                    )

                    sh_cnt = 0
                    for local_fi, t0_idx in enumerate(sub_hm.tolist()):
                        t0_ts = int(track["timestamp"][t0_idx])
                        neighbors = ts_index.get(t0_ts, ())
                        cand_coords = [[tracks[op]["posX"][ol], tracks[op]["posY"][ol], tracks[op]["posZ"][ol]] for op, ol in neighbors if op != pid]
                        if not cand_coords:
                            continue
                        c_arr = np.asarray(cand_coords, dtype=np.float32)
                        dts, _, valid_b = solve_full_bow_ray_and_dt(c_arr, np.broadcast_to(f_pos[local_fi][None, :], c_arr.shape))
                        vi = np.flatnonzero(valid_b)
                        if len(vi) == 0:
                            continue
                        dts_v = dts[vi]
                        si = vi[dts_v <= SHORT_IMPACT_DT_MAX]
                        li = vi[dts_v > SHORT_IMPACT_DT_MAX]
                        if len(si) > 0:
                            shooter_pos_l.append(c_arr[int(si[(local_fi + m_idx) % len(si)])])
                            shooter_local_f_l.append(cur_base + local_fi)
                            shooter_bucket_l.append(0)
                            sh_cnt += 1
                        if len(li) > 0:
                            shooter_pos_l.append(c_arr[int(li[(local_fi + m_idx) % len(li)])])
                            shooter_local_f_l.append(cur_base + local_fi)
                            shooter_bucket_l.append(1)
                            sh_cnt += 1

                    if sh_cnt == 0:
                        continue

                    for t0_idx in sub_hm.tolist():
                        s_dict, ay = _build_frame_features(
                            pid, track, t0_idx, seg_start, tracks, ts_index, etracks, ent_ts_index
                        )
                        buf_samples.append(s_dict)
                        buf_yaws.append(ay)
                        if len(buf_samples) >= MAX_BATCH_BUILD:
                            _flush_infer()

                    frame_pos_l.append(f_pos)
                    frame_tick_l.append(sub_ticks.astype(np.int64))
                    frame_last_arr_l.append(last_arr)
                    frame_arr10_l.append(arr10)
                    track_frame_counts.append(len(sub_hm))
                    gt_pos_l.append(gt_xyz)
                    gt_tick_l.append(gt_ticks.astype(np.int64))
                    track_gt_counts.append(len(gt_ticks))
                    track_shooter_counts.append(sh_cnt)
                    cur_base += len(sub_hm)

        _flush_infer()
        if not tr_w_l:
            return
        out_item = {
            "frame_pos": np.concatenate(frame_pos_l, axis=0),
            "frame_tick": np.concatenate(frame_tick_l, axis=0),
            "frame_trajs": np.concatenate(tr_w_l, axis=0),
            "frame_sigmas": np.concatenate(sg_w_l, axis=0),
            "frame_rhos": np.concatenate(rh_w_l, axis=0),
            "frame_probs": np.concatenate(pr_l, axis=0),
            "frame_beh": np.concatenate(beh_l, axis=0),
            "frame_last_arrow_ticks": np.concatenate(frame_last_arr_l, axis=0),
            "frame_arrows_10s": np.concatenate(frame_arr10_l, axis=0),
            "track_frame_counts": np.asarray(track_frame_counts, dtype=np.int64),
            "gt_pos": np.concatenate(gt_pos_l, axis=0),
            "gt_tick": np.concatenate(gt_tick_l, axis=0),
            "track_gt_counts": np.asarray(track_gt_counts, dtype=np.int64),
            "shooter_pos": np.stack(shooter_pos_l, axis=0).astype(np.float32),
            "shooter_local_f": np.asarray(shooter_local_f_l, dtype=np.int64),
            "shooter_bucket": np.asarray(shooter_bucket_l, dtype=np.uint8),
            "track_shooter_counts": np.asarray(track_shooter_counts, dtype=np.int64),
        }
        split = "test" if m_idx in test_match_indices else "train"
        (test_items if split == "test" else train_items).append(out_item)
        print(
            f"  [{m_idx + 1:2d}/{len(matches)}] ({split:5s}) {p_path.name}: "
            f"{len(out_item['frame_pos']):6,d} frames, {len(track_frame_counts):3d} tracks, "
            f"{len(shooter_pos_l):6,d} shooter pts"
        )

    # Process small matches in small parallel waves (spawn context is CUDA-safe)
    if args.workers > 1 and small_tasks:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
            wave_size = args.workers * 2
            for w0 in range(0, len(small_tasks), wave_size):
                for prep in ex.map(_worker_prepare_match, small_tasks[w0 : w0 + wave_size]):
                    _consume_prepared(prep)
    else:
        for t in small_tasks:
            _consume_prepared(_worker_prepare_match(t))

    # Process huge PvP/BedWars matches cleanly without overlapping massive RAM allocations
    for t in big_tasks:
        _stream_large_match(t)

    _save_split_cache("train", train_items, os.path.join(args.output, "train_cache.npz"))
    _save_split_cache("test", test_items, os.path.join(args.output, "test_cache.npz"))
    print(f"Precompute finished in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
