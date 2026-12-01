"""
Interactive 3D & 2.5D BEV Dataset Visualizer — Enshuu-Neo MTR v2

Reads real sharded v2 NPZ training/test files (41x41 BEV + 13x9x13 3D Voxel +
multi-scale trajectories + entities + behaviors) and exports a standalone,
zero-dependency WebGL HTML viewer (`dataset_viewer_3d.html`).

Usage:
  python visualize_dataset_3d.py \
      --dataset-dir ./processed_mtr_v2 \
      --output ./dataset_viewer_3d.html \
      --per-gamemode 10
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from data_pipeline import (
    BEHAVIOR_NAMES_V2,
    BEV_SIZE_V2,
    FUTURE_DT_SEC,
    GAMEMODE_NAMES,
    HISTORY_DT_SEC,
    VOXEL_SHAPE_ZYX_V2,
)

POI_CLASS_NAMES = [
    "Air / None",          # 0
    "Solid Block",         # 1
    "Slab (Bottom)",       # 2
    "Slab (Top)",          # 3
    "Stairs",              # 4
    "Fence / Wall",        # 5
    "Ice",                 # 6
    "Soul Sand",           # 7
    "Pressure Plate",      # 8
    "Door / Gate / Trap",  # 9
    "Climbable (Ladder)",  # 10
    "Water",               # 11
    "Cobweb",              # 12
    "Hazard (Fire/Cactus)",# 13
    "Lava",                # 14
    "Obsidian / Bedrock",  # 15
    "Workstation",         # 16
    "Chest / Storage",     # 17
    "Iron / Gold Block",   # 18
    "Diamond Block",       # 19
    "Emerald Block",       # 20
    "Bed",                 # 21
    "Item (Equip/Other)",  # 22
    "Item (Resource)",     # 23
    "Other Player (BEV)",  # 24
]

POI_CLASS_COLORS = [
    "#0f172a",  # 0
    "#64748b",  # 1
    "#94a3b8",  # 2
    "#7c8ba1",  # 3
    "#cbd5e1",  # 4
    "#a16207",  # 5
    "#7dd3fc",  # 6
    "#6b4c35",  # 7
    "#fde047",  # 8
    "#b45309",  # 9
    "#d97706",  # 10
    "#2563eb",  # 11
    "#e2e8f0",  # 12
    "#f97316",  # 13
    "#ea580c",  # 14
    "#4c1d95",  # 15
    "#92400e",  # 16
    "#ca8a04",  # 17
    "#fbbf24",  # 18
    "#22d3ee",  # 19
    "#10b981",  # 20
    "#dc2626",  # 21
    "#c084fc",  # 22
    "#facc15",  # 23
    "#ef4444",  # 24
]

ITEM_CLASS_NAMES = [
    "None / Other",        # 0
    "Bow",                 # 1
    "Crossbow",            # 2
    "Fishing Rod",         # 3
    "Shield",              # 4
    "Block",               # 5
    "Water Bucket",        # 6
    "Lava Bucket",         # 7
    "Good Potion",         # 8
    "Bad Potion",          # 9
    "Ender Pearl",         # 10
    "Throwable",           # 11
    "Food",                # 12
    "Sword",               # 13
    "Axe",                 # 14
    "Mining Tool",         # 15
    "TNT / Flint / Mace",  # 16
    "Armor / Equippable",  # 17
]

ENTITY_TYPE_NAMES = [
    "None",           # 0
    "Player",         # 1
    "Arrow",          # 2
    "Ender Pearl",    # 3
    "Potion",         # 4
    "Throwable",      # 5
    "Item: Resource", # 6
    "Item: Equip",    # 7
]


def _shard_sort_key(path: Path) -> Tuple[int, str]:
    m = re.search(r"(\d+)$", path.stem)
    return (int(m.group(1)) if m else 10**9, path.name)


def _gather_candidate_shards(dataset_dir: Path) -> List[Tuple[str, Path]]:
    """Collect test shards and an evenly spaced subset of train shards."""
    candidates: List[Tuple[str, Path]] = []
    test_dir = dataset_dir / "test"
    train_dir = dataset_dir / "train"

    if test_dir.is_dir():
        for p in sorted(test_dir.glob("shard_*.npz"), key=_shard_sort_key):
            candidates.append(("test", p))

    if train_dir.is_dir():
        train_shards = sorted(train_dir.glob("shard_*.npz"), key=_shard_sort_key)
        # Scan up to 8 evenly spaced train shards so all gamemodes & rare POIs appear fast
        if len(train_shards) <= 8:
            picked = train_shards
        else:
            pick_idx = np.linspace(0, len(train_shards) - 1, 8, dtype=int)
            picked = [train_shards[i] for i in dict.fromkeys(pick_idx.tolist())]
        for p in picked:
            candidates.append(("train", p))

    if not candidates:
        raise FileNotFoundError(f"No shard_*.npz found under {dataset_dir}/test or {dataset_dir}/train")
    return candidates


def _score_and_select_for_gamemode(
    shard_pool: List[Tuple[str, Path]],
    target_gm: int,
    k: int,
    seed: int,
) -> List[Tuple[str, Path, int, str]]:
    """
    Pick `k` diverse samples for `target_gm` balancing tactical POIs (beds, resource
    blocks, dropped items, projectiles, block placement, liquids) and active motion.
    Returns list of (split, path, local_idx, tag).
    """
    rng = np.random.default_rng(seed + target_gm * 97)
    chosen: List[Tuple[str, Path, int, str]] = []
    used_keys = set()

    # Track candidates matching specific showcase criteria per gamemode
    buckets: Dict[str, List[Tuple[float, str, Path, int]]] = {
        "bed": [],
        "emerald_diamond": [],
        "iron_gold": [],
        "dropped_item": [],
        "projectile": [],
        "liquid_hazard": [],
        "block_place": [],
        "combat_multiplayer": [],
        "active_parkour": [],
    }

    for split, spath in shard_pool:
        with np.load(spath) as z:
            gms = z["gamemode"].astype(np.int64)
            gm_indices = np.flatnonzero(gms == target_gm)
            if len(gm_indices) == 0:
                continue

            # Subsample evenly within shard if huge to keep scan snappy
            if len(gm_indices) > 1800:
                step_pick = np.linspace(0, len(gm_indices) - 1, 1800, dtype=int)
                scan_idx = gm_indices[step_pick]
            else:
                scan_idx = gm_indices

            beh = z["behavior_labels"][scan_idx]
            etypes = z["entity_types"][scan_idx]
            emask = z["entity_mask"][scan_idx]
            fut = z["future_traj"][scan_idx]
            tc_t0 = z["target_cont"][scan_idx, -1, :]
            vox = z["voxel_grid"][scan_idx]
            poi = z["poi_map"][scan_idx]
            fl = z["floor_map"][scan_idx].astype(np.float32)

        # Vectorized properties across scan_idx
        non_air_vox = np.sum(vox > 0, axis=(1, 2, 3))
        special_vox = np.sum(vox >= 4, axis=(1, 2, 3))
        fl_nonvoid = np.sum(fl > -9.95, axis=(1, 2))
        near_nonvoid = np.sum(fl[:, 17:24, 17:24] > -9.95, axis=(1, 2))
        on_ground = (tc_t0[:, 10] > 0.0) if tc_t0.shape[-1] >= 33 else (tc_t0[:, 10] > 0.5)
        has_bed = np.any(vox == 21, axis=(1, 2, 3)) | np.any(poi == 21, axis=(1, 2))
        has_em_dia = np.any((vox == 19) | (vox == 20), axis=(1, 2, 3)) | np.any((poi == 19) | (poi == 20), axis=(1, 2))
        has_iron_gold = np.any(vox == 18, axis=(1, 2, 3)) | np.any(poi == 18, axis=(1, 2))
        has_item = (
            np.any((vox == 22) | (vox == 23), axis=(1, 2, 3))
            | np.any((poi == 22) | (poi == 23), axis=(1, 2))
            | np.any((~emask) & ((etypes == 6) | (etypes == 7)), axis=1)
        )
        has_proj = np.any((~emask) & (etypes >= 2) & (etypes <= 5), axis=1)
        has_liq = np.any((vox == 11) | (vox == 14) | (vox == 6) | (vox == 12), axis=(1, 2, 3))
        n_players = np.sum((~emask) & (etypes == 1), axis=1)
        disp_5s = np.linalg.norm(fut[:, -1, :], axis=1)
        dy_range = np.ptp(fut[:, :, 1], axis=1)
        split_bonus = 2.0 if split == "test" else 0.0

        for j, orig_idx in enumerate(scan_idx.tolist()):
            # Avoid cluttered underground (>85% solid), nearly empty (<2%), or void-only scenes
            n_v = int(non_air_vox[j])
            if n_v < 40 or n_v > 1250 or int(fl_nonvoid[j]) < 25:
                continue
            richness = (
                split_bonus
                + (2.5 if on_ground[j] else 0.0)
                + (2.0 if near_nonvoid[j] > 0 else 0.0)
                + 0.015 * min(int(special_vox[j]), 200)
                + 0.35 * min(int(n_players[j]), 5)
                + 0.15 * float(beh[j].sum())
                + 0.05 * min(float(disp_5s[j]), 25.0)
            )
            item = (richness, split, spath, orig_idx)
            if has_bed[j]:
                buckets["bed"].append(item)
            if has_em_dia[j]:
                buckets["emerald_diamond"].append(item)
            if has_iron_gold[j]:
                buckets["iron_gold"].append(item)
            if has_item[j]:
                buckets["dropped_item"].append(item)
            if has_proj[j]:
                buckets["projectile"].append(item)
            if has_liq[j]:
                buckets["liquid_hazard"].append(item)
            if beh[j, 2] > 0.5:
                buckets["block_place"].append(item)
            if n_players[j] >= 2 and beh[j, 3] > 0.5:
                buckets["combat_multiplayer"].append(item)
            if disp_5s[j] > 7.0 and dy_range[j] > 1.2:
                buckets["active_parkour"].append(item)

    for bname, lst in buckets.items():
        lst.sort(key=lambda x: x[0], reverse=True)

    # Round-robin across showcase buckets to ensure wide visual variety
    bucket_order = [
        "bed",
        "emerald_diamond",
        "dropped_item",
        "projectile",
        "block_place",
        "iron_gold",
        "liquid_hazard",
        "combat_multiplayer",
        "active_parkour",
    ]
    pointers = {b: 0 for b in bucket_order}

    while len(chosen) < k:
        progressed = False
        for bname in bucket_order:
            if len(chosen) >= k:
                break
            lst = buckets[bname]
            while pointers[bname] < len(lst):
                _, split, spath, orig_idx = lst[pointers[bname]]
                pointers[bname] += 1
                # Space indices at least 20 apart within the same shard
                if any(u_split == split and u_path == spath and abs(u_idx - orig_idx) < 20 for u_split, u_path, u_idx in used_keys):
                    continue
                used_keys.add((split, spath, orig_idx))
                chosen.append((split, spath, orig_idx, bname))
                progressed = True
                break
        if not progressed:
            break

    # Backfill if a gamemode lacks enough high-scoring buckets
    if len(chosen) < k:
        all_gm: List[Tuple[str, Path, int]] = []
        for split, spath in shard_pool:
            with np.load(spath) as z:
                idxs = np.flatnonzero(z["gamemode"].astype(np.int64) == target_gm).tolist()
            for idx in idxs[::25]:
                all_gm.append((split, spath, idx))
        rng.shuffle(all_gm)
        for split, spath, orig_idx in all_gm:
            if len(chosen) >= k:
                break
            if not any(u_split == split and u_path == spath and abs(u_idx - orig_idx) < 20 for u_split, u_path, u_idx in used_keys):
                used_keys.add((split, spath, orig_idx))
                chosen.append((split, spath, orig_idx, "sample"))

    return chosen


def _serialize_sample(
    sample_id: int,
    split: str,
    shard_path: Path,
    local_idx: int,
    highlight_tag: str,
) -> Dict[str, object]:
    """Extract and compactly serialize one v2 NPZ sample into JSON-safe structures."""
    with np.load(shard_path) as z:
        tc = z["target_cont"][local_idx].astype(np.float32)         # (66, 23)
        t_main = z["target_main_hand"][local_idx].astype(np.int32)  # (66,)
        t_off = z["target_off_hand"][local_idx].astype(np.int32)    # (66,)
        t_mask = z["target_mask"][local_idx].astype(bool)           # (66,) True = padded
        ef = z["entity_feats"][local_idx].astype(np.float32)        # (16, 5, 12)
        et = z["entity_types"][local_idx].astype(np.int32)          # (16,)
        ep0 = z["entity_pos_t0"][local_idx].astype(np.float32)      # (16, 3)
        em = z["entity_mask"][local_idx].astype(bool)               # (16,) True = padded
        fl = z["floor_map"][local_idx].astype(np.float32)           # (41, 41)
        ce = z["ceil_map"][local_idx].astype(np.float32)            # (41, 41)
        poi = z["poi_map"][local_idx].astype(np.uint8)              # (41, 41)
        bfl = z["bev_flags"][local_idx].astype(np.uint8)            # (41, 41)
        vox = z["voxel_grid"][local_idx].astype(np.uint8)           # (13, 9, 13)
        fut = z["future_traj"][local_idx].astype(np.float32)        # (22, 3)
        beh = z["behavior_labels"][local_idx].astype(np.float32)    # (6,)
        gm = int(z["gamemode"][local_idx])

    # Target t_0 features
    last = tc[-1]
    rel_yaw = float(math.atan2(float(last[6]), float(last[7])))
    pitch = float(math.atan2(float(last[8]), float(last[9])))
    # MC convention verified against sprinting velocity dot product: forward XZ = (-sin(ry), cos(ry))
    look_dir = [
        round(-math.sin(rel_yaw) * math.cos(pitch), 3),
        round(-math.sin(pitch), 3),
        round(math.cos(rel_yaw) * math.cos(pitch), 3),
    ]
    vel = [round(float(last[3]), 2), round(float(last[4]), 2), round(float(last[5]), 2)]
    speed = round(float(math.hypot(vel[0], vel[2])), 2)

    valid_idx = np.flatnonzero(~t_mask)
    is_v2_feat = tc.shape[-1] >= 33
    sneak_col = 12 if is_v2_feat else 11
    hist_pts = [
        [
            round(float(HISTORY_DT_SEC[i]), 2),
            round(float(tc[i, 0]), 3),
            round(float(tc[i, 1]), 3),
            round(float(tc[i, 2]), 3),
            int(tc[i, sneak_col] > (0.0 if is_v2_feat else 0.5)),
        ]
        for i in valid_idx.tolist()
    ]

    fut_xyz = [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in fut]

    # Sparse non-air voxels [ix, iy, iz, cls]
    nz_z, nz_y, nz_x = np.nonzero(vox > 0)
    nz_cls = vox[nz_z, nz_y, nz_x]
    voxel_list = [
        [int(ix), int(iy), int(iz), int(cls)]
        for ix, iy, iz, cls in zip(nz_x.tolist(), nz_y.tolist(), nz_z.tolist(), nz_cls.tolist())
    ]

    entities_out = []
    for a in np.flatnonzero(~em).tolist():
        steps = []
        for s in range(ef.shape[1]):
            if ef[a, s, 11] > 0.5:
                steps.append([
                    round(float(ef[a, s, 0]), 2),
                    round(float(ef[a, s, 1]), 2),
                    round(float(ef[a, s, 2]), 2),
                ])
        e_yaw = float(math.atan2(float(ef[a, -1, 6]), float(ef[a, -1, 7])))
        entities_out.append({
            "type": int(et[a]),
            "pos": [round(float(ep0[a, 0]), 2), round(float(ep0[a, 1]), 2), round(float(ep0[a, 2]), 2)],
            "vel": [round(float(ef[a, -1, 3]), 2), round(float(ef[a, -1, 4]), 2), round(float(ef[a, -1, 5]), 2)],
            "yaw_deg": round(math.degrees(e_yaw), 1),
            "is_ego": bool(ef[a, -1, 10] > 0.5),
            "trail": steps,
        })

    return {
        "id": sample_id,
        "split": split,
        "shard": shard_path.name,
        "shard_idx": int(local_idx),
        "tag": highlight_tag,
        "gamemode": gm,
        "gamemode_name": GAMEMODE_NAMES.get(gm, str(gm)),
        "sub": [round(float(last[-3]), 3), round(float(last[-2]), 3), round(float(last[-1]), 3)],
        "t0": {
            "vel": vel,
            "speed": speed,
            "rel_yaw_deg": round(math.degrees(rel_yaw), 1),
            "pitch_deg": round(math.degrees(pitch), 1),
            "look_dir": look_dir,
            "on_ground": bool(last[10] > (0.0 if is_v2_feat else 0.5)),
            "sneaking": bool(last[12] > 0.0) if is_v2_feat else bool(last[11] > 0.5),
            "sprinting": bool(last[14] > 0.0) if is_v2_feat else bool(last[12] > 0.5),
            "using_item": bool(last[16] > 0.0) if is_v2_feat else bool(last[13] > 0.5),
            "swing_progress": round(float(last[24] if is_v2_feat else last[14]), 2),
            "hurt_time": round(float(last[25] if is_v2_feat else last[15]), 2),
            "armor_norm": round(float(last[26] if is_v2_feat else last[16]), 2),
            "effects": (
                [int(last[27] > 0.5), int(last[28] > 0.5), int(last[29] > 0.5)]
                if is_v2_feat
                else [int(last[17] > 0.5), int(last[18] > 0.5), int(last[19] > 0.5)]
            ),
            "main_hand": int(t_main[-1]),
            "off_hand": int(t_off[-1]),
        },
        "beh": [int(v > 0.5) for v in beh.tolist()],
        "hist_pts": hist_pts,
        "fut_xyz": fut_xyz,
        "voxels": voxel_list,
        "floor": np.round(fl, 2).ravel().tolist(),
        "ceil": np.round(ce, 2).ravel().tolist(),
        "poi": poi.ravel().astype(int).tolist(),
        "flags": bfl.ravel().astype(int).tolist(),
        "entities": entities_out,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Enshuu-Neo v2 — 3D Trainingsdaten-Visualisierung</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #131c31;
    --panel-alt: #1a2640;
    --border: #2a3958;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #22c55e;
    --amber: #f59e0b;
    --red: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  header {
    padding: 8px 14px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    justify-content: space-between;
    flex-shrink: 0;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .brand h1 {
    margin: 0;
    font-size: 15px;
    font-weight: 700;
    color: var(--accent);
    letter-spacing: 0.2px;
  }
  .brand span {
    font-size: 11px;
    color: var(--muted);
    background: var(--bg);
    padding: 2px 7px;
    border-radius: 999px;
    border: 1px solid var(--border);
  }
  .nav-group {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
  }
  select, button, input[type="range"] {
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    font-size: 12px;
  }
  select, button { padding: 4px 9px; cursor: pointer; }
  button:hover { background: var(--panel-alt); border-color: var(--accent); }
  button.active { background: #0c4a6e; border-color: var(--accent); color: #bae6fd; }
  .main {
    display: grid;
    grid-template-columns: minmax(0, 1.55fr) minmax(360px, 1fr);
    gap: 10px;
    padding: 10px;
    flex: 1;
    min-height: 0;
  }
  .left-col, .right-col {
    display: flex;
    flex-direction: column;
    gap: 8px;
    min-height: 0;
  }
  .right-col {
    overflow-y: auto;
    padding-right: 2px;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 9px 11px;
  }
  .viewport-card {
    flex: 1;
    display: flex;
    flex-direction: column;
    min-height: 0;
    padding: 8px;
    position: relative;
  }
  .viewport-top {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 6px;
    font-size: 12px;
  }
  .chk-row {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
  }
  .chk-row label {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 11.5px;
    color: #cbd5e1;
    cursor: pointer;
    user-select: none;
  }
  .canvas-wrap {
    flex: 1;
    position: relative;
    min-height: 240px;
    border-radius: 7px;
    overflow: hidden;
    background: #070b14;
    border: 1px solid #1e293b;
  }
  #glCanvas {
    width: 100%;
    height: 100%;
    display: block;
    cursor: grab;
  }
  #glCanvas:active { cursor: grabbing; }
  .hud-overlay {
    position: absolute;
    left: 10px;
    bottom: 8px;
    background: rgba(11, 17, 32, 0.78);
    border: 1px solid rgba(51, 65, 85, 0.8);
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 11px;
    color: #cbd5e1;
    pointer-events: none;
    line-height: 1.45;
  }
  .hud-top-right {
    position: absolute;
    right: 10px;
    top: 8px;
    background: rgba(11, 17, 32, 0.82);
    border: 1px solid rgba(51, 65, 85, 0.8);
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 11px;
    color: #e2e8f0;
    pointer-events: none;
  }
  .webgl-err {
    display: none;
    position: absolute;
    inset: 0;
    background: rgba(15, 23, 42, 0.94);
    color: #fca5a5;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 20px;
    font-size: 14px;
  }
  .sliders-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    align-items: center;
    margin-top: 7px;
    font-size: 12px;
  }
  .slider-grp {
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .slider-grp strong {
    color: var(--accent);
    min-width: 48px;
    font-variant-numeric: tabular-nums;
  }
  h2.sec-title {
    margin: 0 0 7px 0;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .bev-tabs {
    display: flex;
    gap: 4px;
  }
  .bev-tabs button {
    padding: 2px 7px;
    font-size: 11px;
  }
  #bev2dCanvas {
    width: 100%;
    max-width: 340px;
    aspect-ratio: 1 / 1;
    display: block;
    margin: 0 auto;
    border-radius: 6px;
    border: 1px solid #1e293b;
    background: #070b14;
  }
  .kv-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 4px 10px;
    font-size: 11.5px;
  }
  .kv-row {
    display: flex;
    justify-content: space-between;
    border-bottom: 1px solid rgba(42, 57, 88, 0.5);
    padding: 2px 0;
  }
  .kv-row span:first-child { color: var(--muted); }
  .kv-row span:last-child { font-variant-numeric: tabular-nums; font-weight: 600; }
  .pills {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    margin-top: 7px;
  }
  .pill {
    font-size: 11px;
    padding: 2px 7px;
    border-radius: 999px;
    background: #0f172a;
    border: 1px solid #334155;
    color: #64748b;
  }
  .pill.on {
    background: #14532d;
    border-color: #22c55e;
    color: #bbf7d0;
    font-weight: 600;
  }
  .pill.warn {
    background: #7f1d1d;
    border-color: #ef4444;
    color: #fecaca;
    font-weight: 600;
  }
  .armor-bar {
    height: 7px;
    background: #0f172a;
    border-radius: 4px;
    overflow: hidden;
    margin-top: 4px;
    border: 1px solid #334155;
  }
  .armor-fill {
    height: 100%;
    background: linear-gradient(90deg, #38bdf8, #818cf8);
  }
  .legend-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
    gap: 4px;
    font-size: 11px;
  }
  .leg-item {
    display: flex;
    align-items: center;
    gap: 5px;
    padding: 2px 4px;
    border-radius: 4px;
    background: rgba(15, 23, 42, 0.55);
  }
  .swatch {
    width: 11px;
    height: 11px;
    border-radius: 3px;
    flex-shrink: 0;
    border: 1px solid rgba(255,255,255,0.22);
  }
  .ent-list {
    display: flex;
    flex-direction: column;
    gap: 3px;
    font-size: 11px;
    max-height: 135px;
    overflow-y: auto;
  }
  .ent-item {
    display: flex;
    justify-content: space-between;
    padding: 2px 6px;
    background: rgba(15, 23, 42, 0.65);
    border-radius: 4px;
    font-variant-numeric: tabular-nums;
  }
  @media (max-width: 1020px) {
    body { height: auto; overflow: auto; }
    .main { grid-template-columns: 1fr; }
    .canvas-wrap { min-height: 460px; }
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>Enshuu-Neo v2 — 3D Trainingsdaten-Viewer</h1>
    <span id="datasetMeta"></span>
  </div>
  <div class="nav-group">
    <label style="font-size:12px;color:var(--muted)">Modus:</label>
    <select id="gmFilter">
      <option value="all">Alle Spielmodi</option>
      <option value="0">PvP</option>
      <option value="1">SkyWars</option>
      <option value="2">MurderMystery</option>
      <option value="3">BedWars</option>
    </select>
    <button id="prevBtn" title="Vorheriges Sample (Links)">&larr;</button>
    <select id="sampleSelect"></select>
    <button id="nextBtn" title="Nächstes Sample (Rechts)">&rarr;</button>
  </div>
  <div class="nav-group">
    <button class="cam-preset active" data-cam="iso">3/4 Iso</button>
    <button class="cam-preset" data-cam="behind">Hinter Spieler</button>
    <button class="cam-preset" data-cam="top">Oben (BEV)</button>
    <button class="cam-preset" data-cam="side">Seite (Z-Y)</button>
  </div>
</header>

<div class="main">
  <div class="left-col">
    <div class="card viewport-card">
      <div class="viewport-top">
        <div class="chk-row">
          <label><input type="checkbox" id="chkVoxel" checked> 3D Voxel (13&times;9&times;13)</label>
          <label><input type="checkbox" id="chkBev3d" checked> 2.5D BEV Terrain (41&times;41)</label>
          <label><input type="checkbox" id="chkHist" checked> Historie (-15s..0)</label>
          <label><input type="checkbox" id="chkFut" checked> Future GT (+5s)</label>
          <label><input type="checkbox" id="chkAnchors"> 6 k-Means Anker</label>
          <label><input type="checkbox" id="chkEnt" checked> Entities &amp; Items</label>
          <label><input type="checkbox" id="chkBox" checked> Voxel-Box</label>
        </div>
      </div>

      <div class="canvas-wrap">
        <canvas id="glCanvas"></canvas>
        <div class="hud-top-right" id="hudTopRight"></div>
        <div class="hud-overlay">
          Linksklick: Drehen &middot; Rechtsklick / Shift+Ziehen: Verschieben &middot; Mausrad: Zoom<br>
          Achsen am Ursprung: <span style="color:#f87171">+X Links</span> &middot;
          <span style="color:#4ade80">+Y Hoch</span> &middot;
          <span style="color:#60a5fa">+Z Vorne (Blickrichtung)</span>
        </div>
        <div class="webgl-err" id="webglErr">
          WebGL-Kontext konnte im Browser nicht initialisiert werden. Bitte Hardware-Beschleunigung / WebGL aktivieren.
        </div>
      </div>

      <div class="sliders-bar">
        <div class="slider-grp">
          <label>Y-Schnitt (ly):</label>
          <input id="ySlice" type="range" min="-4" max="4" step="1" value="4">
          <strong id="ySliceVal">&le; +4</strong>
        </div>
        <div class="slider-grp" style="flex:1; min-width:260px;">
          <button id="playBtn">Play</button>
          <label>Zeitpunkt t:</label>
          <input id="timeSlider" type="range" min="-2.0" max="5.0" step="0.05" value="0.0" style="flex:1;">
          <strong id="timeVal">0.00 s</strong>
        </div>
      </div>
    </div>
  </div>

  <div class="right-col">
    <div class="card">
      <h2 class="sec-title">
        <span>2.5D BEV (41&times;41) &amp; Voxel-Fenster</span>
        <div class="bev-tabs">
          <button class="bev-tab active" data-tab="poi">POI (25)</button>
          <button class="bev-tab" data-tab="floor">Floor</button>
          <button class="bev-tab" data-tab="ceil">Ceil</button>
          <button class="bev-tab" data-tab="flags">Flags</button>
        </div>
      </h2>
      <canvas id="bev2dCanvas" width="340" height="340"></canvas>
    </div>

    <div class="card">
      <h2 class="sec-title">
        <span>Target Zustand @ t<sub>0</sub></span>
        <span id="sampleOriginTag" style="color:var(--accent);font-weight:600;text-transform:none;"></span>
      </h2>
      <div class="kv-grid" id="targetKv"></div>
      <div style="margin-top:6px;">
        <div style="display:flex;justify-content:space-between;font-size:11px;color:var(--muted);">
          <span>Rüstung (ArmorPoints)</span>
          <span id="armorTxt">0 / 20</span>
        </div>
        <div class="armor-bar"><div class="armor-fill" id="armorFill" style="width:0%"></div></div>
      </div>
      <div class="pills" id="statusPills"></div>
    </div>

    <div class="card">
      <h2 class="sec-title"><span>6 Behavior Labels (Zukunft +0.5s/+1s)</span></h2>
      <div class="pills" id="behPills" style="margin-top:0;"></div>
      <div id="causalNote" style="margin-top:6px;font-size:11px;color:#fbbf24;display:none;"></div>
    </div>

    <div class="card">
      <h2 class="sec-title">
        <span>Entities &amp; Gedroppte Items</span>
        <span id="entCountTxt"></span>
      </h2>
      <div class="ent-list" id="entList"></div>
    </div>

    <div class="card">
      <h2 class="sec-title">
        <span>Voxel / POI Klassen (25)</span>
        <button id="toggleAllLegendBtn" style="padding:2px 7px;font-size:11px;">Alle 25 zeigen</button>
      </h2>
      <div class="legend-grid" id="poiLegend"></div>
    </div>
  </div>
</div>

<script>
const DATA = __DATA_JSON__;

// =========================================================================
// Palettes & Constants
// =========================================================================
function hexToRgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}
const POI_RGB = DATA.poi_colors.map(hexToRgb);
const OPAQUE_FULL_CUBE = new Set([1, 7, 15, 16, 18, 19, 20]);
const TRANSLUCENT_VOXEL = new Set([6, 11, 12, 14]);
const ANCHOR_COLORS = [
  [0.22, 0.74, 0.97],
  [0.65, 0.55, 0.98],
  [0.96, 0.45, 0.71],
  [0.20, 0.83, 0.60],
  [0.98, 0.75, 0.14],
  [0.98, 0.57, 0.24],
];

// =========================================================================
// State & Filtered Index
// =========================================================================
let filteredIndices = DATA.samples.map((_, i) => i);
let currentFilteredPos = 0;
let activeBevTab = "poi";
let showAllLegend = false;
let animTimer = null;

// Orbit Camera (Right-handed Y-up; yaw=PI puts camera behind player looking along +Z)
let camYaw = Math.PI - 0.55;
let camPitch = 0.52;
let camDist = 17.5;
let camTarget = [0.0, 0.8, 2.2];

// WebGL buffers for static geometry of current sample + dynamic time ghost
let gl = null;
let shaderProg = null;
let locPos, locCol, locShade, locMVP;
let opaqueBuf = null, opaqueCount = 0;
let lineBuf = null, lineCount = 0;
let transBuf = null, transCount = 0;
let ghostBuf = null, ghostCount = 0;
let ghostLineBuf = null, ghostLineCount = 0;

// =========================================================================
// Matrix & Vector Math (Column-Major 4x4)
// =========================================================================
function vSub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function vCross(a, b) {
  return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]];
}
function vDot(a, b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
function vNorm(a) {
  const l = Math.hypot(a[0], a[1], a[2]) || 1e-8;
  return [a[0]/l, a[1]/l, a[2]/l];
}

function mat4Perspective(fovy, aspect, near, far) {
  const f = 1.0 / Math.tan(fovy * 0.5);
  const nf = 1.0 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) * nf, -1,
    0, 0, 2 * far * near * nf, 0,
  ]);
}

function mat4LookAt(eye, center, up) {
  const f = vNorm(vSub(center, eye));
  const s = vNorm(vCross(f, up));
  const u = vCross(s, f);
  return new Float32Array([
    s[0], u[0], -f[0], 0,
    s[1], u[1], -f[1], 0,
    s[2], u[2], -f[2], 0,
    -vDot(s, eye), -vDot(u, eye), vDot(f, eye), 1,
  ]);
}

function mat4Mul(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c*4 + r] =
        a[0*4 + r] * b[c*4 + 0] +
        a[1*4 + r] * b[c*4 + 1] +
        a[2*4 + r] * b[c*4 + 2] +
        a[3*4 + r] * b[c*4 + 3];
    }
  }
  return out;
}

function getCameraVectors() {
  const cp = Math.cos(camPitch), sp = Math.sin(camPitch);
  const cy = Math.cos(camYaw), sy = Math.sin(camYaw);
  const eye = [
    camTarget[0] + camDist * cp * sy,
    camTarget[1] + camDist * sp,
    camTarget[2] + camDist * cp * cy,
  ];
  const fwd = vNorm(vSub(camTarget, eye));
  const right = vNorm(vCross(fwd, [0, 1, 0]));
  const up = vCross(right, fwd);
  return { eye, fwd, right, up };
}

// =========================================================================
// WebGL Geometry Mesh Builders (Vertex layout: x,y,z, r,g,b,a, shade)
// =========================================================================
function pushTri(arr, a, b, c, r, g, bl, alpha, shade) {
  arr.push(
    a[0], a[1], a[2], r, g, bl, alpha, shade,
    b[0], b[1], b[2], r, g, bl, alpha, shade,
    c[0], c[1], c[2], r, g, bl, alpha, shade
  );
}

function pushQuad(arr, p0, p1, p2, p3, r, g, bl, alpha, shade) {
  pushTri(arr, p0, p1, p2, r, g, bl, alpha, shade);
  pushTri(arr, p0, p2, p3, r, g, bl, alpha, shade);
}

function pushBox(arr, x0, y0, z0, x1, y1, z1, r, g, b, alpha, maskFaces = 63) {
  const p000 = [x0, y0, z0], p100 = [x1, y0, z0], p110 = [x1, y1, z0], p010 = [x0, y1, z0];
  const p001 = [x0, y0, z1], p101 = [x1, y0, z1], p111 = [x1, y1, z1], p011 = [x0, y1, z1];
  // Top (+Y), Bottom (-Y), +X, -X, +Z, -Z
  if (maskFaces & 1)  pushQuad(arr, p010, p110, p111, p011, r, g, b, alpha, 1.00);
  if (maskFaces & 2)  pushQuad(arr, p001, p101, p100, p000, r, g, b, alpha, 0.52);
  if (maskFaces & 4)  pushQuad(arr, p100, p101, p111, p110, r, g, b, alpha, 0.78);
  if (maskFaces & 8)  pushQuad(arr, p001, p000, p010, p011, r, g, b, alpha, 0.72);
  if (maskFaces & 16) pushQuad(arr, p001, p101, p111, p011, r, g, b, alpha, 0.88);
  if (maskFaces & 32) pushQuad(arr, p100, p000, p010, p110, r, g, b, alpha, 0.84);
}

function pushWireBox(arr, x0, y0, z0, x1, y1, z1, r, g, b, a = 1.0) {
  const segs = [
    [[x0,y0,z0],[x1,y0,z0]], [[x1,y0,z0],[x1,y0,z1]], [[x1,y0,z1],[x0,y0,z1]], [[x0,y0,z1],[x0,y0,z0]],
    [[x0,y1,z0],[x1,y1,z0]], [[x1,y1,z0],[x1,y1,z1]], [[x1,y1,z1],[x0,y1,z1]], [[x0,y1,z1],[x0,y1,z0]],
    [[x0,y0,z0],[x0,y1,z0]], [[x1,y0,z0],[x1,y1,z0]], [[x1,y0,z1],[x1,y1,z1]], [[x0,y0,z1],[x0,y1,z1]],
  ];
  for (const [p, q] of segs) {
    arr.push(p[0], p[1], p[2], r, g, b, a, 1.0, q[0], q[1], q[2], r, g, b, a, 1.0);
  }
}

function pushLine(arr, p, q, r, g, b, a = 1.0) {
  arr.push(p[0], p[1], p[2], r, g, b, a, 1.0, q[0], q[1], q[2], r, g, b, a, 1.0);
}

function pushOctahedron(arr, cx, cy, cz, rad, r, g, b, alpha) {
  const top = [cx, cy + rad, cz], bot = [cx, cy - rad, cz];
  const px = [cx + rad, cy, cz], nx = [cx - rad, cy, cz];
  const pz = [cx, cy, cz + rad], nz = [cx, cy, cz - rad];
  pushTri(arr, top, pz, px, r, g, b, alpha, 1.0);
  pushTri(arr, top, px, nz, r, g, b, alpha, 0.88);
  pushTri(arr, top, nz, nx, r, g, b, alpha, 0.78);
  pushTri(arr, top, nx, pz, r, g, b, alpha, 0.90);
  pushTri(arr, bot, px, pz, r, g, b, alpha, 0.65);
  pushTri(arr, bot, nz, px, r, g, b, alpha, 0.60);
  pushTri(arr, bot, nx, nz, r, g, b, alpha, 0.55);
  pushTri(arr, bot, pz, nx, r, g, b, alpha, 0.68);
}

function pushRibbonPolyline(arr, pts, radius, r, g, b, a = 1.0) {
  for (let i = 0; i < pts.length - 1; i++) {
    const p = pts[i], q = pts[i + 1];
    const dx = q[0] - p[0], dy = q[1] - p[1], dz = q[2] - p[2];
    const len = Math.hypot(dx, dy, dz);
    if (len < 1e-5) continue;
    // Perpendicular vectors in XZ and Y to form a crisp visible 3D cross-ribbon
    const hx = Math.hypot(dx, dz);
    let rx = radius, rz = 0;
    if (hx > 1e-4) {
      rx = (-dz / hx) * radius;
      rz = (dx / hx) * radius;
    }
    pushQuad(arr, [p[0]-rx, p[1], p[2]-rz], [p[0]+rx, p[1], p[2]+rz], [q[0]+rx, q[1], q[2]+rz], [q[0]-rx, q[1], q[2]-rz], r, g, b, a, 1.0);
    pushQuad(arr, [p[0], p[1]-radius, p[2]], [p[0], p[1]+radius, p[2]], [q[0], q[1]+radius, q[2]], [q[0], q[1]-radius, q[2]], r, g, b, a, 0.85);
  }
}

// =========================================================================
// WebGL Initialization & Geometry Upload
// =========================================================================
function initWebGL() {
  const cv = document.getElementById("glCanvas");
  gl = cv.getContext("webgl", { antialias: true, alpha: false });
  if (!gl) {
    document.getElementById("webglErr").style.display = "flex";
    return false;
  }

  const vsSrc = `
    attribute vec3 aPos;
    attribute vec4 aColor;
    attribute float aShade;
    uniform mat4 uMVP;
    varying vec4 vColor;
    void main() {
      gl_Position = uMVP * vec4(aPos, 1.0);
      vColor = vec4(aColor.rgb * aShade, aColor.a);
    }
  `;
  const fsSrc = `
    precision mediump float;
    varying vec4 vColor;
    void main() {
      gl_FragColor = vColor;
    }
  `;

  function compile(type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    return sh;
  }
  shaderProg = gl.createProgram();
  gl.attachShader(shaderProg, compile(gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(shaderProg, compile(gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(shaderProg);
  gl.useProgram(shaderProg);

  locPos = gl.getAttribLocation(shaderProg, "aPos");
  locCol = gl.getAttribLocation(shaderProg, "aColor");
  locShade = gl.getAttribLocation(shaderProg, "aShade");
  locMVP = gl.getUniformLocation(shaderProg, "uMVP");

  opaqueBuf = gl.createBuffer();
  lineBuf = gl.createBuffer();
  transBuf = gl.createBuffer();
  ghostBuf = gl.createBuffer();
  ghostLineBuf = gl.createBuffer();

  gl.enableVertexAttribArray(locPos);
  gl.enableVertexAttribArray(locCol);
  gl.enableVertexAttribArray(locShade);
  return true;
}

function uploadArray(buf, arr) {
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(arr), gl.STATIC_DRAW);
  return Math.floor(arr.length / 8);
}

function buildSceneGeometry() {
  if (!gl) return;
  const s = DATA.samples[filteredIndices[currentFilteredPos]];
  const showVoxel = document.getElementById("chkVoxel").checked;
  const showBev3d = document.getElementById("chkBev3d").checked;
  const showHist = document.getElementById("chkHist").checked;
  const showFut = document.getElementById("chkFut").checked;
  const showAnchors = document.getElementById("chkAnchors").checked;
  const showEnt = document.getElementById("chkEnt").checked;
  const showBox = document.getElementById("chkBox").checked;
  const ySliceMax = parseInt(document.getElementById("ySlice").value, 10);

  const [sx, sy, sz] = s.sub;
  const opq = [];
  const lns = [];
  const trn = [];

  // 1. 3D Voxels (13x9x13)
  if (showVoxel) {
    // Lookup array for interior opaque neighbor culling
    const grid = new Uint8Array(13 * 9 * 13);
    for (const [ix, iy, iz, cls] of s.voxels) {
      if ((iy - 4) <= ySliceMax) {
        grid[iz * 117 + iy * 13 + ix] = cls;
      }
    }
    const isOpaqueFullAt = (ix, iy, iz) => {
      if (ix < 0 || ix >= 13 || iy < 0 || iy >= 9 || iz < 0 || iz >= 13) return false;
      return OPAQUE_FULL_CUBE.has(grid[iz * 117 + iy * 13 + ix]);
    };

    for (const [ix, iy, iz, cls] of s.voxels) {
      const ly = iy - 4;
      if (ly > ySliceMax) continue;
      const lx = ix - 6;
      const lz = iz - 6;
      const x0 = lx - sx, x1 = x0 + 1.0;
      const y0 = ly - sy, y1 = y0 + 1.0;
      const z0 = lz - sz, z1 = z0 + 1.0;
      const [r, g, b] = POI_RGB[cls] || [0.6, 0.6, 0.6];

      if (cls === 22 || cls === 23) {
        // Floating dropped item marker inside voxel
        pushOctahedron(opq, x0 + 0.5, y0 + 0.35, z0 + 0.5, 0.24, r, g, b, 1.0);
      } else if (cls === 2) {
        pushBox(opq, x0, y0, z0, x1, y0 + 0.5, z1, r, g, b, 1.0);
      } else if (cls === 3) {
        pushBox(opq, x0, y0 + 0.5, z0, x1, y1, z1, r, g, b, 1.0);
      } else if (cls === 4) {
        // Stair: lower half + upper step
        pushBox(opq, x0, y0, z0, x1, y0 + 0.5, z1, r, g, b, 1.0);
        pushBox(opq, x0, y0 + 0.5, z0 + 0.5, x1, y1, z1, r, g, b, 1.0);
      } else if (cls === 5) {
        pushBox(opq, x0 + 0.34, y0, z0 + 0.34, x1 - 0.34, y1, z1 - 0.34, r, g, b, 1.0);
      } else if (cls === 8) {
        pushBox(opq, x0 + 0.08, y0, z0 + 0.08, x1 - 0.08, y0 + 0.12, z1 - 0.08, r, g, b, 1.0);
      } else if (cls === 9) {
        pushBox(opq, x0 + 0.05, y0, z0 + 0.41, x1 - 0.05, y1, z0 + 0.59, r, g, b, 1.0);
      } else if (cls === 10) {
        pushBox(opq, x0 + 0.15, y0, z0 + 0.04, x1 - 0.15, y1, z0 + 0.16, r, g, b, 1.0);
      } else if (cls === 17) {
        pushBox(opq, x0 + 0.06, y0, z0 + 0.06, x1 - 0.06, y0 + 0.88, z1 - 0.06, r, g, b, 1.0);
      } else if (cls === 21) {
        // Bed + white pillow strip
        pushBox(opq, x0, y0, z0, x1, y0 + 0.56, z1, r, g, b, 1.0);
        pushBox(opq, x0 + 0.08, y0 + 0.48, z0 + 0.08, x1 - 0.08, y0 + 0.58, z0 + 0.36, 0.95, 0.96, 0.98, 1.0);
      } else if (TRANSLUCENT_VOXEL.has(cls)) {
        const a = cls === 14 ? 0.82 : (cls === 6 ? 0.72 : 0.54);
        const topY = cls === 11 || cls === 14 ? y1 - 0.12 : y1;
        pushBox(trn, x0 + 0.01, y0 + 0.01, z0 + 0.01, x1 - 0.01, topY, z1 - 0.01, r, g, b, a);
      } else {
        // Full cube with interior opaque neighbor culling
        let mask = 0;
        if (!isOpaqueFullAt(ix, iy + 1, iz)) mask |= 1;
        if (!isOpaqueFullAt(ix, iy - 1, iz)) mask |= 2;
        if (!isOpaqueFullAt(ix + 1, iy, iz)) mask |= 4;
        if (!isOpaqueFullAt(ix - 1, iy, iz)) mask |= 8;
        if (!isOpaqueFullAt(ix, iy, iz + 1)) mask |= 16;
        if (!isOpaqueFullAt(ix, iy, iz - 1)) mask |= 32;
        if (mask !== 0) {
          pushBox(opq, x0, y0, z0, x1, y1, z1, r, g, b, 1.0, mask);
          // Crisp wireframe outlines for special non-stone POIs + top exposed edges
          if (cls >= 15 || ((mask & 1) && (lx + lz) % 2 === 0)) {
            const er = cls >= 18 ? 1.0 : 0.08, eg = cls >= 18 ? 1.0 : 0.10, eb = cls >= 18 ? 1.0 : 0.14;
            pushWireBox(lns, x0, y0, z0, x1, y1, z1, er, eg, eb, cls >= 18 ? 0.7 : 0.38);
          }
        }
      }
    }
  }

  // 2. 2.5D BEV Floor Terrain (41x41)
  if (showBev3d) {
    for (let rz = 0; rz < 41; rz++) {
      const lz = rz - 20;
      for (let rx = 0; rx < 41; rx++) {
        const lx = rx - 20;
        if (showVoxel && Math.abs(lx) <= 6 && Math.abs(lz) <= 6) continue;
        const idx = rz * 41 + rx;
        const fy = s.floor[idx];
        if (fy <= -9.95) continue; // Void sentinel
        const poi = s.poi[idx];
        const flg = s.flags[idx];
        const x0 = lx - sx, x1 = x0 + 1.0;
        const z0 = lz - sz, z1 = z0 + 1.0;
        if (fy >= 13.95) {
          const wallCol = (poi > 0 && poi < POI_RGB.length) ? POI_RGB[poi] : [0.22, 0.21, 0.31];
          pushBox(opq, x0, 0.0, z0, x1, 6.0, z1, wallCol[0], wallCol[1], wallCol[2], 1.0, 61);
          continue;
        }
        let [r, g, b] = [0.16, 0.25, 0.38];
        if (poi > 0 && poi < POI_RGB.length) {
          [r, g, b] = POI_RGB[poi];
        } else if (flg & 2) {
          [r, g, b] = POI_RGB[14];
        } else if (flg & 1) {
          [r, g, b] = POI_RGB[11];
        } else if (fy > 1.0) {
          const eNorm = Math.max(0, Math.min(1, (fy - 1.0) / 12.0));
          r = 0.42 + 0.46 * eNorm;
          g = 0.60 + 0.14 * eNorm;
          b = 0.66 - 0.34 * eNorm;
        } else {
          const hNorm = Math.max(0, Math.min(1, (fy + 9.5) / 10.5));
          r = 0.10 + 0.26 * hNorm;
          g = 0.16 + 0.38 * hNorm;
          b = 0.27 + 0.36 * hNorm;
        }
        let minNb = fy;
        const nbCoords = [[rx - 1, rz], [rx + 1, rz], [rx, rz - 1], [rx, rz + 1]];
        for (const [nx, nz] of nbCoords) {
          if (nx < 0 || nx >= 41 || nz < 0 || nz >= 41) continue;
          const nfy = s.floor[nz * 41 + nx];
          if (nfy > -9.95 && nfy < 13.95 && nfy < minNb) minNb = nfy;
        }
        const botY = minNb < fy ? Math.max(fy - 3.0, Math.min(fy - 0.35, minNb - 0.1)) : (fy - 0.38);
        pushBox(opq, x0, botY, z0, x1, fy, z1, r, g, b, 1.0, 61);
      }
    }
  }

  // 3. Voxel Box & Coordinate Axis Compass at origin
  if (showBox) {
    pushWireBox(lns, -6 - sx, -4 - sy, -6 - sz, 7 - sx, 5 - sy, 7 - sz, 0.22, 0.74, 0.97, 0.45);
  }
  // Origin RGB compass: +X (Left, Red), +Y (Up, Green), +Z (Forward, Blue)
  pushRibbonPolyline(opq, [[0, 0.03, 0], [1.6, 0.03, 0]], 0.03, 0.97, 0.44, 0.44, 1.0);
  pushRibbonPolyline(opq, [[0, 0, 0], [0, 1.8, 0]], 0.03, 0.29, 0.87, 0.50, 1.0);
  pushRibbonPolyline(opq, [[0, 0.03, 0], [0, 0.03, 2.2]], 0.035, 0.38, 0.65, 0.98, 1.0);

  // Target t_0 look & velocity arrows
  const ld = s.t0.look_dir;
  const eyeH = s.t0.sneaking ? 1.27 : 1.62;
  pushRibbonPolyline(opq, [[0, eyeH, 0], [ld[0]*1.8, eyeH + ld[1]*1.8, ld[2]*1.8]], 0.03, 0.22, 0.95, 0.98, 1.0);

  // Target t_0 Hitbox (translucent sky-blue)
  const hPlayer = s.t0.sneaking ? 1.5 : 1.8;
  pushBox(trn, -0.3, 0, -0.3, 0.3, hPlayer, 0.3, 0.22, 0.74, 0.97, 0.32);
  pushWireBox(lns, -0.3, 0, -0.3, 0.3, hPlayer, 0.3, 0.45, 0.85, 1.0, 0.9);

  // 4. Target History (-15s..0s, amber)
  if (showHist && s.hist_pts.length >= 2) {
    const hPts = s.hist_pts.map(p => [p[1], p[2] + 0.08, p[3]]);
    pushRibbonPolyline(opq, hPts, 0.045, 0.96, 0.62, 0.04, 1.0);
    for (const p of hPts) {
      pushLine(lns, [p[0], 0, p[2]], p, 0.96, 0.62, 0.04, 0.12);
    }
  }

  // 5. Future Ground Truth (+0.1s..+5.0s, bright emerald)
  if (showFut && s.fut_xyz.length >= 1) {
    const fPts = [[0, 0.08, 0], ...s.fut_xyz.map(p => [p[0], p[1] + 0.08, p[2]])];
    pushRibbonPolyline(opq, fPts, 0.06, 0.13, 0.82, 0.42, 1.0);
    for (let i = 0; i < s.fut_xyz.length; i++) {
      const p = s.fut_xyz[i];
      const rad = (i === 4 || i === 9 || i === 21) ? 0.13 : 0.075;
      pushOctahedron(opq, p[0], p[1] + 0.08, p[2], rad, 0.30, 0.95, 0.55, 1.0);
    }
  }

  // 6. 6 k-Means Anchors
  if (showAnchors && DATA.anchors) {
    DATA.anchors.forEach((traj, k) => {
      const [ar, ag, ab] = ANCHOR_COLORS[k % ANCHOR_COLORS.length];
      let prev = [0, 0.05, 0];
      for (const p of traj) {
        const cur = [p[0], p[1] + 0.05, p[2]];
        pushLine(lns, prev, cur, ar, ag, ab, 0.65);
        prev = cur;
      }
    });
  }

  // 7. Entities (Players, Projectiles, Dropped Items)
  if (showEnt) {
    for (const e of s.entities) {
      const [ex, ey, ez] = e.pos;
      if (e.type === 1) {
        // Other living player
        pushBox(trn, ex - 0.3, ey, ez - 0.3, ex + 0.3, ey + 1.8, ez + 0.3, 0.94, 0.27, 0.27, 0.35);
        pushWireBox(lns, ex - 0.3, ey, ez - 0.3, ex + 0.3, ey + 1.8, ez + 0.3, 0.98, 0.45, 0.45, 0.95);
      } else if (e.type === 6 || e.type === 7) {
        const [ir, ig, ib] = e.type === 6 ? [0.98, 0.80, 0.08] : [0.75, 0.52, 0.99];
        pushOctahedron(opq, ex, ey + 0.25, ez, 0.24, ir, ig, ib, 1.0);
      } else {
        pushOctahedron(opq, ex, ey + 0.15, ez, 0.20, 0.98, 0.57, 0.24, 1.0);
      }
      if (e.trail.length >= 2) {
        const tc = e.type === 1 ? [0.98, 0.45, 0.45] : (e.type >= 6 ? [0.98, 0.80, 0.08] : [0.98, 0.57, 0.24]);
        pushRibbonPolyline(opq, e.trail, 0.03, tc[0], tc[1], tc[2], 1.0);
      }
    }
  }

  opaqueCount = uploadArray(opaqueBuf, opq);
  lineCount = uploadArray(lineBuf, lns);
  transCount = uploadArray(transBuf, trn);
  buildGhostAtTime(parseFloat(document.getElementById("timeSlider").value));
}

function interpolatePlayerAtTime(s, tSec) {
  // Combine [-2.0..0] from hist_pts and [0..5.0] from fut_xyz
  const pts = [];
  for (const h of s.hist_pts) {
    if (h[0] >= -2.1) pts.push([h[0], h[1], h[2], h[3]]);
  }
  const lastH = pts[pts.length - 1];
  if (!lastH || Math.abs(lastH[0]) > 1e-4) pts.push([0.0, 0.0, 0.0, 0.0]);
  for (let i = 0; i < DATA.future_dt.length; i++) {
    const f = s.fut_xyz[i];
    pts.push([DATA.future_dt[i], f[0], f[1], f[2]]);
  }
  if (tSec <= pts[0][0]) return [pts[0][1], pts[0][2], pts[0][3]];
  if (tSec >= pts[pts.length - 1][0]) {
    const p = pts[pts.length - 1];
    return [p[1], p[2], p[3]];
  }
  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i], b = pts[i + 1];
    if (tSec >= a[0] && tSec <= b[0]) {
      const u = (b[0] - a[0]) > 1e-6 ? (tSec - a[0]) / (b[0] - a[0]) : 0;
      return [
        a[1] + (b[1] - a[1]) * u,
        a[2] + (b[2] - a[2]) * u,
        a[3] + (b[3] - a[3]) * u,
      ];
    }
  }
  return [0, 0, 0];
}

function buildGhostAtTime(tSec) {
  if (!gl) return;
  const s = DATA.samples[filteredIndices[currentFilteredPos]];
  const [gx, gy, gz] = interpolatePlayerAtTime(s, tSec);
  const trn = [];
  const lns = [];
  if (Math.abs(tSec) > 0.01) {
    const h = s.t0.sneaking ? 1.5 : 1.8;
    const isFut = tSec > 0;
    const col = isFut ? [0.29, 0.92, 0.55] : [0.98, 0.72, 0.22];
    pushBox(trn, gx - 0.3, gy, gz - 0.3, gx + 0.3, gy + h, gz + 0.3, col[0], col[1], col[2], 0.40);
    pushWireBox(lns, gx - 0.3, gy, gz - 0.3, gx + 0.3, gy + h, gz + 0.3, col[0], col[1], col[2], 1.0);
  }
  ghostCount = uploadArray(ghostBuf, trn);
  ghostLineCount = uploadArray(ghostLineBuf, lns);
}

function drawBuffer(buf, count, mode) {
  if (count <= 0) return;
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  const stride = 8 * 4;
  gl.vertexAttribPointer(locPos, 3, gl.FLOAT, false, stride, 0);
  gl.vertexAttribPointer(locCol, 4, gl.FLOAT, false, stride, 3 * 4);
  gl.vertexAttribPointer(locShade, 1, gl.FLOAT, false, stride, 7 * 4);
  gl.drawArrays(mode, 0, count);
}

function renderGL() {
  if (!gl) return;
  const cv = document.getElementById("glCanvas");
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.floor(cv.clientWidth * dpr));
  const h = Math.max(1, Math.floor(cv.clientHeight * dpr));
  if (cv.width !== w || cv.height !== h) {
    cv.width = w;
    cv.height = h;
  }
  gl.viewport(0, 0, w, h);
  gl.clearColor(0.028, 0.043, 0.080, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST);
  gl.depthFunc(gl.LEQUAL);

  const { eye } = getCameraVectors();
  const proj = mat4Perspective((48 * Math.PI) / 180, w / h, 0.15, 220.0);
  const view = mat4LookAt(eye, camTarget, [0, 1, 0]);
  const mvp = mat4Mul(proj, view);
  gl.uniformMatrix4fv(locMVP, false, mvp);

  // 1. Opaque geometry
  gl.disable(gl.BLEND);
  gl.depthMask(true);
  drawBuffer(opaqueBuf, opaqueCount, gl.TRIANGLES);

  // 2. Wireframe & trajectories
  drawBuffer(lineBuf, lineCount, gl.LINES);
  drawBuffer(ghostLineBuf, ghostLineCount, gl.LINES);

  // 3. Translucent pass (water, lava, ice, hitboxes, ghost hitbox)
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  gl.depthMask(false);
  drawBuffer(transBuf, transCount, gl.TRIANGLES);
  drawBuffer(ghostBuf, ghostCount, gl.TRIANGLES);
  gl.depthMask(true);
  gl.disable(gl.BLEND);
}

// =========================================================================
// 2D BEV Inspector & Sidebar UI
// =========================================================================
function draw2DBEV(s) {
  const cv = document.getElementById("bev2dCanvas");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const scale = W / 43.0;
  const cx = W / 2, cy = H / 2;
  // Screen-left = +X, screen-right = -X (matches 3rd-person MC view along +Z up)
  const toX = x => cx - x * scale;
  const toY = z => cy - z * scale;
  const [sx, , sz] = s.sub;

  for (let rz = 0; rz < 41; rz++) {
    const lz = rz - 20;
    for (let rx = 0; rx < 41; rx++) {
      const lx = rx - 20;
      const idx = rz * 41 + rx;
      let fill = "#0f172a";
      if (activeBevTab === "poi") {
        const p = s.poi[idx];
        fill = p > 0 ? DATA.poi_colors[p] : (s.floor[idx] <= -9.95 ? "#04070f" : "#162238");
      } else if (activeBevTab === "floor") {
        const fy = s.floor[idx];
        if (fy <= -9.95) fill = "#04070f";
        else if (fy >= 13.95) fill = "#3b2f4a";
        else if (fy > 1.0) {
          const et = Math.max(0, Math.min(1, (fy - 1.0) / 12.0));
          const r = Math.round(115 + 125 * et), g = Math.round(165 + 35 * et), b = Math.round(190 - 110 * et);
          fill = `rgb(${r},${g},${b})`;
        } else {
          const t = Math.max(0, Math.min(1, (fy + 9.5) / 10.5));
          const r = Math.round(20 + 70 * t), g = Math.round(35 + 140 * t), b = Math.round(70 + 155 * t);
          fill = `rgb(${r},${g},${b})`;
        }
      } else if (activeBevTab === "ceil") {
        const ch = s.ceil[idx];
        const t = Math.max(0, Math.min(1, ch / 4.0));
        fill = t > 0.98 ? "#0f172a" : `rgba(249, 115, 22, ${(1.0 - t) * 0.85 + 0.15})`;
      } else {
        const flg = s.flags[idx];
        if (flg & 2) fill = "#ea580c";
        else if (flg & 1) fill = "#2563eb";
        else if (flg & 4) fill = "#facc15";
        else fill = "#131e33";
      }
      ctx.fillStyle = fill;
      // Since +X goes left, x0 = lx - sx, x1 = x0 + 1 sits between toX(x1) .. toX(x0)
      const px = toX(lx - sx + 1.0);
      const py = toY(lz - sz + 1.0);
      ctx.fillRect(px, py, scale + 0.35, scale + 0.35);
    }
  }

  // Voxel 13x13 footprint dashed box
  ctx.save();
  ctx.strokeStyle = "rgba(56, 189, 248, 0.85)";
  ctx.setLineDash([4, 3]);
  ctx.lineWidth = 1.4;
  ctx.strokeRect(toX(7 - sx), toY(7 - sz), 13 * scale, 13 * scale);
  ctx.restore();

  // History
  if (s.hist_pts.length >= 2) {
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    s.hist_pts.forEach((p, i) => {
      if (i === 0) ctx.moveTo(toX(p[1]), toY(p[3]));
      else ctx.lineTo(toX(p[1]), toY(p[3]));
    });
    ctx.stroke();
  }

  // Future GT
  ctx.strokeStyle = "#22c55e";
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  ctx.moveTo(toX(0), toY(0));
  s.fut_xyz.forEach(p => ctx.lineTo(toX(p[0]), toY(p[2])));
  ctx.stroke();

  // Entities
  for (const e of s.entities) {
    ctx.fillStyle = e.type === 1 ? "#ef4444" : (e.type >= 6 ? "#facc15" : "#fb923c");
    ctx.beginPath();
    ctx.arc(toX(e.pos[0]), toY(e.pos[2]), e.type === 1 ? 4.0 : 3.0, 0, Math.PI * 2);
    ctx.fill();
  }

  // Target center + look direction
  ctx.strokeStyle = "#22d3ee";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(toX(0), toY(0));
  ctx.lineTo(toX(s.t0.look_dir[0] * 2.5), toY(s.t0.look_dir[2] * 2.5));
  ctx.stroke();
  ctx.fillStyle = "#38bdf8";
  ctx.beginPath();
  ctx.arc(toX(0), toY(0), 4, 0, Math.PI * 2);
  ctx.fill();

  // Direction labels
  ctx.fillStyle = "rgba(226,232,240,0.85)";
  ctx.font = "10px sans-serif";
  ctx.fillText("+Z Vorne", cx - 21, 12);
  ctx.fillText("+X Links", 6, cy - 4);
  ctx.fillText("-X Rechts", W - 54, cy - 4);
}

function renderSidebar(s) {
  document.getElementById("sampleOriginTag").textContent =
    `${s.gamemode_name} · ${s.split}/${s.shard}#${s.shard_idx} (${s.tag})`;
  document.getElementById("hudTopRight").textContent =
    `${s.gamemode_name} · ${s.voxels.length} Voxel · ${s.entities.length} Entities · 5s-Dist=${Math.hypot(...s.fut_xyz[21]).toFixed(1)}m`;

  const t0 = s.t0;
  const kvRows = [
    ["Speed XZ", `${t0.speed.toFixed(2)} b/s`],
    ["Vel (X,Y,Z)", `${t0.vel[0]}, ${t0.vel[1]}, ${t0.vel[2]}`],
    ["Rel-Yaw / Pitch", `${t0.rel_yaw_deg}° / ${t0.pitch_deg}°`],
    ["Sub-Block", `${s.sub[0]}, ${s.sub[1]}, ${s.sub[2]}`],
    ["Main-Hand", DATA.item_names[t0.main_hand] || t0.main_hand],
    ["Off-Hand", DATA.item_names[t0.off_hand] || t0.off_hand],
  ];
  document.getElementById("targetKv").innerHTML = kvRows
    .map(([k, v]) => `<div class="kv-row"><span>${k}</span><span>${v}</span></div>`)
    .join("");

  const armor20 = Math.round(t0.armor_norm * 20);
  document.getElementById("armorTxt").textContent = `${armor20} / 20`;
  document.getElementById("armorFill").style.width = `${Math.round(t0.armor_norm * 100)}%`;

  const statusItems = [
    ["OnGround", t0.on_ground, false],
    ["Sprint", t0.sprinting, false],
    ["Sneak", t0.sneaking, false],
    ["UsingItem", t0.using_item, false],
    [`Swing (${t0.swing_progress})`, t0.swing_progress > 0.05, false],
    [`Hurt (${t0.hurt_time})`, t0.hurt_time > 0.05, true],
    ["Speed Eff", t0.effects[0] > 0, false],
    ["Slow Eff", t0.effects[1] > 0, true],
    ["Jump Eff", t0.effects[2] > 0, false],
  ];
  document.getElementById("statusPills").innerHTML = statusItems
    .map(([lbl, on, warn]) => `<span class="pill ${on ? (warn ? "warn" : "on") : ""}">${lbl}</span>`)
    .join("");

  document.getElementById("behPills").innerHTML = DATA.behavior_names
    .map((name, i) => `<span class="pill ${s.beh[i] ? "on" : ""}">${name}: ${s.beh[i] ? "JA" : "nein"}</span>`)
    .join("");

  const causalEl = document.getElementById("causalNote");
  const maxFl = Math.max(...s.floor);
  if (s.beh[2]) {
    causalEl.style.display = "block";
    causalEl.textContent = "Bridging / BlockPlace nach t0: Welt zeigt den kausalen t0-Snapshot — neue Brückenblöcke werden erst während +0.1s..+5.0s gesetzt.";
  } else if (maxFl > 1.55) {
    causalEl.style.display = "block";
    causalEl.textContent = `Erhöhte Plattformen im BEV erkannt (Floor bis +${maxFl.toFixed(1)} bl über t0).`;
  } else {
    causalEl.style.display = "none";
  }

  document.getElementById("entCountTxt").textContent = `${s.entities.length} aktiv`;
  if (s.entities.length === 0) {
    document.getElementById("entList").innerHTML = `<div style="font-size:11px;color:var(--muted);">Keine Entities im Umkreis.</div>`;
  } else {
    document.getElementById("entList").innerHTML = s.entities
      .map(e => {
        const name = DATA.entity_names[e.type] || `Typ ${e.type}`;
        const d = Math.hypot(e.pos[0], e.pos[1], e.pos[2]).toFixed(1);
        const egoTag = e.is_ego ? " [REC]" : "";
        return `<div class="ent-item"><span>${name}${egoTag}</span><span>d=${d}m (${e.pos[0]}, ${e.pos[1]}, ${e.pos[2]})</span></div>`;
      })
      .join("");
  }

  // Count present classes in Voxel + BEV POI
  const counts = {};
  for (const v of s.voxels) counts[v[3]] = (counts[v[3]] || 0) + 1;
  for (const p of s.poi) if (p > 0) counts["bev_" + p] = (counts["bev_" + p] || 0) + 1;
  const rows = [];
  for (let cid = 1; cid < DATA.poi_names.length; cid++) {
    const vc = counts[cid] || 0;
    const bc = counts["bev_" + cid] || 0;
    if (!showAllLegend && vc === 0 && bc === 0) continue;
    const tag = vc > 0 ? `${vc}v` : (bc > 0 ? `${bc}b` : "0");
    rows.push(
      `<div class="leg-item"><span class="swatch" style="background:${DATA.poi_colors[cid]}"></span>` +
      `<span style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${cid}: ${DATA.poi_names[cid]}</span>` +
      `<span style="color:var(--muted);font-variant-numeric:tabular-nums;">${tag}</span></div>`
    );
  }
  document.getElementById("poiLegend").innerHTML = rows.join("");
}

function populateSampleDropdown() {
  const sel = document.getElementById("sampleSelect");
  sel.innerHTML = "";
  filteredIndices.forEach((origIdx, pos) => {
    const s = DATA.samples[origIdx];
    const opt = document.createElement("option");
    opt.value = pos;
    opt.textContent = `#${origIdx + 1} [${s.gamemode_name}] ${s.tag} (v=${s.voxels.length}, e=${s.entities.length})`;
    sel.appendChild(opt);
  });
  sel.value = String(currentFilteredPos);
}

function loadCurrentSample() {
  const s = DATA.samples[filteredIndices[currentFilteredPos]];
  document.getElementById("sampleSelect").value = String(currentFilteredPos);
  buildSceneGeometry();
  renderGL();
  draw2DBEV(s);
  renderSidebar(s);
}

// =========================================================================
// Event Wiring
// =========================================================================
function applyFilter(gmStr) {
  filteredIndices = [];
  DATA.samples.forEach((s, i) => {
    if (gmStr === "all" || String(s.gamemode) === gmStr) filteredIndices.push(i);
  });
  currentFilteredPos = 0;
  populateSampleDropdown();
  loadCurrentSample();
}

document.getElementById("gmFilter").addEventListener("change", e => applyFilter(e.target.value));
document.getElementById("sampleSelect").addEventListener("change", e => {
  currentFilteredPos = parseInt(e.target.value, 10) || 0;
  loadCurrentSample();
});
document.getElementById("prevBtn").addEventListener("click", () => {
  currentFilteredPos = (currentFilteredPos - 1 + filteredIndices.length) % filteredIndices.length;
  loadCurrentSample();
});
document.getElementById("nextBtn").addEventListener("click", () => {
  currentFilteredPos = (currentFilteredPos + 1) % filteredIndices.length;
  loadCurrentSample();
});
window.addEventListener("keydown", e => {
  if (e.key === "ArrowLeft") document.getElementById("prevBtn").click();
  if (e.key === "ArrowRight") document.getElementById("nextBtn").click();
});

for (const id of ["chkVoxel", "chkBev3d", "chkHist", "chkFut", "chkAnchors", "chkEnt", "chkBox"]) {
  document.getElementById(id).addEventListener("change", () => {
    buildSceneGeometry();
    renderGL();
  });
}

document.getElementById("ySlice").addEventListener("input", e => {
  const v = parseInt(e.target.value, 10);
  document.getElementById("ySliceVal").textContent = v >= 0 ? `<= +${v}` : `<= ${v}`;
  buildSceneGeometry();
  renderGL();
});

document.getElementById("timeSlider").addEventListener("input", e => {
  const t = parseFloat(e.target.value);
  document.getElementById("timeVal").textContent = `${t.toFixed(2)} s`;
  buildGhostAtTime(t);
  renderGL();
});

document.getElementById("playBtn").addEventListener("click", () => {
  const btn = document.getElementById("playBtn");
  const slider = document.getElementById("timeSlider");
  if (animTimer !== null) {
    clearInterval(animTimer);
    animTimer = null;
    btn.textContent = "Play";
    btn.classList.remove("active");
    return;
  }
  btn.textContent = "Pause";
  btn.classList.add("active");
  animTimer = setInterval(() => {
    let t = parseFloat(slider.value) + 0.05;
    if (t > 5.0) t = -2.0;
    slider.value = t.toFixed(2);
    document.getElementById("timeVal").textContent = `${t.toFixed(2)} s`;
    buildGhostAtTime(t);
    renderGL();
  }, 50);
});

document.querySelectorAll(".cam-preset").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".cam-preset").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    const mode = btn.dataset.cam;
    if (mode === "iso") {
      camYaw = Math.PI - 0.55; camPitch = 0.52; camDist = 17.5; camTarget = [0, 0.8, 2.2];
    } else if (mode === "behind") {
      camYaw = Math.PI; camPitch = 0.28; camDist = 9.5; camTarget = [0, 1.0, 2.5];
    } else if (mode === "top") {
      camYaw = Math.PI; camPitch = 1.48; camDist = 28.0; camTarget = [0, 0, 2.0];
    } else if (mode === "side") {
      camYaw = Math.PI * 0.5; camPitch = 0.14; camDist = 18.0; camTarget = [0, 1.0, 2.5];
    }
    renderGL();
  });
});

document.querySelectorAll(".bev-tab").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".bev-tab").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    activeBevTab = btn.dataset.tab;
    draw2DBEV(DATA.samples[filteredIndices[currentFilteredPos]]);
  });
});

document.getElementById("toggleAllLegendBtn").addEventListener("click", () => {
  showAllLegend = !showAllLegend;
  document.getElementById("toggleAllLegendBtn").textContent = showAllLegend ? "Nur aktive" : "Alle 25 zeigen";
  renderSidebar(DATA.samples[filteredIndices[currentFilteredPos]]);
});

// Mouse Orbit / Pan / Zoom
(function wireMouse() {
  const cv = document.getElementById("glCanvas");
  let dragMode = null; // "orbit" | "pan"
  let lastX = 0, lastY = 0;

  cv.addEventListener("contextmenu", e => e.preventDefault());
  cv.addEventListener("mousedown", e => {
    lastX = e.clientX;
    lastY = e.clientY;
    dragMode = (e.button === 2 || e.shiftKey || e.button === 1) ? "pan" : "orbit";
  });
  window.addEventListener("mouseup", () => { dragMode = null; });
  window.addEventListener("mousemove", e => {
    if (!dragMode) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    if (dragMode === "orbit") {
      camYaw -= dx * 0.008;
      camPitch = Math.max(-1.48, Math.min(1.48, camPitch + dy * 0.008));
    } else {
      const { right, up } = getCameraVectors();
      const ps = camDist * 0.0018;
      camTarget[0] += (-right[0] * dx + up[0] * dy) * ps;
      camTarget[1] += (-right[1] * dx + up[1] * dy) * ps;
      camTarget[2] += (-right[2] * dx + up[2] * dy) * ps;
    }
    renderGL();
  });
  cv.addEventListener("wheel", e => {
    e.preventDefault();
    camDist = Math.max(3.5, Math.min(85.0, camDist * (e.deltaY > 0 ? 1.1 : 0.91)));
    renderGL();
  }, { passive: false });
  window.addEventListener("resize", renderGL);
})();

// =========================================================================
// Boot
// =========================================================================
document.getElementById("datasetMeta").textContent =
  `${DATA.samples.length} kuratierte Samples · 4 Spielmodi · Voxel 13×9×13 + BEV 41×41`;
initWebGL();
populateSampleDropdown();
loadCurrentSample();
</script>
</body>
</html>
"""


def build_dataset_viewer_html(
    dataset_dir: Path,
    output_path: Path,
    per_gamemode: int = 10,
    seed: int = 42,
) -> Dict[str, object]:
    """Curate representative v2 samples and write the standalone 3D HTML viewer."""
    shard_pool = _gather_candidate_shards(dataset_dir)
    anchors_path = dataset_dir / "anchors.npy"
    anchors_list: Optional[List[List[List[float]]]] = None
    if anchors_path.exists():
        anchors = np.load(anchors_path).astype(np.float32)
        anchors_list = np.round(anchors, 3).tolist()

    selected_entries: List[Tuple[str, Path, int, str]] = []
    gm_counts: Dict[str, int] = {}
    for gm in sorted(GAMEMODE_NAMES):
        picks = _score_and_select_for_gamemode(shard_pool, gm, per_gamemode, seed)
        selected_entries.extend(picks)
        gm_counts[GAMEMODE_NAMES[gm]] = len(picks)

    samples_json = [
        _serialize_sample(i, split, spath, idx, tag)
        for i, (split, spath, idx, tag) in enumerate(selected_entries)
    ]

    payload = {
        "schema_version": 2,
        "bev_size": BEV_SIZE_V2,
        "voxel_shape_zyx": list(VOXEL_SHAPE_ZYX_V2),
        "future_dt": [round(float(x), 2) for x in FUTURE_DT_SEC.tolist()],
        "behavior_names": list(BEHAVIOR_NAMES_V2),
        "poi_names": POI_CLASS_NAMES,
        "poi_colors": POI_CLASS_COLORS,
        "item_names": ITEM_CLASS_NAMES,
        "entity_names": ENTITY_TYPE_NAMES,
        "anchors": anchors_list,
        "samples": samples_json,
    }

    data_json = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    html = HTML_TEMPLATE.replace("__DATA_JSON__", data_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")

    return {
        "output_path": str(output_path),
        "size_mb": output_path.stat().st_size / (1024 * 1024),
        "total_samples": len(samples_json),
        "by_gamemode": gm_counts,
    }


def main():
    parser = argparse.ArgumentParser(description="Generate interactive 3D WebGL viewer for v2 MTR dataset")
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default="/home/yaraksan/Documents/projects/enshuu-neo/processed_mtr_v2",
        help="Processed v2 dataset root (contains train/, test/, anchors.npy)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="/home/yaraksan/Documents/projects/enshuu-neo/dataset_viewer_3d.html",
        help="Output self-contained HTML file",
    )
    parser.add_argument("--per-gamemode", type=int, default=10, help="Samples per gamemode (default: 10 -> 40 total)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = build_dataset_viewer_html(
        dataset_dir=Path(args.dataset_dir),
        output_path=Path(args.output),
        per_gamemode=args.per_gamemode,
        seed=args.seed,
    )
    print(
        f"Saved 3D dataset viewer -> {stats['output_path']} "
        f"({stats['size_mb']:.2f} MB, {stats['total_samples']} samples: {stats['by_gamemode']})"
    )


if __name__ == "__main__":
    main()
