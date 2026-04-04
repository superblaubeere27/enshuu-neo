"""
Train Data Generation Pipeline — Enshuu-Neo

Stages (from trans-data-spec.md):
  1. Downsampling (20Hz -> 5Hz)
  2. Train/test split (large random chunks)
  3. Sequence extraction (per-player contiguous runs, broken on teleports)
  4. Data preprocessing (compute model features)
  5. Data filtering (stationary players, small-area movement)
  6. Train sample generation (2-10s windows with 4 future labels)

Output format: NPZ (one .npz file per sample, stored in numbered directories)
  Optional --compress flag enables np.savez_compressed for smaller files.

Usage:
  python data_pipeline.py --data-dir ./train-data --gamemode 0 --output ./processed
  python data_pipeline.py --data-dir ./train-data --gamemode 0 --output ./processed --compress
"""

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tqdm import tqdm


# ============================================================================
# Constants
# ============================================================================

TICK_RATE = 20  # raw data is 20 Hz
DOWNSAMPLE_FACTOR = 4  # 20Hz -> 5Hz
TARGET_RATE = TICK_RATE // DOWNSAMPLE_FACTOR  # 5 Hz
MAX_DELTA_PER_STEP = 7.0  # blocks per 5Hz timestep; break sequence if exceeded
STANDSTILL_THRESHOLD = 0.15  # blocks; below this = standing still
MAX_STANDSTILL_SECONDS = 20
MAX_STANDSTILL_FRAMES = MAX_STANDSTILL_SECONDS * TARGET_RATE  # 100 frames at 5Hz

# Sample generation
MIN_CONTEXT_SECONDS = 2
MAX_CONTEXT_SECONDS = 10
MIN_CONTEXT_FRAMES = MIN_CONTEXT_SECONDS * TARGET_RATE  # 10
MAX_CONTEXT_FRAMES = MAX_CONTEXT_SECONDS * TARGET_RATE  # 50
MAX_HORIZON = 15  # prediction horizon in frames (at 5Hz = 3 seconds)
NUM_LABELS_PER_SAMPLE = 4

# Map constants
MAP_SIZE = 15
MAP_CELLS = MAP_SIZE * MAP_SIZE  # 255
FIXED_POINT_SCALE = 256.0


# ============================================================================
# Stage 1: Load and Downsample
# ============================================================================

def load_parquets(data_dir: str) -> pd.DataFrame:
    """Recursively load all .parquet files from data_dir."""
    paths = sorted(Path(data_dir).rglob("*.parquet"))
    if not paths:
        print(f"ERROR: No parquet files found in {data_dir}", file=sys.stderr)
        sys.exit(1)
    print(f"Found {len(paths)} parquet file(s)")
    dfs = []
    for p in tqdm(paths, desc="Loading parquets"):
        df = pd.read_parquet(p)
        dfs.append(df)
    df = pd.concat(dfs, ignore_index=True)
    print(f"Total rows: {len(df):,}")
    return df


def downsample(df: pd.DataFrame) -> pd.DataFrame:
    """
    Downsample from 20Hz to 5Hz by taking every 4th tick.
    For boolean event flags (isSwinging, wasHit), OR over the 4 tick window.
    """
    # Sort by player and timestamp
    dups = df.duplicated(subset=["playerId", "timestamp"])
    if dups.any():
        print(f"WARNING: Found {dups.sum()} duplicate (playerId, timestamp) rows. These should be globally unique. Dropping duplicates.")
        df = df.drop_duplicates(subset=["playerId", "timestamp"], keep="last")
    df = df.sort_values(["playerId", "timestamp"]).reset_index(drop=True)

    # Assign a per-player tick index
    df["tick_idx"] = df.groupby("playerId").cumcount()

    # Boolean flags that should be OR-aggregated over windows
    event_flags = ["isSwinging", "wasHit"]

    # For event flags, compute rolling OR over windows of 4
    # We mark the flag True if any of the 4 ticks in the window had it True
    for flag in event_flags:
        if flag in df.columns:
            df[f"{flag}_window"] = (
                df.groupby("playerId")[flag]
                .transform(lambda s: s.rolling(DOWNSAMPLE_FACTOR, min_periods=1).max())
            )

    # Take every 4th sample (starting from index 3 so we have a full window behind)
    mask = df["tick_idx"] % DOWNSAMPLE_FACTOR == (DOWNSAMPLE_FACTOR - 1)
    ds = df[mask].copy()

    # Replace event flags with their windowed versions
    for flag in event_flags:
        if f"{flag}_window" in ds.columns:
            ds[flag] = ds[f"{flag}_window"].astype(bool)
            ds.drop(columns=[f"{flag}_window"], inplace=True)

    ds.drop(columns=["tick_idx"], inplace=True)

    # Clean up original event flag window columns in case
    for flag in event_flags:
        if f"{flag}_window" in df.columns:
            df.drop(columns=[f"{flag}_window"], inplace=True)

    ds = ds.reset_index(drop=True)
    print(f"After downsampling: {len(ds):,} rows ({len(ds) / max(len(df), 1) * 100:.1f}%)")
    return ds


# ============================================================================
# Stage 2: Train/Test Split (large random chunks)
# ============================================================================

def train_test_split_chunks(df: pd.DataFrame, test_ratio: float = 0.15,
                            chunk_seconds: int = 60) -> tuple:
    """
    Split into train/test by selecting large contiguous time chunks as test data.
    This ensures the model hasn't seen neighboring frames of test data.
    """
    chunk_frames = chunk_seconds * TARGET_RATE
    timestamps = df["timestamp"].unique()
    timestamps.sort()

    if len(timestamps) == 0:
        return df, pd.DataFrame()

    # Divide the timeline into chunks based on actual data
    # Instead of creating an array for every possible chunk between min and max timestamp,
    # we just compute the chunk index for every row directly.
    min_ts = timestamps.min()
    
    # A chunk index is just (timestamp - min_ts) // chunk_frames
    chunk_indices = ((df["timestamp"] - min_ts) // chunk_frames).astype(int)
    unique_chunks = chunk_indices.unique()
    
    n_chunks = len(unique_chunks)
    n_test = max(1, int(n_chunks * test_ratio))
    
    rng = np.random.default_rng(42)
    test_chunk_indices = set(rng.choice(unique_chunks, size=n_test, replace=False))
    
    test_mask = chunk_indices.isin(test_chunk_indices).values

    train_df = df[~test_mask].reset_index(drop=True)
    test_df = df[test_mask].reset_index(drop=True)

    print(f"Train/test split: {len(train_df):,} train, {len(test_df):,} test "
          f"({len(test_df) / max(len(df), 1) * 100:.1f}% test)")
    return train_df, test_df


# ============================================================================
# Stage 3: Sequence Extraction
# ============================================================================

def extract_sequences(df: pd.DataFrame) -> list:
    """
    Extract contiguous sequences per player.
    A sequence breaks when:
      - timestamp gap > 1 frame (non-contiguous)
      - player moves > MAX_DELTA_PER_STEP blocks in one step (teleport)
    Returns list of DataFrames, each a contiguous sequence.
    """
    sequences = []
    expected_dt = DOWNSAMPLE_FACTOR  # at 5Hz, timestamps increment by 4 ticks

    # Diagnostic counters
    break_dt_count = 0
    break_dist_count = 0
    too_short_count = 0
    total_segments = 0

    for pid, group in tqdm(df.groupby("playerId"), desc="Extracting sequences"):
        group = group.sort_values("timestamp").reset_index(drop=True)

        # Compute deltas
        ts = group["timestamp"].values
        px = group["posX"].values
        py = group["posY"].values
        pz = group["posZ"].values

        dt = np.diff(ts)
        dx = np.diff(px.astype(float))
        dy = np.diff(py.astype(float))
        dz = np.diff(pz.astype(float))
        dist = np.sqrt(dx**2 + dy**2 + dz**2)

        # Find break points
        dt_breaks = dt != expected_dt
        dist_breaks = dist > MAX_DELTA_PER_STEP

        break_dt_count += int(np.sum(dt_breaks))
        break_dist_count += int(np.sum(dist_breaks))

        breaks = np.where(dt_breaks | dist_breaks)[0] + 1  # +1 because diff is shifted

        # Split into segments
        split_indices = [0] + breaks.tolist() + [len(group)]
        for i in range(len(split_indices) - 1):
            start, end = split_indices[i], split_indices[i + 1]
            total_segments += 1
            if end - start >= MIN_CONTEXT_FRAMES:  # need at least minimum context
                sequences.append(group.iloc[start:end].reset_index(drop=True))
            else:
                too_short_count += 1

    print(f"Sequence Extraction Diagnostics:")
    print(f"  - Breaks due to timestamp gaps: {break_dt_count}")
    print(f"  - Breaks due to teleportation/movement (> {MAX_DELTA_PER_STEP} blocks): {break_dist_count}")
    print(f"  - Segments discarded (too short, < {MIN_CONTEXT_FRAMES} frames): {too_short_count} / {total_segments}")

    print(f"Extracted {len(sequences)} sequences "
          f"(min len: {min(len(s) for s in sequences) if sequences else 0}, "
          f"max len: {max(len(s) for s in sequences) if sequences else 0})")
    return sequences



# ============================================================================
# Stage 4: Data Preprocessing — compute model input features
# ============================================================================

def rotate_to_view(dx, dz, yaw):
    """Rotate world-frame XZ delta to player-view frame using yaw."""
    cos_y = np.cos(-yaw)
    sin_y = np.sin(-yaw)
    rx = dx * cos_y - dz * sin_y
    rz = dx * sin_y + dz * cos_y
    return rx, rz


def preprocess_sequence(seq: pd.DataFrame) -> dict:
    """
    Compute all model features for a sequence.
    Returns dict with numpy arrays.
    """
    n = len(seq)

    # Positions
    px = seq["posX"].values
    py = seq["posY"].values
    pz = seq["posZ"].values
    yaw = seq["yaw"].values
    pitch = seq["pitch"].values

    # --- Delta pos (view-relative) ---
    # delta from previous frame
    raw_dx = np.zeros(n)
    raw_dy = np.zeros(n)
    raw_dz = np.zeros(n)
    raw_dx[1:] = np.diff(px)
    raw_dy[1:] = np.diff(py)
    raw_dz[1:] = np.diff(pz)

    # Rotate to current frame's view
    view_dx = np.zeros(n)
    view_dy = raw_dy.copy()  # Y doesn't rotate
    view_dz = np.zeros(n)
    view_dx, view_dz = rotate_to_view(raw_dx, raw_dz, yaw)
    
    # --- Acceleration (diff of velocity) ---
    acc_x = np.zeros(n)
    acc_y = np.zeros(n)
    acc_z = np.zeros(n)
    acc_x[1:] = np.diff(view_dx)
    acc_y[1:] = np.diff(view_dy)
    acc_z[1:] = np.diff(view_dz)

    # --- Delta pos from last frame in context ---
    # Displacement from the last frame (frame n-1) to current frame i
    # This is: pos[i] - pos[-1], rotated into frame i's view
    last_dx = px - px[-1]
    last_dy = py - py[-1]
    last_dz = pz - pz[-1]
    last_view_dx, last_view_dz = rotate_to_view(last_dx, last_dz, yaw)

    # --- Velocity (scalar) ---
    velocity = np.sqrt(raw_dx**2 + raw_dy**2 + raw_dz**2)

    # --- Delta rotation ---
    d_yaw = np.zeros(n)
    d_pitch = np.zeros(n)
    d_yaw[1:] = np.diff(yaw)
    d_pitch[1:] = np.diff(pitch)
    # Wrap yaw delta to [-pi, pi]
    d_yaw = (d_yaw + np.pi) % (2 * np.pi) - np.pi

    # --- Absolute rotation (sin/cos encoding) ---
    sin_yaw = np.sin(yaw)
    cos_yaw = np.cos(yaw)
    sin_pitch = np.sin(pitch)
    cos_pitch = np.cos(pitch)

    # --- Boolean flags ---
    is_sneaking = seq["isSneaking"].values.astype(np.float32)
    is_using_item = seq["isUsingItem"].values.astype(np.float32)
    is_on_ground = seq["isOnGround"].values.astype(np.float32)
    was_hit = seq["wasHit"].values.astype(np.float32)
    is_swinging = seq["isSwinging"].values.astype(np.float32)

    # --- Closest arrow (view-relative) ---
    arrow_x = seq["closestArrowX"].values
    arrow_y = seq["closestArrowY"].values
    arrow_z = seq["closestArrowZ"].values

    # Arrow is already relative to player pos, but in world frame.
    # Rotate XZ to player view, compute distance and normalize direction.
    arr_view_x, arr_view_z = rotate_to_view(arrow_x, arrow_z, yaw)
    arrow_dist = np.sqrt(arrow_x**2 + arrow_y**2 + arrow_z**2)
    # Normalized direction (handle zero distance)
    safe_dist = np.maximum(arrow_dist, 1e-6)
    arr_dir_x = arr_view_x / safe_dist
    arr_dir_y = arrow_y / safe_dist
    arr_dir_z = arr_view_z / safe_dist
    # If no arrow (dist ~0), direction should be 0
    no_arrow = arrow_dist < 0.01
    arr_dir_x[no_arrow] = 0.0
    arr_dir_y[no_arrow] = 0.0
    arr_dir_z[no_arrow] = 0.0
    arrow_dist[no_arrow] = 0.0

    # --- Scalar features (25 dims, without item embeddings) ---
    # Order: delta_pos(3), delta_from_last(3), velocity(1), delta_rot(2),
    #        abs_rot_sincos(4), booleans(5), arrow(4) = 25
    scalar_features = np.stack([
        view_dx, view_dy, view_dz,
        last_view_dx, last_dy, last_view_dz,
        velocity,
        d_yaw, d_pitch,
        sin_yaw, cos_yaw, sin_pitch, cos_pitch,
        is_sneaking, is_using_item, is_on_ground, was_hit, is_swinging,
        arr_dir_x, arr_dir_y, arr_dir_z, arrow_dist,
        acc_x, acc_y, acc_z,
    ], axis=-1).astype(np.float32)  # [n, 25]

    # --- Maps ---
    floor_maps = np.array(seq["floorMap"].tolist(), dtype=np.float32) / FIXED_POINT_SCALE
    ceil_maps = np.array(seq["ceilMap"].tolist(), dtype=np.float32) / FIXED_POINT_SCALE
    poi_maps = np.array(seq["poiMap"].tolist(), dtype=np.int64)

    # Clamp POI to valid range
    poi_maps = np.clip(poi_maps, 0, 19)

    # Reshape to [n, 15, 15]
    floor_maps = floor_maps.reshape(n, MAP_SIZE, MAP_SIZE)
    ceil_maps = ceil_maps.reshape(n, MAP_SIZE, MAP_SIZE)
    poi_maps = poi_maps.reshape(n, MAP_SIZE, MAP_SIZE)

    # --- Item categories ---
    main_hand = seq["mainHandCategory"].values.astype(np.int64)
    off_hand = seq["offHandCategory"].values.astype(np.int64)
    # Clamp to valid range
    main_hand = np.clip(main_hand, 0, 15)
    off_hand = np.clip(off_hand, 0, 15)

    # --- Positions (absolute, for label computation) ---
    return {
        "scalar_features": scalar_features,  # [n, 25]
        "floor_maps": floor_maps,             # [n, 15, 15]
        "ceil_maps": ceil_maps,               # [n, 15, 15]
        "poi_maps": poi_maps,                 # [n, 15, 15]
        "main_hand": main_hand,               # [n]
        "off_hand": off_hand,                 # [n]
        "posX": px,                           # [n]
        "posY": py,                           # [n]
        "posZ": pz,                           # [n]
        "yaw": yaw,                           # [n]
        "n_frames": n,
    }


# ============================================================================
# Stage 5: Data Filtering
# ============================================================================

def compute_movement_extent(px, py, pz):
    """Compute the bounding box extent (max - min) for X, Y, Z."""
    return (px.max() - px.min(), py.max() - py.min(), pz.max() - pz.min())


def filter_sequences(sequences: list) -> list:
    """
    Filter entire sequences:
      - max 5% may have players in a 1x2x1 (XYZ) area
      - max 10% may have players in a 5x1x5 (XYZ) area
    Also split sequences on long standstill periods (>20s of <0.15 blocks movement).
    """
    # First: split on standstill
    split_sequences = []
    for seq_data in tqdm(sequences, desc="Splitting standstill"):
        split_sequences.extend(split_on_standstill(seq_data))

    # Classify sequences by movement extent
    tiny_area = []    # within 1x2x1
    small_area = []   # within 5x1x5
    normal = []

    for seq_data in split_sequences:
        if seq_data["n_frames"] < MIN_CONTEXT_FRAMES:
            continue  # too short after splitting
        ex, ey, ez = compute_movement_extent(
            seq_data["posX"], seq_data["posY"], seq_data["posZ"]
        )
        if ex <= 1.0 and ey <= 2.0 and ez <= 1.0:
            tiny_area.append(seq_data)
        elif ex <= 5.0 and ey <= 1.0 and ez <= 5.0:
            small_area.append(seq_data)
        else:
            normal.append(seq_data)

    total = len(tiny_area) + len(small_area) + len(normal)
    if total == 0:
        print("WARNING: No sequences survived filtering!")
        return []

    # Cap tiny_area at 5% of total
    max_tiny = max(1, int(total * 0.05))
    if len(tiny_area) > max_tiny:
        rng = np.random.default_rng(42)
        tiny_area = [tiny_area[i] for i in rng.choice(len(tiny_area), max_tiny, replace=False)]

    # Cap small_area at 10% of total
    max_small = max(1, int(total * 0.10))
    if len(small_area) > max_small:
        rng = np.random.default_rng(43)
        small_area = [small_area[i] for i in rng.choice(len(small_area), max_small, replace=False)]

    result = normal + small_area + tiny_area
    print(f"After filtering: {len(result)} sequences "
          f"({len(normal)} normal, {len(small_area)} small-area, {len(tiny_area)} tiny-area)")
    return result


def split_on_standstill(seq_data: dict) -> list:
    """
    If the player stands still (<0.15 blocks) for >20s consecutively,
    cut out the standing period and split the sequence.
    """
    n = seq_data["n_frames"]
    px, py, pz = seq_data["posX"], seq_data["posY"], seq_data["posZ"]

    # Per-frame displacement
    displacements = np.zeros(n)
    if n > 1:
        dx = np.diff(px)
        dy = np.diff(py)
        dz = np.diff(pz)
        displacements[1:] = np.sqrt(dx**2 + dy**2 + dz**2)

    # Find standstill runs
    is_still = displacements < STANDSTILL_THRESHOLD
    still_runs = []
    run_start = None
    for i in range(n):
        if is_still[i]:
            if run_start is None:
                run_start = i
        else:
            if run_start is not None:
                run_len = i - run_start
                if run_len >= MAX_STANDSTILL_FRAMES:
                    still_runs.append((run_start, i))
                run_start = None
    # Handle run at end
    if run_start is not None:
        run_len = n - run_start
        if run_len >= MAX_STANDSTILL_FRAMES:
            still_runs.append((run_start, n))

    if not still_runs:
        return [seq_data]

    # Split: keep segments between standstill runs
    segments = []
    prev_end = 0
    for start, end in still_runs:
        if start - prev_end >= MIN_CONTEXT_FRAMES:
            segments.append(_slice_seq_data(seq_data, prev_end, start))
        prev_end = end
    if n - prev_end >= MIN_CONTEXT_FRAMES:
        segments.append(_slice_seq_data(seq_data, prev_end, n))

    return segments


def _slice_seq_data(seq_data: dict, start: int, end: int) -> dict:
    """Slice all arrays in seq_data from start to end."""
    sliced = {}
    for k, v in seq_data.items():
        if isinstance(v, np.ndarray):
            sliced[k] = v[start:end]
        elif k == "n_frames":
            sliced[k] = end - start
        else:
            sliced[k] = v
    return sliced


# ============================================================================
# Stage 6: Train Sample Generation
# ============================================================================

def generate_samples(sequences: list, rng: np.random.Generator) -> list:
    """
    Generate training samples from filtered sequences.

    Each sample:
      - Context window of L frames (L uniform in [10, 50] at 5Hz = 2s-10s)
      - 4 future labels at different Y horizons (1-15 frames ahead)
      - Labels are relative delta position (view-relative) from the last context frame

    Constraints:
      - Each player frame should be in at most ~2 samples
      - Uniform distribution of context lengths and prediction horizons
      - Max 10% stationary samples (player in 2x2 area)
    """
    samples = []

    # Track per-frame usage count across all sequences (keyed by sequence index)
    # For the "max 2 samples per frame" constraint, we track usage per (seq_idx, frame_idx)
    frame_usage = {}

    # Generate target distributions for context length and horizon
    # We want uniform context lengths in [MIN_CONTEXT_FRAMES, MAX_CONTEXT_FRAMES]
    context_range = MAX_CONTEXT_FRAMES - MIN_CONTEXT_FRAMES + 1
    horizon_range = MAX_HORIZON  # 1-15

    for seq_idx, seq_data in enumerate(tqdm(sequences, desc="Generating samples")):
        n = seq_data["n_frames"]
        if n < MIN_CONTEXT_FRAMES + 1:
            continue

        # Maximum number of non-overlapping samples from this sequence
        # Each frame used in max 2 samples, so roughly: 2 * n / avg_context_len
        avg_context = (MIN_CONTEXT_FRAMES + MAX_CONTEXT_FRAMES) / 2
        max_samples = max(1, int(2.0 * n / avg_context))

        for _ in range(max_samples):
            # Choose context length uniformly
            max_possible_context = min(MAX_CONTEXT_FRAMES, n - MAX_HORIZON)
            if max_possible_context < MIN_CONTEXT_FRAMES:
                max_possible_context = min(MAX_CONTEXT_FRAMES, n - 1)
            if max_possible_context < MIN_CONTEXT_FRAMES:
                break

            ctx_len = rng.integers(MIN_CONTEXT_FRAMES, max_possible_context + 1)

            # Choose start position
            max_start = n - ctx_len - 1  # need at least 1 frame after context for labels
            if max_start < 0:
                continue
            start = rng.integers(0, max_start + 1)

            # Check frame usage
            frames_key = [(seq_idx, start + i) for i in range(ctx_len)]
            usage_ok = all(frame_usage.get(fk, 0) < 2 for fk in frames_key)
            if not usage_ok:
                continue

            # Choose 4 future horizons (distinct, sorted)
            end_of_context = start + ctx_len - 1
            max_future = min(MAX_HORIZON, n - 1 - end_of_context)
            if max_future < 1:
                continue

            if max_future >= NUM_LABELS_PER_SAMPLE:
                horizons = sorted(rng.choice(
                    np.arange(1, max_future + 1),
                    size=NUM_LABELS_PER_SAMPLE,
                    replace=False,
                ))
            else:
                # Not enough distinct horizons, use what we can
                horizons = sorted(rng.choice(
                    np.arange(1, max_future + 1),
                    size=NUM_LABELS_PER_SAMPLE,
                    replace=True,
                ))

            # Compute labels: delta position from last context frame, in view-relative frame
            last_frame_idx = end_of_context
            last_yaw = seq_data["yaw"][last_frame_idx]
            last_px = seq_data["posX"][last_frame_idx]
            last_py = seq_data["posY"][last_frame_idx]
            last_pz = seq_data["posZ"][last_frame_idx]

            labels = []
            for h in horizons:
                target_idx = end_of_context + h
                dx = seq_data["posX"][target_idx] - last_px
                dy = seq_data["posY"][target_idx] - last_py
                dz = seq_data["posZ"][target_idx] - last_pz
                # Rotate to last frame's view
                rx, rz = rotate_to_view(np.array([dx]), np.array([dz]), np.array([last_yaw]))
                labels.append([rx[0], dy, rz[0]])

            labels = np.array(labels, dtype=np.float32)  # [4, 3]
            horizons = np.array(horizons, dtype=np.int64)  # [4]

            # Recompute "delta_from_last_frame" for this specific context window
            # The last frame in context is at end_of_context
            scalar_features = seq_data["scalar_features"][start:start + ctx_len].copy()
            # Overwrite the delta_from_last columns (indices 3, 4, 5)
            for i in range(ctx_len):
                frame_idx = start + i
                dx_last = seq_data["posX"][frame_idx] - last_px
                dy_last = seq_data["posY"][frame_idx] - last_py
                dz_last = seq_data["posZ"][frame_idx] - last_pz
                frame_yaw = seq_data["yaw"][frame_idx]
                rx_l, rz_l = rotate_to_view(
                    np.array([dx_last]), np.array([dz_last]), np.array([frame_yaw])
                )
                scalar_features[i, 3] = rx_l[0]
                scalar_features[i, 4] = dy_last
                scalar_features[i, 5] = rz_l[0]

            sample = {
                "scalar_features": scalar_features,                                # [ctx_len, 25]
                "floor_maps": seq_data["floor_maps"][start:start + ctx_len],       # [ctx_len, 15, 15]
                "ceil_maps": seq_data["ceil_maps"][start:start + ctx_len],         # [ctx_len, 15, 15]
                "poi_maps": seq_data["poi_maps"][start:start + ctx_len],           # [ctx_len, 15, 15]
                "main_hand": seq_data["main_hand"][start:start + ctx_len],         # [ctx_len]
                "off_hand": seq_data["off_hand"][start:start + ctx_len],           # [ctx_len]
                "y_horizons": horizons,                                             # [4]
                "labels": labels,                                                   # [4, 3]
                "ctx_len": ctx_len,
            }
            samples.append(sample)

            # Update frame usage
            for fk in frames_key:
                frame_usage[fk] = frame_usage.get(fk, 0) + 1

    print(f"Generated {len(samples)} raw samples")

    # --- Final filtering: max 10% stationary (within 2x2 area) ---
    stationary = []
    active = []
    for s in samples:
        # Check if player stays within 2x2 XZ area during the context
        sf = s["scalar_features"]
        # Cumulative XZ displacement from first frame
        cum_dx = np.cumsum(sf[:, 0])  # view_dx
        cum_dz = np.cumsum(sf[:, 2])  # view_dz
        extent_x = cum_dx.max() - cum_dx.min()
        extent_z = cum_dz.max() - cum_dz.min()
        if extent_x <= 2.0 and extent_z <= 2.0:
            stationary.append(s)
        else:
            active.append(s)

    max_stationary = max(1, int(len(samples) * 0.10))
    if len(stationary) > max_stationary:
        stationary = [stationary[i] for i in rng.choice(len(stationary), max_stationary, replace=False)]

    samples = active + stationary
    rng.shuffle(samples)

    print(f"After final filtering: {len(samples)} samples "
          f"({len(active)} active, {len(stationary)} stationary)")
    return samples


# ============================================================================
# Output: save to batched NPZ files
# ============================================================================

# Target ~2 GB per shard, but estimate conservatively.
# Max sample (50 frames): ~117 KB unpadded.  Padded to 50 frames always: ~117 KB.
# 2 GB / 117 KB ≈ 17,000 samples per shard.
MAX_SAMPLES_PER_SHARD = 15_000


def save_samples_npz(samples: list, gamemode: int, output_path: str,
                     split_name: str, compress: bool = False):
    """
    Save all samples into one or more large NPZ files (sharded if needed).

    Layout:
      output_path/split_name/shard_0.npz
      output_path/split_name/shard_1.npz  (only if > MAX_SAMPLES_PER_SHARD)
      ...

    Each shard NPZ contains (N = number of samples in shard, T = max context):
      scalar_features  [N, T, 25]  float32     (zero-padded)
      floor_maps       [N, T, 15, 15]  float32  (zero-padded)
      ceil_maps        [N, T, 15, 15]  float32  (zero-padded)
      poi_maps         [N, T, 15, 15]  int16     (zero-padded)
      main_hand        [N, T]  int8              (zero-padded)
      off_hand         [N, T]  int8              (zero-padded)
      y_horizons       [N, 4]  int8
      labels           [N, 4, 3]  float32
      ctx_lens         [N]  int32
      gamemode         scalar int8
    """
    split_dir = os.path.join(output_path, split_name)
    os.makedirs(split_dir, exist_ok=True)

    save_fn = np.savez_compressed if compress else np.savez
    n_samples = len(samples)
    n_shards = max(1, (n_samples + MAX_SAMPLES_PER_SHARD - 1) // MAX_SAMPLES_PER_SHARD)

    total_bytes = 0
    for shard_idx in range(n_shards):
        start = shard_idx * MAX_SAMPLES_PER_SHARD
        end = min(start + MAX_SAMPLES_PER_SHARD, n_samples)
        shard_samples = samples[start:end]
        N = len(shard_samples)

        # Find max context length in this shard for padding
        max_ctx = max(s["ctx_len"] for s in shard_samples)

        # Pre-allocate padded arrays
        scalar_features = np.zeros((N, max_ctx, 25), dtype=np.float32)
        floor_maps = np.zeros((N, max_ctx, MAP_SIZE, MAP_SIZE), dtype=np.float32)
        ceil_maps = np.zeros((N, max_ctx, MAP_SIZE, MAP_SIZE), dtype=np.float32)
        poi_maps = np.zeros((N, max_ctx, MAP_SIZE, MAP_SIZE), dtype=np.int16)
        main_hand = np.zeros((N, max_ctx), dtype=np.int8)
        off_hand = np.zeros((N, max_ctx), dtype=np.int8)
        y_horizons = np.zeros((N, NUM_LABELS_PER_SAMPLE), dtype=np.int8)
        labels = np.zeros((N, NUM_LABELS_PER_SAMPLE, 3), dtype=np.float32)
        ctx_lens = np.zeros(N, dtype=np.int32)

        for i, s in enumerate(tqdm(shard_samples,
                                   desc=f"Packing {split_name} shard {shard_idx}")):
            L = s["ctx_len"]
            ctx_lens[i] = L
            scalar_features[i, :L] = s["scalar_features"]
            floor_maps[i, :L] = s["floor_maps"]
            ceil_maps[i, :L] = s["ceil_maps"]
            poi_maps[i, :L] = s["poi_maps"].astype(np.int16)
            main_hand[i, :L] = s["main_hand"].astype(np.int8)
            off_hand[i, :L] = s["off_hand"].astype(np.int8)
            y_horizons[i] = s["y_horizons"].astype(np.int8)
            labels[i] = s["labels"]

        shard_path = os.path.join(split_dir, f"shard_{shard_idx}.npz")
        save_fn(
            shard_path,
            scalar_features=scalar_features,
            floor_maps=floor_maps,
            ceil_maps=ceil_maps,
            poi_maps=poi_maps,
            main_hand=main_hand,
            off_hand=off_hand,
            y_horizons=y_horizons,
            labels=labels,
            ctx_lens=ctx_lens,
            gamemode=np.array(gamemode, dtype=np.int8),
        )
        shard_bytes = os.path.getsize(shard_path)
        total_bytes += shard_bytes
        print(f"  Shard {shard_idx}: {N} samples, max_ctx={max_ctx}, "
              f"{shard_bytes / 1024 / 1024:.1f} MB")

    print(f"Saved {n_samples} samples in {n_shards} shard(s) to {split_dir}/ "
          f"({total_bytes / 1024 / 1024:.1f} MB total, compress={compress})")


# ============================================================================
# Duration Statistics
# ============================================================================

def compute_duration_stats(
    raw_df: pd.DataFrame,
    downsampled_df: pd.DataFrame,
    sequences_by_split: dict,
    filtered_by_split: dict,
):
    """
    Print raw vs usable data duration.

    raw_df:              full DataFrame before downsampling (20 Hz)
    downsampled_df:      DataFrame after downsampling (5 Hz)
    sequences_by_split:  {"train": [seq_data, ...], "test": [...]}  — after extraction
    filtered_by_split:   {"train": [seq_data, ...], "test": [...]}  — after filtering
    """
    print(f"\n{'='*70}")
    print("  DATA DURATION SUMMARY")
    print(f"{'='*70}")

    # Raw data: count unique (playerId, timestamp) pairs — each is one tick at 20 Hz
    raw_player_ticks = len(raw_df)
    raw_hours = raw_player_ticks / TICK_RATE / 3600
    print(f"\n  Raw data (20 Hz):")
    print(f"    Total player-ticks:       {raw_player_ticks:>12,}")
    print(f"    Total player-hours:       {raw_hours:>12.2f} h")

    # After downsampling
    ds_frames = len(downsampled_df)
    ds_hours = ds_frames / TARGET_RATE / 3600
    print(f"\n  After downsampling (5 Hz):")
    print(f"    Total player-frames:      {ds_frames:>12,}")
    print(f"    Total player-hours:       {ds_hours:>12.2f} h")

    # Per split
    for split_name in ["train", "test"]:
        seqs = sequences_by_split.get(split_name, [])
        filt = filtered_by_split.get(split_name, [])

        seq_frames = sum(s["n_frames"] for s in seqs)
        seq_hours = seq_frames / TARGET_RATE / 3600

        filt_frames = sum(s["n_frames"] for s in filt)
        filt_hours = filt_frames / TARGET_RATE / 3600

        print(f"\n  {split_name.upper()} split:")
        print(f"    After sequence extraction:")
        print(f"      Sequences:              {len(seqs):>12,}")
        print(f"      Frames:                 {seq_frames:>12,}")
        print(f"      Player-hours:           {seq_hours:>12.2f} h")
        print(f"    After filtering:")
        print(f"      Sequences:              {len(filt):>12,}")
        print(f"      Frames:                 {filt_frames:>12,}")
        print(f"      Player-hours:           {filt_hours:>12.2f} h")
        if seq_hours > 0:
            retention = filt_hours / seq_hours * 100
            print(f"      Retention:              {retention:>11.1f}%")

    total_filt_frames = sum(
        sum(s["n_frames"] for s in filtered_by_split.get(sp, []))
        for sp in ["train", "test"]
    )
    total_filt_hours = total_filt_frames / TARGET_RATE / 3600
    if ds_hours > 0:
        overall_retention = total_filt_hours / ds_hours * 100
    else:
        overall_retention = 0.0
    print(f"\n  Overall usable data:        {total_filt_hours:>12.2f} h "
          f"({overall_retention:.1f}% of downsampled)")
    print(f"{'='*70}\n")


# ============================================================================
# Main Pipeline
# ============================================================================

def run_pipeline(data_dir: str, gamemode: int, output_dir: str, compress: bool = False):
    """Execute the full pipeline."""
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(42)

    # Stage 1: Load & downsample
    print("\n=== Stage 1: Load & Downsample ===")
    raw_df = load_parquets(data_dir)
    df = downsample(raw_df)

    # Stage 2: Train/test split
    print("\n=== Stage 2: Train/Test Split ===")
    train_df, test_df = train_test_split_chunks(df)

    # Track stats for duration summary
    sequences_by_split = {}
    filtered_by_split = {}

    for split_name, split_df in [("train", train_df), ("test", test_df)]:
        if len(split_df) == 0:
            print(f"WARNING: {split_name} split is empty, skipping")
            sequences_by_split[split_name] = []
            filtered_by_split[split_name] = []
            continue

        print(f"\n=== Processing {split_name} split ===")

        # Stage 3: Sequence extraction
        print(f"\n--- Stage 3: Sequence Extraction ({split_name}) ---")
        sequences = extract_sequences(split_df)

        # Stage 4: Preprocessing
        print(f"\n--- Stage 4: Preprocessing ({split_name}) ---")
        processed = []
        for seq_df in tqdm(sequences, desc="Preprocessing"):
            processed.append(preprocess_sequence(seq_df))

        sequences_by_split[split_name] = processed

        # Stage 5: Filtering
        print(f"\n--- Stage 5: Filtering ({split_name}) ---")
        filtered = filter_sequences(processed)
        filtered_by_split[split_name] = filtered

        # Stage 6: Sample generation
        print(f"\n--- Stage 6: Sample Generation ({split_name}) ---")
        samples = generate_samples(filtered, rng)

        # Save
        print(f"\n--- Saving {split_name} ---")
        save_samples_npz(samples, gamemode, output_dir, split_name, compress=compress)

    # Duration summary
    compute_duration_stats(raw_df, df, sequences_by_split, filtered_by_split)

    print("=== Pipeline Complete ===")


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enshuu-Neo Train Data Pipeline")
    parser.add_argument("--data-dir", required=True,
                        help="Directory containing raw .parquet files (recursive)")
    parser.add_argument("--gamemode", type=int, required=True,
                        help="Game mode ID (0-7)")
    parser.add_argument("--output", required=True,
                        help="Output directory for processed train/test NPZ files")
    parser.add_argument("--compress", action="store_true",
                        help="Use np.savez_compressed for smaller output files (slower)")
    args = parser.parse_args()

    run_pipeline(args.data_dir, args.gamemode, args.output, compress=args.compress)
