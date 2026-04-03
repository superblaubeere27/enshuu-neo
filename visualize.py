"""
Data Visualization & Inspection — Enshuu-Neo

Utilities for inspecting raw parquet data and processed training samples.

Commands:
  python visualize.py raw --data-dir ./train-data --player 0 --ticks 100
  python visualize.py sample --npz-dir ./processed/train --index 42
  python visualize.py stats --npz-dir ./processed/train
  python visualize.py maps --data-dir ./train-data --player 0 --tick 50
"""

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend; saves to files
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import matplotlib.gridspec as gridspec


# ============================================================================
# Constants
# ============================================================================

MAP_SIZE = 15
FIXED_POINT_SCALE = 256.0


# ============================================================================
# Raw Data Inspection
# ============================================================================

def load_raw_data(data_dir: str) -> pd.DataFrame:
    paths = sorted(Path(data_dir).rglob("*.parquet"))
    if not paths:
        print(f"No parquet files found in {data_dir}", file=sys.stderr)
        sys.exit(1)
    dfs = [pd.read_parquet(p) for p in paths]
    return pd.concat(dfs, ignore_index=True)


def cmd_raw(args):
    """Visualize raw player trajectories."""
    df = load_raw_data(args.data_dir)

    players = df["playerId"].unique()
    if args.player is not None:
        if args.player >= len(players):
            print(f"Player index {args.player} out of range (0..{len(players)-1})")
            sys.exit(1)
        players = [players[args.player]]

    print(f"Plotting {len(players)} player(s)...")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Raw Player Trajectories", fontsize=14)

    colors = plt.cm.tab10(np.linspace(0, 1, min(len(players), 10)))

    for i, pid in enumerate(players[:10]):  # max 10 players
        pdata = df[df["playerId"] == pid].sort_values("timestamp")
        if args.ticks:
            pdata = pdata.head(args.ticks)

        px = pdata["posX"].values
        py = pdata["posY"].values
        pz = pdata["posZ"].values
        t = np.arange(len(pdata))
        color = colors[i % len(colors)]
        label = f"P{i} ({pid[:8]}...)"

        # XZ (top-down view)
        axes[0].plot(px, pz, color=color, alpha=0.7, linewidth=0.8, label=label)
        axes[0].scatter(px[0], pz[0], color=color, marker="o", s=30, zorder=5)
        axes[0].scatter(px[-1], pz[-1], color=color, marker="x", s=30, zorder=5)
        axes[0].set_xlabel("X")
        axes[0].set_ylabel("Z")
        axes[0].set_title("Top-down (XZ)")
        axes[0].set_aspect("equal")

        # XY (side view)
        axes[1].plot(px, py, color=color, alpha=0.7, linewidth=0.8)
        axes[1].set_xlabel("X")
        axes[1].set_ylabel("Y (height)")
        axes[1].set_title("Side (XY)")

        # Y over time
        axes[2].plot(t, py, color=color, alpha=0.7, linewidth=0.8)
        axes[2].set_xlabel("Tick")
        axes[2].set_ylabel("Y (height)")
        axes[2].set_title("Height over time")

    axes[0].legend(fontsize=7, loc="best")
    plt.tight_layout()
    out = args.output or "raw_trajectories.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved to {out}")


# ============================================================================
# Map Visualization
# ============================================================================

def cmd_maps(args):
    """Visualize floor, ceiling, and POI maps for a specific player/tick."""
    df = load_raw_data(args.data_dir)

    players = df["playerId"].unique()
    if args.player >= len(players):
        print(f"Player index {args.player} out of range")
        sys.exit(1)

    pid = players[args.player]
    pdata = df[df["playerId"] == pid].sort_values("timestamp").reset_index(drop=True)

    if args.tick >= len(pdata):
        print(f"Tick {args.tick} out of range (0..{len(pdata)-1})")
        sys.exit(1)

    row = pdata.iloc[args.tick]

    # Decode maps
    floor = np.array(row["floorMap"], dtype=np.float32).reshape(MAP_SIZE, MAP_SIZE) / FIXED_POINT_SCALE
    ceil = np.array(row["ceilMap"], dtype=np.float32).reshape(MAP_SIZE, MAP_SIZE) / FIXED_POINT_SCALE
    poi = np.array(row["poiMap"], dtype=np.int32).reshape(MAP_SIZE, MAP_SIZE)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(f"Maps — Player {args.player} ({pid[:8]}...), Tick {args.tick}\n"
                 f"Pos=({row['posX']:.1f}, {row['posY']:.1f}, {row['posZ']:.1f})  "
                 f"Yaw={math.degrees(row['yaw']):.0f}deg",
                 fontsize=11)

    # Floor map
    im0 = axes[0].imshow(floor, cmap="terrain", origin="upper")
    axes[0].set_title("Floor Distance")
    axes[0].set_xlabel("X offset")
    axes[0].set_ylabel("Z offset")
    plt.colorbar(im0, ax=axes[0], label="blocks")
    # Mark center
    axes[0].plot(7, 7, "r+", markersize=10, markeredgewidth=2)

    # Ceiling map
    im1 = axes[1].imshow(ceil, cmap="YlOrRd", origin="upper")
    axes[1].set_title("Ceiling Distance")
    axes[1].set_xlabel("X offset")
    plt.colorbar(im1, ax=axes[1], label="blocks")
    axes[1].plot(7, 7, "r+", markersize=10, markeredgewidth=2)

    # POI map
    im2 = axes[2].imshow(poi, cmap="Set3", origin="upper", interpolation="nearest")
    axes[2].set_title("POI Map")
    axes[2].set_xlabel("X offset")
    plt.colorbar(im2, ax=axes[2], label="POI ID")
    axes[2].plot(7, 7, "r+", markersize=10, markeredgewidth=2)

    plt.tight_layout()
    out = args.output or "maps.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved to {out}")


# ============================================================================
# Processed Sample Inspection
# ============================================================================

def load_sharded_npz(npz_dir: str):
    """Load all shards and return combined arrays."""
    shard_paths = sorted(
        Path(npz_dir).glob("shard_*.npz"),
        key=lambda p: int(p.stem.split("_")[1]),
    )
    if not shard_paths:
        print(f"No shard_*.npz found in {npz_dir}", file=sys.stderr)
        sys.exit(1)

    all_data = {}
    for sp in shard_paths:
        data = np.load(sp)
        for key in data.files:
            if key == "gamemode":
                all_data[key] = int(data[key])
                continue
            if key not in all_data:
                all_data[key] = []
            all_data[key].append(data[key])

    # Concatenate along sample axis
    for key in all_data:
        if isinstance(all_data[key], list):
            all_data[key] = np.concatenate(all_data[key], axis=0)

    return all_data


def cmd_sample(args):
    """Visualize a specific training sample."""
    data = load_sharded_npz(args.npz_dir)
    n_samples = len(data["ctx_lens"])

    idx = args.index
    if idx >= n_samples:
        print(f"Sample index {idx} out of range (0..{n_samples-1})")
        sys.exit(1)

    ctx_len = int(data["ctx_lens"][idx])
    scalars = data["scalar_features"][idx, :ctx_len]  # [T, 22]
    y_horizons = data["y_horizons"][idx]               # [4]
    labels = data["labels"][idx]                       # [4, 3]

    # Feature indices (from data_pipeline.py):
    # 0:3  delta_pos (view-relative XYZ)
    # 3:6  delta_from_last (view-relative XYZ)
    # 6    velocity
    # 7:9  delta_rot (yaw, pitch)
    # 9:13 abs_rot (sin_yaw, cos_yaw, sin_pitch, cos_pitch)
    # 13:18 booleans (sneak, useItem, ground, hit, swing)
    # 18:22 arrow (dir_x, dir_y, dir_z, dist)

    t = np.arange(ctx_len) / 5.0  # seconds

    fig = plt.figure(figsize=(18, 14))
    gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.35, wspace=0.3)
    fig.suptitle(f"Training Sample #{idx}  |  ctx_len={ctx_len} frames "
                 f"({ctx_len/5:.1f}s)  |  gamemode={data['gamemode']}",
                 fontsize=13)

    # 1. Delta position (view-relative)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(t, scalars[:, 0], label="dX", alpha=0.8)
    ax1.plot(t, scalars[:, 1], label="dY", alpha=0.8)
    ax1.plot(t, scalars[:, 2], label="dZ", alpha=0.8)
    ax1.set_title("Delta Pos (view-relative)")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("blocks/frame")
    ax1.legend(fontsize=7)
    ax1.grid(True, alpha=0.3)

    # 2. Velocity
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(t, scalars[:, 6], color="tab:orange")
    ax2.set_title("Velocity (scalar)")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("blocks/frame")
    ax2.grid(True, alpha=0.3)

    # 3. Cumulative trajectory (XZ from deltas)
    cum_x = np.cumsum(scalars[:, 0])
    cum_z = np.cumsum(scalars[:, 2])
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(cum_x, cum_z, "b-", alpha=0.7, linewidth=1)
    ax3.scatter(cum_x[0], cum_z[0], color="green", marker="o", s=40, zorder=5, label="start")
    ax3.scatter(cum_x[-1], cum_z[-1], color="red", marker="x", s=40, zorder=5, label="end")
    # Plot label targets
    for li in range(4):
        ax3.scatter(cum_x[-1] + labels[li, 0], cum_z[-1] + labels[li, 2],
                    color="purple", marker="*", s=60, zorder=5,
                    alpha=0.8)
    ax3.set_title("Trajectory (view XZ) + targets (*)")
    ax3.set_xlabel("cumulative X")
    ax3.set_ylabel("cumulative Z")
    ax3.set_aspect("equal")
    ax3.legend(fontsize=7)
    ax3.grid(True, alpha=0.3)

    # 4. Rotation
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.plot(t, scalars[:, 7], label="d_yaw", alpha=0.8)
    ax4.plot(t, scalars[:, 8], label="d_pitch", alpha=0.8)
    ax4.set_title("Delta Rotation")
    ax4.set_xlabel("Time (s)")
    ax4.set_ylabel("rad/frame")
    ax4.legend(fontsize=7)
    ax4.grid(True, alpha=0.3)

    # 5. Absolute rotation (reconstruct yaw from sin/cos)
    ax5 = fig.add_subplot(gs[1, 1])
    yaw_recon = np.arctan2(scalars[:, 9], scalars[:, 10])
    pitch_recon = np.arctan2(scalars[:, 11], scalars[:, 12])
    ax5.plot(t, np.degrees(yaw_recon), label="yaw", alpha=0.8)
    ax5.plot(t, np.degrees(pitch_recon), label="pitch", alpha=0.8)
    ax5.set_title("Absolute Rotation")
    ax5.set_xlabel("Time (s)")
    ax5.set_ylabel("degrees")
    ax5.legend(fontsize=7)
    ax5.grid(True, alpha=0.3)

    # 6. Boolean flags
    ax6 = fig.add_subplot(gs[1, 2])
    flag_names = ["sneak", "useItem", "ground", "hit", "swing"]
    for fi, name in enumerate(flag_names):
        ax6.fill_between(t, fi, fi + scalars[:, 13 + fi] * 0.8,
                         alpha=0.6, label=name)
    ax6.set_title("Boolean Flags")
    ax6.set_xlabel("Time (s)")
    ax6.set_yticks(np.arange(len(flag_names)) + 0.4)
    ax6.set_yticklabels(flag_names, fontsize=8)
    ax6.grid(True, alpha=0.3)

    # 7. Arrow info
    ax7 = fig.add_subplot(gs[2, 0])
    ax7.plot(t, scalars[:, 21], label="arrow_dist", color="red", alpha=0.8)
    ax7.set_title("Closest Arrow Distance")
    ax7.set_xlabel("Time (s)")
    ax7.set_ylabel("blocks")
    ax7.grid(True, alpha=0.3)

    # 8. Delta from last frame
    ax8 = fig.add_subplot(gs[2, 1])
    ax8.plot(t, scalars[:, 3], label="dX_last", alpha=0.8)
    ax8.plot(t, scalars[:, 4], label="dY_last", alpha=0.8)
    ax8.plot(t, scalars[:, 5], label="dZ_last", alpha=0.8)
    ax8.set_title("Delta from Last Frame")
    ax8.set_xlabel("Time (s)")
    ax8.set_ylabel("blocks")
    ax8.legend(fontsize=7)
    ax8.grid(True, alpha=0.3)

    # 9. Labels summary
    ax9 = fig.add_subplot(gs[2, 2])
    bar_x = np.arange(4)
    dist_3d = np.sqrt(labels[:, 0]**2 + labels[:, 1]**2 + labels[:, 2]**2)
    bars = ax9.bar(bar_x, dist_3d, color=["#4e79a7", "#f28e2c", "#e15759", "#76b7b2"])
    for bi, (h, d) in enumerate(zip(y_horizons, dist_3d)):
        ax9.text(bi, d + 0.02, f"Y={h}\n{d:.2f}b", ha="center", fontsize=8)
    ax9.set_title("Prediction Targets (3D distance)")
    ax9.set_xlabel("Label index")
    ax9.set_ylabel("blocks from last frame")
    ax9.set_xticks(bar_x)
    ax9.grid(True, alpha=0.3, axis="y")

    # 10. Floor/ceil maps at first and last frame
    floor_first = data["floor_maps"][idx, 0]
    floor_last = data["floor_maps"][idx, ctx_len - 1]

    ax10 = fig.add_subplot(gs[3, 0])
    im10 = ax10.imshow(floor_first, cmap="terrain", origin="upper")
    ax10.set_title("Floor Map (first frame)")
    ax10.plot(7, 7, "r+", markersize=8, markeredgewidth=2)
    plt.colorbar(im10, ax=ax10, fraction=0.046)

    ax11 = fig.add_subplot(gs[3, 1])
    im11 = ax11.imshow(floor_last, cmap="terrain", origin="upper")
    ax11.set_title("Floor Map (last frame)")
    ax11.plot(7, 7, "r+", markersize=8, markeredgewidth=2)
    plt.colorbar(im11, ax=ax11, fraction=0.046)

    # POI map at last frame
    poi_last = data["poi_maps"][idx, ctx_len - 1]
    ax12 = fig.add_subplot(gs[3, 2])
    im12 = ax12.imshow(poi_last, cmap="Set3", origin="upper", interpolation="nearest")
    ax12.set_title("POI Map (last frame)")
    ax12.plot(7, 7, "r+", markersize=8, markeredgewidth=2)
    plt.colorbar(im12, ax=ax12, fraction=0.046)

    out = args.output or f"sample_{idx}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved to {out}")


# ============================================================================
# Dataset Statistics
# ============================================================================

def cmd_stats(args):
    """Print and plot dataset statistics."""
    data = load_sharded_npz(args.npz_dir)
    ctx_lens = data["ctx_lens"]
    y_horizons = data["y_horizons"]  # [N, 4]
    labels = data["labels"]          # [N, 4, 3]
    n_samples = len(ctx_lens)

    print(f"\n{'='*60}")
    print(f"  Dataset: {args.npz_dir}")
    print(f"  Samples: {n_samples:,}")
    print(f"  Gamemode: {data['gamemode']}")
    print(f"{'='*60}")

    print(f"\n  Context length (frames at 5Hz):")
    print(f"    Min:    {ctx_lens.min()}")
    print(f"    Max:    {ctx_lens.max()}")
    print(f"    Mean:   {ctx_lens.mean():.1f}")
    print(f"    Median: {np.median(ctx_lens):.1f}")

    print(f"\n  Context duration (seconds):")
    durations = ctx_lens / 5.0
    print(f"    Min:    {durations.min():.1f}s")
    print(f"    Max:    {durations.max():.1f}s")
    print(f"    Mean:   {durations.mean():.1f}s")

    y_flat = y_horizons.flatten()
    print(f"\n  Prediction horizons (Y):")
    for y in range(1, 16):
        count = (y_flat == y).sum()
        pct = count / len(y_flat) * 100
        bar = "#" * int(pct * 2)
        print(f"    Y={y:>2d}: {count:>6d} ({pct:>5.1f}%) {bar}")

    label_dist_3d = np.sqrt((labels ** 2).sum(axis=-1))  # [N, 4]
    print(f"\n  Label 3D distances (blocks):")
    print(f"    Min:    {label_dist_3d.min():.3f}")
    print(f"    Max:    {label_dist_3d.max():.3f}")
    print(f"    Mean:   {label_dist_3d.mean():.3f}")
    print(f"    Median: {np.median(label_dist_3d):.3f}")
    print(f"    P95:    {np.percentile(label_dist_3d, 95):.3f}")
    print(f"    P99:    {np.percentile(label_dist_3d, 99):.3f}")

    # Velocity stats
    velocities = data["scalar_features"][:, :, 6]  # [N, T]
    # Mask out padding
    mask = np.zeros_like(velocities, dtype=bool)
    for i in range(n_samples):
        mask[i, :ctx_lens[i]] = True
    valid_vel = velocities[mask]
    print(f"\n  Velocity (blocks/frame at 5Hz):")
    print(f"    Mean:   {valid_vel.mean():.4f}")
    print(f"    Max:    {valid_vel.max():.4f}")
    print(f"    P95:    {np.percentile(valid_vel, 95):.4f}")

    # --- Plots ---
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"Dataset Statistics — {n_samples:,} samples", fontsize=13)

    # Context length distribution
    axes[0, 0].hist(ctx_lens, bins=40, color="steelblue", edgecolor="white", alpha=0.8)
    axes[0, 0].set_title("Context Length Distribution")
    axes[0, 0].set_xlabel("Frames")
    axes[0, 0].set_ylabel("Count")

    # Y horizon distribution
    axes[0, 1].hist(y_flat, bins=np.arange(0.5, 16.5), color="coral",
                    edgecolor="white", alpha=0.8, rwidth=0.85)
    axes[0, 1].set_title("Y Horizon Distribution")
    axes[0, 1].set_xlabel("Y (frames ahead)")
    axes[0, 1].set_ylabel("Count")
    axes[0, 1].set_xticks(range(1, 16))

    # Label 3D distance distribution
    axes[0, 2].hist(label_dist_3d.flatten(), bins=50, color="mediumpurple",
                    edgecolor="white", alpha=0.8)
    axes[0, 2].set_title("Label 3D Distance Distribution")
    axes[0, 2].set_xlabel("blocks")
    axes[0, 2].set_ylabel("Count")

    # Label distance vs Y horizon
    for y in range(1, 16):
        mask_y = y_horizons == y
        if mask_y.any():
            dists = label_dist_3d[mask_y]
            axes[1, 0].boxplot(dists, positions=[y], widths=0.6,
                               manage_ticks=False,
                               boxprops=dict(color="steelblue"),
                               medianprops=dict(color="red"))
    axes[1, 0].set_title("Label Distance by Y Horizon")
    axes[1, 0].set_xlabel("Y")
    axes[1, 0].set_ylabel("3D distance (blocks)")
    axes[1, 0].set_xticks(range(1, 16))

    # Velocity distribution
    axes[1, 1].hist(valid_vel, bins=50, color="seagreen", edgecolor="white",
                    alpha=0.8, log=True)
    axes[1, 1].set_title("Velocity Distribution (log scale)")
    axes[1, 1].set_xlabel("blocks/frame")
    axes[1, 1].set_ylabel("Count (log)")

    # Per-axis label distributions
    for ax_i, (dim, name) in enumerate([(0, "X"), (1, "Y"), (2, "Z")]):
        if ax_i == 0:
            ax = axes[1, 2]
        else:
            break  # only X in last panel, rest would need more space
    vals = labels[:, :, 0].flatten()
    axes[1, 2].hist(vals, bins=50, color="tab:blue", alpha=0.5, label="X", edgecolor="white")
    vals = labels[:, :, 1].flatten()
    axes[1, 2].hist(vals, bins=50, color="tab:orange", alpha=0.5, label="Y", edgecolor="white")
    vals = labels[:, :, 2].flatten()
    axes[1, 2].hist(vals, bins=50, color="tab:green", alpha=0.5, label="Z", edgecolor="white")
    axes[1, 2].set_title("Label Per-Axis Distribution")
    axes[1, 2].set_xlabel("blocks (delta)")
    axes[1, 2].set_ylabel("Count")
    axes[1, 2].legend(fontsize=8)

    plt.tight_layout()
    out = args.output or "dataset_stats.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPlot saved to {out}")


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Enshuu-Neo Data Visualization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python visualize.py raw --data-dir ./train-data
  python visualize.py raw --data-dir ./train-data --player 0 --ticks 500
  python visualize.py maps --data-dir ./train-data --player 0 --tick 50
  python visualize.py sample --npz-dir ./processed/train --index 42
  python visualize.py stats --npz-dir ./processed/train
""",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # raw
    p_raw = sub.add_parser("raw", help="Visualize raw player trajectories")
    p_raw.add_argument("--data-dir", required=True)
    p_raw.add_argument("--player", type=int, default=None,
                       help="Player index (default: all)")
    p_raw.add_argument("--ticks", type=int, default=None,
                       help="Max ticks to show per player")
    p_raw.add_argument("--output", type=str, default=None)

    # maps
    p_maps = sub.add_parser("maps", help="Visualize floor/ceil/POI maps")
    p_maps.add_argument("--data-dir", required=True)
    p_maps.add_argument("--player", type=int, default=0)
    p_maps.add_argument("--tick", type=int, default=0)
    p_maps.add_argument("--output", type=str, default=None)

    # sample
    p_sample = sub.add_parser("sample", help="Inspect a processed training sample")
    p_sample.add_argument("--npz-dir", required=True)
    p_sample.add_argument("--index", type=int, default=0)
    p_sample.add_argument("--output", type=str, default=None)

    # stats
    p_stats = sub.add_parser("stats", help="Dataset statistics and distributions")
    p_stats.add_argument("--npz-dir", required=True)
    p_stats.add_argument("--output", type=str, default=None)

    args = parser.parse_args()

    if args.command == "raw":
        cmd_raw(args)
    elif args.command == "maps":
        cmd_maps(args)
    elif args.command == "sample":
        cmd_sample(args)
    elif args.command == "stats":
        cmd_stats(args)


if __name__ == "__main__":
    main()
