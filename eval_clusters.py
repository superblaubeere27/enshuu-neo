"""
Cluster-Count (K) Evaluation Script for MTR k-Means Trajectory Anchors

Evaluates how well different numbers of k-Means trajectory anchors K
(e.g. K = 2, 3, 4, 5, 6, 8, 10, 12, 16) cover the real Minecraft PvP
trajectory distribution on out-of-sample test data.

Metrics per K:
  - Test minADE@1s, minFDE@1s, minADE@5s, minFDE@5s (raw anchor coverage)
  - Marginal gain per added mode (Elbow detection)
  - Time-normalized minADE (matches MTR time-normalized WTA)
  - Cluster balance: min/max cluster share (%) and normalized entropy H / ln(K)
  - Cluster separation: mean ratio d_1st / d_2nd (lower = sharper clusters)
  - Optional matplotlib Elbow & Top-Down Anchor visualization (--plot)

Usage:
  python eval_clusters.py --train-data ./processed_mtr_all/train \
                          --test-data ./processed_mtr_all/test \
                          --k-values 2 3 4 5 6 8 10 12 16 \
                          --plot ./cluster_eval.png
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List

import numpy as np

from data_pipeline import FUTURE_DT_SEC, compute_kmeans_anchors


def load_future_trajs(split_dir: str) -> np.ndarray:
    shard_paths = sorted(
        Path(split_dir).glob("shard_*.npz"),
        key=lambda p: int(p.stem.split("_")[1]),
    )
    if not shard_paths:
        raise FileNotFoundError(f"No shard_*.npz found in {split_dir}")
    trajs = [np.load(sp)["future_traj"] for sp in shard_paths]
    return np.concatenate(trajs, axis=0)  # [N, 22, 3]


def evaluate_anchors_on_test(
    anchors: np.ndarray,   # [K, T, 3]
    test_trajs: np.ndarray,  # [N, T, 3]
    wta_weights: np.ndarray,  # [T]
) -> Dict[str, float]:
    K, T, _ = anchors.shape
    # [N, K, T] Euclidean distances per waypoint
    # Process in chunks to keep memory low
    N = len(test_trajs)
    chunk = 4096
    ade1_min_sum = 0.0
    fde1_min_sum = 0.0
    ade5_min_sum = 0.0
    fde5_min_sum = 0.0
    wade_min_sum = 0.0
    sep_ratio_sum = 0.0
    counts_wta = np.zeros(K, dtype=np.int64)

    for start in range(0, N, chunk):
        gt = test_trajs[start : start + chunk]  # [B, T, 3]
        diff = gt[:, None, :, :] - anchors[None, :, :, :]  # [B, K, T, 3]
        dists = np.linalg.norm(diff, axis=-1)  # [B, K, T]

        ade1_k = dists[:, :, :10].mean(axis=-1)                 # [B, K]
        fde1_k = dists[:, :, 9]                                 # [B, K]
        ade5_k = dists.mean(axis=-1)                            # [B, K]
        fde5_k = dists[:, :, -1]                                # [B, K]
        wade_k = (dists * wta_weights[None, None, :]).mean(axis=-1)  # [B, K]

        ade1_min_sum += ade1_k.min(axis=-1).sum()
        fde1_min_sum += fde1_k.min(axis=-1).sum()
        ade5_min_sum += ade5_k.min(axis=-1).sum()
        fde5_min_sum += fde5_k.min(axis=-1).sum()
        wade_min_sum += wade_k.min(axis=-1).sum()

        winners = wade_k.argmin(axis=-1)
        counts_wta += np.bincount(winners, minlength=K)

        if K >= 2:
            part = np.partition(wade_k, 1, axis=-1)
            d1 = part[:, 0]
            d2 = np.maximum(part[:, 1], 1e-6)
            sep_ratio_sum += (d1 / d2).sum()
        else:
            sep_ratio_sum += len(gt)

    shares = counts_wta / float(N)
    nz = shares[shares > 0]
    entropy = float(-(nz * np.log(nz)).sum())
    norm_entropy = entropy / math.log(K) if K > 1 else 1.0

    return {
        "K": K,
        "minADE@1s": float(ade1_min_sum / N),
        "minFDE@1s": float(fde1_min_sum / N),
        "minADE@5s": float(ade5_min_sum / N),
        "minFDE@5s": float(fde5_min_sum / N),
        "wADE": float(wade_min_sum / N),
        "min_share": float(shares.min() * 100.0),
        "max_share": float(shares.max() * 100.0),
        "norm_entropy": norm_entropy,
        "sep_ratio": float(sep_ratio_sum / N),
        "shares": shares,
        "anchors": anchors,
    }


def save_plot(results: List[Dict], plot_path: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"\nSkipping matplotlib plot ({exc}). Pass --plot '' to disable.")
        return

    ks = [r["K"] for r in results]
    ade1 = [r["minADE@1s"] for r in results]
    ade5 = [r["minADE@5s"] for r in results]
    wade = [r["wADE"] for r in results]
    max_s = [r["max_share"] for r in results]
    min_s = [r["min_share"] for r in results]
    ent = [r["norm_entropy"] for r in results]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # 1. Elbow curves
    ax = axes[0]
    ax.plot(ks, ade5, "o-", label="minADE@5s", linewidth=2)
    ax.plot(ks, wade, "s-", label="time-norm ADE", linewidth=2)
    ax.plot(ks, ade1, "^-", label="minADE@1s", linewidth=2)
    if 6 in ks:
        ax.axvline(6, color="red", linestyle="--", alpha=0.6, label="K=6 (Spec)")
    ax.set_xlabel("Anzahl Cluster K")
    ax.set_ylabel("Raw Anchor Fehler (Blöcke)")
    ax.set_title("Elbow-Kurve (Test-Set)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 2. Cluster Balance
    ax = axes[1]
    ax.plot(ks, max_s, "o-", label="Größter Cluster (%)", color="#ef4444", linewidth=2)
    ax.plot(ks, min_s, "s-", label="Kleinster Cluster (%)", color="#3b82f6", linewidth=2)
    ax.plot(ks, [100.0 / k for k in ks], "--", label="Ideal (100/K %)", color="gray", alpha=0.7)
    if 6 in ks:
        ax.axvline(6, color="red", linestyle="--", alpha=0.4)
    ax.set_xlabel("Anzahl Cluster K")
    ax.set_ylabel("Anteil am Test-Set (%)")
    ax.set_title("Cluster-Balance (Catch-All-Risiko)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 3. Top-Down Anchors for K=6 vs K=8 (or largest <= 8)
    ax = axes[2]
    chosen = next((r for r in results if r["K"] == 8), results[len(results) // 2])
    anc = chosen["anchors"]
    shares = chosen["shares"]
    for k in range(len(anc)):
        ax.plot(anc[k, :, 0], anc[k, :, 2], "o-", markersize=2.5, linewidth=1.8, label=f"M{k} ({shares[k]*100:.0f}%)")
    ax.axhline(0, color="gray", linewidth=0.6)
    ax.axvline(0, color="gray", linewidth=0.6)
    ax.set_xlabel("X (Blöcke, links/rechts)")
    ax.set_ylabel("+Z (Blöcke, Blickrichtung)")
    ax.set_title(f"Top-Down Anker (K={chosen['K']})")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)

    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    print(f"\nSaved cluster evaluation plot -> {plot_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate optimal number of k-Means trajectory clusters K")
    parser.add_argument("--train-data", type=str, default="./processed_mtr_all/train")
    parser.add_argument("--test-data", type=str, default="./processed_mtr_all/test")
    parser.add_argument("--k-values", type=int, nargs="+", default=[2, 3, 4, 5, 6, 8, 10, 12, 16])
    parser.add_argument("--max-train", type=int, default=60000, help="Subsample train trajs for fast k-Means")
    parser.add_argument("--num-iters", type=int, default=60)
    parser.add_argument("--plot", type=str, default="./cluster_eval.png")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_trajs = load_future_trajs(args.train_data)
    test_trajs = load_future_trajs(args.test_data)
    print(f"Loaded {len(train_trajs):,} train trajectories, {len(test_trajs):,} test trajectories")

    rng = np.random.default_rng(args.seed)
    if len(train_trajs) > args.max_train:
        idx = rng.choice(len(train_trajs), size=args.max_train, replace=False)
        fit_trajs = train_trajs[idx]
    else:
        fit_trajs = train_trajs

    wta_weights = 1.0 / (FUTURE_DT_SEC + 0.5)
    wta_weights = wta_weights / wta_weights.mean()

    results: List[Dict] = []
    print(
        f"\n{'K':>3s} | {'minADE@1s':>9s} | {'minADE@5s':>9s} | {'dADE/mode':>9s} | "
        f"{'wADE':>7s} | {'min%':>6s} | {'max%':>6s} | {'H/lnK':>6s} | {'d1/d2':>6s}"
    )
    print("-" * 84)

    prev_ade5 = None
    prev_k = None
    for k in sorted(args.k_values):
        anchors = compute_kmeans_anchors(fit_trajs, num_modes=k, num_iters=args.num_iters, seed=args.seed)
        r = evaluate_anchors_on_test(anchors, test_trajs, wta_weights)
        results.append(r)

        if prev_ade5 is not None:
            gain_per_mode = (prev_ade5 - r["minADE@5s"]) / (k - prev_k)
            gain_str = f"{gain_per_mode:+.3f}"
        else:
            gain_str = "   -  "
        prev_ade5 = r["minADE@5s"]
        prev_k = k

        print(
            f"{k:3d} | {r['minADE@1s']:9.3f} | {r['minADE@5s']:9.3f} | {gain_str:>9s} | "
            f"{r['wADE']:7.3f} | {r['min_share']:5.1f}% | {r['max_share']:5.1f}% | "
            f"{r['norm_entropy']:6.3f} | {r['sep_ratio']:6.3f}"
        )

    if args.plot:
        save_plot(results, args.plot)


if __name__ == "__main__":
    main()
