"""
Comprehensive MTR Evaluation, Sanity Checks, 3D Ray-Hitbox Metric & Interactive HTML Viewer

Evaluates a trained MTRPlayerPredictor checkpoint on the test set:
  1. Baseline comparison (Zero-Move, Constant-Velocity, MTR Top-1, MTR MixMean, MTR Oracle-6)
  2. MTR Iterative Refinement check (Anchors -> Layer 1 -> Layer 2 -> Layer 3)
  3. Modality Ablation sanity check (Full vs No-Map vs No-Entities vs No-History)
  4. Per-gamemode breakdown (PvP, SkyWars, MurderMystery) & Per-behavior Precision/Recall/F1
  5. Uncertainty calibration (predicted sigma vs observed error)
  6. Exact 3D Ray-AABB Hitbox Hit-Rate Metric:
       Player hitbox = 0.6 x 1.6 x 0.6 (centered at feet + [0, 0.8, 0]).
       Ray from direction `ray_dir` aimed at predicted player center -> exact Kay-Kajiya slab hit test.
  7. Generates standalone interactive HTML viewer (`mtr_viewer.html`) to inspect
     BEV map, entities, history, iterative refinement across layers, 6 modes + sigma,
     behaviors, and live ray-hitbox hits.

Usage:
  python eval_mtr.py --checkpoint ./checkpoints_mtr_all/best_model.pt \
                     --test-data ./processed_mtr_all/test \
                     --html ./mtr_viewer.html
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader

from data_pipeline import BEHAVIOR_NAMES, BEHAVIOR_NAMES_V2, FUTURE_DT_SEC, GAMEMODE_NAMES
from model import MTRConfig, MTRPlayerPredictor, select_best_aim_for_ray
from train import MTRDataset, forward_mtr_batch


HITBOX_HALF_EXTENTS = (0.3, 0.8, 0.3)  # 0.6 x 1.6 x 0.6 blocks


# ============================================================================
# Exact 3D Ray-AABB Slab Intersection
# ============================================================================

def ray_hits_hitbox_np(
    gt_pos: np.ndarray,
    pred_pos: np.ndarray,
    ray_dir: Tuple[float, float, float] = (1.0, 0.0, 0.0),
    half_extents: Tuple[float, float, float] = HITBOX_HALF_EXTENTS,
) -> np.ndarray:
    """
    Exact Kay-Kajiya slab intersection test for an infinite ray passing through
    `pred_pos + (0, 0.8, 0)` along `ray_dir` against the AABB hitbox centered at
    `gt_pos + (0, 0.8, 0)` with half-extents (0.3, 0.8, 0.3).

    Args:
        gt_pos:   [..., 3] float array
        pred_pos: [..., 3] float array
        ray_dir:  (rx, ry, rz) ray direction vector (need not be unit length)
    Returns:
        hits: [...] bool array
    """
    r = np.asarray(ray_dir, dtype=np.float64)
    norm = np.linalg.norm(r)
    if norm < 1e-12:
        raise ValueError("ray_dir must be non-zero")
    r = r / norm

    # Since both centers shift by (0, +0.8, 0), relative box center is simply gt - pred
    d = (gt_pos - pred_pos).astype(np.float64)
    h = np.asarray(half_extents, dtype=np.float64)

    tmin = np.full(d.shape[:-1], -np.inf, dtype=np.float64)
    tmax = np.full(d.shape[:-1], np.inf, dtype=np.float64)
    valid = np.ones(d.shape[:-1], dtype=bool)

    for axis in range(3):
        ri = r[axis]
        di = d[..., axis]
        hi = h[axis]
        if abs(ri) < 1e-9:
            valid &= (np.abs(di) <= hi)
        else:
            t1 = (di - hi) / ri
            t2 = (di + hi) / ri
            lo = np.minimum(t1, t2)
            hi_t = np.maximum(t1, t2)
            tmin = np.maximum(tmin, lo)
            tmax = np.minimum(tmax, hi_t)

    return valid & (tmin <= tmax)


def load_model_from_checkpoint(ckpt_path: str, device: torch.device) -> Tuple[MTRPlayerPredictor, Dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_dict = ckpt["config"]
    # Backward-compatible config loading if new fields were added to MTRConfig
    valid_fields = {f.name for f in MTRConfig.__dataclass_fields__.values()}
    filtered = {k: v for k, v in cfg_dict.items() if k in valid_fields}
    cfg = MTRConfig(**filtered)
    model = MTRPlayerPredictor(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


# ============================================================================
# Full Test-Set Inference Collection
# ============================================================================

@torch.no_grad()
def run_full_eval(model: MTRPlayerPredictor, test_ds: MTRDataset, device: torch.device, batch_size: int = 128):
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda"))

    all_gt = []
    all_v0 = []
    all_gm = []
    all_beh_gt = []
    all_beh_prob = []
    all_layer_trajs = [[] for _ in range(model.cfg.decoder_layers)]
    all_sigmas = []
    all_rhos = []
    all_mode_logits = []
    all_probs = []

    for batch in loader:
        out = forward_mtr_batch(model, batch, device)
        all_gt.append(batch["future_traj"].numpy())
        # Target velocity at t_0 (last token index 65, cols 3..6 = vx, vy, vz in b/s)
        all_v0.append(batch["target_cont"][:, -1, 3:6].numpy())
        all_gm.append(batch["gamemode"].numpy())
        all_beh_gt.append(batch["behavior_labels"].numpy())
        if out.get("behavior_probs") is not None:
            all_beh_prob.append(out["behavior_probs"].cpu().numpy())
        elif out.get("behavior_logits") is not None:
            all_beh_prob.append(torch.sigmoid(out["behavior_logits"]).cpu().numpy())

        for l_i, lt in enumerate(out["layer_trajs"]):
            all_layer_trajs[l_i].append(lt.cpu().numpy())
        all_sigmas.append(out["sigmas"].cpu().numpy())
        if "rhos" in out and out["rhos"] is not None:
            all_rhos.append(out["rhos"].cpu().numpy())
        else:
            all_rhos.append(np.zeros(out["sigmas"].shape[:-1], dtype=np.float32))
        all_mode_logits.append(out["mode_logits"].cpu().numpy())
        all_probs.append(F.softmax(out["mode_logits"], dim=-1).cpu().numpy())

    res = {
        "gt": np.concatenate(all_gt, axis=0),                   # [N, 22, 3]
        "v0": np.concatenate(all_v0, axis=0),                   # [N, 3]
        "gamemode": np.concatenate(all_gm, axis=0),             # [N]
        "beh_gt": np.concatenate(all_beh_gt, axis=0),           # [N, 5]
        "beh_prob": np.concatenate(all_beh_prob, axis=0) if all_beh_prob else None,
        "layer_trajs": [np.concatenate(x, axis=0) for x in all_layer_trajs],  # List[L] of [N, K, 22, 3]
        "sigmas": np.concatenate(all_sigmas, axis=0),           # [N, K, 22, 3]
        "rhos": np.concatenate(all_rhos, axis=0),               # [N, K, 22]
        "mode_logits": np.concatenate(all_mode_logits, axis=0), # [N, K]
        "probs": np.concatenate(all_probs, axis=0),             # [N, K]
        "anchors": model.anchors.cpu().numpy(),                 # [K, 22, 3]
    }
    return res


@torch.no_grad()
def run_modality_ablation(
    model: MTRPlayerPredictor,
    test_ds: MTRDataset,
    device: torch.device,
    max_samples: int = 4096,
) -> Dict[str, Dict[str, object]]:
    """
    Zero out each modality in turn and report ALL, CLOSE<=6bl, and FAR>20bl slices across:
      minADE6@1s, minADE6@5s, top1ADE@5s, behF1 (plus per-behavior F1).
    Includes `no_entities_all` which also strips entity POIs (22..24 / 19) from maps.
    """
    indices = np.linspace(0, len(test_ds) - 1, min(max_samples, len(test_ds)), dtype=int)
    subset = torch.utils.data.Subset(test_ds, indices.tolist())
    loader = DataLoader(subset, batch_size=128, shuffle=False, num_workers=2)

    modes = ["full", "no_map", "no_entities", "no_entities_all", "no_history"]
    raw_by_mode: Dict[str, Dict[str, np.ndarray]] = {}
    nearest_player_dist = None
    gt_all = None
    beh_gt_all = None

    poi_strip_ids = (22, 23, 24) if model.cfg.poi_num_classes >= 25 else (19,)

    for m_name in modes:
        all_trajs, all_probs, all_beh_p = [], [], []
        all_gt, all_beh_gt, all_pdist = [], [], []
        for batch in loader:
            b = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            if m_name == "full":
                ep = b["entity_pos_t0"]
                et = b["entity_types"]
                em = b["entity_mask"]
                dists_p = torch.linalg.norm(ep, dim=-1)
                valid_p = (~em) & (et == 1)
                dists_p = dists_p.masked_fill(~valid_p, float("inf"))
                all_pdist.append(dists_p.min(dim=-1).values.numpy())

            if m_name == "no_map":
                b["floor_map"].zero_()
                b["ceil_map"].fill_(4.0)
                b["poi_map"].zero_()
                if "bev_flags" in b:
                    b["bev_flags"].zero_()
                if "voxel_grid" in b:
                    b["voxel_grid"].zero_()
            elif m_name in ("no_entities", "no_entities_all"):
                b["entity_feats"].zero_()
                b["entity_types"].zero_()
                b["entity_pos_t0"].zero_()
                b["entity_mask"].fill_(True)
                if "entity_main_hand" in b:
                    b["entity_main_hand"].zero_()
                if m_name == "no_entities_all":
                    pm = b["poi_map"]
                    for pid_val in poi_strip_ids:
                        pm[pm == pid_val] = 0
                    if "voxel_grid" in b:
                        vg = b["voxel_grid"]
                        for pid_val in poi_strip_ids:
                            vg[vg == pid_val] = 0
            elif m_name == "no_history":
                b["target_cont"].zero_()
                b["target_main_hand"].zero_()
                b["target_off_hand"].zero_()

            out = forward_mtr_batch(model, b, device)
            all_trajs.append(out["trajs"].cpu().numpy())
            all_probs.append(F.softmax(out["mode_logits"], dim=-1).cpu().numpy())
            if out.get("behavior_probs") is not None:
                all_beh_p.append(out["behavior_probs"].cpu().numpy())
            elif out.get("behavior_logits") is not None:
                all_beh_p.append(torch.sigmoid(out["behavior_logits"]).cpu().numpy())
            if gt_all is None:
                all_gt.append(b["future_traj"].numpy())
                all_beh_gt.append(b["behavior_labels"].numpy())

        if m_name == "full":
            nearest_player_dist = np.concatenate(all_pdist, axis=0)
            gt_all = np.concatenate(all_gt, axis=0)
            beh_gt_all = np.concatenate(all_beh_gt, axis=0)
        raw_by_mode[m_name] = {
            "trajs": np.concatenate(all_trajs, axis=0),
            "probs": np.concatenate(all_probs, axis=0),
            "beh_p": np.concatenate(all_beh_p, axis=0) if all_beh_p else None,
        }

    assert gt_all is not None and beh_gt_all is not None and nearest_player_dist is not None
    beh_dim = beh_gt_all.shape[1]
    beh_names = BEHAVIOR_NAMES_V2 if beh_dim == len(BEHAVIOR_NAMES_V2) else BEHAVIOR_NAMES
    n_tot = len(gt_all)

    slices = {
        "ALL": np.ones(n_tot, dtype=bool),
        "CLOSE<=6bl": nearest_player_dist <= 6.0,
        "FAR>20bl": nearest_player_dist > 20.0,
    }

    report: Dict[str, Dict[str, object]] = {}
    for s_name, s_mask in slices.items():
        n_s = int(s_mask.sum())
        if n_s == 0:
            continue
        gt_s = gt_all[s_mask]
        bg_s = beh_gt_all[s_mask]
        mode_metrics: Dict[str, Dict[str, object]] = {}
        for m_name in modes:
            tr = raw_by_mode[m_name]["trajs"][s_mask]
            pr = raw_by_mode[m_name]["probs"][s_mask]
            dists = np.linalg.norm(tr - gt_s[:, None, :, :], axis=-1)  # [N_s, K, T]
            ade1_k = dists[:, :, :10].mean(axis=-1)
            ade5_k = dists.mean(axis=-1)
            min1 = float(ade1_k.min(axis=-1).mean())
            min5 = float(ade5_k.min(axis=-1).mean())
            top1_idx = pr.argmax(axis=-1)
            top1_5 = float(ade5_k[np.arange(n_s), top1_idx].mean())

            per_beh_f1: Dict[str, float] = {}
            bp_all = raw_by_mode[m_name]["beh_p"]
            if bp_all is not None:
                bp_s = bp_all[s_mask] >= 0.5
                for bi, bname in enumerate(beh_names[:beh_dim]):
                    yt = bg_s[:, bi] > 0.5
                    yp = bp_s[:, bi]
                    tp = int(np.sum(yp & yt))
                    fp = int(np.sum(yp & ~yt))
                    fn = int(np.sum((~yp) & yt))
                    per_beh_f1[bname] = float((2.0 * tp) / max(1, 2 * tp + fp + fn))
                macro_f1 = float(np.mean(list(per_beh_f1.values())))
            else:
                macro_f1 = 0.0

            mode_metrics[m_name] = {
                "minADE1": min1,
                "minADE5": min5,
                "top1ADE5": top1_5,
                "behF1": macro_f1,
                "per_beh_f1": per_beh_f1,
            }
        report[s_name] = {"n": n_s, "modes": mode_metrics}

    return report


# ============================================================================
# Print Reports
# ============================================================================

def print_evaluation_report(res: Dict, ablation: Dict[str, Dict[str, object]]):
    gt = res["gt"]             # [N, 22, 3]
    v0 = res["v0"]             # [N, 3]
    trajs = res["layer_trajs"][-1]  # [N, 6, 22, 3]
    sigmas = res["sigmas"]     # [N, 6, 22, 3]
    probs = res["probs"]       # [N, 6]
    N = len(gt)

    # Baselines
    zero_pred = np.zeros_like(gt)
    cv_pred = v0[:, None, :] * FUTURE_DT_SEC[None, :, None]  # [N, 22, 3]
    top1_idx = probs.argmax(axis=-1)
    top1_pred = trajs[np.arange(N), top1_idx]                # [N, 22, 3]
    top1_sigma = sigmas[np.arange(N), top1_idx]              # [N, 22, 3]
    mix_pred = np.sum(probs[:, :, None, None] * trajs, axis=1)  # [N, 22, 3]

    # Oracle Best-of-6 (by 5s ADE)
    dists_k = np.linalg.norm(trajs - gt[:, None, :, :], axis=-1)  # [N, 6, 22]
    oracle_idx = dists_k.mean(axis=-1).argmin(axis=-1)
    oracle_pred = trajs[np.arange(N), oracle_idx]

    print("=" * 88)
    print("1. BASELINE COMPARISON (Test Set, N = {:,})".format(N))
    print("=" * 88)
    print(f"{'Predictor':22s} | {'ADE@1s':>8s} | {'FDE@1s':>8s} | {'ADE@5s':>8s} | {'FDE@5s':>8s}")
    print("-" * 88)
    for name, pred in [
        ("Zero-Move (t0 pos)", zero_pred),
        ("Const-Velocity", cv_pred),
        ("MTR Mixture-Mean", mix_pred),
        ("MTR Top-1 Mode", top1_pred),
        ("MTR Best-of-6 (Oracle)", oracle_pred),
    ]:
        err = np.linalg.norm(pred - gt, axis=-1)  # [N, 22]
        print(
            f"{name:22s} | {err[:, :10].mean():8.3f} | {err[:, 9].mean():8.3f} | "
            f"{err.mean():8.3f} | {err[:, -1].mean():8.3f}"
        )

    print("\n" + "=" * 88)
    print("2. ITERATIVE REFINEMENT CHECK (Anchors -> Layer 1 -> Layer 2 -> Layer 3)")
    print("=" * 88)
    anchors_b = np.broadcast_to(res["anchors"][None, ...], trajs.shape)
    stages = [("Raw k-Means Anchors", anchors_b)] + [
        (f"Decoder Layer {i + 1}", lt) for i, lt in enumerate(res["layer_trajs"])
    ]
    print(f"{'Stage':22s} | {'minADE6@1s':>10s} | {'minFDE6@1s':>10s} | {'minADE6@5s':>10s} | {'minFDE6@5s':>10s}")
    print("-" * 88)
    for s_name, s_trajs in stages:
        dk = np.linalg.norm(s_trajs - gt[:, None, :, :], axis=-1)
        print(
            f"{s_name:22s} | {dk[:, :, :10].mean(axis=-1).min(axis=-1).mean():10.3f} | "
            f"{dk[:, :, 9].min(axis=-1).mean():10.3f} | {dk.mean(axis=-1).min(axis=-1).mean():10.3f} | "
            f"{dk[:, :, -1].min(axis=-1).mean():10.3f}"
        )

    print("\n" + "=" * 88)
    print("3. MODALITY ABLATION SANITY CHECK (subset N <= 4096)")
    print("=" * 88)
    for s_name, s_data in ablation.items():
        n_s = s_data["n"]
        modes = s_data["modes"]
        base = modes["full"]
        print(f"  --- Slice: {s_name} (N={n_s}) ---")
        for m_name, m_val in modes.items():
            d1 = m_val["minADE1"] - base["minADE1"]
            d5 = m_val["minADE5"] - base["minADE5"]
            dt5 = m_val["top1ADE5"] - base["top1ADE5"]
            df1 = m_val["behF1"] - base["behF1"]
            print(
                f"    {m_name:16s}: minADE1={m_val['minADE1']:.3f} ({d1:+.3f}) | "
                f"minADE5={m_val['minADE5']:.3f} ({d5:+.3f}) | "
                f"top1ADE5={m_val['top1ADE5']:.3f} ({dt5:+.3f}) | "
                f"behF1={m_val['behF1']:.3f} ({df1:+.3f})"
            )
        if s_name == "CLOSE<=6bl" and base["per_beh_f1"]:
            print("    CLOSE<=6bl Combat Behavior F1 (full -> no_entities -> no_entities_all):")
            for bname in ("attack_swing_1s", "strafe_flip_1s", "retreat_1s"):
                if bname in base["per_beh_f1"]:
                    f0 = base["per_beh_f1"][bname]
                    f1 = modes["no_entities"]["per_beh_f1"][bname]
                    f2 = modes["no_entities_all"]["per_beh_f1"][bname]
                    print(f"      {bname:16s}: {f0:.3f} -> {f1:.3f} ({f1 - f0:+.3f}) -> {f2:.3f} ({f2 - f0:+.3f})")

    print("\n" + "=" * 88)
    print("4. PER-GAMEMODE BREAKDOWN")
    print("=" * 88)
    for gm_id in sorted(np.unique(res["gamemode"]).tolist()):
        mask = res["gamemode"] == gm_id
        dk = dists_k[mask]
        t1 = np.linalg.norm(top1_pred[mask] - gt[mask], axis=-1)
        print(
            f"  {GAMEMODE_NAMES.get(gm_id, str(gm_id)):14s} (N={mask.sum():6,d}): "
            f"minADE6@1s={dk[:, :, :10].mean(axis=-1).min(axis=-1).mean():.3f} | "
            f"minADE6@5s={dk.mean(axis=-1).min(axis=-1).mean():.3f} | "
            f"top1ADE@1s={t1[:, :10].mean():.3f} | top1ADE@5s={t1.mean():.3f}"
        )

    if res["beh_prob"] is not None:
        print("\n" + "=" * 88)
        print("5. PvP BEHAVIOR HEAD BREAKDOWN")
        print("=" * 88)
        bg = res["beh_gt"]
        bp = res["beh_prob"] >= 0.5
        beh_names = BEHAVIOR_NAMES_V2 if bg.shape[1] == len(BEHAVIOR_NAMES_V2) else BEHAVIOR_NAMES
        for i, name in enumerate(beh_names[: bg.shape[1]]):
            tp = np.sum(bp[:, i] & (bg[:, i] > 0.5))
            fp = np.sum(bp[:, i] & (bg[:, i] <= 0.5))
            fn = np.sum((~bp[:, i]) & (bg[:, i] > 0.5))
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = 2 * prec * rec / max(1e-8, prec + rec)
            print(f"  {name:16s}: pos_rate={bg[:, i].mean()*100:5.1f}% | P={prec:.3f} R={rec:.3f} F1={f1:.3f}")

    print("\n" + "=" * 88)
    print("6. UNCERTAINTY CALIBRATION (Top-1 Mode sigma vs actual L2 error)")
    print("=" * 88)
    top1_err = np.linalg.norm(top1_pred - gt, axis=-1)           # [N, 22]
    top1_sig_norm = np.linalg.norm(top1_sigma, axis=-1)          # [N, 22]
    for idx, label in [(4, "0.5 s"), (9, "1.0 s"), (17, "3.0 s"), (21, "5.0 s")]:
        corr = float(np.corrcoef(top1_sig_norm[:, idx], top1_err[:, idx])[0, 1])
        print(
            f"  @{label}: mean_err={top1_err[:, idx].mean():.3f} bl | "
            f"mean_sigma={top1_sig_norm[:, idx].mean():.3f} bl | corr(sigma, err)={corr:.3f}"
        )

    # ========================================================================
    # 7. RAY-HITBOX HIT-RATE METRIC (0.6 x 1.6 x 0.6 hitbox)
    # ========================================================================
    print("\n" + "=" * 88)
    print("7. RAY-HITBOX HIT PROBABILITY (Hitbox = 0.6 x 1.6 x 0.6, aiming at predicted center)")
    print("=" * 88)
    key_indices = [0, 1, 2, 4, 6, 9, 11, 13, 17, 21]  # 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0 s

    ray_configs = [
        ("Ray [1, 0, 0] (seitlich)", [(1.0, 0.0, 0.0)]),
        ("Ray [0, 0, 1] (vorne/hinten)", [(0.0, 0.0, 1.0)]),
        ("Ray [0.71, 0, 0.71] (45 deg)", [(0.7071, 0.0, 0.7071)]),
        ("Ray [0.98, -0.20, 0] (Bogen)", [(0.9806, -0.1961, 0.0)]),
        (
            "360-deg Horizontal Avg (12 dirs)",
            [(math.cos(a), 0.0, math.sin(a)) for a in np.linspace(0, math.pi, 12, endpoint=False)],
        ),
    ]

    # Pre-build torch tensors for fast Ray-projected aim selection (MTR RayOpt)
    trajs_th = torch.from_numpy(trajs)
    sigmas_th = torch.from_numpy(sigmas)
    rhos_th = torch.from_numpy(res["rhos"])
    logits_th = torch.from_numpy(res["mode_logits"])

    for ray_label, dirs in ray_configs:
        print(f"\n--- {ray_label} ---")
        header = f"{'Horizon':>8s} | {'ZeroMove':>9s} | {'ConstVel':>9s} | {'MTR Mix':>9s} | {'MTR Top1':>9s} | {'MTR RayOpt':>10s} | {'MTR BestK':>9s}"
        print(header)
        print("-" * len(header))
        for t_idx in key_indices:
            t_sec = FUTURE_DT_SEC[t_idx]
            gt_t = gt[:, t_idx, :]
            rates = []
            for pred_t in (zero_pred[:, t_idx], cv_pred[:, t_idx], mix_pred[:, t_idx], top1_pred[:, t_idx]):
                r_sum = 0.0
                for rd in dirs:
                    r_sum += ray_hits_hitbox_np(gt_t, pred_t, rd).mean()
                rates.append(100.0 * r_sum / len(dirs))
            # Ray-projected optimal aim selection using bivariate (sigma, rho_xz)
            r_opt = 0.0
            for rd in dirs:
                aim_t, _ = select_best_aim_for_ray(
                    trajs_th, sigmas_th, rhos_th, logits_th, torch.tensor(rd, dtype=torch.float32), t_idx
                )
                r_opt += ray_hits_hitbox_np(gt_t, aim_t.numpy(), rd).mean()
            rates.append(100.0 * r_opt / len(dirs))
            # Best-of-K: hit if ANY of the K modes hits
            r_bk = 0.0
            for rd in dirs:
                hits_k = ray_hits_hitbox_np(gt_t[:, None, :], trajs[:, :, t_idx, :], rd)  # [N, K]
                r_bk += hits_k.any(axis=-1).mean()
            rates.append(100.0 * r_bk / len(dirs))
            print(
                f"{t_sec:6.2f} s | {rates[0]:8.1f}% | {rates[1]:8.1f}% | "
                f"{rates[2]:8.1f}% | {rates[3]:8.1f}% | {rates[4]:9.1f}% | {rates[5]:8.1f}%"
            )

    # Confidence-filtered shot precision for Ray [1, 0, 0] at 0.5s and 1.0s
    print("\n--- Confidence-Filtered Ray [1, 0, 0] Hit Rate (MTR Top-1, filter by sigma) ---")
    for t_idx, label in [(4, "0.5 s"), (9, "1.0 s")]:
        hits = ray_hits_hitbox_np(gt[:, t_idx], top1_pred[:, t_idx], (1.0, 0.0, 0.0))
        sig_t = np.linalg.norm(top1_sigma[:, t_idx], axis=-1)
        print(f"  Horizon {label} (unfiltered = {hits.mean()*100:.1f}%):")
        for pct in (100, 75, 50, 25, 10):
            thresh = np.percentile(sig_t, pct)
            sel = sig_t <= thresh
            print(f"    Most confident {pct:3d}% (sigma <= {thresh:.2f}): hit rate = {hits[sel].mean()*100:5.1f}%")


# ============================================================================
# Standalone Interactive HTML Viewer Generator
# ============================================================================

def export_interactive_html(
    model: MTRPlayerPredictor,
    test_ds: MTRDataset,
    device: torch.device,
    html_path: str,
    num_samples: int = 60,
):
    """Export diverse test cases into a standalone interactive HTML5 Canvas viewer."""
    rng = np.random.default_rng(42)
    # Sample evenly across all shards so PvP, SkyWars, MurderMystery are all represented
    idxs = np.linspace(0, len(test_ds) - 1, num_samples, dtype=int)

    cases = []
    with torch.no_grad():
        for idx in idxs:
            item = test_ds[int(idx)]
            batch = {k: v.unsqueeze(0) for k, v in item.items()}
            out = forward_mtr_batch(model, batch, device)

            gt = item["future_traj"].numpy()                              # [22, 3]
            probs = F.softmax(out["mode_logits"][0], dim=-1).cpu().numpy()  # [6]
            layer_trajs = [lt[0].cpu().numpy() for lt in out["layer_trajs"]]  # 3 x [6, 22, 3]
            sigmas = out["sigmas"][0].cpu().numpy()                       # [6, 22, 3]
            if out.get("behavior_probs") is not None:
                beh_prob = out["behavior_probs"][0].cpu().numpy()
            elif out.get("behavior_logits") is not None:
                beh_prob = torch.sigmoid(out["behavior_logits"][0]).cpu().numpy()
            else:
                beh_prob = [0] * model.cfg.num_behaviors
            beh_gt = item["behavior_labels"].numpy()

            # Valid history points
            t_mask = item["target_mask"].numpy()
            hist_xyz = item["target_cont"].numpy()[~t_mask, :3]           # [H, 3]
            v0 = item["target_cont"].numpy()[-1, 3:6]

            # Valid entities
            e_mask = item["entity_mask"].numpy()
            e_pos = item["entity_pos_t0"].numpy()[~e_mask]
            e_vel = item["entity_feats"].numpy()[~e_mask, -1, 3:6]
            e_typ = item["entity_types"].numpy()[~e_mask]

            # Metrics for quick dropdown summary
            final_t = layer_trajs[-1]
            dk = np.linalg.norm(final_t - gt[None, :, :], axis=-1)
            min_ade_1s = float(dk[:, :10].mean(axis=-1).min())
            min_ade_5s = float(dk.mean(axis=-1).min())
            top1_i = int(probs.argmax())
            hit_05 = bool(ray_hits_hitbox_np(gt[4], final_t[top1_i, 4], (1.0, 0.0, 0.0)))

            cases.append({
                "idx": int(idx),
                "gamemode": GAMEMODE_NAMES.get(int(item["gamemode"].item()), str(int(item["gamemode"].item()))),
                "min_ade_1s": round(min_ade_1s, 3),
                "min_ade_5s": round(min_ade_5s, 3),
                "hit_05": hit_05,
                "floor_map": np.round(item["floor_map"].numpy(), 2).tolist(),
                "poi_map": item["poi_map"].numpy().tolist(),
                "hist_xyz": np.round(hist_xyz, 2).tolist(),
                "v0": np.round(v0, 2).tolist(),
                "entities": [
                    {"pos": np.round(p, 2).tolist(), "vel": np.round(v, 2).tolist(), "type": int(tp)}
                    for p, v, tp in zip(e_pos, e_vel, e_typ)
                ],
                "gt": np.round(gt, 3).tolist(),
                "anchors": np.round(model.anchors.cpu().numpy(), 3).tolist(),
                "layers": [np.round(lt, 3).tolist() for lt in layer_trajs],
                "sigmas": np.round(sigmas, 3).tolist(),
                "probs": [round(float(p), 4) for p in probs],
                "beh_prob": [round(float(p), 3) for p in beh_prob],
                "beh_gt": [int(x) for x in beh_gt],
            })

    beh_names = BEHAVIOR_NAMES_V2 if model.cfg.num_behaviors == len(BEHAVIOR_NAMES_V2) else BEHAVIOR_NAMES
    payload = {
        "future_dt": [round(float(x), 2) for x in FUTURE_DT_SEC],
        "behavior_names": list(beh_names[: model.cfg.num_behaviors]),
        "cases": cases,
    }

    html = _build_viewer_html(json.dumps(payload))
    Path(html_path).write_text(html, encoding="utf-8")
    print(f"\nSaved interactive MTR viewer ({len(cases)} cases) -> {html_path}")


def _build_viewer_html(data_json: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="UTF-8">
<title>Enshuu-Neo MTR Predictor — Interactive Viewer</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; }}
  header {{ padding: 12px 20px; background: #1e293b; border-bottom: 1px solid #334155; display: flex; flex-wrap: wrap; gap: 14px; align-items: center; }}
  header h1 {{ margin: 0; font-size: 16px; color: #38bdf8; }}
  select, button, input[type=range] {{ background: #0f172a; color: #e2e8f0; border: 1px solid #475569; border-radius: 6px; padding: 5px 10px; font-size: 13px; }}
  button:hover {{ background: #334155; cursor: pointer; }}
  .ctrl {{ display: flex; align-items: center; gap: 6px; font-size: 13px; }}
  .grid {{ display: grid; grid-template-columns: 1.45fr 1fr; gap: 14px; padding: 14px; max-width: 1500px; margin: 0 auto; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 12px; }}
  .card h2 {{ margin: 0 0 8px 0; font-size: 14px; color: #94a3b8; display: flex; justify-content: space-between; }}
  canvas {{ width: 100%; background: #0b1120; border-radius: 8px; display: block; }}
  .row {{ display: flex; flex-direction: column; gap: 14px; }}
  .badge {{ padding: 2px 8px; border-radius: 999px; font-weight: 700; font-size: 12px; }}
  .hit {{ background: #166534; color: #86efac; }}
  .miss {{ background: #7f1d1d; color: #fca5a5; }}
  .bar-row {{ display: grid; grid-template-columns: 115px 1fr 48px 36px; gap: 8px; align-items: center; font-size: 12px; margin: 5px 0; }}
  .bar-bg {{ height: 12px; background: #0f172a; border-radius: 6px; overflow: hidden; }}
  .bar-fill {{ height: 100%; background: #38bdf8; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 12px; font-size: 12px; margin-top: 8px; color: #cbd5e1; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }}
  .mode-table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 6px; }}
  .mode-table th, .mode-table td {{ padding: 4px 6px; border-bottom: 1px solid #334155; text-align: right; }}
  .mode-table th:first-child, .mode-table td:first-child {{ text-align: left; }}
</style>
</head>
<body>
<header>
  <h1>Enshuu-Neo MTR Viewer</h1>
  <div class="ctrl">
    <button id="prevBtn">&larr;</button>
    <select id="caseSelect"></select>
    <button id="nextBtn">&rarr;</button>
  </div>
  <div class="ctrl">
    <label>Decoder:</label>
    <select id="stageSelect">
      <option value="0">k-Means Anchors</option>
      <option value="1">Layer 1</option>
      <option value="2">Layer 2</option>
      <option value="3" selected>Layer 3 (Final)</option>
    </select>
  </div>
  <div class="ctrl">
    <label>Horizon: <strong id="horizonVal">0.50 s</strong></label>
    <input id="horizonSlider" type="range" min="0" max="21" value="4">
  </div>
  <div class="ctrl">
    <label>Ray:</label>
    <select id="raySelect">
      <option value="1,0,0">[1, 0, 0] seitlich</option>
      <option value="0,0,1">[0, 0, 1] vorne/hinten</option>
      <option value="0.7071,0,0.7071">[0.71, 0, 0.71] 45&deg;</option>
    </select>
  </div>
  <div class="ctrl">
    <label><input type="checkbox" id="showSigma" checked> 1-&sigma; Ellipsen</label>
  </div>
</header>

<div class="grid">
  <div class="card">
    <h2>
      <span>Top-Down BEV (X rechts, +Z Blickrichtung oben)</span>
      <span id="hitBadge" class="badge"></span>
    </h2>
    <canvas id="bevCanvas" width="760" height="700"></canvas>
    <div class="legend">
      <span><span class="dot" style="background:#22c55e"></span>Ground Truth (+5s)</span>
      <span><span class="dot" style="background:#f59e0b"></span>Historie (-15s..0)</span>
      <span><span class="dot" style="background:#ef4444"></span>Andere Spieler</span>
      <span><span class="dot" style="background:#38bdf8"></span>Top-1 Mode</span>
      <span><span class="dot" style="background:#a78bfa"></span>Weitere Modes (&pi;<sub>k</sub>)</span>
      <span><span class="dot" style="background:#f43f5e"></span>Ray &amp; 0.6&times;0.6 Hitbox</span>
    </div>
  </div>

  <div class="row">
    <div class="card">
      <h2><span>Seitenansicht (Z vs. Y, Hitbox 1.6 hoch)</span><span id="metricsSpan"></span></h2>
      <canvas id="sideCanvas" width="520" height="240"></canvas>
    </div>

    <div class="card">
      <h2><span>Modes (&pi;<sub>k</sub> &amp; Fehler)</span></h2>
      <table class="mode-table" id="modeTable"></table>
    </div>

    <div class="card">
      <h2><span>PvP Behavior Head (Prognose vs. GT)</span></h2>
      <div id="behBars"></div>
    </div>
  </div>
</div>

<script>
const DATA = {data_json};
const MODE_COLORS = ["#38bdf8", "#a78bfa", "#f472b6", "#34d399", "#fbbf24", "#fb923c", "#2dd4bf", "#e879f9", "#818cf8", "#f87171"];

const caseSelect = document.getElementById("caseSelect");
const stageSelect = document.getElementById("stageSelect");
const horizonSlider = document.getElementById("horizonSlider");
const horizonVal = document.getElementById("horizonVal");
const raySelect = document.getElementById("raySelect");
const showSigma = document.getElementById("showSigma");
const hitBadge = document.getElementById("hitBadge");
const metricsSpan = document.getElementById("metricsSpan");

DATA.cases.forEach((c, i) => {{
  const opt = document.createElement("option");
  opt.value = i;
  opt.textContent = `#${{i}} [${{c.gamemode}}] minADE@1s=${{c.min_ade_1s}} | @5s=${{c.min_ade_5s}} | @0.5s ${{c.hit_05 ? "HIT" : "MISS"}}`;
  caseSelect.appendChild(opt);
}});

function rayHitsHitbox(gt, pred, dir) {{
  const norm = Math.hypot(dir[0], dir[1], dir[2]);
  const r = [dir[0]/norm, dir[1]/norm, dir[2]/norm];
  const d = [gt[0]-pred[0], gt[1]-pred[1], gt[2]-pred[2]];
  const h = [0.3, 0.8, 0.3];
  let tmin = -Infinity, tmax = Infinity;
  for (let a = 0; a < 3; a++) {{
    if (Math.abs(r[a]) < 1e-9) {{
      if (Math.abs(d[a]) > h[a]) return false;
    }} else {{
      const t1 = (d[a] - h[a]) / r[a];
      const t2 = (d[a] + h[a]) / r[a];
      tmin = Math.max(tmin, Math.min(t1, t2));
      tmax = Math.min(tmax, Math.max(t1, t2));
    }}
  }}
  return tmin <= tmax;
}}

function render() {{
  const c = DATA.cases[parseInt(caseSelect.value)];
  const stage = parseInt(stageSelect.value);
  const tIdx = parseInt(horizonSlider.value);
  const tSec = DATA.future_dt[tIdx];
  horizonVal.textContent = tSec.toFixed(2) + " s";
  const rayDir = raySelect.value.split(",").map(Number);

  const trajs = stage === 0 ? c.anchors : c.layers[stage - 1];
  const top1Idx = c.probs.indexOf(Math.max(...c.probs));
  const gtPt = c.gt[tIdx];
  const predPt = trajs[top1Idx][tIdx];
  const isHit = rayHitsHitbox(gtPt, predPt, rayDir);

  hitBadge.textContent = `Top-1 @ ${{tSec.toFixed(2)}}s: ${{isHit ? "HIT" : "MISS"}}`;
  hitBadge.className = "badge " + (isHit ? "hit" : "miss");
  const errNow = Math.hypot(gtPt[0]-predPt[0], gtPt[1]-predPt[1], gtPt[2]-predPt[2]);
  metricsSpan.textContent = `Top-1 L2 @ ${{tSec.toFixed(2)}}s: ${{errNow.toFixed(2)}} bl`;

  drawBEV(c, trajs, top1Idx, tIdx, rayDir, isHit);
  drawSide(c, trajs, top1Idx, tIdx);
  drawModeTable(c, trajs, top1Idx, tIdx);
  drawBehaviors(c);
}}

function drawBEV(c, trajs, top1Idx, tIdx, rayDir, isHit) {{
  const cv = document.getElementById("bevCanvas");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);

  // Auto-scale to cover at least [-12, 12] or full trajectory
  let maxR = 12.0;
  c.gt.forEach(p => {{ maxR = Math.max(maxR, Math.abs(p[0])+2, Math.abs(p[2])+2); }});
  trajs[top1Idx].forEach(p => {{ maxR = Math.max(maxR, Math.abs(p[0])+2, Math.abs(p[2])+2); }});
  maxR = Math.min(maxR, 32.0);

  const scale = Math.min(W, H) / (2 * maxR);
  const cx = W / 2, cy = H / 2;
  const toX = x => cx + x * scale;
  const toY = z => cy - z * scale; // +Z forward is UP

  // 1. 15x15 floor_map heatmap
  for (let zi = 0; zi < 15; zi++) {{
    for (let xi = 0; xi < 15; xi++) {{
      const wx = xi - 7;
      const wz = zi - 7;
      const fy = c.floor_map[zi][xi];
      let fill = "#1e293b";
      if (fy <= -4.0) fill = "rgba(239, 68, 68, 0.30)";       // drop hazard
      else if (fy > 0.5) fill = "rgba(148, 163, 184, 0.45)";  // wall/step up
      else {{
        const v = Math.max(0, Math.min(1, (fy + 4.0) / 5.0));
        fill = `rgba(30, 58, 95, ${{0.2 + 0.35 * v}})`;
      }}
      ctx.fillStyle = fill;
      ctx.fillRect(toX(wx - 0.5), toY(wz + 0.5), scale, scale);
      if (c.poi_map[zi][xi] === 19) {{
        ctx.fillStyle = "rgba(239, 68, 68, 0.5)";
        ctx.fillRect(toX(wx - 0.3), toY(wz + 0.3), scale*0.6, scale*0.6);
      }}
    }}
  }}

  // Grid lines every 5 blocks
  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
  for (let g = -30; g <= 30; g += 5) {{
    ctx.beginPath(); ctx.moveTo(toX(g), 0); ctx.lineTo(toX(g), H); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, toY(g)); ctx.lineTo(W, toY(g)); ctx.stroke();
  }}
  ctx.strokeStyle = "#334155";
  ctx.beginPath(); ctx.moveTo(cx, 0); ctx.lineTo(cx, H); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(0, cy); ctx.lineTo(W, cy); ctx.stroke();

  // 2. Other entities
  c.entities.forEach(e => {{
    ctx.fillStyle = e.type === 1 ? "#ef4444" : "#facc15";
    ctx.beginPath();
    ctx.arc(toX(e.pos[0]), toY(e.pos[2]), 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = ctx.fillStyle;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(toX(e.pos[0]), toY(e.pos[2]));
    ctx.lineTo(toX(e.pos[0] + e.vel[0]*0.3), toY(e.pos[2] + e.vel[2]*0.3));
    ctx.stroke();
  }});

  // 3. Target History
  ctx.strokeStyle = "#f59e0b";
  ctx.lineWidth = 2;
  ctx.beginPath();
  c.hist_xyz.forEach((p, i) => {{
    if (i === 0) ctx.moveTo(toX(p[0]), toY(p[2]));
    else ctx.lineTo(toX(p[0]), toY(p[2]));
  }});
  ctx.stroke();

  // 4. All 6 Predicted Modes
  trajs.forEach((tr, k) => {{
    const isTop = k === top1Idx;
    const prob = c.probs[k];
    ctx.strokeStyle = isTop ? "#38bdf8" : MODE_COLORS[k % MODE_COLORS.length];
    ctx.globalAlpha = isTop ? 1.0 : Math.max(0.22, Math.min(0.85, prob * 2.2));
    ctx.lineWidth = isTop ? 3.2 : 1.8;
    ctx.beginPath();
    ctx.moveTo(toX(0), toY(0));
    tr.forEach(p => ctx.lineTo(toX(p[0]), toY(p[2])));
    ctx.stroke();

    if (showSigma.checked && isTop) {{
      const p = tr[tIdx], s = c.sigmas[k][tIdx];
      ctx.beginPath();
      ctx.ellipse(toX(p[0]), toY(p[2]), Math.max(2, s[0]*scale), Math.max(2, s[2]*scale), 0, 0, Math.PI*2);
      ctx.fillStyle = "rgba(56, 189, 248, 0.18)";
      ctx.fill();
      ctx.stroke();
    }}
    ctx.globalAlpha = 1.0;
  }});

  // 5. Ground Truth Trajectory
  ctx.strokeStyle = "#22c55e";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(toX(0), toY(0));
  c.gt.forEach(p => ctx.lineTo(toX(p[0]), toY(p[2])));
  ctx.stroke();

  // 6. Ray + 0.6x0.6 Hitbox at selected horizon
  const gtPt = c.gt[tIdx], predPt = trajs[top1Idx][tIdx];
  ctx.strokeStyle = isHit ? "#4ade80" : "#f43f5e";
  ctx.lineWidth = 2;
  ctx.setLineDash([6, 4]);
  ctx.beginPath();
  ctx.moveTo(toX(predPt[0] - rayDir[0]*40), toY(predPt[2] - rayDir[2]*40));
  ctx.lineTo(toX(predPt[0] + rayDir[0]*40), toY(predPt[2] + rayDir[2]*40));
  ctx.stroke();
  ctx.setLineDash([]);

  // GT 0.6 x 0.6 hitbox
  ctx.fillStyle = isHit ? "rgba(74, 222, 128, 0.35)" : "rgba(244, 63, 94, 0.35)";
  ctx.strokeStyle = isHit ? "#4ade80" : "#f43f5e";
  ctx.lineWidth = 2;
  ctx.fillRect(toX(gtPt[0]-0.3), toY(gtPt[2]+0.3), 0.6*scale, 0.6*scale);
  ctx.strokeRect(toX(gtPt[0]-0.3), toY(gtPt[2]+0.3), 0.6*scale, 0.6*scale);

  // Predicted aim point
  ctx.fillStyle = "#38bdf8";
  ctx.beginPath(); ctx.arc(toX(predPt[0]), toY(predPt[2]), 5, 0, Math.PI*2); ctx.fill();

  // Target at t_0
  ctx.fillStyle = "#ffffff";
  ctx.beginPath(); ctx.arc(toX(0), toY(0), 5, 0, Math.PI*2); ctx.fill();
}}

function drawSide(c, trajs, top1Idx, tIdx) {{
  const cv = document.getElementById("sideCanvas");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);

  const zMin = -10, zMax = 26, yMin = -6, yMax = 6;
  const toX = z => ((z - zMin) / (zMax - zMin)) * W;
  const toY = y => H - ((y - yMin) / (yMax - yMin)) * H;

  ctx.strokeStyle = "#334155";
  ctx.beginPath(); ctx.moveTo(0, toY(0)); ctx.lineTo(W, toY(0)); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(toX(0), 0); ctx.lineTo(toX(0), H); ctx.stroke();

  // GT
  ctx.strokeStyle = "#22c55e"; ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.moveTo(toX(0), toY(0));
  c.gt.forEach(p => ctx.lineTo(toX(p[2]), toY(p[1])));
  ctx.stroke();

  // Top-1
  ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.moveTo(toX(0), toY(0));
  trajs[top1Idx].forEach(p => ctx.lineTo(toX(p[2]), toY(p[1])));
  ctx.stroke();

  // GT vertical hitbox (0.6 x 1.6)
  const gp = c.gt[tIdx], pp = trajs[top1Idx][tIdx];
  ctx.strokeStyle = "#4ade80"; ctx.lineWidth = 2;
  ctx.strokeRect(toX(gp[2]-0.3), toY(gp[1]+1.6), toX(gp[2]+0.3)-toX(gp[2]-0.3), toY(gp[1])-toY(gp[1]+1.6));
  ctx.fillStyle = "#38bdf8";
  ctx.beginPath(); ctx.arc(toX(pp[2]), toY(pp[1]+0.8), 4.5, 0, Math.PI*2); ctx.fill();
}}

function drawModeTable(c, trajs, top1Idx, tIdx) {{
  let html = "<tr><th>Mode</th><th>&pi;<sub>k</sub></th><th>ADE@1s</th><th>ADE@5s</th><th>L2 @ t</th></tr>";
  const order = c.probs.map((p, k) => [p, k]).sort((a, b) => b[0] - a[0]);
  order.forEach(([p, k]) => {{
    const tr = trajs[k];
    let a1 = 0, a5 = 0;
    for (let i = 0; i < 22; i++) {{
      const d = Math.hypot(tr[i][0]-c.gt[i][0], tr[i][1]-c.gt[i][1], tr[i][2]-c.gt[i][2]);
      a5 += d;
      if (i < 10) a1 += d;
    }}
    const dt = Math.hypot(tr[tIdx][0]-c.gt[tIdx][0], tr[tIdx][1]-c.gt[tIdx][1], tr[tIdx][2]-c.gt[tIdx][2]);
    const bold = k === top1Idx ? "style='color:#38bdf8;font-weight:700'" : "";
    html += `<tr ${{bold}}><td>Mode ${{k}}</td><td>${{(p*100).toFixed(1)}}%</td><td>${{(a1/10).toFixed(2)}}</td><td>${{(a5/22).toFixed(2)}}</td><td>${{dt.toFixed(2)}}</td></tr>`;
  }});
  document.getElementById("modeTable").innerHTML = html;
}}

function drawBehaviors(c) {{
  let html = "";
  DATA.behavior_names.forEach((name, i) => {{
    const p = c.beh_prob[i], gt = c.beh_gt[i];
    html += `<div class="bar-row">
      <span>${{name}}</span>
      <div class="bar-bg"><div class="bar-fill" style="width:${{(p*100).toFixed(1)}}%"></div></div>
      <span>${{(p*100).toFixed(0)}}%</span>
      <span class="badge ${{gt ? 'hit' : 'miss'}}">${{gt ? 'JA' : 'nein'}}</span>
    </div>`;
  }});
  document.getElementById("behBars").innerHTML = html;
}}

caseSelect.addEventListener("change", render);
stageSelect.addEventListener("change", render);
horizonSlider.addEventListener("input", render);
raySelect.addEventListener("change", render);
showSigma.addEventListener("change", render);
document.getElementById("prevBtn").onclick = () => {{ caseSelect.selectedIndex = Math.max(0, caseSelect.selectedIndex - 1); render(); }};
document.getElementById("nextBtn").onclick = () => {{ caseSelect.selectedIndex = Math.min(DATA.cases.length - 1, caseSelect.selectedIndex + 1); render(); }};
render();
</script>
</body>
</html>"""


def main():
    parser = argparse.ArgumentParser(description="Evaluate MTR model, Ray-Hitbox metric & build HTML viewer")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--test-data", type=str, required=True)
    parser.add_argument("--html", type=str, default="./mtr_viewer.html")
    parser.add_argument("--num-vis", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model_from_checkpoint(args.checkpoint, device)
    print(f"Loaded checkpoint {args.checkpoint} (epoch {ckpt.get('epoch', '?')}) on {device}")

    test_ds = MTRDataset(args.test_data, augment_x_flip=False)
    res = run_full_eval(model, test_ds, device, batch_size=args.batch_size)
    ablation = run_modality_ablation(model, test_ds, device)
    print_evaluation_report(res, ablation)

    if args.html:
        export_interactive_html(model, test_ds, device, args.html, num_samples=args.num_vis)


if __name__ == "__main__":
    main()
