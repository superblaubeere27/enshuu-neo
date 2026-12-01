"""
Training & Evaluation Loop — Enshuu-Neo MTR Player Predictor

Implements new_spec.md §6 & §8:
  - MTRDataset with on-the-fly X-axis mirror augmentation (p = 0.5)
  - Automatic k-Means anchor loading (or fitting if missing)
  - Deep Supervision across all 3 MTR decoder layers (weights 0.25, 0.5, 1.0)
  - Soft-to-Hard WTA (Min-of-K) trajectory loss + Mode Cross-Entropy + Focal Behavior Loss
  - Full validation metrics:
      * minADE6@1s, minFDE6@1s, minADE6@5s, minFDE6@5s
      * top1_ADE@1s, top1_FDE@1s, top1_ADE@5s, top1_FDE@5s
      * Mode calibration: multi-class Brier score, top-1 winner accuracy, pi entropy
      * Behavior macro & per-class F1

Usage:
  python train.py --train-data ./processed_mtr/train \
                  --test-data ./processed_mtr/test \
                  --anchors ./processed_mtr/anchors.npy \
                  --output ./checkpoints_mtr
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from data_pipeline import (
    BEHAVIOR_NAMES,
    BEHAVIOR_NAMES_V2,
    ENTITY_NUM_TYPES_V2,
    HISTORY_DT_SEC,
    ITEM_NUM_CLASSES_V2,
    POI_NUM_CLASSES_V2,
    VOXEL_NUM_CLASSES_V2,
    compute_anchor_sample_weights,
    compute_kmeans_anchors,
    detect_bridging_mask_v2,
)
from model import MTRConfig, MTRPlayerPredictor, get_mtr_config, mtr_loss


# Waypoint index for t = +1.0 s (index 9 in FUTURE_OFFSETS_TICKS: 2,4,...,20)
IDX_1S = 9


# ============================================================================
# Dataset with X-Axis Mirror Augmentation
# ============================================================================

def apply_x_flip_numpy(sample: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """
    Exact left <-> right mirror augmentation across the X axis:
      - Negate x, vx, sin(rel_yaw) in target_cont; mirror sub_x -> (1 - sub_x) % 1
      - Negate x, vx, sin(rel_yaw) in entity_feats and x in entity_pos_t0
      - Flip X-axis (axis -1) of floor_map, ceil_map, poi_map, bev_flags, voxel_grid
      - Negate x in future_traj
      - Behavior labels (jump, strafe_flip, block_place, attack_swing, use_item, retreat) are symmetric.
    """
    tc = sample["target_cont"].copy()
    valid_t = ~sample["target_mask"]
    tc[valid_t, 0] = -tc[valid_t, 0]   # rel_x
    tc[valid_t, 3] = -tc[valid_t, 3]   # vx
    tc[valid_t, 6] = -tc[valid_t, 6]   # sin(rel_yaw)
    sub_x_idx = tc.shape[-1] - 3
    tc[valid_t, sub_x_idx] = np.mod(1.0 - tc[valid_t, sub_x_idx], 1.0)  # sub_x

    ef = sample["entity_feats"].copy()
    ef[..., 0] = -ef[..., 0]   # rel_x
    ef[..., 3] = -ef[..., 3]   # vx
    ef[..., 6] = -ef[..., 6]   # sin(rel_yaw)

    ep = sample["entity_pos_t0"].copy()
    ep[..., 0] = -ep[..., 0]

    ft = sample["future_traj"].copy()
    ft[..., 0] = -ft[..., 0]

    out = {
        **sample,
        "target_cont": tc,
        "entity_feats": ef,
        "entity_pos_t0": ep,
        "floor_map": np.ascontiguousarray(sample["floor_map"][..., ::-1]),
        "ceil_map": np.ascontiguousarray(sample["ceil_map"][..., ::-1]),
        "poi_map": np.ascontiguousarray(sample["poi_map"][..., ::-1]),
        "future_traj": ft,
    }
    if "bev_flags" in sample and sample["bev_flags"] is not None:
        out["bev_flags"] = np.ascontiguousarray(sample["bev_flags"][..., ::-1])
    if "voxel_grid" in sample and sample["voxel_grid"] is not None:
        out["voxel_grid"] = np.ascontiguousarray(sample["voxel_grid"][..., ::-1])
    if "ego_ray_dir" in sample and sample["ego_ray_dir"] is not None:
        er = sample["ego_ray_dir"].copy()
        er[0] = -er[0]
        out["ego_ray_dir"] = er
    return out


class MTRDataset(Dataset):
    """Loads sharded MTR NPZ files produced by data_pipeline.py (supports v1 & v2)."""

    def __init__(self, npz_dir: str, augment_x_flip: bool = False):
        self.npz_dir = npz_dir
        self.augment_x_flip = augment_x_flip

        shard_paths = sorted(
            Path(npz_dir).glob("shard_*.npz"),
            key=lambda p: int(p.stem.split("_")[1]),
        )
        if not shard_paths:
            raise FileNotFoundError(f"No shard_*.npz files found in {npz_dir}")

        self.shards: List[Dict[str, object]] = []
        self.index_map: List[Tuple[int, int]] = []

        for s_idx, sp in enumerate(shard_paths):
            raw = np.load(sp)
            n = len(raw["future_traj"])
            gm_raw = raw["gamemode"]
            if gm_raw.ndim == 0:
                gm_arr = np.full(n, int(gm_raw), dtype=np.int8)
            else:
                gm_arr = gm_raw.astype(np.int8)

            schema_ver = (
                int(raw["schema_version"])
                if "schema_version" in raw
                else (2 if raw["target_cont"].shape[-1] >= 23 else 1)
            )
            shard = {
                "target_cont": raw["target_cont"],
                "target_main_hand": raw["target_main_hand"],
                "target_off_hand": raw["target_off_hand"],
                "target_mask": raw["target_mask"],
                "entity_feats": raw["entity_feats"],
                "entity_types": raw["entity_types"],
                "entity_pos_t0": raw["entity_pos_t0"],
                "entity_mask": raw["entity_mask"],
                "entity_main_hand": raw["entity_main_hand"] if "entity_main_hand" in raw else None,
                "floor_map": raw["floor_map"],
                "ceil_map": raw["ceil_map"],
                "poi_map": raw["poi_map"],
                "bev_flags": raw["bev_flags"] if "bev_flags" in raw else None,
                "future_traj": raw["future_traj"],
                "behavior_labels": raw["behavior_labels"],
                "history_dt_sec": raw["history_dt_sec"] if "history_dt_sec" in raw else HISTORY_DT_SEC,
                "gamemode": gm_arr,
                "schema_version": schema_ver,
                "voxel_grid": raw["voxel_grid"] if "voxel_grid" in raw else None,
                "ego_ray_dir": raw["ego_ray_dir"] if "ego_ray_dir" in raw else None,
                "is_bridging": (
                    detect_bridging_mask_v2(
                        raw["target_cont"], raw["target_main_hand"], raw["floor_map"], raw["future_traj"]
                    )
                    if schema_ver >= 2
                    else np.zeros(n, dtype=bool)
                ),
            }
            self.shards.append(shard)
            for local_i in range(n):
                self.index_map.append((s_idx, local_i))

        print(f"Loaded MTRDataset from {npz_dir}: {len(self.index_map):,} samples ({len(shard_paths)} shard(s))")

    def __len__(self) -> int:
        return len(self.index_map)

    def get_all_future_trajs(self) -> np.ndarray:
        return np.concatenate([s["future_traj"] for s in self.shards], axis=0)

    def get_gamemode_sample_weights(self) -> torch.Tensor:
        """Inverse-sqrt gamemode weights so rare modes (SkyWars, MurderMystery) aren't drowned out."""
        gms = np.array(
            [int(self.shards[s_idx]["gamemode"][local_i]) for s_idx, local_i in self.index_map],
            dtype=np.int64,
        )
        uniq, counts = np.unique(gms, return_counts=True)
        w_map = {int(u): 1.0 / math.sqrt(float(c)) for u, c in zip(uniq, counts)}
        weights = np.array([w_map[int(g)] for g in gms], dtype=np.float64)
        return torch.from_numpy(weights)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s_idx, local_i = self.index_map[idx]
        s = self.shards[s_idx]
        sample = {
            "target_cont": s["target_cont"][local_i],
            "target_main_hand": s["target_main_hand"][local_i],
            "target_off_hand": s["target_off_hand"][local_i],
            "target_mask": s["target_mask"][local_i],
            "entity_feats": s["entity_feats"][local_i],
            "entity_types": s["entity_types"][local_i],
            "entity_pos_t0": s["entity_pos_t0"][local_i],
            "entity_mask": s["entity_mask"][local_i],
            "floor_map": s["floor_map"][local_i],
            "ceil_map": s["ceil_map"][local_i],
            "poi_map": s["poi_map"][local_i],
            "future_traj": s["future_traj"][local_i],
            "behavior_labels": s["behavior_labels"][local_i],
        }
        if s["bev_flags"] is not None:
            sample["bev_flags"] = s["bev_flags"][local_i]
        if s["entity_main_hand"] is not None:
            sample["entity_main_hand"] = s["entity_main_hand"][local_i]
        if s["voxel_grid"] is not None:
            sample["voxel_grid"] = s["voxel_grid"][local_i]
        if s["ego_ray_dir"] is not None:
            sample["ego_ray_dir"] = s["ego_ray_dir"][local_i]

        if self.augment_x_flip and np.random.random() < 0.5:
            sample = apply_x_flip_numpy(sample)

        item = {
            "target_cont": torch.from_numpy(np.ascontiguousarray(sample["target_cont"])).float(),
            "target_main_hand": torch.from_numpy(np.ascontiguousarray(sample["target_main_hand"])).long(),
            "target_off_hand": torch.from_numpy(np.ascontiguousarray(sample["target_off_hand"])).long(),
            "target_mask": torch.from_numpy(np.ascontiguousarray(sample["target_mask"])).bool(),
            "history_dt_sec": torch.from_numpy(np.ascontiguousarray(s["history_dt_sec"])).float(),
            "entity_feats": torch.from_numpy(np.ascontiguousarray(sample["entity_feats"])).float(),
            "entity_types": torch.from_numpy(np.ascontiguousarray(sample["entity_types"])).long(),
            "entity_pos_t0": torch.from_numpy(np.ascontiguousarray(sample["entity_pos_t0"])).float(),
            "entity_mask": torch.from_numpy(np.ascontiguousarray(sample["entity_mask"])).bool(),
            "floor_map": torch.from_numpy(np.ascontiguousarray(sample["floor_map"])).float(),
            "ceil_map": torch.from_numpy(np.ascontiguousarray(sample["ceil_map"])).float(),
            "poi_map": torch.from_numpy(np.ascontiguousarray(sample["poi_map"])).long(),
            "gamemode": torch.tensor(int(s["gamemode"][local_i]), dtype=torch.long),
            "future_traj": torch.from_numpy(np.ascontiguousarray(sample["future_traj"])).float(),
            "behavior_labels": torch.from_numpy(np.ascontiguousarray(sample["behavior_labels"])).float(),
            "is_bridging": torch.tensor(bool(s["is_bridging"][local_i]), dtype=torch.bool),
        }
        if "bev_flags" in sample:
            item["bev_flags"] = torch.from_numpy(np.ascontiguousarray(sample["bev_flags"])).to(torch.uint8)
        if "entity_main_hand" in sample:
            item["entity_main_hand"] = torch.from_numpy(np.ascontiguousarray(sample["entity_main_hand"])).long()
        if "voxel_grid" in sample:
            item["voxel_grid"] = torch.from_numpy(np.ascontiguousarray(sample["voxel_grid"])).long()
        if "ego_ray_dir" in sample:
            item["ego_ray_dir"] = torch.from_numpy(np.ascontiguousarray(sample["ego_ray_dir"])).float()
        return item


# ============================================================================
# Forward & Validation Metrics
# ============================================================================

def sample_random_player_ray(
    entity_pos_t0: torch.Tensor,   # [B, N, 3]
    entity_types: torch.Tensor,    # [B, N] long (1 = other player)
    entity_mask: torch.Tensor,     # [B, N] bool (True = padded)
) -> torch.Tensor:
    """
    Sample one random valid other player per batch item and return the ray direction
    from that player to the target at (0, 0, 0): ray = -entity_pos_t0[chosen].
    Returns zero vector for samples with no valid other player (automatically masked in mtr_loss).
    """
    valid_players = (~entity_mask) & (entity_types == 1)  # [B, N]
    # Random uniform score in (0, 1] for valid players, -1 for invalid
    scores = torch.rand_like(entity_pos_t0[..., 0]) * valid_players.to(entity_pos_t0.dtype)
    scores = scores.masked_fill(~valid_players, -1.0)
    chosen_idx = scores.argmax(dim=-1)  # [B]
    has_any = valid_players.any(dim=-1, keepdim=True).to(entity_pos_t0.dtype)  # [B, 1]
    chosen_pos = entity_pos_t0[torch.arange(entity_pos_t0.size(0), device=entity_pos_t0.device), chosen_idx]
    return (-chosen_pos) * has_any


def forward_mtr_batch(
    model: MTRPlayerPredictor,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, object]:
    voxel_grid = batch["voxel_grid"].to(device, non_blocking=True) if "voxel_grid" in batch else None
    bev_flags = batch["bev_flags"].to(device, non_blocking=True) if "bev_flags" in batch else None
    entity_main_hand = batch["entity_main_hand"].to(device, non_blocking=True) if "entity_main_hand" in batch else None
    return model(
        target_cont=batch["target_cont"].to(device, non_blocking=True),
        target_main_hand=batch["target_main_hand"].to(device, non_blocking=True),
        target_off_hand=batch["target_off_hand"].to(device, non_blocking=True),
        target_mask=batch["target_mask"].to(device, non_blocking=True),
        history_dt_sec=batch["history_dt_sec"].to(device, non_blocking=True),
        entity_feats=batch["entity_feats"].to(device, non_blocking=True),
        entity_types=batch["entity_types"].to(device, non_blocking=True),
        entity_pos_t0=batch["entity_pos_t0"].to(device, non_blocking=True),
        entity_mask=batch["entity_mask"].to(device, non_blocking=True),
        floor_map=batch["floor_map"].to(device, non_blocking=True),
        ceil_map=batch["ceil_map"].to(device, non_blocking=True),
        poi_map=batch["poi_map"].to(device, non_blocking=True),
        gamemode=batch["gamemode"].to(device, non_blocking=True),
        voxel_grid=voxel_grid,
        bev_flags=bev_flags,
        entity_main_hand=entity_main_hand,
    )


@torch.no_grad()
def evaluate(
    model: MTRPlayerPredictor,
    loader: DataLoader,
    device: torch.device,
    reg_type: str = "beta_nll",
    beta_nll: float = 0.5,
    time_normalize_wta: bool = True,
    soft_cls_temp: Optional[float] = 0.5,
    lambda_cls: float = 1.0,
    lambda_beh: float = 0.5,
    lambda_ortho: float = 0.5,
) -> Dict[str, float]:
    model.eval()

    total_n = 0
    loss_sum = 0.0
    reg_sum = 0.0
    cls_sum = 0.0
    beh_sum = 0.0

    min_ade_1s_sum = 0.0
    min_fde_1s_sum = 0.0
    min_ade_5s_sum = 0.0
    min_fde_5s_sum = 0.0

    top1_ade_1s_sum = 0.0
    top1_fde_1s_sum = 0.0
    top1_ade_5s_sum = 0.0
    top1_fde_5s_sum = 0.0

    brier_sum = 0.0
    top1_acc_sum = 0.0
    entropy_sum = 0.0

    beh_tp = None
    beh_fp = None
    beh_fn = None

    for batch in loader:
        gt = batch["future_traj"].to(device, non_blocking=True)       # [B, T, 3]
        beh_gt = batch["behavior_labels"].to(device, non_blocking=True)
        if "ego_ray_dir" in batch:
            ego_ray = batch["ego_ray_dir"].to(device, non_blocking=True)
        else:
            ego_ray = sample_random_player_ray(
                batch["entity_pos_t0"].to(device, non_blocking=True),
                batch["entity_types"].to(device, non_blocking=True),
                batch["entity_mask"].to(device, non_blocking=True),
            )
        B = gt.size(0)

        outputs = forward_mtr_batch(model, batch, device)
        _, stats = mtr_loss(
            outputs,
            gt,
            behavior_targets=beh_gt,
            ego_ray_dir=ego_ray,
            reg_type=reg_type,
            beta_nll=beta_nll,
            time_normalize_wta=time_normalize_wta,
            soft_cls_temp=soft_cls_temp,
            soft_wta_temp=None,
            lambda_cls=lambda_cls,
            lambda_beh=lambda_beh,
            lambda_ortho=lambda_ortho,
        )
        loss_sum += stats["loss"] * B
        reg_sum += stats["reg_loss"] * B
        cls_sum += stats["cls_loss"] * B
        beh_sum += stats["beh_loss"] * B

        trajs = outputs["trajs"]             # [B, K, T, 3]
        mode_logits = outputs["mode_logits"] # [B, K]
        probs = F.softmax(mode_logits, dim=-1)  # [B, K]

        # Per-waypoint L2 error: [B, K, T]
        dists = torch.linalg.norm(trajs - gt.unsqueeze(1), dim=-1)
        ade_5s_k = dists.mean(dim=-1)                       # [B, K]
        fde_5s_k = dists[:, :, -1]                          # [B, K]
        ade_1s_k = dists[:, :, : IDX_1S + 1].mean(dim=-1)   # [B, K]
        fde_1s_k = dists[:, :, IDX_1S]                      # [B, K]

        # Oracle (min-of-K) metrics
        winner_idx = ade_5s_k.argmin(dim=-1)  # [B]
        min_ade_5s_sum += ade_5s_k.min(dim=-1).values.sum().item()
        min_fde_5s_sum += fde_5s_k.min(dim=-1).values.sum().item()
        min_ade_1s_sum += ade_1s_k.min(dim=-1).values.sum().item()
        min_fde_1s_sum += fde_1s_k.min(dim=-1).values.sum().item()

        # Top-1 predicted mode metrics
        top1_idx = probs.argmax(dim=-1)  # [B]
        gather_i = top1_idx.unsqueeze(1)
        top1_ade_5s_sum += ade_5s_k.gather(1, gather_i).sum().item()
        top1_fde_5s_sum += fde_5s_k.gather(1, gather_i).sum().item()
        top1_ade_1s_sum += ade_1s_k.gather(1, gather_i).sum().item()
        top1_fde_1s_sum += fde_1s_k.gather(1, gather_i).sum().item()

        # Mode probability calibration (multi-class Brier score + accuracy + entropy)
        one_hot_winner = F.one_hot(winner_idx, num_classes=probs.size(-1)).float()
        brier_sum += ((probs - one_hot_winner) ** 2).sum(dim=-1).sum().item()
        top1_acc_sum += (top1_idx == winner_idx).float().sum().item()
        entropy_sum += (-(probs * torch.log(probs.clamp(min=1e-8))).sum(dim=-1)).sum().item()

        # Behavior F1 accumulators (uses mixture-weighted per-mode probabilities)
        beh_probs = outputs.get("behavior_probs")
        if beh_probs is None and outputs.get("behavior_logits") is not None:
            beh_probs = torch.sigmoid(outputs["behavior_logits"])
        if beh_probs is not None:
            preds = (beh_probs >= 0.5).float()
            tp = (preds * beh_gt).sum(dim=0)
            fp = (preds * (1.0 - beh_gt)).sum(dim=0)
            fn = ((1.0 - preds) * beh_gt).sum(dim=0)
            if beh_tp is None:
                beh_tp, beh_fp, beh_fn = tp, fp, fn
            else:
                beh_tp += tp
                beh_fp += fp
                beh_fn += fn

        total_n += B

    denom = max(1, total_n)
    metrics = {
        "loss": loss_sum / denom,
        "reg_loss": reg_sum / denom,
        "cls_loss": cls_sum / denom,
        "beh_loss": beh_sum / denom,
        "minADE6@1s": min_ade_1s_sum / denom,
        "minFDE6@1s": min_fde_1s_sum / denom,
        "minADE6@5s": min_ade_5s_sum / denom,
        "minFDE6@5s": min_fde_5s_sum / denom,
        "top1_ADE@1s": top1_ade_1s_sum / denom,
        "top1_FDE@1s": top1_fde_1s_sum / denom,
        "top1_ADE@5s": top1_ade_5s_sum / denom,
        "top1_FDE@5s": top1_fde_5s_sum / denom,
        "mode_brier": brier_sum / denom,
        "mode_top1_acc": top1_acc_sum / denom,
        "mode_entropy": entropy_sum / denom,
    }

    if beh_tp is not None:
        f1_per_cls = (2.0 * beh_tp) / (2.0 * beh_tp + beh_fp + beh_fn + 1e-8)
        metrics["beh_macro_f1"] = float(f1_per_cls.mean().item())
        beh_names = BEHAVIOR_NAMES_V2 if len(f1_per_cls) == len(BEHAVIOR_NAMES_V2) else BEHAVIOR_NAMES
        for i, name in enumerate(beh_names[: len(f1_per_cls)]):
            metrics[f"beh_f1_{name}"] = float(f1_per_cls[i].item())

    return metrics


# ============================================================================
# Training Loop
# ============================================================================

def train_one_epoch(
    model: MTRPlayerPredictor,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    soft_wta_epochs: int = 3,
    reg_type: str = "beta_nll",
    beta_nll: float = 0.5,
    time_normalize_wta: bool = True,
    soft_cls_temp: Optional[float] = 0.5,
    lambda_cls: float = 1.0,
    lambda_beh: float = 0.5,
    lambda_ortho: float = 0.5,
    bridging_reg_weight: float = 1.0,
    grad_clip: float = 1.0,
) -> Dict[str, float]:
    model.train()

    # Soft WTA warmup for epochs 1..soft_wta_epochs, then hard Min-of-K
    if epoch <= soft_wta_epochs and soft_wta_epochs > 0:
        soft_temp = max(0.3, 1.0 - 0.25 * (epoch - 1))
    else:
        soft_temp = None

    total_n = 0
    sums = {"loss": 0.0, "reg_loss": 0.0, "cls_loss": 0.0, "beh_loss": 0.0}

    for batch in loader:
        gt = batch["future_traj"].to(device, non_blocking=True)
        beh_gt = batch["behavior_labels"].to(device, non_blocking=True)
        if "ego_ray_dir" in batch:
            ego_ray = batch["ego_ray_dir"].to(device, non_blocking=True)
        else:
            ego_ray = sample_random_player_ray(
                batch["entity_pos_t0"].to(device, non_blocking=True),
                batch["entity_types"].to(device, non_blocking=True),
                batch["entity_mask"].to(device, non_blocking=True),
            )
        B = gt.size(0)

        sample_reg_weights = None
        if bridging_reg_weight != 1.0 and "is_bridging" in batch:
            is_br = batch["is_bridging"].to(device, non_blocking=True)
            sample_reg_weights = torch.where(
                is_br,
                gt.new_full((B,), float(bridging_reg_weight)),
                gt.new_ones((B,)),
            )

        optimizer.zero_grad(set_to_none=True)
        outputs = forward_mtr_batch(model, batch, device)
        loss, stats = mtr_loss(
            outputs,
            gt,
            behavior_targets=beh_gt,
            ego_ray_dir=ego_ray,
            reg_type=reg_type,
            beta_nll=beta_nll,
            time_normalize_wta=time_normalize_wta,
            soft_cls_temp=soft_cls_temp,
            soft_wta_temp=soft_temp,
            lambda_cls=lambda_cls,
            lambda_beh=lambda_beh,
            lambda_ortho=lambda_ortho,
            sample_reg_weights=sample_reg_weights,
        )
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        for k in sums:
            sums[k] += stats[k] * B
        total_n += B

    denom = max(1, total_n)
    return {k: v / denom for k, v in sums.items()}


def main():
    parser = argparse.ArgumentParser(description="Train MTR Minecraft PvP Trajectory Predictor")
    parser.add_argument("--train-data", type=str, required=True, help="Directory with train shard_*.npz")
    parser.add_argument("--test-data", type=str, required=True, help="Directory with test shard_*.npz")
    parser.add_argument("--anchors", type=str, default=None, help="Path to anchors.npy (auto-computed if omitted)")
    parser.add_argument("--output", type=str, default="./checkpoints_mtr", help="Checkpoint output directory")
    parser.add_argument("--preset", choices=["base", "medium", "large"], default="base")
    parser.add_argument("--num-modes", type=int, default=8, help="Number of trajectory modes K")
    parser.add_argument("--bridging-reg-weight", type=float, default=2.5, help="Regression-only loss weight multiplier for active bridging samples (1.0=off)")
    parser.add_argument("--anchor-bridging-weight", type=float, default=3.0, help="Bridging weight multiplier when auto-fitting k-Means anchors")
    parser.add_argument("--use-voxel", action="store_true", help="Enable 3D voxel branch (auto-enabled if v2 shards present)")
    parser.add_argument("--no-voxel", action="store_true", help="Disable 3D voxel branch even if voxel_grid is present")
    parser.add_argument("--sample-in-layer0", action="store_true", help="Enable map grid_sample in decoder layer 1")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--resume", type=str, default=None, help="Optional checkpoint path to resume from")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--soft-wta-epochs", type=int, default=3)
    parser.add_argument("--reg-type", choices=["beta_nll", "gaussian_nll", "huber"], default="beta_nll")
    parser.add_argument("--beta-nll", type=float, default=0.5)
    parser.add_argument("--soft-cls-temp", type=float, default=0.5, help="Soft-target mode CE temp (<=0 for hard CE)")
    parser.add_argument("--no-time-norm-wta", action="store_true")
    parser.add_argument("--gamemode-dropout", type=float, default=0.3)
    parser.add_argument("--balance-gamemodes", action="store_true", help="Use inverse-sqrt WeightedRandomSampler")
    parser.add_argument("--lambda-cls", type=float, default=1.0)
    parser.add_argument("--lambda-beh", type=float, default=0.5)
    parser.add_argument("--lambda-ortho", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--no-x-flip", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    train_ds = MTRDataset(args.train_data, augment_x_flip=not args.no_x_flip)
    val_ds = MTRDataset(args.test_data, augment_x_flip=False)

    # Load or compute k-Means anchors
    anchor_path = args.anchors
    if anchor_path is None:
        candidate = Path(args.train_data).parent / "anchors.npy"
        if candidate.exists():
            anchor_path = str(candidate)

    if anchor_path and os.path.exists(anchor_path):
        anchors_np = np.load(anchor_path)
        num_modes = int(anchors_np.shape[0])
        print(f"Loaded k-Means anchors {anchors_np.shape} from {anchor_path}")
    else:
        num_modes = args.num_modes
        print(f"Fitting {num_modes} weighted x-flip k-Means anchors on training trajectories...")
        all_gms = np.concatenate([s["gamemode"] for s in train_ds.shards], axis=0)
        all_br = np.concatenate([s["is_bridging"] for s in train_ds.shards], axis=0)
        anchor_w = compute_anchor_sample_weights(
            all_gms,
            bridging_mask=all_br,
            balance_gamemodes=True,
            bridging_weight=args.anchor_bridging_weight,
        )
        anchors_np = compute_kmeans_anchors(
            train_ds.get_all_future_trajs(),
            num_modes=num_modes,
            seed=args.seed,
            include_x_flip=True,
            weights=anchor_w,
        )
        os.makedirs(args.output, exist_ok=True)
        save_p = os.path.join(args.output, "anchors.npy")
        np.save(save_p, anchors_np)
        print(f"Saved fitted anchors -> {save_p}")

    # Auto-detect v1 vs v2 schema, BEV size, and voxel presence from first shard
    s0 = train_ds.shards[0]
    bev_size = int(s0["floor_map"].shape[-1])
    bev_radius = bev_size / 2.0
    target_cont_dim = int(s0["target_cont"].shape[-1])
    entity_feat_dim = int(s0["entity_feats"].shape[-1])
    num_behaviors = int(s0["behavior_labels"].shape[-1])
    schema_ver = int(s0["schema_version"])
    has_voxel = s0["voxel_grid"] is not None
    use_voxel = (args.use_voxel or has_voxel) and not args.no_voxel

    extra_overrides: Dict[str, object] = {}
    if schema_ver >= 2:
        has_ent_mh = s0["entity_main_hand"] is not None
        extra_overrides.update(
            poi_num_classes=POI_NUM_CLASSES_V2,
            voxel_num_classes=VOXEL_NUM_CLASSES_V2,
            item_num_classes=ITEM_NUM_CLASSES_V2,
            entity_num_types=ENTITY_NUM_TYPES_V2,
            use_entity_item_embed=has_ent_mh,
            entity_input_norm=has_ent_mh,
        )

    cfg = get_mtr_config(
        args.preset,
        num_modes=num_modes,
        target_cont_dim=target_cont_dim,
        entity_feat_dim=entity_feat_dim,
        num_behaviors=num_behaviors,
        gamemode_dropout=args.gamemode_dropout,
        use_voxel=use_voxel,
        sample_in_layer0=args.sample_in_layer0,
        bev_size=bev_size,
        bev_radius=bev_radius,
        **extra_overrides,
    )
    model = MTRPlayerPredictor(cfg, anchors=torch.from_numpy(anchors_np)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"MTRPlayerPredictor (v{schema_ver} {args.preset}, K={num_modes}, bev={bev_size}, voxel={use_voxel}): {n_params:,} params")

    if args.balance_gamemodes:
        sample_weights = train_ds.get_gamemode_sample_weights()
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds), replacement=True)
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            sampler=sampler,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
        )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    os.makedirs(args.output, exist_ok=True)
    start_epoch = 1
    best_min_ade_5s = float("inf")

    if args.resume and os.path.exists(args.resume):
        ckpt_in = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt_in["model_state_dict"])
        optimizer.load_state_dict(ckpt_in["optimizer_state_dict"])
        start_epoch = int(ckpt_in.get("epoch", 0)) + 1
        for _ in range(start_epoch - 1):
            scheduler.step()
        best_min_ade_5s = float(ckpt_in.get("val_metrics", {}).get("minADE6@5s", float("inf")))
        print(f"Resumed from {args.resume} -> continuing at epoch {start_epoch}/{args.epochs}")

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        soft_cls = args.soft_cls_temp if args.soft_cls_temp > 0 else None
        tr_stats = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            epoch=epoch,
            soft_wta_epochs=args.soft_wta_epochs,
            reg_type=args.reg_type,
            beta_nll=args.beta_nll,
            time_normalize_wta=not args.no_time_norm_wta,
            soft_cls_temp=soft_cls,
            lambda_cls=args.lambda_cls,
            lambda_beh=args.lambda_beh,
            lambda_ortho=args.lambda_ortho,
            bridging_reg_weight=args.bridging_reg_weight,
        )
        scheduler.step()
        val_metrics = evaluate(
            model,
            val_loader,
            device,
            reg_type=args.reg_type,
            beta_nll=args.beta_nll,
            time_normalize_wta=not args.no_time_norm_wta,
            soft_cls_temp=soft_cls,
            lambda_cls=args.lambda_cls,
            lambda_beh=args.lambda_beh,
            lambda_ortho=args.lambda_ortho,
        )
        dt = time.perf_counter() - t0
        lr_now = scheduler.get_last_lr()[0]

        print(
            f"Epoch {epoch:02d}/{args.epochs} ({dt:.1f}s, lr={lr_now:.2e}) | "
            f"tr_loss={tr_stats['loss']:.4f} | val_loss={val_metrics['loss']:.4f} | "
            f"minADE6@1s={val_metrics['minADE6@1s']:.3f} minFDE6@1s={val_metrics['minFDE6@1s']:.3f} | "
            f"minADE6@5s={val_metrics['minADE6@5s']:.3f} minFDE6@5s={val_metrics['minFDE6@5s']:.3f} | "
            f"top1ADE@5s={val_metrics['top1_ADE@5s']:.3f} brier={val_metrics['mode_brier']:.3f} "
            f"ent={val_metrics['mode_entropy']:.2f} behF1={val_metrics.get('beh_macro_f1', 0.0):.3f}"
        )

        ckpt = {
            "epoch": epoch,
            "config": dataclasses.asdict(cfg),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_metrics": val_metrics,
        }
        torch.save(ckpt, os.path.join(args.output, f"checkpoint_epoch{epoch}.pt"))

        if val_metrics["minADE6@5s"] < best_min_ade_5s:
            best_min_ade_5s = val_metrics["minADE6@5s"]
            torch.save(ckpt, os.path.join(args.output, "best_model.pt"))
            print(f"  -> New best model saved (minADE6@5s = {best_min_ade_5s:.4f})")


if __name__ == "__main__":
    main()
