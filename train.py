"""
Training & Validation — Enshuu-Neo

Features:
  - Custom Dataset/DataLoader for variable-length sequences (padded batching)
  - Loads NPZ files produced by data_pipeline.py
  - Mixture Density Network (MDN) beta-NLL loss (default)
  - Regular validation during training (every N steps)
  - Detailed validation metrics:
      * Alpha error (predicting uncertain when correct) and Beta error (predicting
        confident when wrong) at different sigma thresholds
      * Accuracy at +-0.3, +-1.0, +-5.0 block thresholds
      * All metrics stratified by Y horizon intervals
  - Checkpointing with best-model tracking
  - Learning rate scheduling with warmup

Usage:
  python train.py --train-data ./processed/train \
                  --test-data ./processed/test \
                  --output ./checkpoints
"""

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from model import (
    PlayerPredictionModel,
    ModelConfig,
    beta_nll_loss,
    gaussian_nll_loss,
    mdn_nll_loss,
    mdn_beta_nll_loss,
    mdn_mixture_mean,
    mdn_total_uncertainty,
    mdn_best_mode_prediction,
    mdn_pi_entropy,
    CFG,
)


# ============================================================================
# Dataset
# ============================================================================

MAP_SIZE = 15
NUM_SCALARS = 25  # base scalar features (hand embeddings are added in-model)
NUM_LABELS = 4


class PlayerDataset(Dataset):
    """
    Loads pre-processed samples from sharded NPZ files.
    Each shard contains pre-padded arrays for many samples.

    Expected directory layout (produced by data_pipeline.py):
      dir/shard_0.npz, dir/shard_1.npz, ...

    Each shard NPZ contains:
      scalar_features  [N, T, 25]       float32
      floor_maps       [N, T, 15, 15]   float32
      ceil_maps        [N, T, 15, 15]   float32
      poi_maps         [N, T, 15, 15]   int16
      main_hand        [N, T]           int8
      off_hand         [N, T]           int8
      y_horizons       [N, 4]           int8
      labels           [N, 4, 3]        float32
      ctx_lens         [N]              int32
      gamemode         scalar           int8
    """

    def __init__(self, npz_dir: str):
        print(f"Loading dataset from {npz_dir}/ ...")
        self.npz_dir = npz_dir

        # Discover shards
        shard_paths = sorted(
            Path(npz_dir).glob("shard_*.npz"),
            key=lambda p: int(p.stem.split("_")[1]),
        )
        if not shard_paths:
            raise FileNotFoundError(f"No shard_*.npz files found in {npz_dir}")

        # Load all shards into memory (pre-padded, so this is fast)
        self.scalar_features = []
        self.floor_maps = []
        self.ceil_maps = []
        self.poi_maps = []
        self.main_hand = []
        self.off_hand = []
        self.y_horizons = []
        self.labels = []
        self.ctx_lens = []
        self.gamemode = None

        for sp in shard_paths:
            data = np.load(sp)
            self.scalar_features.append(data["scalar_features"])
            self.floor_maps.append(data["floor_maps"])
            self.ceil_maps.append(data["ceil_maps"])
            self.poi_maps.append(data["poi_maps"])
            self.main_hand.append(data["main_hand"])
            self.off_hand.append(data["off_hand"])
            self.y_horizons.append(data["y_horizons"])
            self.labels.append(data["labels"])
            self.ctx_lens.append(data["ctx_lens"])
            self.gamemode = int(data["gamemode"])

        # Build a global index: (shard_idx, local_idx)
        self.index_map = []
        for shard_idx, cl in enumerate(self.ctx_lens):
            for local_idx in range(len(cl)):
                self.index_map.append((shard_idx, local_idx))

        print(f"  {len(self.index_map)} samples across {len(shard_paths)} shard(s)")

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        shard_idx, local_idx = self.index_map[idx]
        ctx_len = int(self.ctx_lens[shard_idx][local_idx])

        # Slice out only the real frames (remove padding) for this sample
        return {
            "scalar_features": torch.from_numpy(
                self.scalar_features[shard_idx][local_idx, :ctx_len].astype(np.float32)),
            "floor_maps": torch.from_numpy(
                self.floor_maps[shard_idx][local_idx, :ctx_len].astype(np.float32)),
            "ceil_maps": torch.from_numpy(
                self.ceil_maps[shard_idx][local_idx, :ctx_len].astype(np.float32)),
            "poi_maps": torch.from_numpy(
                self.poi_maps[shard_idx][local_idx, :ctx_len].astype(np.int64)),
            "main_hand": torch.from_numpy(
                self.main_hand[shard_idx][local_idx, :ctx_len].astype(np.int64)),
            "off_hand": torch.from_numpy(
                self.off_hand[shard_idx][local_idx, :ctx_len].astype(np.int64)),
            "y_horizons": torch.from_numpy(
                self.y_horizons[shard_idx][local_idx].astype(np.int64)),
            "labels": torch.from_numpy(
                self.labels[shard_idx][local_idx].astype(np.float32)),
            "gamemode": torch.tensor(self.gamemode, dtype=torch.long),
            "ctx_len": ctx_len,
        }


def collate_fn(batch):
    """Pad variable-length sequences to max length in batch."""
    max_len = max(item["ctx_len"] for item in batch)
    B = len(batch)

    padded = {
        "scalar_features": torch.zeros(B, max_len, NUM_SCALARS),
        "floor_maps": torch.zeros(B, max_len, MAP_SIZE, MAP_SIZE),
        "ceil_maps": torch.zeros(B, max_len, MAP_SIZE, MAP_SIZE),
        "poi_maps": torch.zeros(B, max_len, MAP_SIZE, MAP_SIZE, dtype=torch.long),
        "main_hand": torch.zeros(B, max_len, dtype=torch.long),
        "off_hand": torch.zeros(B, max_len, dtype=torch.long),
        "y_horizons": torch.stack([item["y_horizons"] for item in batch]),
        "labels": torch.stack([item["labels"] for item in batch]),
        "gamemode": torch.stack([item["gamemode"] for item in batch]),
        "ctx_len": torch.tensor([item["ctx_len"] for item in batch]),
    }

    for i, item in enumerate(batch):
        L = item["ctx_len"]
        padded["scalar_features"][i, :L] = item["scalar_features"]
        padded["floor_maps"][i, :L] = item["floor_maps"]
        padded["ceil_maps"][i, :L] = item["ceil_maps"]
        padded["poi_maps"][i, :L] = item["poi_maps"]
        padded["main_hand"][i, :L] = item["main_hand"]
        padded["off_hand"][i, :L] = item["off_hand"]

    return padded


# ============================================================================
# Modified forward pass to handle variable-length sequences in a batch
# ============================================================================

def forward_batch(model: PlayerPredictionModel, batch: dict, device: torch.device):
    """
    Run the model on a padded batch and gather last real token per sample.
    Returns MDN outputs.
    """
    B = batch["scalar_features"].size(0)
    max_len = batch["scalar_features"].size(1)
    ctx_lens = batch["ctx_len"].to(device)  # [B]

    # Move to device
    scalar_features = batch["scalar_features"].to(device)
    floor_maps = batch["floor_maps"].to(device)
    ceil_maps = batch["ceil_maps"].to(device)
    poi_maps = batch["poi_maps"].to(device)
    main_hand = batch["main_hand"].to(device)
    off_hand = batch["off_hand"].to(device)
    y_horizons = batch["y_horizons"].to(device)
    game_mode = batch["gamemode"].to(device)

    cfg = model.cfg
    T = max_len

    # --- Feature encoding (per token) ---
    fm = floor_maps.reshape(B * T, MAP_SIZE, MAP_SIZE)
    cm = ceil_maps.reshape(B * T, MAP_SIZE, MAP_SIZE)
    pm = poi_maps.reshape(B * T, MAP_SIZE, MAP_SIZE)
    cnn_out = model.spatial_cnn(fm, cm, pm).reshape(B, T, -1)

    main_item = model.item_embed(main_hand)
    off_item = model.item_embed(off_hand)
    item_feat = torch.cat([main_item, off_item], dim=-1)
    scalars = torch.cat([scalar_features, item_feat], dim=-1)
    token_feat = model.input_proj(torch.cat([cnn_out, scalars], dim=-1))

    # --- Transformer with key padding mask ---
    head_dim = cfg.tf.d_model // cfg.tf.n_heads
    from model import build_rope_cache
    rope_sin, rope_cos = build_rope_cache(T, head_dim, device, token_feat.dtype)

    positions = torch.arange(T, device=device).unsqueeze(0)  # [1, T]
    key_padding_mask = positions >= ctx_lens.unsqueeze(1)  # [B, T]

    x = token_feat
    for block in model.blocks:
        x = block(x, rope_sin, rope_cos, model.causal_mask, key_padding_mask)
    x = model.ln_final(x)

    # Gather last real token per sample
    last_indices = (ctx_lens - 1).long()
    last_tokens = x[torch.arange(B, device=device), last_indices]  # [B, d_model]

    # --- Prediction Head ---
    num_labels = y_horizons.shape[1]
    h_enc = model.encode_horizon(y_horizons)
    gm_emb = model.gamemode_embed(game_mode).unsqueeze(1).expand(-1, num_labels, -1)
    lt = last_tokens.unsqueeze(1).expand(-1, num_labels, -1)

    pred_input = torch.cat([lt, h_enc, gm_emb], dim=-1)
    pred_hidden = model.pred_backbone(pred_input.reshape(B * num_labels, -1))

    k = cfg.head.mixture_components
    out_dim = cfg.head.output_dim
    pi_logits = model.pred_head_pi(pred_hidden).reshape(B, num_labels, k)
    mu = model.pred_head_mu(pred_hidden).reshape(B, num_labels, k, out_dim)
    log_sigma = model.pred_head_sigma(pred_hidden).reshape(B, num_labels, k, out_dim)
    sigma = F.softplus(log_sigma) + 1e-4

    return pi_logits, mu, sigma


# ============================================================================
# Validation Metrics
# ============================================================================

def _compute_loss(loss_fn: str, pi_logits, mu, sigma, targets):
    if loss_fn == "mdn_beta_nll":
        return mdn_beta_nll_loss(pi_logits, mu, sigma, targets)
    if loss_fn == "mdn_nll":
        return mdn_nll_loss(pi_logits, mu, sigma, targets)

    # For legacy losses we use the mixture mean + total uncertainty
    point_mu = mdn_mixture_mean(pi_logits, mu)
    point_sigma = mdn_total_uncertainty(pi_logits, mu, sigma)
    if loss_fn == "beta_nll":
        return beta_nll_loss(point_mu, point_sigma, targets)
    if loss_fn == "gnll":
        return gaussian_nll_loss(point_mu, point_sigma, targets)
    raise ValueError(f"Unknown loss function: {loss_fn}")


@torch.no_grad()
def validate(model, dataloader, device, verbose: bool = True, loss_fn: str = "mdn_beta_nll"):
    """
    Run validation and compute detailed metrics.

    Returns dict with:
      - loss: mean validation loss
      - accuracy_03, accuracy_1, accuracy_5: fraction of predictions within threshold
      - alpha_error: P(sigma > threshold | error < threshold)
      - beta_error: P(sigma < threshold | error > threshold)
      - per-horizon breakdowns
    """
    model.eval()

    all_mu = []
    all_sigma = []
    all_targets = []
    all_horizons = []
    all_pi_entropy = []
    total_loss = 0.0
    n_batches = 0

    for batch in dataloader:
        pi_logits, mu_mdn, sigma_mdn = forward_batch(model, batch, device)
        targets = batch["labels"].to(device)
        loss = _compute_loss(loss_fn, pi_logits, mu_mdn, sigma_mdn, targets)

        total_loss += loss.item()
        n_batches += 1

        point_mu = mdn_best_mode_prediction(pi_logits, mu_mdn)
        point_sigma = mdn_total_uncertainty(pi_logits, mu_mdn, sigma_mdn)
        entropy = mdn_pi_entropy(pi_logits)

        all_mu.append(point_mu.cpu())
        all_sigma.append(point_sigma.cpu())
        all_targets.append(targets.cpu())
        all_horizons.append(batch["y_horizons"])
        all_pi_entropy.append(entropy.cpu())

    if n_batches == 0:
        return {"loss": float("inf")}

    all_mu = torch.cat(all_mu, dim=0)
    all_sigma = torch.cat(all_sigma, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    all_horizons = torch.cat(all_horizons, dim=0)
    all_pi_entropy = torch.cat(all_pi_entropy, dim=0)

    mu_flat = all_mu.reshape(-1, 3)
    sigma_flat = all_sigma.reshape(-1, 3)
    target_flat = all_targets.reshape(-1, 3)
    horizon_flat = all_horizons.reshape(-1)
    pi_entropy_flat = all_pi_entropy.reshape(-1)

    error = (mu_flat - target_flat).abs()
    error_3d = error.norm(dim=-1)

    def accuracy_at(thresh):
        return (error_3d <= thresh).float().mean().item()

    acc_03 = accuracy_at(0.3)
    acc_1 = accuracy_at(1.0)
    acc_5 = accuracy_at(5.0)

    sigma_mean = sigma_flat.mean(dim=-1)
    error_thresh = 1.0
    sigma_thresh = 1.0

    is_correct = error_3d < error_thresh
    is_confident = sigma_mean < sigma_thresh

    if is_correct.sum() > 0:
        alpha_error = (~is_confident & is_correct).float().sum().item() / is_correct.sum().item()
    else:
        alpha_error = 0.0

    if (~is_correct).sum() > 0:
        beta_error = (is_confident & ~is_correct).float().sum().item() / (~is_correct).sum().item()
    else:
        beta_error = 0.0

    horizon_groups = {
        "Y=1-5 (0.2-1.0s)": (1, 5),
        "Y=6-10 (1.2-2.0s)": (6, 10),
        "Y=11-15 (2.2-3.0s)": (11, 15),
    }

    per_horizon = {}
    for group_name, (lo, hi) in horizon_groups.items():
        mask = (horizon_flat >= lo) & (horizon_flat <= hi)
        if mask.sum() == 0:
            continue

        g_error_3d = error_3d[mask]
        g_sigma_mean = sigma_mean[mask]
        g_entropy = pi_entropy_flat[mask]

        g_acc_03 = (g_error_3d <= 0.3).float().mean().item()
        g_acc_1 = (g_error_3d <= 1.0).float().mean().item()
        g_acc_5 = (g_error_3d <= 5.0).float().mean().item()
        g_mean_err = g_error_3d.mean().item()
        g_mean_sigma = g_sigma_mean.mean().item()

        g_correct = g_error_3d < error_thresh
        g_confident = g_sigma_mean < sigma_thresh

        if g_correct.sum() > 0:
            g_alpha = (~g_confident & g_correct).float().sum().item() / g_correct.sum().item()
        else:
            g_alpha = 0.0

        if (~g_correct).sum() > 0:
            g_beta = (g_confident & ~g_correct).float().sum().item() / (~g_correct).sum().item()
        else:
            g_beta = 0.0

        per_horizon[group_name] = {
            "acc_03": g_acc_03,
            "acc_1": g_acc_1,
            "acc_5": g_acc_5,
            "mean_error": g_mean_err,
            "mean_sigma": g_mean_sigma,
            "mean_pi_entropy": g_entropy.mean().item(),
            "alpha_error": g_alpha,
            "beta_error": g_beta,
            "n_samples": int(mask.sum().item()),
        }

    metrics = {
        "loss": total_loss / n_batches,
        "acc_03": acc_03,
        "acc_1": acc_1,
        "acc_5": acc_5,
        "alpha_error": alpha_error,
        "beta_error": beta_error,
        "mean_error_3d": error_3d.mean().item(),
        "mean_sigma": sigma_mean.mean().item(),
        "mean_pi_entropy": pi_entropy_flat.mean().item(),
        "per_horizon": per_horizon,
    }

    if verbose:
        print_metrics(metrics)

    model.train()
    return metrics


def print_metrics(metrics: dict):
    """Pretty-print validation metrics."""
    print(f"\n{'='*70}")
    print(f"  Validation Loss:     {metrics['loss']:.4f}")
    print(f"  Mean 3D Error:       {metrics['mean_error_3d']:.4f} blocks")
    print(f"  Mean Sigma:          {metrics['mean_sigma']:.4f}")
    print(f"  Mean Pi Entropy:     {metrics['mean_pi_entropy']:.4f}")
    print(f"  Accuracy (±0.3):     {metrics['acc_03']*100:.1f}%")
    print(f"  Accuracy (±1.0):     {metrics['acc_1']*100:.1f}%")
    print(f"  Accuracy (±5.0):     {metrics['acc_5']*100:.1f}%")
    print(f"  Alpha Error:         {metrics['alpha_error']*100:.1f}%  "
          f"(uncertain when correct)")
    print(f"  Beta Error:          {metrics['beta_error']*100:.1f}%  "
          f"(confident when wrong)")
    print(f"{'='*70}")

    if "per_horizon" in metrics:
        for group_name, gm in metrics["per_horizon"].items():
            print(f"\n  {group_name} (n={gm['n_samples']})")
            print(f"    Mean Error:      {gm['mean_error']:.4f} blocks")
            print(f"    Mean Sigma:      {gm['mean_sigma']:.4f}")
            print(f"    Pi Entropy:      {gm['mean_pi_entropy']:.4f}")
            print(f"    Acc ±0.3:        {gm['acc_03']*100:.1f}%")
            print(f"    Acc ±1.0:        {gm['acc_1']*100:.1f}%")
            print(f"    Acc ±5.0:        {gm['acc_5']*100:.1f}%")
            print(f"    Alpha Error:     {gm['alpha_error']*100:.1f}%")
            print(f"    Beta Error:      {gm['beta_error']*100:.1f}%")
    print()


# ============================================================================
# Learning Rate Schedule: Linear warmup + cosine decay
# ============================================================================

class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_steps: int, total_steps: int,
                 lr_max: float, lr_min: float = 1e-6):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.lr_max = lr_max
        self.lr_min = lr_min
        self.step_count = 0

    def step(self):
        self.step_count += 1
        if self.step_count <= self.warmup_steps:
            lr = self.lr_max * self.step_count / self.warmup_steps
        else:
            progress = (self.step_count - self.warmup_steps) / max(
                1, self.total_steps - self.warmup_steps
            )
            lr = self.lr_min + 0.5 * (self.lr_max - self.lr_min) * (
                1.0 + math.cos(math.pi * progress)
            )
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        return lr

    def get_lr(self):
        return self.optimizer.param_groups[0]["lr"]


# ============================================================================
# Training Loop
# ============================================================================

def train(
    model: PlayerPredictionModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    loss_fn: str = "mdn_beta_nll",
    train_target: str = "both",
    epochs: int = 30,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    val_every_steps: int = 500,
    output_dir: str = "./checkpoints",
    grad_clip: float = 1.0,
):
    os.makedirs(output_dir, exist_ok=True)
    
    # Freeze heads based on train_target
    if train_target == "mu":
        for param in model.pred_head_sigma.parameters():
            param.requires_grad = False
    elif train_target == "sigma":
        for param in model.pred_head_mu.parameters():
            param.requires_grad = False

    model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = epochs * len(train_loader)
    warmup_steps = min(1000, total_steps // 10)
    scheduler = WarmupCosineScheduler(optimizer, warmup_steps, total_steps, lr)

    best_val_loss = float("inf")
    global_step = 0
    running_loss = 0.0
    log_interval = 50

    print(f"\nTraining: {epochs} epochs, {len(train_loader)} batches/epoch, "
          f"{total_steps} total steps")
    print(f"Warmup: {warmup_steps} steps, Validate every: {val_every_steps} steps")
    print(f"Device: {device}\n")

    # Initial validation
    print("--- Initial Validation ---")
    val_metrics = validate(model, val_loader, device, loss_fn=loss_fn)

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        epoch_loss = 0.0
        epoch_steps = 0

        for batch_idx, batch in enumerate(train_loader):
            pi_logits, mu_mdn, sigma_mdn = forward_batch(model, batch, device)
            targets = batch["labels"].to(device)
            loss = _compute_loss(loss_fn, pi_logits, mu_mdn, sigma_mdn, targets)

            optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            optimizer.step()
            current_lr = scheduler.step()

            running_loss += loss.item()
            epoch_loss += loss.item()
            epoch_steps += 1
            global_step += 1

            # Log
            if global_step % log_interval == 0:
                avg = running_loss / log_interval
                print(f"  [step {global_step:>6d}] loss={avg:.4f}  lr={current_lr:.2e}")
                running_loss = 0.0

            # Periodic validation
            if global_step % val_every_steps == 0:
                print(f"\n--- Validation at step {global_step} ---")
                val_metrics = validate(model, val_loader, device, loss_fn=loss_fn)

                if val_metrics["loss"] < best_val_loss:
                    best_val_loss = val_metrics["loss"]
                    save_path = os.path.join(output_dir, "best_model.pt")
                    torch.save({
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "global_step": global_step,
                        "epoch": epoch,
                        "val_loss": best_val_loss,
                        "config": model.cfg,
                        "model_size": f"d{model.cfg.tf.d_model}_L{model.cfg.tf.n_layers}_H{model.cfg.tf.n_heads}",
                        "loss_fn": loss_fn,
                        "mixture_components": model.cfg.head.mixture_components,
                        "scalar_feature_dim": model.cfg.embed.base_scalar_features,
                        "effective_scalar_dim": model.cfg.embed.num_scalar_features,
                    }, save_path)
                    print(f"  New best model saved (val_loss={best_val_loss:.4f})")
                else:
                    print(f"  No improvement (best={best_val_loss:.4f})")

        # End of epoch
        epoch_time = time.time() - epoch_start
        avg_epoch_loss = epoch_loss / max(epoch_steps, 1)
        print(f"\n--- Epoch {epoch}/{epochs} complete in {epoch_time:.1f}s "
              f"(avg loss={avg_epoch_loss:.4f}) ---")

        # Epoch-end validation
        print(f"\n--- Epoch {epoch} Validation ---")
        val_metrics = validate(model, val_loader, device, loss_fn=loss_fn)

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            save_path = os.path.join(output_dir, "best_model.pt")
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "global_step": global_step,
                "epoch": epoch,
                "val_loss": best_val_loss,
                "config": model.cfg,
                "model_size": f"d{model.cfg.tf.d_model}_L{model.cfg.tf.n_layers}_H{model.cfg.tf.n_heads}",
                "loss_fn": loss_fn,
                "mixture_components": model.cfg.head.mixture_components,
                "scalar_feature_dim": model.cfg.embed.base_scalar_features,
                "effective_scalar_dim": model.cfg.embed.num_scalar_features,
            }, save_path)
            print(f"  New best model saved (val_loss={best_val_loss:.4f})")

        # Periodic checkpoint
        ckpt_path = os.path.join(output_dir, f"checkpoint_epoch{epoch}.pt")
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "global_step": global_step,
            "epoch": epoch,
            "val_loss": val_metrics["loss"],
            "config": model.cfg,
            "model_size": f"d{model.cfg.tf.d_model}_L{model.cfg.tf.n_layers}_H{model.cfg.tf.n_heads}",
            "loss_fn": loss_fn,
            "mixture_components": model.cfg.head.mixture_components,
            "scalar_feature_dim": model.cfg.embed.base_scalar_features,
            "effective_scalar_dim": model.cfg.embed.num_scalar_features,
        }, ckpt_path)

    print(f"\nTraining complete. Best validation loss: {best_val_loss:.4f}")
    return model


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Enshuu-Neo Training")
    parser.add_argument("--train-data", required=True,
                        help="Path to train NPZ directory")
    parser.add_argument("--test-data", required=True,
                        help="Path to test NPZ directory")
    parser.add_argument("--output", default="./checkpoints",
                        help="Output directory for checkpoints")
    parser.add_argument("--model-size", type=str, choices=["small", "medium", "large"], default="medium")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--loss", type=str, choices=["mdn_beta_nll", "mdn_nll", "gnll", "beta_nll"], default="mdn_beta_nll")
    parser.add_argument("--train-target", type=str, choices=["mu", "sigma", "both"], default="both")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-every", type=int, default=500,
                        help="Validate every N steps")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    args = parser.parse_args()

    # Device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")

    # Data
    train_ds = PlayerDataset(args.train_data)
    test_ds = PlayerDataset(args.test_data)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"), drop_last=True,
    )
    val_loader = DataLoader(
        test_ds, batch_size=args.batch_size * 2, shuffle=False,
        collate_fn=collate_fn, num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # Model
    from model import get_config
    cfg = get_config(args.model_size)
    model = PlayerPredictionModel(cfg)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    # Resume
    if args.resume:
        print(f"Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"  Loaded from epoch {ckpt.get('epoch', '?')}, "
              f"step {ckpt.get('global_step', '?')}")

    # Train
    train(loss_fn=args.loss, train_target=args.train_target,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        val_every_steps=args.val_every,
        output_dir=args.output,
        grad_clip=args.grad_clip,
    )


if __name__ == "__main__":
    main()
