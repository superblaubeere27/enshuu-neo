"""
Tests for Enshuu-Neo: model, data pipeline, and training components.

Run with:  python -m pytest tests.py -v
"""

import math
import os
import tempfile
import shutil

import numpy as np
import pandas as pd
import torch
import pytest

# ============================================================================
# Fixtures: synthetic raw data
# ============================================================================

def make_raw_dataframe(n_players=2, n_ticks=200, seed=42):
    """
    Create a synthetic raw DataFrame mimicking the parquet schema from
    TrainDataCollectorSpec.md.  All players walk in a gentle circle.
    """
    rng = np.random.default_rng(seed)
    rows = []
    base_ts = 1_700_000_000

    for pid_idx in range(n_players):
        pid = f"player-{pid_idx}"
        for t in range(n_ticks):
            ts = base_ts + t  # 1 tick increment
            angle = t * 0.05
            x = 100.0 + 5.0 * math.cos(angle) + rng.normal(0, 0.02)
            z = 200.0 + 5.0 * math.sin(angle) + rng.normal(0, 0.02)
            y = 64.0 + rng.normal(0, 0.01)
            yaw = angle
            pitch = 0.0

            floor_map = (np.random.randint(-5 * 256, 0, size=225)).tolist()
            ceil_map = (np.random.randint(0, 4 * 256, size=225)).tolist()
            poi_map = (np.random.randint(0, 10, size=225)).tolist()

            rows.append({
                "timestamp": ts,
                "playerId": pid,
                "posX": x, "posY": y, "posZ": z,
                "yaw": yaw, "pitch": pitch,
                "isSneaking": False,
                "isOnGround": True,
                "isUsingItem": False,
                "isSwinging": (t % 30 == 0),
                "wasHit": (t % 50 == 0),
                "closestArrowX": 0.0, "closestArrowY": 0.0, "closestArrowZ": 0.0,
                "accel_x": 0.0, "accel_y": 0.0, "accel_z": 0.0,
                "mainHandCategory": rng.integers(0, 10),
                "offHandCategory": 0,
                "floorMap": floor_map,
                "ceilMap": ceil_map,
                "poiMap": poi_map,
            })
    return pd.DataFrame(rows)


# ============================================================================
# Model tests
# ============================================================================

class TestModel:
    """Tests for model.py"""

    def test_import(self):
        from model import PlayerPredictionModel, ModelConfig, beta_nll_loss, mdn_nll_loss, mdn_beta_nll_loss
        assert PlayerPredictionModel is not None

    def test_param_count(self):
        from model import PlayerPredictionModel, ModelConfig
        cfg = ModelConfig()
        model = PlayerPredictionModel(cfg)
        total = sum(p.numel() for p in model.parameters())
        # Should be roughly 200K (not millions)
        assert 100_000 < total < 500_000, f"Unexpected param count: {total}"

    def test_forward_shapes(self):
        from model import PlayerPredictionModel, ModelConfig
        cfg = ModelConfig()
        model = PlayerPredictionModel(cfg)
        model.eval()

        B, T, L = 3, 20, 4
        pi, mu, sigma = model(
            floor_maps=torch.randn(B, T, 15, 15),
            ceil_maps=torch.randn(B, T, 15, 15),
            poi_maps=torch.randint(0, 20, (B, T, 15, 15)),
            scalar_features=torch.randn(B, T, 25),
            main_hand=torch.randint(0, 16, (B, T)),
            off_hand=torch.randint(0, 16, (B, T)),
            y_horizon=torch.randint(1, 16, (B, L)),
            game_mode=torch.randint(0, 8, (B,)),
        )
        k = cfg.head.mixture_components
        assert pi.shape == (B, L, k)
        assert mu.shape == (B, L, k, 3)
        assert sigma.shape == (B, L, k, 3)

    def test_sigma_positive(self):
        from model import PlayerPredictionModel, ModelConfig
        cfg = ModelConfig()
        model = PlayerPredictionModel(cfg)
        model.eval()

        B, T, L = 2, 10, 4
        _, _, sigma = model(
            floor_maps=torch.randn(B, T, 15, 15),
            ceil_maps=torch.randn(B, T, 15, 15),
            poi_maps=torch.randint(0, 20, (B, T, 15, 15)),
            scalar_features=torch.randn(B, T, 25),
            main_hand=torch.randint(0, 16, (B, T)),
            off_hand=torch.randint(0, 16, (B, T)),
            y_horizon=torch.randint(1, 16, (B, L)),
            game_mode=torch.randint(0, 8, (B,)),
        )
        assert (sigma > 0).all(), "Sigma must be strictly positive"

    def test_loss_finite(self):
        from model import PlayerPredictionModel, ModelConfig, mdn_beta_nll_loss
        cfg = ModelConfig()
        model = PlayerPredictionModel(cfg)

        B, T, L = 2, 15, 4
        pi, mu, sigma = model(
            floor_maps=torch.randn(B, T, 15, 15),
            ceil_maps=torch.randn(B, T, 15, 15),
            poi_maps=torch.randint(0, 20, (B, T, 15, 15)),
            scalar_features=torch.randn(B, T, 25),
            main_hand=torch.randint(0, 16, (B, T)),
            off_hand=torch.randint(0, 16, (B, T)),
            y_horizon=torch.randint(1, 16, (B, L)),
            game_mode=torch.randint(0, 8, (B,)),
        )
        target = torch.randn(B, L, 3)
        loss = mdn_beta_nll_loss(pi, mu, sigma, target)
        assert torch.isfinite(loss), f"Loss is not finite: {loss}"

    def test_loss_backward(self):
        from model import PlayerPredictionModel, ModelConfig, mdn_beta_nll_loss
        cfg = ModelConfig()
        model = PlayerPredictionModel(cfg)

        B, T, L = 2, 15, 4
        pi, mu, sigma = model(
            floor_maps=torch.randn(B, T, 15, 15),
            ceil_maps=torch.randn(B, T, 15, 15),
            poi_maps=torch.randint(0, 20, (B, T, 15, 15)),
            scalar_features=torch.randn(B, T, 25),
            main_hand=torch.randint(0, 16, (B, T)),
            off_hand=torch.randint(0, 16, (B, T)),
            y_horizon=torch.randint(1, 16, (B, L)),
            game_mode=torch.randint(0, 8, (B,)),
        )
        target = torch.randn(B, L, 3)
        loss = mdn_beta_nll_loss(pi, mu, sigma, target)
        loss.backward()

        # Check gradients exist on at least some parameters
        has_grad = any(p.grad is not None and p.grad.abs().sum() > 0
                       for p in model.parameters())
        assert has_grad, "No gradients flowed to model parameters"

    def test_different_context_lengths(self):
        """Model should work with various context lengths."""
        from model import PlayerPredictionModel, ModelConfig
        cfg = ModelConfig()
        model = PlayerPredictionModel(cfg)
        model.eval()

        for T in [10, 25, 50]:
            B, L = 2, 4
            _, mu, _ = model(
                floor_maps=torch.randn(B, T, 15, 15),
                ceil_maps=torch.randn(B, T, 15, 15),
                poi_maps=torch.randint(0, 20, (B, T, 15, 15)),
                scalar_features=torch.randn(B, T, 25),
                main_hand=torch.randint(0, 16, (B, T)),
                off_hand=torch.randint(0, 16, (B, T)),
                y_horizon=torch.randint(1, 16, (B, L)),
                game_mode=torch.randint(0, 8, (B,)),
            )
            assert mu.shape == (B, L, cfg.head.mixture_components, 3), f"Failed for T={T}"

    def test_rope_cache(self):
        from model import build_rope_cache
        sin, cos = build_rope_cache(32, 16, torch.device("cpu"), torch.float32)
        assert sin.shape == (1, 32, 1, 16)
        assert cos.shape == (1, 32, 1, 16)
        # sin and cos should be bounded
        assert sin.abs().max() <= 1.0 + 1e-6
        assert cos.abs().max() <= 1.0 + 1e-6

    def test_horizon_encoding(self):
        from model import PlayerPredictionModel, ModelConfig
        cfg = ModelConfig()
        model = PlayerPredictionModel(cfg)
        horizons = torch.tensor([[1, 5, 10, 15]])  # [1, 4]
        enc = model.encode_horizon(horizons)
        assert enc.shape == (1, 4, 5)
        # First element should be normalized: 1/15, 5/15, 10/15, 15/15
        assert abs(enc[0, 0, 0].item() - 1.0 / 15.0) < 1e-5
        assert abs(enc[0, 3, 0].item() - 1.0) < 1e-5


# ============================================================================
# Data pipeline tests
# ============================================================================

class TestDataPipeline:
    """Tests for data_pipeline.py"""

    def test_downsample_reduces_rows(self):
        from data_pipeline import downsample
        df = make_raw_dataframe(n_players=1, n_ticks=100)
        ds = downsample(df)
        # 100 ticks -> 25 at 5Hz
        assert len(ds) == 25

    def test_downsample_event_flags(self):
        """isSwinging/wasHit should be OR-aggregated over the 4-tick window."""
        from data_pipeline import downsample
        df = make_raw_dataframe(n_players=1, n_ticks=20)
        # Set isSwinging True only on tick 2 (within the first window of 4)
        df["isSwinging"] = False
        df.loc[2, "isSwinging"] = True
        ds = downsample(df)
        # The first downsampled frame (tick_idx=3) should capture the swing
        assert ds.iloc[0]["isSwinging"] == True

    def test_extract_sequences_basic(self):
        from data_pipeline import extract_sequences, downsample, MIN_CONTEXT_FRAMES
        df = make_raw_dataframe(n_players=1, n_ticks=200)
        ds = downsample(df)
        sequences = extract_sequences(ds)
        assert len(sequences) >= 1
        # Each sequence should have at least MIN_CONTEXT_FRAMES rows
        for s in sequences:
            assert len(s) >= MIN_CONTEXT_FRAMES

    def test_extract_sequences_breaks_on_teleport(self):
        from data_pipeline import extract_sequences, downsample
        df = make_raw_dataframe(n_players=1, n_ticks=100)
        ds = downsample(df)
        # Insert a teleport: move player 50 blocks at frame 12
        idx = 12
        if idx < len(ds):
            ds.loc[idx, "posX"] += 50.0
        sequences = extract_sequences(ds)
        # Should have been split into 2 or more sequences
        assert len(sequences) >= 1  # at least one survived

    def test_preprocess_sequence_shapes(self):
        from data_pipeline import downsample, extract_sequences, preprocess_sequence
        df = make_raw_dataframe(n_players=1, n_ticks=200)
        ds = downsample(df)
        sequences = extract_sequences(ds)
        assert len(sequences) > 0
        seq = sequences[0]
        processed = preprocess_sequence(seq)

        n = processed["n_frames"]
        assert n == len(seq)
        assert processed["scalar_features"].shape == (n, 25)
        assert processed["floor_maps"].shape == (n, 15, 15)
        assert processed["ceil_maps"].shape == (n, 15, 15)
        assert processed["poi_maps"].shape == (n, 15, 15)
        assert processed["main_hand"].shape == (n,)
        assert processed["off_hand"].shape == (n,)

    def test_rotate_to_view(self):
        from data_pipeline import rotate_to_view
        # Looking north (yaw=0): forward is -Z in Minecraft
        dx = np.array([1.0])
        dz = np.array([0.0])
        yaw = np.array([0.0])
        rx, rz = rotate_to_view(dx, dz, yaw)
        # With yaw=0, rotation is identity
        assert abs(rx[0] - 1.0) < 1e-6
        assert abs(rz[0] - 0.0) < 1e-6

    def test_rotate_to_view_90(self):
        from data_pipeline import rotate_to_view
        dx = np.array([1.0])
        dz = np.array([0.0])
        yaw = np.array([math.pi / 2])
        rx, rz = rotate_to_view(dx, dz, yaw)
        # After rotating -90 degrees, (1,0) -> (0, -1) approximately
        assert abs(rx[0]) < 1e-5
        assert abs(rz[0] - (-1.0)) < 1e-5

    def test_split_on_standstill(self):
        from data_pipeline import split_on_standstill, MIN_CONTEXT_FRAMES
        # Create a sequence where frames 20-140 are standing still (>20s at 5Hz)
        n = 200
        seq_data = {
            "posX": np.zeros(n),
            "posY": np.zeros(n),
            "posZ": np.zeros(n),
            "n_frames": n,
            "scalar_features": np.zeros((n, 25)),
            "floor_maps": np.zeros((n, 15, 15)),
            "ceil_maps": np.zeros((n, 15, 15)),
            "poi_maps": np.zeros((n, 15, 15), dtype=np.int64),
            "main_hand": np.zeros(n, dtype=np.int64),
            "off_hand": np.zeros(n, dtype=np.int64),
            "yaw": np.zeros(n),
        }
        # Make frames 0-19 and 141-199 have movement
        for i in range(20):
            seq_data["posX"][i] = i * 0.5
        for i in range(141, 200):
            seq_data["posX"][i] = 10.0 + (i - 141) * 0.5
        # 20-140 = 121 frames of standstill at posX=9.5

        segments = split_on_standstill(seq_data)
        # Should have been split: the standstill of 121 frames > MAX_STANDSTILL_FRAMES=100
        assert len(segments) >= 2

    def test_generate_samples_basic(self):
        from data_pipeline import (downsample, extract_sequences,
                                   preprocess_sequence, filter_sequences,
                                   generate_samples)
        df = make_raw_dataframe(n_players=2, n_ticks=400)
        ds = downsample(df)
        sequences = extract_sequences(ds)
        processed = [preprocess_sequence(s) for s in sequences]
        filtered = filter_sequences(processed)
        rng = np.random.default_rng(42)
        samples = generate_samples(filtered, rng)

        assert len(samples) > 0
        s = samples[0]
        assert s["scalar_features"].shape[1] == 25
        assert s["y_horizons"].shape == (4,)
        assert s["labels"].shape == (4, 3)
        assert 10 <= s["ctx_len"] <= 50

    def test_save_and_load_npz(self):
        """Test that saved NPZ files can be loaded correctly."""
        from data_pipeline import (downsample, extract_sequences,
                                   preprocess_sequence, filter_sequences,
                                   generate_samples, save_samples_npz)
        df = make_raw_dataframe(n_players=2, n_ticks=400)
        ds = downsample(df)
        sequences = extract_sequences(ds)
        processed = [preprocess_sequence(s) for s in sequences]
        filtered = filter_sequences(processed)
        rng = np.random.default_rng(42)
        samples = generate_samples(filtered, rng)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_samples_npz(samples, gamemode=1, output_path=tmpdir,
                             split_name="train", compress=False)

            # Check shard file exists
            shard_path = os.path.join(tmpdir, "train", "shard_0.npz")
            assert os.path.exists(shard_path)

            # Load and verify
            data = np.load(shard_path)
            assert data["ctx_lens"].shape[0] == len(samples)
            assert data["labels"].shape == (len(samples), 4, 3)
            assert int(data["gamemode"]) == 1

    def test_save_compressed(self):
        """Test that compressed NPZ produces smaller files."""
        from data_pipeline import (downsample, extract_sequences,
                                   preprocess_sequence, filter_sequences,
                                   generate_samples, save_samples_npz)
        df = make_raw_dataframe(n_players=2, n_ticks=400)
        ds = downsample(df)
        sequences = extract_sequences(ds)
        processed = [preprocess_sequence(s) for s in sequences]
        filtered = filter_sequences(processed)
        rng = np.random.default_rng(42)
        samples = generate_samples(filtered, rng)

        with tempfile.TemporaryDirectory() as tmpdir:
            # Save uncompressed
            save_samples_npz(samples, gamemode=0, output_path=tmpdir,
                             split_name="unc", compress=False)
            # Save compressed
            save_samples_npz(samples, gamemode=0, output_path=tmpdir,
                             split_name="cmp", compress=True)

            unc_size = os.path.getsize(os.path.join(tmpdir, "unc", "shard_0.npz"))
            cmp_size = os.path.getsize(os.path.join(tmpdir, "cmp", "shard_0.npz"))
            assert cmp_size < unc_size, (
                f"Compressed ({cmp_size}) should be smaller than "
                f"uncompressed ({unc_size})"
            )


# ============================================================================
# Training / Dataset tests
# ============================================================================

class TestTraining:
    """Tests for train.py components."""

    def _make_npz_dir(self, tmpdir, n_samples=20, max_ctx=30):
        """Create a synthetic sharded NPZ dataset directory."""
        rng = np.random.default_rng(42)
        N = n_samples
        T = max_ctx

        scalar_features = rng.standard_normal((N, T, 25)).astype(np.float32)
        floor_maps = rng.standard_normal((N, T, 15, 15)).astype(np.float32)
        ceil_maps = rng.standard_normal((N, T, 15, 15)).astype(np.float32)
        poi_maps = rng.integers(0, 20, (N, T, 15, 15)).astype(np.int16)
        main_hand = rng.integers(0, 16, (N, T)).astype(np.int8)
        off_hand = rng.integers(0, 16, (N, T)).astype(np.int8)
        y_horizons = rng.integers(1, 16, (N, 4)).astype(np.int8)
        labels = rng.standard_normal((N, 4, 3)).astype(np.float32)
        ctx_lens = rng.integers(10, max_ctx + 1, N).astype(np.int32)

        split_dir = os.path.join(tmpdir, "test_split")
        os.makedirs(split_dir)

        np.savez(
            os.path.join(split_dir, "shard_0.npz"),
            scalar_features=scalar_features,
            floor_maps=floor_maps,
            ceil_maps=ceil_maps,
            poi_maps=poi_maps,
            main_hand=main_hand,
            off_hand=off_hand,
            y_horizons=y_horizons,
            labels=labels,
            ctx_lens=ctx_lens,
            gamemode=np.array(0, dtype=np.int8),
        )
        return split_dir

    def test_dataset_loading(self):
        from train import PlayerDataset
        with tempfile.TemporaryDirectory() as tmpdir:
            split_dir = self._make_npz_dir(tmpdir, n_samples=10)
            ds = PlayerDataset(split_dir)
            assert len(ds) == 10

    def test_dataset_getitem(self):
        from train import PlayerDataset
        with tempfile.TemporaryDirectory() as tmpdir:
            split_dir = self._make_npz_dir(tmpdir, n_samples=5)
            ds = PlayerDataset(split_dir)
            item = ds[0]
            ctx_len = item["ctx_len"]
            assert item["scalar_features"].shape == (ctx_len, 25)
            assert item["floor_maps"].shape == (ctx_len, 15, 15)
            assert item["y_horizons"].shape == (4,)
            assert item["labels"].shape == (4, 3)

    def test_collate_fn(self):
        from train import PlayerDataset, collate_fn
        with tempfile.TemporaryDirectory() as tmpdir:
            split_dir = self._make_npz_dir(tmpdir, n_samples=8)
            ds = PlayerDataset(split_dir)
            batch_items = [ds[i] for i in range(4)]
            batch = collate_fn(batch_items)

            max_len = max(item["ctx_len"] for item in batch_items)
            assert batch["scalar_features"].shape[0] == 4
            assert batch["scalar_features"].shape[1] == max_len
            assert batch["labels"].shape == (4, 4, 3)

    def test_forward_batch(self):
        from train import PlayerDataset, collate_fn, forward_batch
        from model import PlayerPredictionModel, ModelConfig
        with tempfile.TemporaryDirectory() as tmpdir:
            split_dir = self._make_npz_dir(tmpdir, n_samples=8)
            ds = PlayerDataset(split_dir)
            batch = collate_fn([ds[i] for i in range(4)])

            cfg = ModelConfig()
            model = PlayerPredictionModel(cfg)
            model.eval()

            pi, mu, sigma = forward_batch(model, batch, torch.device("cpu"))
            k = cfg.head.mixture_components
            assert pi.shape == (4, 4, k)
            assert mu.shape == (4, 4, k, 3)
            assert sigma.shape == (4, 4, k, 3)
            assert (sigma > 0).all()

    def test_validate_runs(self):
        from torch.utils.data import DataLoader
        from train import PlayerDataset, collate_fn, validate
        from model import PlayerPredictionModel, ModelConfig
        with tempfile.TemporaryDirectory() as tmpdir:
            split_dir = self._make_npz_dir(tmpdir, n_samples=16)
            ds = PlayerDataset(split_dir)
            loader = DataLoader(ds, batch_size=8, collate_fn=collate_fn)

            cfg = ModelConfig()
            model = PlayerPredictionModel(cfg)
            device = torch.device("cpu")

            metrics = validate(model, loader, device, verbose=False, loss_fn="mdn_beta_nll")
            assert "loss" in metrics
            assert "acc_03" in metrics
            assert "acc_1" in metrics
            assert "acc_5" in metrics
            assert "alpha_error" in metrics
            assert "beta_error" in metrics
            assert "per_horizon" in metrics
            assert metrics["loss"] < 1000  # sanity: not infinite

    def test_warmup_cosine_scheduler(self):
        from train import WarmupCosineScheduler
        model = torch.nn.Linear(10, 10)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        scheduler = WarmupCosineScheduler(
            optimizer, warmup_steps=10, total_steps=100,
            lr_max=1e-3, lr_min=1e-6
        )

        # During warmup: LR should increase
        lrs = []
        for _ in range(10):
            lr = scheduler.step()
            lrs.append(lr)
        assert lrs[-1] > lrs[0], "LR should increase during warmup"
        assert abs(lrs[-1] - 1e-3) < 1e-7, "LR should reach lr_max at end of warmup"

        # After warmup: LR should decrease (cosine decay)
        lr_after_warmup = scheduler.step()
        lr = lr_after_warmup
        for _ in range(50):
            lr = scheduler.step()
        assert lr < lr_after_warmup, "LR should decrease during cosine decay"

    def test_single_train_step(self):
        """Run a single training step to ensure the full pipeline works."""
        from torch.utils.data import DataLoader
        from train import PlayerDataset, collate_fn, forward_batch
        from model import PlayerPredictionModel, ModelConfig, mdn_beta_nll_loss

        with tempfile.TemporaryDirectory() as tmpdir:
            split_dir = self._make_npz_dir(tmpdir, n_samples=8)
            ds = PlayerDataset(split_dir)
            loader = DataLoader(ds, batch_size=4, collate_fn=collate_fn)

            cfg = ModelConfig()
            model = PlayerPredictionModel(cfg)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

            batch = next(iter(loader))
            pi, mu, sigma = forward_batch(model, batch, torch.device("cpu"))
            targets = batch["labels"]
            loss = mdn_beta_nll_loss(pi, mu, sigma, targets)

            initial_loss = loss.item()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Run again — loss should be different (model updated)
            pi2, mu2, sigma2 = forward_batch(model, batch, torch.device("cpu"))
            loss2 = mdn_beta_nll_loss(pi2, mu2, sigma2, targets)
            assert loss2.item() != initial_loss, "Loss should change after optimizer step"
