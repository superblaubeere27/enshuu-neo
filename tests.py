"""
Unit & Integration Tests — Enshuu-Neo MTR Architecture & 20 Hz Data Pipeline

Verifies:
  1. Synthetic 20 Hz Parquet -> data_pipeline -> NPZ shards & k-Means anchors
     (including POI 100->19 mapping, extreme arrow_dist filtering, other-player entities,
      sub-block offsets, and PvP behavior labels)
  2. MTRDataset + X-axis flip augmentation symmetry
  3. MTRPlayerPredictor forward/backward shapes & gradient flow
     (both use_voxel=False / 15x15 BEV and use_voxel=True / 41x41 BEV + 13x9x13 Voxel)
  4. Deep Supervision + Soft/Hard WTA + Focal Behavior losses
  5. DiscreteYawHysteresis 55-degree live switching rule
  6. End-to-end train_one_epoch + evaluate smoke test
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch.utils.data import DataLoader

from data_pipeline import (
    ACTION_TIME_CAP_SEC,
    ACTION_TIME_TAU_SEC,
    BEHAVIOR_NAMES_V2,
    BEV_SIZE_V2,
    ENTITY_FEAT_DIM,
    ENTITY_FEAT_DIM_V2,
    ENTITY_NUM_TYPES_V2,
    HISTORY_DT_SEC,
    ITEM_NUM_CLASSES_V2,
    MAP_SIZE,
    MAX_ENTITIES,
    NUM_BEHAVIORS,
    NUM_BEHAVIORS_V2,
    NUM_ENTITY_STEPS,
    NUM_FUTURE_WAYPOINTS,
    NUM_HISTORY_TOKENS,
    POI_NUM_CLASSES_V2,
    POI_PLAYER_MAPPED_ID,
    POI_PLAYER_RAW_ID,
    TARGET_CONT_DIM,
    TARGET_CONT_DIM_V2,
    VOXEL_NUM_CLASSES_V2,
    VOXEL_SHAPE_ZYX_V2,
    build_v2_entity_tracks,
    compute_action_duration_and_recency,
    compute_kmeans_anchors,
    compute_smoothed_velocity,
    extract_entities_v2,
    generate_samples_from_split,
    load_parquet_table,
    map_poi_values,
    process_v2_dataset,
    quantize_yaw_90,
    rotate_xz,
    save_mtr_shards,
)
from eval_mtr import run_modality_ablation
from model import (
    DiscreteYawHysteresis,
    MTRPlayerPredictor,
    get_mtr_config,
    mtr_loss,
    select_best_aim_for_ray,
)
from train import (
    MTRDataset,
    apply_x_flip_numpy,
    evaluate,
    train_one_epoch,
)


def _write_synthetic_parquet(path: Path, n_ticks: int = 450) -> None:
    """Create a realistic 20 Hz Parquet file with 2 players, jumps, swings, and an outlier arrow."""
    rows = {
        "timestamp": [],
        "playerId": [],
        "posX": [],
        "posY": [],
        "posZ": [],
        "yaw": [],
        "pitch": [],
        "isSneaking": [],
        "isOnGround": [],
        "isUsingItem": [],
        "isSwinging": [],
        "wasHit": [],
        "closestArrowX": [],
        "closestArrowY": [],
        "closestArrowZ": [],
        "mainHandCategory": [],
        "offHandCategory": [],
        "floorMap": [],
        "ceilMap": [],
        "poiMap": [],
    }

    base_floor = [0] * (MAP_SIZE * MAP_SIZE)
    base_ceil = [int(4.0 * 256)] * (MAP_SIZE * MAP_SIZE)
    base_poi = [0] * (MAP_SIZE * MAP_SIZE)
    base_poi[0] = POI_PLAYER_RAW_ID  # verify 100 -> 19 mapping
    base_poi[5] = 7

    for t in range(n_ticks):
        ts = 1_700_000_000 + t
        # Player A: runs forward + strafes + periodic jumps & swings
        px_a = 10.25 + 1.5 * math.sin(t / 15.0)
        py_a = 64.0 + (0.6 if (t % 40) in (5, 6, 7, 8) else 0.0)
        pz_a = -5.75 + 0.22 * t
        on_ground_a = (t % 40) not in (5, 6, 7, 8)

        # Inject extreme outlier arrow on odd ticks, valid arrow on even ticks
        if t % 2 == 0:
            ax, ay, az = 3.0, 0.5, 4.0
        else:
            ax, ay, az = 50000.0, 0.0, 50000.0

        rows["timestamp"].append(ts)
        rows["playerId"].append("player-A")
        rows["posX"].append(px_a)
        rows["posY"].append(py_a)
        rows["posZ"].append(pz_a)
        rows["yaw"].append(0.25)
        rows["pitch"].append(-0.1)
        rows["isSneaking"].append(False)
        rows["isOnGround"].append(on_ground_a)
        rows["isUsingItem"].append((t % 30) < 3)
        rows["isSwinging"].append((t % 25) == 0)
        rows["wasHit"].append(False)
        rows["closestArrowX"].append(ax)
        rows["closestArrowY"].append(ay)
        rows["closestArrowZ"].append(az)
        rows["mainHandCategory"].append(1)
        rows["offHandCategory"].append(0)
        rows["floorMap"].append(base_floor)
        rows["ceilMap"].append(base_ceil)
        rows["poiMap"].append(base_poi)

        # Player B: nearby opponent 6 blocks away
        rows["timestamp"].append(ts)
        rows["playerId"].append("player-B")
        rows["posX"].append(px_a + 4.0)
        rows["posY"].append(64.0)
        rows["posZ"].append(pz_a + 4.5)
        rows["yaw"].append(-1.2)
        rows["pitch"].append(0.0)
        rows["isSneaking"].append(False)
        rows["isOnGround"].append(True)
        rows["isUsingItem"].append(False)
        rows["isSwinging"].append(False)
        rows["wasHit"].append(False)
        rows["closestArrowX"].append(0.0)
        rows["closestArrowY"].append(0.0)
        rows["closestArrowZ"].append(0.0)
        rows["mainHandCategory"].append(2)
        rows["offHandCategory"].append(0)
        rows["floorMap"].append(base_floor)
        rows["ceilMap"].append(base_ceil)
        rows["poiMap"].append(base_poi)

    table = pa.table(rows)
    pq.write_table(table, path)


def test_poi_mapping_preserves_player_id():
    raw = np.array([0, 5, 18, 25, POI_PLAYER_RAW_ID], dtype=np.int32)
    mapped = map_poi_values(raw)
    assert mapped.tolist() == [0, 5, 18, 18, POI_PLAYER_MAPPED_ID]


def test_pipeline_end_to_end_and_kmeans(tmp_path: Path):
    pq_dir = tmp_path / "raw"
    pq_dir.mkdir()
    _write_synthetic_parquet(pq_dir / "session.parquet", n_ticks=450)

    raw = load_parquet_table(str(pq_dir))
    samples = generate_samples_from_split(
        raw, rotation_mode="continuous", stride_ticks=20, min_history_ticks=40, max_stationary_ratio=1.0
    )
    assert len(samples) >= 20

    s = samples[0]
    assert s["target_cont"].shape == (NUM_HISTORY_TOKENS, TARGET_CONT_DIM)
    assert s["entity_feats"].shape == (MAX_ENTITIES, NUM_ENTITY_STEPS, ENTITY_FEAT_DIM)
    assert s["floor_map"].shape == (MAP_SIZE, MAP_SIZE)
    assert s["future_traj"].shape == (NUM_FUTURE_WAYPOINTS, 3)
    assert s["behavior_labels"].shape == (NUM_BEHAVIORS,)

    # Other player entity must be detected (entity_type == 1) and unmasked
    assert np.any(s["entity_types"] == 1)
    # Extreme 50000-block arrow must NEVER leak into entity_feats
    assert np.max(np.abs(s["entity_feats"][..., :3])) < 100.0
    # POI 100 must be mapped to 19
    assert s["poi_map"][0, 0] == POI_PLAYER_MAPPED_ID

    out_dir = tmp_path / "processed"
    save_mtr_shards(samples, gamemode=0, output_dir=str(out_dir), split_name="train")
    trajs = np.stack([x["future_traj"] for x in samples], axis=0)
    anchors = compute_kmeans_anchors(trajs, num_modes=6, num_iters=20)
    assert anchors.shape == (6, NUM_FUTURE_WAYPOINTS, 3)
    assert np.isfinite(anchors).all()


def test_x_flip_augmentation_involution(tmp_path: Path):
    pq_dir = tmp_path / "raw"
    pq_dir.mkdir()
    _write_synthetic_parquet(pq_dir / "session.parquet", n_ticks=200)
    raw = load_parquet_table(str(pq_dir))
    samples = generate_samples_from_split(raw, stride_ticks=50, min_history_ticks=40, max_stationary_ratio=1.0)
    s0 = samples[0]

    flipped = apply_x_flip_numpy(s0)
    double_flipped = apply_x_flip_numpy(flipped)

    assert np.allclose(flipped["future_traj"][:, 0], -s0["future_traj"][:, 0])
    assert np.allclose(flipped["future_traj"][:, 1:], s0["future_traj"][:, 1:])
    assert np.array_equal(flipped["poi_map"], s0["poi_map"][:, ::-1])
    assert np.allclose(double_flipped["future_traj"], s0["future_traj"], atol=1e-6)
    assert np.allclose(double_flipped["target_cont"], s0["target_cont"], atol=1e-5)


@pytest.mark.parametrize("use_voxel,bev_size,bev_radius", [(False, 15, 7.5), (True, 41, 20.5)])
def test_mtr_model_forward_and_gradients(use_voxel: bool, bev_size: int, bev_radius: float):
    cfg = get_mtr_config(
        "base",
        use_voxel=use_voxel,
        bev_size=bev_size,
        bev_radius=bev_radius,
        encoder_layers=2,
        decoder_layers=3,
    )
    model = MTRPlayerPredictor(cfg)
    assert not model.anchors.requires_grad

    B = 4
    kwargs = dict(
        target_cont=torch.randn(B, cfg.num_history_tokens, cfg.target_cont_dim),
        target_main_hand=torch.randint(0, cfg.item_num_classes, (B, cfg.num_history_tokens)),
        target_off_hand=torch.randint(0, cfg.item_num_classes, (B, cfg.num_history_tokens)),
        target_mask=torch.zeros(B, cfg.num_history_tokens, dtype=torch.bool),
        history_dt_sec=torch.from_numpy(HISTORY_DT_SEC),
        entity_feats=torch.randn(B, cfg.max_entities, cfg.entity_steps, cfg.entity_feat_dim),
        entity_types=torch.randint(0, cfg.entity_num_types, (B, cfg.max_entities)),
        entity_pos_t0=torch.randn(B, cfg.max_entities, 3),
        entity_mask=torch.zeros(B, cfg.max_entities, dtype=torch.bool),
        floor_map=torch.randn(B, bev_size, bev_size),
        ceil_map=torch.rand(B, bev_size, bev_size) * 4.0,
        poi_map=torch.randint(0, cfg.poi_num_classes, (B, bev_size, bev_size)),
        gamemode=torch.zeros(B, dtype=torch.long),
    )
    # Mask some history and entity tokens to test key_padding_mask
    kwargs["target_mask"][:, :10] = True
    kwargs["entity_mask"][:, 4:] = True

    if use_voxel:
        vx, vy, vz = cfg.voxel_dims
        kwargs["voxel_grid"] = torch.randint(0, cfg.voxel_num_classes, (B, vz, vy, vx))

    out = model(**kwargs)
    assert out["trajs"].shape == (B, cfg.num_modes, cfg.num_future_waypoints, 3)
    assert out["sigmas"].shape == (B, cfg.num_modes, cfg.num_future_waypoints, 3)
    assert out["rhos"].shape == (B, cfg.num_modes, cfg.num_future_waypoints)
    assert (out["rhos"].abs() < 0.96).all()
    assert out["mode_logits"].shape == (B, cfg.num_modes)
    assert out["behavior_logits"].shape == (B, cfg.num_modes, cfg.num_behaviors)
    assert out["behavior_probs"].shape == (B, cfg.num_behaviors)
    assert len(out["layer_trajs"]) == cfg.decoder_layers

    gt_traj = torch.randn(B, cfg.num_future_waypoints, 3)
    gt_beh = torch.randint(0, 2, (B, cfg.num_behaviors)).float()
    ego_ray = torch.randn(B, 3)

    # Soft WTA warmup + Hard WTA with beta_nll (bivariate XZ+Y + ortho ray loss + soft cls) and gaussian_nll
    for reg_type in ("beta_nll", "gaussian_nll"):
        for temp in (0.8, None):
            model.zero_grad()
            out = model(**kwargs)
            loss, stats = mtr_loss(
                out,
                gt_traj,
                behavior_targets=gt_beh,
                ego_ray_dir=ego_ray,
                reg_type=reg_type,
                soft_wta_temp=temp,
            )
            assert torch.isfinite(loss)
            assert stats["ortho_loss"] >= 0.0
            loss.backward()
            grads_present = sum(1 for p in model.parameters() if p.requires_grad and p.grad is not None)
            assert grads_present > 0
            for name, p in model.named_parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"


def test_select_best_aim_for_ray():
    # Two modes: Mode 0 has lower pi (0.4) but tight sigma; Mode 1 has higher pi (0.6) but huge sigma.
    # Projected density orthogonal to ray [1,0,0] should favor Mode 0's sharp peak!
    B, K, T = 2, 2, 4
    trajs = torch.zeros(B, K, T, 3)
    trajs[:, 0, :, 2] = 2.0
    trajs[:, 1, :, 2] = -2.0
    sigmas = torch.ones(B, K, T, 3)
    sigmas[:, 0] = 0.2
    sigmas[:, 1] = 2.5
    rhos = torch.zeros(B, K, T)
    mode_logits = torch.tensor([[math.log(0.4), math.log(0.6)]] * B)

    best_aim, best_score = select_best_aim_for_ray(
        trajs, sigmas, rhos, mode_logits, torch.tensor([1.0, 0.0, 0.0]), t_idx=1
    )
    assert best_aim.shape == (B, 3)
    assert torch.isfinite(best_score).all()
    assert torch.allclose(best_aim[:, 2], torch.full((B,), 2.0), atol=1e-4)


def test_ray_hits_hitbox_geometry():
    from eval_mtr import ray_hits_hitbox_np

    pred = np.array([[0.0, 0.0, 0.0]])
    # Ray along +X: any X offset hits iff |dy| <= 0.8 and |dz| <= 0.3
    assert ray_hits_hitbox_np(np.array([[10.0, 0.79, 0.29]]), pred, (1.0, 0.0, 0.0))[0]
    assert not ray_hits_hitbox_np(np.array([[10.0, 0.81, 0.0]]), pred, (1.0, 0.0, 0.0))[0]
    assert not ray_hits_hitbox_np(np.array([[0.0, 0.0, 0.31]]), pred, (1.0, 0.0, 0.0))[0]
    # Ray along +Z: any Z offset hits iff |dx| <= 0.3 and |dy| <= 0.8
    assert ray_hits_hitbox_np(np.array([[0.29, -0.79, -5.0]]), pred, (0.0, 0.0, 1.0))[0]
    assert not ray_hits_hitbox_np(np.array([[0.31, 0.0, 0.0]]), pred, (0.0, 0.0, 1.0))[0]


def test_discrete_yaw_hysteresis():
    h = DiscreteYawHysteresis(threshold_deg=55.0)
    assert math.isclose(h.update(math.radians(10.0)), 0.0, abs_tol=1e-6)
    # 50 deg < 55 deg -> stays in sector 0
    assert math.isclose(h.update(math.radians(50.0)), 0.0, abs_tol=1e-6)
    # 60 deg > 55 deg -> switches to 90 deg
    assert math.isclose(h.update(math.radians(60.0)), math.pi / 2, abs_tol=1e-6)
    # 40 deg is within 50 deg of 90 deg -> stays in 90 deg sector
    assert math.isclose(h.update(math.radians(40.0)), math.pi / 2, abs_tol=1e-6)


def test_train_and_eval_smoke(tmp_path: Path):
    pq_dir = tmp_path / "raw"
    pq_dir.mkdir()
    _write_synthetic_parquet(pq_dir / "session.parquet", n_ticks=450)
    raw = load_parquet_table(str(pq_dir))
    samples = generate_samples_from_split(raw, stride_ticks=15, min_history_ticks=40, max_stationary_ratio=1.0)

    out_dir = tmp_path / "processed"
    save_mtr_shards(samples, gamemode=0, output_dir=str(out_dir), split_name="train")
    save_mtr_shards(samples[:8], gamemode=0, output_dir=str(out_dir), split_name="test")

    train_ds = MTRDataset(str(out_dir / "train"), augment_x_flip=True)
    val_ds = MTRDataset(str(out_dir / "test"), augment_x_flip=False)
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False)

    cfg = get_mtr_config("base", encoder_layers=2, decoder_layers=3)
    anchors = compute_kmeans_anchors(train_ds.get_all_future_trajs(), num_modes=6)
    model = MTRPlayerPredictor(cfg, anchors=torch.from_numpy(anchors))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    tr_stats = train_one_epoch(model, train_loader, opt, torch.device("cpu"), epoch=1)
    assert math.isfinite(tr_stats["loss"])

    val_metrics = evaluate(model, val_loader, torch.device("cpu"))
    for key in ("minADE6@1s", "minFDE6@1s", "minADE6@5s", "minFDE6@5s", "mode_brier", "beh_macro_f1"):
        assert key in val_metrics
        assert math.isfinite(val_metrics[key])


def test_discrete_90_rotation_exact_inverse():
    # Must match WorldState.java local (lx, lz) -> world (dx, dz) across all 4 sectors
    lx, lz = 5.0, -11.0
    for sector, yaw_deg in [(0, 0.0), (1, 90.0), (2, 180.0), (3, -90.0)]:
        yaw_rad = math.radians(yaw_deg)
        anchor_yaw = quantize_yaw_90(yaw_rad)
        if sector == 0:
            dx, dz = lx, lz
        elif sector == 1:
            dx, dz = -lz, lx
        elif sector == 2:
            dx, dz = -lx, -lz
        else:
            dx, dz = lz, -lx
        rx, rz = rotate_xz(np.array([dx]), np.array([dz]), anchor_yaw)
        assert np.allclose([rx[0], rz[0]], [lx, lz], atol=1e-6)


def _write_synthetic_v2_match(
    players_path: Path, entities_path: Path, gamemode: int, n_ticks: int = 320
) -> None:
    from extract_replays import ENTITY_PARQUET_SCHEMA, PLAYER_PARQUET_SCHEMA

    fl_bytes = (np.zeros(BEV_SIZE_V2 * BEV_SIZE_V2, dtype="<i2")).tobytes()
    ce_bytes = (np.full(BEV_SIZE_V2 * BEV_SIZE_V2, int(4.0 * 256), dtype="<i2")).tobytes()
    poi_arr = np.zeros(BEV_SIZE_V2 * BEV_SIZE_V2, dtype=np.uint8)
    poi_arr[10] = 18  # IRON_GOLD_BLOCK
    poi_arr[11] = 19  # DIAMOND_BLOCK
    poi_arr[12] = 20  # EMERALD_BLOCK
    poi_arr[13] = 21  # BED
    poi_arr[14] = 22  # ITEM_OTHER_EQUIP
    poi_arr[15] = 23  # ITEM_RESOURCE
    poi_arr[16] = 24  # OTHER_PLAYER
    poi_bytes = poi_arr.tobytes()

    bfl_arr = np.zeros(BEV_SIZE_V2 * BEV_SIZE_V2, dtype=np.uint8)
    bfl_arr[0] = 1  # water
    bfl_arr[1] = 2  # lava
    bfl_arr[2] = 4  # eye blocked
    bfl_bytes = bfl_arr.tobytes()

    vox_arr = np.zeros(VOXEL_SHAPE_ZYX_V2, dtype=np.uint8)
    vox_arr[1, 4, 2] = 18
    vox_arr[2, 4, 3] = 19
    vox_arr[3, 4, 4] = 20
    vox_arr[4, 4, 5] = 21
    vox_arr[5, 4, 6] = 22
    vox_arr[6, 4, 7] = 23
    vox_bytes = vox_arr.tobytes()

    p_rows = {name: [] for name in PLAYER_PARQUET_SCHEMA.names}
    e_rows = {name: [] for name in ENTITY_PARQUET_SCHEMA.names}

    for t in range(n_ticks):
        has_maps = (t % 5 == 0)
        for is_rec, pid, x_off, z_off in [
            (False, "player-A", 0.0, 0.0),
            (True, "player-B", 4.0, 5.0),
        ]:
            px = 10.25 + x_off + 1.5 * math.sin(t / 15.0)
            py = 64.0 + (0.6 if (t % 40) in (5, 6, 7, 8) else 0.0)
            pz = -5.75 + z_off + 0.22 * t
            p_rows["tick"].append(t)
            p_rows["gamemode"].append(gamemode)
            p_rows["playerId"].append(pid)
            p_rows["isRecordingPlayer"].append(is_rec)
            p_rows["posX"].append(px)
            p_rows["posY"].append(py)
            p_rows["posZ"].append(pz)
            p_rows["yaw"].append(1.57 if not is_rec else -1.57)
            p_rows["pitch"].append(-0.1)
            p_rows["isOnGround"].append((t % 40) not in (5, 6, 7, 8))
            p_rows["isSneaking"].append(False)
            p_rows["isSprinting"].append(not is_rec)
            p_rows["isUsingItem"].append((t % 30) < 3)
            p_rows["isSwinging"].append((t % 20) == 0)
            p_rows["wasHit"].append(False)
            p_rows["didPlaceBlock"].append((t % 30) == 10)
            p_rows["hasMaps"].append(has_maps)
            p_rows["swingProgress"].append(0.5 if (t % 20) == 0 else 0.0)
            p_rows["hurtTime"].append(0.0)
            p_rows["armorPoints"].append(0.6)
            p_rows["effectSpeed"].append(not is_rec)
            p_rows["effectSlowness"].append(False)
            p_rows["effectJumpBoost"].append(False)
            p_rows["mainHandCategory"].append(13 if not is_rec else 5)
            p_rows["offHandCategory"].append(4)
            p_rows["yawSector"].append(1)
            p_rows["floorMap"].append(fl_bytes if has_maps else None)
            p_rows["ceilMap"].append(ce_bytes if has_maps else None)
            p_rows["poiMap"].append(poi_bytes if has_maps else None)
            p_rows["bevFlags"].append(bfl_bytes if has_maps else None)
            p_rows["voxelGrid"].append(vox_bytes if has_maps else None)

        # Nearby arrow, pearl, resource item, equip item
        for eid, etype, dx, dz in [(101, 2, 2.0, 2.0), (102, 3, -3.0, 1.0), (103, 6, 1.0, 3.0), (104, 7, -1.5, 2.0)]:
            e_rows["tick"].append(t)
            e_rows["entityId"].append(eid)
            e_rows["entityType"].append(etype)
            e_rows["posX"].append(10.25 + dx)
            e_rows["posY"].append(64.0)
            e_rows["posZ"].append(-5.75 + 0.22 * t + dz)
            e_rows["vx"].append(0.0)
            e_rows["vy"].append(0.0)
            e_rows["vz"].append(4.4)
            e_rows["yaw"].append(0.0)
            e_rows["pitch"].append(0.0)

    pq.write_table(pa.table(p_rows, schema=PLAYER_PARQUET_SCHEMA), players_path)
    pq.write_table(pa.table(e_rows, schema=ENTITY_PARQUET_SCHEMA), entities_path)


def test_v2_pipeline_and_model_end_to_end(tmp_path: Path):
    raw_dir = tmp_path / "v2_raw"
    (raw_dir / "players").mkdir(parents=True)
    (raw_dir / "entities").mkdir(parents=True)

    _write_synthetic_v2_match(
        raw_dir / "players" / "players_m1_BedWars.parquet",
        raw_dir / "entities" / "entities_m1_BedWars.parquet",
        gamemode=3,
        n_ticks=320,
    )
    _write_synthetic_v2_match(
        raw_dir / "players" / "players_m2_BedWars.parquet",
        raw_dir / "entities" / "entities_m2_BedWars.parquet",
        gamemode=3,
        n_ticks=320,
    )
    _write_synthetic_v2_match(
        raw_dir / "players" / "players_m3_PvP.parquet",
        raw_dir / "entities" / "entities_m3_PvP.parquet",
        gamemode=0,
        n_ticks=320,
    )

    out_dir = tmp_path / "processed_v2"
    summary = process_v2_dataset(
        str(raw_dir), str(out_dir), stride_ticks=10, min_history_ticks=40, max_stationary_ratio=1.0
    )
    assert summary["total_train"] > 0
    assert summary["total_test"] > 0
    assert summary["anchors_shape"] == (8, NUM_FUTURE_WAYPOINTS, 3)

    train_ds = MTRDataset(str(out_dir / "train"), augment_x_flip=False)
    val_ds = MTRDataset(str(out_dir / "test"), augment_x_flip=False)
    item = train_ds[0]

    assert item["target_cont"].shape == (NUM_HISTORY_TOKENS, TARGET_CONT_DIM_V2)
    assert item["entity_feats"].shape == (MAX_ENTITIES, NUM_ENTITY_STEPS, ENTITY_FEAT_DIM_V2)
    assert item["entity_main_hand"].shape == (MAX_ENTITIES, NUM_ENTITY_STEPS)
    assert item["floor_map"].shape == (BEV_SIZE_V2, BEV_SIZE_V2)
    assert item["bev_flags"].shape == (BEV_SIZE_V2, BEV_SIZE_V2)
    assert item["voxel_grid"].shape == VOXEL_SHAPE_ZYX_V2
    assert item["behavior_labels"].shape == (NUM_BEHAVIORS_V2,)

    # Check entity types (player=1, arrow=2, pearl=3, item_res=6, item_equip=7), is_ego, and held items
    valid_et = item["entity_types"][~item["entity_mask"]].tolist()
    assert 1 in valid_et and 6 in valid_et and 7 in valid_et
    assert torch.any(item["entity_feats"][..., 10] > 0.5)  # is_ego present for neighbor recording player
    assert torch.any(item["entity_main_hand"] > 0)        # neighbor player's mainHandCategory present

    # Check POIs 18..24 preserved
    for poi_id in (18, 19, 20, 21, 22, 23, 24):
        assert (item["poi_map"] == poi_id).any()

    # Verify v2 X-flip involution (including sub_x at col 30, entity_feats 31 dims, entity_main_hand, bev_flags, voxel_grid)
    s_raw = {k: train_ds.shards[0][k][0] for k in (
        "target_cont", "target_main_hand", "target_off_hand", "target_mask",
        "entity_feats", "entity_types", "entity_pos_t0", "entity_mask", "entity_main_hand",
        "floor_map", "ceil_map", "poi_map", "bev_flags", "voxel_grid",
        "future_traj", "behavior_labels",
    )}
    flipped = apply_x_flip_numpy(s_raw)
    dbl = apply_x_flip_numpy(flipped)
    assert np.array_equal(flipped["bev_flags"], s_raw["bev_flags"][:, ::-1])
    assert np.array_equal(flipped["voxel_grid"], s_raw["voxel_grid"][:, :, ::-1])
    assert np.array_equal(flipped["entity_main_hand"], s_raw["entity_main_hand"])
    assert np.allclose(flipped["entity_feats"][..., 12:], s_raw["entity_feats"][..., 12:], atol=1e-6)
    assert np.allclose(dbl["entity_feats"], s_raw["entity_feats"], atol=1e-5)
    assert np.allclose(dbl["target_cont"], s_raw["target_cont"], atol=1e-5)

    # End-to-end model forward/train/eval smoke test with v2 config + new entity encoder upgrades
    anchors = np.load(out_dir / "anchors.npy")
    cfg = get_mtr_config(
        "base",
        num_modes=int(anchors.shape[0]),
        encoder_layers=2,
        decoder_layers=3,
        use_voxel=True,
        bev_size=BEV_SIZE_V2,
        bev_radius=BEV_SIZE_V2 / 2.0,
        target_cont_dim=TARGET_CONT_DIM_V2,
        entity_feat_dim=ENTITY_FEAT_DIM_V2,
        entity_num_types=ENTITY_NUM_TYPES_V2,
        item_num_classes=ITEM_NUM_CLASSES_V2,
        poi_num_classes=POI_NUM_CLASSES_V2,
        voxel_num_classes=VOXEL_NUM_CLASSES_V2,
        num_behaviors=NUM_BEHAVIORS_V2,
        use_entity_item_embed=True,
        entity_input_norm=True,
    )
    model = MTRPlayerPredictor(cfg, anchors=torch.from_numpy(anchors))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tr_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    va_loader = DataLoader(val_ds, batch_size=4, shuffle=False)

    tr_stats = train_one_epoch(model, tr_loader, opt, torch.device("cpu"), epoch=1)
    assert math.isfinite(tr_stats["loss"])
    val_metrics = evaluate(model, va_loader, torch.device("cpu"))
    assert "beh_f1_block_place_1s" in val_metrics
    assert math.isfinite(val_metrics["minADE6@5s"])

    ablation = run_modality_ablation(model, val_ds, torch.device("cpu"), max_samples=16)
    assert "ALL" in ablation and "modes" in ablation["ALL"]
    for m_name in ("full", "no_map", "no_entities", "no_entities_all", "no_history"):
        assert m_name in ablation["ALL"]["modes"]
        assert math.isfinite(ablation["ALL"]["modes"][m_name]["top1ADE5"])


def test_action_duration_and_recency():
    # Prefix never-seen -> active streak [1,2,3] -> idle [1,2] -> active across tick gap resets -> idle across gap
    flags = np.array([False, False, True, True, True, False, False, True, False, True], dtype=bool)
    ts = np.array([10, 11, 12, 13, 14, 15, 16, 25, 28, 300], dtype=np.int64)
    dur, last = compute_action_duration_and_recency(flags, ts)

    assert dur.shape == (len(flags),) and last.shape == (len(flags),)
    assert dur.dtype == np.float32 and last.dtype == np.float32
    assert np.all(dur >= 0.0) and np.all(dur <= 1.0)
    assert np.all(last >= 0.0) and np.all(last <= 1.0)

    # Disjoint support: never both > 0 at same tick; when never active yet, last saturates at 1.0
    assert np.all((dur == 0.0) | (last == 0.0))
    assert math.isclose(float(last[0]), 1.0, abs_tol=1e-6)
    assert math.isclose(float(last[1]), 1.0, abs_tol=1e-6)

    # Active streak strictly increasing while held, then resets on gap (ts=25 != 17)
    scale = math.log1p(ACTION_TIME_CAP_SEC / ACTION_TIME_TAU_SEC)
    exp_1 = math.log1p(0.05 / ACTION_TIME_TAU_SEC) / scale
    exp_2 = math.log1p(0.10 / ACTION_TIME_TAU_SEC) / scale
    exp_3 = math.log1p(0.15 / ACTION_TIME_TAU_SEC) / scale
    assert math.isclose(float(dur[2]), exp_1, abs_tol=1e-5)
    assert math.isclose(float(dur[3]), exp_2, abs_tol=1e-5)
    assert math.isclose(float(dur[4]), exp_3, abs_tol=1e-5)
    assert last[2] == 0.0 and last[3] == 0.0 and last[4] == 0.0
    assert math.isclose(float(dur[7]), exp_1, abs_tol=1e-5)  # gap reset streak to 1 tick

    # Inactive elapsed time measured by tick delta (ts=15 -> 1 tick idle; ts=28 -> 3 ticks idle)
    assert dur[5] == 0.0 and math.isclose(float(last[5]), exp_1, abs_tol=1e-5)
    assert dur[6] == 0.0 and math.isclose(float(last[6]), exp_2, abs_tol=1e-5)
    assert dur[8] == 0.0 and math.isclose(float(last[8]), exp_3, abs_tol=1e-5)

    # Causal invariance: changing future flags must NEVER affect earlier ticks
    flags_alt = flags.copy()
    flags_alt[5:] = ~flags_alt[5:]
    dur2, last2 = compute_action_duration_and_recency(flags_alt, ts)
    assert np.allclose(dur[:5], dur2[:5], atol=1e-7)
    assert np.allclose(last[:5], last2[:5], atol=1e-7)


def test_smoothed_velocity_and_stuck_arrow_filter():
    # Simulate MC 2-tick position updates (0, +0.56, 0, +0.56...) + teleport at tick 8
    ts = np.arange(10, dtype=np.int64)
    px = np.array([0.0, 0.0, 0.56, 0.56, 1.12, 1.12, 1.68, 1.68, 50.0, 50.28], dtype=np.float64)
    py = np.zeros(10, dtype=np.float64)
    pz = np.zeros(10, dtype=np.float64)
    vx, vy, vz = compute_smoothed_velocity(ts, px, py, pz, window_ticks=5, max_step_dist=2.5)
    # Ticks 2..7 should have smooth positive velocity ~5.6 b/s (zero stutter eliminated!)
    assert np.all(vx[2:8] > 3.5)
    # Teleport at tick 8 must break smoothing window -> tick 8 has 0, tick 9 has (0.28)*20 = 5.6
    assert math.isclose(float(vx[8]), 0.0, abs_tol=1e-5)
    assert math.isclose(float(vx[9]), 5.6, abs_tol=1e-4)

    # Stuck arrow (eid=1) vs moving arrow (eid=2)
    e_ticks = np.tile(np.arange(0, 30, dtype=np.int64), 2)
    e_ids = np.concatenate([np.full(30, 1, dtype=np.int64), np.full(30, 2, dtype=np.int64)])
    e_types = np.full(60, 2, dtype=np.int8)
    e_px = np.concatenate([np.full(30, 3.0), 3.0 + 1.5 * np.arange(30)])
    e_py = np.full(60, 64.0)
    e_pz = np.full(60, 0.0)
    e_zero = np.zeros(60, dtype=np.float32)
    e_data = {
        "tick": e_ticks, "entityId": e_ids, "entityType": e_types,
        "posX": e_px, "posY": e_py, "posZ": e_pz,
        "vx": e_zero, "vy": e_zero, "vz": e_zero, "yaw": e_zero, "pitch": e_zero,
    }
    etracks, ent_ts_index = build_v2_entity_tracks(e_data)
    target_track = {
        "timestamp": np.arange(30, dtype=np.int64),
        "ts_to_local": {t: t for t in range(30)},
        "posX": np.zeros(30), "posY": np.full(30, 64.0), "posZ": np.zeros(30),
        "vx": np.zeros(30, dtype=np.float32), "vy": np.zeros(30, dtype=np.float32), "vz": np.zeros(30, dtype=np.float32),
        "yaw": np.zeros(30, dtype=np.float32), "pitch": np.zeros(30, dtype=np.float32),
    }
    ef, et, _, em, _ = extract_entities_v2(
        "target", target_track, 25, {}, {}, etracks, ent_ts_index, 0.0, 0.0, 64.0, 0.0
    )
    # Only the moving arrow (1 slot) should survive; the stuck arrow must be dropped
    assert int((~em).sum()) == 1
    assert int(et[0]) == 2 and ef[0, -1, 3] > 20.0


def test_bow_ballistics_exact_hit():
    from decision_env import BOW_DRAG, BOW_GRAVITY_TICK, BOW_V0_TICK, _S_TABLE, _G_TABLE, solve_full_bow_ray_and_dt

    shooters = np.array([
        [0.0, 64.0, 0.0],
        [0.0, 64.0, 0.0],
        [0.0, 64.0, 0.0],
        [0.0, 79.0, 0.0],
        [0.0, 64.0, 0.0],
    ], dtype=np.float64)
    targets = np.array([
        [15.0, 64.0, 0.0],   # short ~0.27s
        [45.0, 64.0, 10.0],  # mid ~0.95s
        [90.0, 64.0, 0.0],   # long ~2.4s
        [35.0, 64.0, 20.0],  # downhill dy=-15
        [160.0, 64.0, 0.0],  # unreachable >115 bl
    ], dtype=np.float64)
    dts, rays, valid = solve_full_bow_ray_and_dt(shooters, targets)
    assert valid[:4].all() and not valid[4]
    assert np.all((dts[:4] >= 0.1) & (dts[:4] <= 4.0))

    # Forward-simulate tick-by-tick MC arrow loop for the 4 reachable shots and verify hit < 0.05 bl
    for i in range(4):
        n_ex = float(dts[i]) * 20.0
        n_int = int(math.floor(n_ex))
        frac = n_ex - n_int
        n0 = max(1, n_int)
        n1 = min(len(_S_TABLE) - 1, n0 + 1)
        s_ex = (1.0 - frac) * _S_TABLE[n0] + frac * _S_TABLE[n1]
        g_ex = (1.0 - frac) * _G_TABLE[n0] + frac * _G_TABLE[n1]
        dx = targets[i, 0] - shooters[i, 0]
        dy = (targets[i, 1] + 0.80) - (shooters[i, 1] + 1.62)
        dz = targets[i, 2] - shooters[i, 2]
        v = np.array([dx / s_ex, (dy + g_ex) / s_ex, dz / s_ex], dtype=np.float64)
        assert abs(np.linalg.norm(v) - BOW_V0_TICK) < 0.05

        pos = np.array([shooters[i, 0], shooters[i, 1] + 1.62, shooters[i, 2]], dtype=np.float64)
        for _ in range(n_int):
            pos += v
            v = v * BOW_DRAG
            v[1] -= BOW_GRAVITY_TICK
        pos += frac * v
        err = np.linalg.norm(pos - np.array([targets[i, 0], targets[i, 1] + 0.80, targets[i, 2]]))
        assert err < 0.05, f"Arrow ballistic mismatch on case {i}: err={err}"


def test_rotate_mtr_to_world_covariance():
    from decision_env import rotate_mtr_to_world

    rng = np.random.default_rng(7)
    tr_loc = rng.normal(size=(4, 6, 22, 3)).astype(np.float32)
    sg_loc = np.abs(rng.normal(loc=1.0, scale=0.4, size=(4, 6, 22, 3))).clip(0.1, 5.0).astype(np.float32)
    rh_loc = rng.uniform(-0.85, 0.85, size=(4, 6, 22)).astype(np.float32)
    ay = np.array([0.0, math.pi / 2, math.pi, -math.pi / 2], dtype=np.float64)

    tr_w, sg_w, rh_w = rotate_mtr_to_world(tr_loc, sg_loc, rh_loc, ay)
    for b in range(4):
        c, s = math.cos(ay[b]), math.sin(ay[b])
        R = np.array([[c, -s], [s, c]], dtype=np.float64)
        # Check displacement vector at k=2, t=5
        v_exp = R @ np.array([tr_loc[b, 2, 5, 0], tr_loc[b, 2, 5, 2]], dtype=np.float64)
        assert np.allclose([tr_w[b, 2, 5, 0], tr_w[b, 2, 5, 2]], v_exp, atol=1e-5)
        # Check exact 2x2 rotated covariance matrix
        sx, sz, r = float(sg_loc[b, 2, 5, 0]), float(sg_loc[b, 2, 5, 2]), float(rh_loc[b, 2, 5])
        Sig_l = np.array([[sx * sx, r * sx * sz], [r * sx * sz, sz * sz]])
        Sig_exp = R @ Sig_l @ R.T
        sxw, szw, rw = float(sg_w[b, 2, 5, 0]), float(sg_w[b, 2, 5, 2]), float(rh_w[b, 2, 5])
        Sig_got = np.array([[sxw * sxw, rw * sxw * szw], [rw * sxw * szw, szw * szw]])
        assert np.allclose(Sig_got, Sig_exp, atol=1e-5)


def test_decision_env_cooldown_regime_switch_and_model(tmp_path: Path):
    from decision_env import BowDecisionVecEnv, COOLDOWN_STEPS, EnvConfig
    from decision_model import BowDecisionNet, DecisionConfig

    # Build minimal synthetic cache with 1 unaware track + 1 post-arrow track (each 30 frames @ 4Hz)
    n_f = 60
    n_gt_per = 250  # > 30*5 + 80
    frame_pos = np.zeros((n_f, 3), dtype=np.float32)
    frame_tick = np.concatenate([np.arange(0, 150, 5, dtype=np.int64), np.arange(0, 150, 5, dtype=np.int64)])
    gt_pos = np.zeros((2 * n_gt_per, 3), dtype=np.float32)
    gt_tick = np.concatenate([np.arange(n_gt_per, dtype=np.int64), np.arange(n_gt_per, dtype=np.int64)])
    frame_pos[:, 1] = 64.0
    gt_pos[:, 1] = 64.0

    # Zero displacement trajectories (mode 0 sits cleanly on stationary target -> always hits!)
    frame_trajs = np.zeros((n_f, 6, 22, 3), dtype=np.float16)
    frame_trajs[:, 1:, :, 0] = 3.0  # other modes miss sideways
    frame_sigmas = np.full((n_f, 6, 22, 3), 0.25, dtype=np.float16)
    frame_rhos = np.zeros((n_f, 6, 22), dtype=np.float16)
    frame_probs = np.full((n_f, 6), 1.0 / 6.0, dtype=np.float16)
    frame_beh = np.zeros((n_f, 6), dtype=np.float16)
    frame_last_arr = np.concatenate([np.full(30, 200, dtype=np.int16), np.full(30, 5, dtype=np.int16)])
    frame_arr10 = np.concatenate([np.zeros(30, dtype=np.uint8), np.ones(30, dtype=np.uint8)])

    # Static shooter 25 blocks away (short bucket 0) on both tracks
    sh_pos = np.tile(np.array([[0.0, 64.0, -25.0]], dtype=np.float32), (n_f, 1))
    sh_fidx = np.arange(n_f, dtype=np.int32)
    sh_bucket = np.zeros(n_f, dtype=np.uint8)

    cache_path = tmp_path / "mini_cache.npz"
    np.savez(
        cache_path,
        frame_pos=frame_pos, frame_tick=frame_tick,
        frame_trajs=frame_trajs, frame_sigmas=frame_sigmas, frame_rhos=frame_rhos,
        frame_probs=frame_probs, frame_beh=frame_beh,
        frame_last_arrow_ticks=frame_last_arr, frame_arrows_10s=frame_arr10,
        track_frame_starts=np.array([0, 30, 60], dtype=np.int64),
        gt_pos=gt_pos, gt_tick=gt_tick,
        track_gt_starts=np.array([0, n_gt_per, 2 * n_gt_per], dtype=np.int64),
        shooter_pos=sh_pos, shooter_frame_idx=sh_fidx, shooter_dt_bucket=sh_bucket,
        track_shooter_starts=np.array([0, 30, 60], dtype=np.int64),
    )

    # Start explicitly in unaware regime (post_arrow_ep_frac=0.0) with miss_penalty=0.2
    env = BowDecisionVecEnv(
        str(cache_path),
        num_envs=4,
        cfg=EnvConfig(post_arrow_ep_frac=0.0, min_ep_steps_left=10, max_ep_steps=20, fixed_miss_penalty=0.2),
        seed=1,
    )
    obs = env.reset_all(fixed_miss_penalty=0.2)
    assert bool(obs["action_mask"][:, 1:].all())
    assert np.all(~env.env_in_post_arrow)

    # Step 0: Shoot Mode 0 -> should hit (+1.0), trigger 4-step cooldown AND regime switch!
    obs, rew, term, trunc, info = env.step(np.full(4, 1, dtype=np.int64))
    assert np.allclose(rew, 1.0)
    assert np.all(env.env_in_post_arrow) and np.all(env.env_switched)
    assert int(COOLDOWN_STEPS) == 4
    # Steps 1, 2, 3 must mask all SHOOT actions (1..6) while allowing WAIT (0)
    for _ in range(3):
        assert bool(obs["action_mask"][:, 0].all())
        assert not bool(obs["action_mask"][:, 1:].any())
        obs, rew, _, _, _ = env.step(np.zeros(4, dtype=np.int64))
        assert np.allclose(rew, 0.0)
    # Step 4 (+1.00 s): bow fully drawn again -> SHOOT unmasked
    assert bool(obs["action_mask"][:, 1:].all())

    # Test BowDecisionNet forward, hard mask behavior, and backward gradients
    net = BowDecisionNet(DecisionConfig())
    # Verify cooldown masking zeros probabilities on masked shoots
    obs_masked = {k: v.clone() for k, v in obs.items()}
    obs_masked["action_mask"][0, 1:] = False
    act, lp, ent, val, hit_logits, m_logits = net.get_action_and_value(obs_masked, deterministic=True)
    assert int(act[0].item()) == 0
    loss = (m_logits.sum() + val.sum() + hit_logits.sum())
    loss.backward()
    for name, p in net.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"


def test_world_map_rotation_matches_worldstate_java():
    """Verify np.rot90 world->local map rotation matches WorldState.java bit-for-bit across sectors 0..3."""
    from inference_service import rotate_world_maps_to_sector, yaw_rad_to_sector

    # Check strict quantize_yaw_90 sector mapping (no hysteresis)
    cases = [
        (0.0, 0),
        (math.radians(40.0), 0),
        (math.radians(50.0), 1),
        (math.radians(90.0), 1),
        (math.radians(179.0), 2),
        (math.radians(-179.0), 2),
        (math.radians(-90.0), 3),
        (math.radians(-40.0), 0),
        (math.radians(-50.0), 3),
    ]
    for yr, exp_sec in cases:
        sec, ayaw = yaw_rad_to_sector(yr)
        assert sec == exp_sec, f"yaw={math.degrees(yr)} deg -> sector {sec}, expected {exp_sec}"
        assert abs(ayaw - exp_sec * (0.5 * math.pi)) < 1e-6

    rng = np.random.default_rng(7)
    w_floor = rng.integers(-2500, 3500, size=(41, 41), dtype=np.int16)
    w_ceil = rng.integers(0, 1024, size=(41, 41), dtype=np.int16)
    w_poi = rng.integers(0, 25, size=(41, 41), dtype=np.uint8)
    w_flags = rng.integers(0, 8, size=(41, 41), dtype=np.uint8)
    w_vox = rng.integers(0, 25, size=(13, 9, 13), dtype=np.uint8)

    for sector in range(4):
        rf, rc, rp, rfl, rv = rotate_world_maps_to_sector(
            w_floor, w_ceil, w_poi, w_flags, w_vox, sector
        )
        # Explicit coordinate transform from WorldState.java lines 935-965
        for lz in range(-20, 21):
            for lx in range(-20, 21):
                if sector == 0:
                    dx, dz = lx, lz
                elif sector == 1:
                    dx, dz = -lz, lx
                elif sector == 2:
                    dx, dz = -lx, -lz
                else:
                    dx, dz = lz, -lx
                wi, wj = dz + 20, dx + 20
                li, lj = lz + 20, lx + 20
                assert rf[li, lj] == w_floor[wi, wj]
                assert rc[li, lj] == w_ceil[wi, wj]
                assert rp[li, lj] == w_poi[wi, wj]
                assert rfl[li, lj] == w_flags[wi, wj]

        for lz in range(-6, 7):
            for lx in range(-6, 7):
                if sector == 0:
                    dx, dz = lx, lz
                elif sector == 1:
                    dx, dz = -lz, lx
                elif sector == 2:
                    dx, dz = -lx, -lz
                else:
                    dx, dz = lz, -lx
                wi, wj = dz + 6, dx + 6
                li, lj = lz + 6, lx + 6
                assert np.array_equal(rv[li, :, lj], w_vox[wi, :, wj])


def test_inference_service_feature_parity_and_roundtrip(tmp_path):
    """Verify WorldStateTracker feature parity vs data_pipeline v2 and TCP/Unix binary RPC roundtrips."""
    import dataclasses
    import threading
    from data_pipeline import FIXED_POINT_SCALE, VOXEL_SHAPE_ZYX_V2, generate_v2_samples_from_match
    from decision_model import BowDecisionNet, DecisionConfig
    from model import MTRConfig, MTRPlayerPredictor
    from inference_service import (
        BIT_DID_PLACE_BLOCK,
        BIT_EFFECT_SPEED,
        BIT_ON_GROUND,
        BIT_RECORDING_PLAYER,
        BIT_SPRINTING,
        BIT_SWINGING,
        BIT_USING_ITEM,
        BIT_WAS_HIT,
        DecisionQueryData,
        EnshuuInferenceEngine,
        EnshuuPythonClient,
        EntityTickData,
        InferenceServer,
        PlayerTickData,
        TargetMapData,
        TickFrameData,
        WorldStateTracker,
        rotate_world_maps_to_sector,
        yaw_rad_to_sector,
    )

    # 1. Exact feature parity: 5-tick streamed WorldStateTracker vs batch generate_v2_samples_from_match
    n_ticks = 150  # 0..149 so t0=45 has >=40 history ticks & +100 future ticks
    t0_target_tick = 45
    ticks = np.arange(n_ticks, dtype=np.int64)
    rng = np.random.default_rng(123)

    # Smooth curvilinear motion + yaw around +85 deg (sector 1)
    p1_x = 12.3 + 0.14 * ticks + np.sin(ticks * 0.1)
    p1_y = 64.0 + 0.25 * (ticks % 4 == 0)
    p1_z = -5.4 + 0.19 * ticks
    p1_yaw_deg = 82.0 + 6.0 * np.sin(ticks * 0.08)
    p1_pitch_deg = -10.0 + 3.0 * np.cos(ticks * 0.05)

    p2_x = 8.0 + 0.10 * ticks
    p2_y = np.full(n_ticks, 64.0)
    p2_z = -1.0 + 0.12 * ticks
    p2_yaw_deg = np.full(n_ticks, -40.0)
    p2_pitch_deg = np.zeros(n_ticks)

    arr_x = 14.0 + 0.6 * (ticks - 20)
    arr_y = np.full(n_ticks, 65.2)
    arr_z = -2.0 + 0.4 * (ticks - 20)

    w_floor = rng.integers(-1200, 600, size=(41, 41), dtype=np.int16)
    w_ceil = rng.integers(512, 1024, size=(41, 41), dtype=np.int16)
    w_poi = rng.integers(0, 25, size=(41, 41), dtype=np.uint8)
    w_flags = rng.integers(0, 8, size=(41, 41), dtype=np.uint8)
    w_vox = rng.integers(0, 25, size=VOXEL_SHAPE_ZYX_V2, dtype=np.uint8)

    sector_t0, _ = yaw_rad_to_sector(math.radians(float(p1_yaw_deg[t0_target_tick])))
    rf, rc, rp, rfl, rv = rotate_world_maps_to_sector(w_floor, w_ceil, w_poi, w_flags, w_vox, sector_t0)

    empty_map_i16 = np.zeros(41 * 41, dtype="<i2").tobytes()
    empty_map_u8 = np.zeros(41 * 41, dtype=np.uint8).tobytes()
    empty_vox_u8 = np.zeros(int(np.prod(VOXEL_SHAPE_ZYX_V2)), dtype=np.uint8).tobytes()
    rot_f_bytes = np.ascontiguousarray(rf, dtype="<i2").tobytes()
    rot_c_bytes = np.ascontiguousarray(rc, dtype="<i2").tobytes()
    rot_p_bytes = np.ascontiguousarray(rp, dtype=np.uint8).tobytes()
    rot_fl_bytes = np.ascontiguousarray(rfl, dtype=np.uint8).tobytes()
    rot_v_bytes = np.ascontiguousarray(rv, dtype=np.uint8).tobytes()

    # Build offline Parquet-like column dict for t0_target_tick
    rows_pid, rows_tick = [], []
    rows_gm, rows_rec = [], []
    rows_px, rows_py, rows_pz = [], [], []
    rows_yaw, rows_pitch = [], []
    rows_og, rows_sn, rows_sp, rows_ui, rows_sw, rows_wh, rows_pb, rows_hm = ([] for _ in range(8))
    rows_swp, rows_ht, rows_arm = [], [], []
    rows_es, rows_esl, rows_ej = [], [], []
    rows_mh, rows_oh, rows_ys = [], [], []
    rows_fm, rows_cm, rows_pm, rows_bf, rows_vg = [], [], [], [], []

    for pid, x, y, z, yd, pd, rec in [
        ("1", p1_x, p1_y, p1_z, p1_yaw_deg, p1_pitch_deg, 0.0),
        ("2", p2_x, p2_y, p2_z, p2_yaw_deg, p2_pitch_deg, 1.0),
    ]:
        for t in range(n_ticks):
            rows_pid.append(pid)
            rows_tick.append(t)
            rows_gm.append(0)
            rows_rec.append(rec)
            rows_px.append(float(x[t]))
            rows_py.append(float(y[t]))
            rows_pz.append(float(z[t]))
            rows_yaw.append(math.radians(float(yd[t])))
            rows_pitch.append(math.radians(float(pd[t])))
            rows_og.append(1 if t % 3 != 0 else 0)
            rows_sn.append(1 if 15 <= t <= 22 else 0)
            rows_sp.append(1 if pid == "1" else 0)
            rows_ui.append(1 if (pid == "2" and t >= 30) else 0)
            rows_sw.append(1 if t == 38 else 0)
            rows_wh.append(1 if t == 40 else 0)
            rows_pb.append(1 if t == 35 else 0)
            has_m = (pid == "1" and t == t0_target_tick)
            rows_hm.append(has_m)
            rows_swp.append(0.5 if t == 38 else 0.0)
            rows_ht.append(4.0 if t == 40 else 0.0)
            rows_arm.append(12.0)
            rows_es.append(1 if pid == "1" else 0)
            rows_esl.append(0)
            rows_ej.append(0)
            rows_mh.append(13 if pid == "1" else 1)
            rows_oh.append(5 if pid == "1" else 0)
            rows_ys.append(sector_t0 if has_m else 0)
            rows_fm.append(rot_f_bytes if has_m else empty_map_i16)
            rows_cm.append(rot_c_bytes if has_m else empty_map_i16)
            rows_pm.append(rot_p_bytes if has_m else empty_map_u8)
            rows_bf.append(rot_fl_bytes if has_m else empty_map_u8)
            rows_vg.append(rot_v_bytes if has_m else empty_vox_u8)

    p_data = {
        "playerId": np.asarray(rows_pid, dtype=object),
        "tick": np.asarray(rows_tick, dtype=np.int64),
        "gamemode": np.asarray(rows_gm, dtype=np.int8),
        "isRecordingPlayer": np.asarray(rows_rec, dtype=np.float32),
        "posX": np.asarray(rows_px, dtype=np.float64),
        "posY": np.asarray(rows_py, dtype=np.float64),
        "posZ": np.asarray(rows_pz, dtype=np.float64),
        "yaw": np.asarray(rows_yaw, dtype=np.float32),
        "pitch": np.asarray(rows_pitch, dtype=np.float32),
        "isOnGround": np.asarray(rows_og, dtype=np.uint8),
        "isSneaking": np.asarray(rows_sn, dtype=np.uint8),
        "isSprinting": np.asarray(rows_sp, dtype=np.uint8),
        "isUsingItem": np.asarray(rows_ui, dtype=np.uint8),
        "isSwinging": np.asarray(rows_sw, dtype=np.uint8),
        "wasHit": np.asarray(rows_wh, dtype=np.uint8),
        "didPlaceBlock": np.asarray(rows_pb, dtype=np.uint8),
        "hasMaps": np.asarray(rows_hm, dtype=bool),
        "swingProgress": np.asarray(rows_swp, dtype=np.float32),
        "hurtTime": np.asarray(rows_ht, dtype=np.float32),
        "armorPoints": np.asarray(rows_arm, dtype=np.float32),
        "effectSpeed": np.asarray(rows_es, dtype=np.uint8),
        "effectSlowness": np.asarray(rows_esl, dtype=np.uint8),
        "effectJumpBoost": np.asarray(rows_ej, dtype=np.uint8),
        "mainHandCategory": np.asarray(rows_mh, dtype=np.int16),
        "offHandCategory": np.asarray(rows_oh, dtype=np.int16),
        "yawSector": np.asarray(rows_ys, dtype=np.uint8),
        "floorMap": np.asarray(rows_fm, dtype=object),
        "ceilMap": np.asarray(rows_cm, dtype=object),
        "poiMap": np.asarray(rows_pm, dtype=object),
        "bevFlags": np.asarray(rows_bf, dtype=object),
        "voxelGrid": np.asarray(rows_vg, dtype=object),
    }
    e_rows = range(20, t0_target_tick + 1)
    e_data = {
        "entityId": np.full(len(e_rows), 900, dtype=np.int64),
        "tick": np.asarray(list(e_rows), dtype=np.int64),
        "entityType": np.full(len(e_rows), 2, dtype=np.int8),
        "posX": np.asarray([float(arr_x[t]) for t in e_rows], dtype=np.float64),
        "posY": np.asarray([float(arr_y[t]) for t in e_rows], dtype=np.float64),
        "posZ": np.asarray([float(arr_z[t]) for t in e_rows], dtype=np.float64),
        "vx": np.full(len(e_rows), 12.0, dtype=np.float32),
        "vy": np.zeros(len(e_rows), dtype=np.float32),
        "vz": np.full(len(e_rows), 8.0, dtype=np.float32),
        "yaw": np.zeros(len(e_rows), dtype=np.float32),
        "pitch": np.zeros(len(e_rows), dtype=np.float32),
    }

    offline_samples = generate_v2_samples_from_match(
        p_data, e_data, stride_ticks=1, min_history_ticks=40, max_stationary_ratio=1.0
    )
    assert len(offline_samples) == 1
    off = offline_samples[0]

    # Stream ticks 0..45 in 5-tick (and final 1-tick) bundles into WorldStateTracker using UNROTATED world maps
    tracker = WorldStateTracker()
    all_frames = []
    for t in range(t0_target_tick + 1):
        p1_bits = (
            (BIT_ON_GROUND if t % 3 != 0 else 0)
            | (0x02 if 15 <= t <= 22 else 0)
            | BIT_SPRINTING
            | (BIT_SWINGING if t == 38 else 0)
            | (BIT_WAS_HIT if t == 40 else 0)
            | (BIT_DID_PLACE_BLOCK if t == 35 else 0)
            | BIT_EFFECT_SPEED
        )
        p2_bits = (
            (BIT_ON_GROUND if t % 3 != 0 else 0)
            | (0x02 if 15 <= t <= 22 else 0)
            | (BIT_USING_ITEM if t >= 30 else 0)
            | (BIT_SWINGING if t == 38 else 0)
            | (BIT_WAS_HIT if t == 40 else 0)
            | (BIT_DID_PLACE_BLOCK if t == 35 else 0)
            | BIT_RECORDING_PLAYER
        )
        players_t = [
            PlayerTickData(
                1, float(p1_x[t]), float(p1_y[t]), float(p1_z[t]),
                float(p1_yaw_deg[t]), float(p1_pitch_deg[t]),
                0.5 if t == 38 else 0.0, 4.0 if t == 40 else 0.0, 12.0,
                p1_bits, 13, 5,
            ),
            PlayerTickData(
                2, float(p2_x[t]), float(p2_y[t]), float(p2_z[t]),
                float(p2_yaw_deg[t]), float(p2_pitch_deg[t]),
                0.5 if t == 38 else 0.0, 4.0 if t == 40 else 0.0, 12.0,
                p2_bits, 1, 0,
            ),
        ]
        ents_t = []
        if 20 <= t <= t0_target_tick:
            ents_t.append(EntityTickData(900, 2, float(arr_x[t]), float(arr_y[t]), float(arr_z[t]), 12.0, 0.0, 8.0, 0.0, 0.0))
        all_frames.append(TickFrameData(tick=t, players=players_t, entities=ents_t))

    for i0 in range(0, len(all_frames), 5):
        tracker.ingest_bundle(all_frames[i0 : i0 + 5])

    live = tracker.build_mtr_target_features(
        TargetMapData(1, 0, w_floor, w_ceil, w_poi, w_flags, w_vox),
        maps_pre_rotated=False,
    )
    assert live is not None
    assert np.array_equal(live["target_mask"], off["target_mask"])
    assert np.allclose(live["target_cont"], off["target_cont"], atol=1e-4)
    assert np.array_equal(live["target_main_hand"], off["target_main_hand"])
    assert np.array_equal(live["target_off_hand"], off["target_off_hand"])
    assert np.array_equal(live["entity_mask"], off["entity_mask"])
    assert np.array_equal(live["entity_types"], off["entity_types"])
    assert np.allclose(live["entity_feats"], off["entity_feats"], atol=1e-4)
    assert np.allclose(live["entity_pos_t0"], off["entity_pos_t0"], atol=1e-4)
    assert np.array_equal(live["entity_main_hand"], off["entity_main_hand"])
    assert np.allclose(live["floor_map"], off["floor_map"].astype(np.float32), atol=1e-2)
    assert np.allclose(live["ceil_map"], off["ceil_map"].astype(np.float32), atol=1e-2)
    assert np.array_equal(live["poi_map"], off["poi_map"])
    assert np.array_equal(live["bev_flags"], off["bev_flags"])
    assert np.array_equal(live["voxel_grid"], off["voxel_grid"])

    # 2. Save tiny synthetic MTR + Decision checkpoints and run live TCP + Unix InferenceServer RPC tests
    mtr_cfg = MTRConfig(
        d_model=32,
        n_heads=4,
        encoder_layers=1,
        decoder_layers=1,
        ffn_dim=64,
        target_cont_dim=33,
        item_num_classes=18,
        entity_feat_dim=31,
        entity_num_types=8,
        use_entity_item_embed=True,
        entity_input_norm=True,
        bev_size=41,
        bev_radius=20.5,
        poi_num_classes=25,
        bev_feat_dim=16,
        use_voxel=True,
        voxel_dims=(13, 9, 13),
        voxel_radii=(6.5, 4.5, 6.5),
        voxel_num_classes=25,
        voxel_feat_dim=16,
        num_behaviors=6,
    )
    mtr_model = MTRPlayerPredictor(mtr_cfg)
    mtr_ckpt_path = str(tmp_path / "mtr_tiny.pt")
    torch.save({"config": dataclasses.asdict(mtr_cfg), "model_state_dict": mtr_model.state_dict()}, mtr_ckpt_path)

    dec_cfg = DecisionConfig(d_mode=32, d_model=32, n_heads=2, temporal_layers=1)
    dec_model = BowDecisionNet(dec_cfg)
    dec_ckpt_path = str(tmp_path / "dec_tiny.pt")
    torch.save({"config": dataclasses.asdict(dec_cfg), "model_state_dict": dec_model.state_dict()}, dec_ckpt_path)

    engine = EnshuuInferenceEngine(mtr_ckpt_path, dec_ckpt_path, device_str="cpu", max_batch=4)

    # TCP roundtrips
    tcp_srv = InferenceServer(engine, transport="tcp", host="127.0.0.1", port=0)
    tcp_srv.start()
    tcp_thread = threading.Thread(target=tcp_srv.serve_forever, daemon=True)
    tcp_thread.start()
    try:
        with EnshuuPythonClient(host="127.0.0.1", port=tcp_srv.port) as cli:
            pong = cli.ping()
            assert pong["protocol_version"] == 1
            assert pong["decision_loaded"] == 1
            assert pong["future_waypoints"] == 22
            assert pong["num_modes"] == 6

            cli.reset(-1)
            # Unknown target on DECIDE must safely return valid=False, action=0
            _, unk_dec = cli.decide(10, [DecisionQueryData(999, 0.5, 0.0, 0.0, 1.0, 0.0, 0.2, True)])
            assert len(unk_dec) == 1
            assert (not unk_dec[0].valid) and unk_dec[0].action == 0

            # Cold-start PREDICT (5 ticks only -> valid=True, history_ticks=5) + second snapshot accumulation
            tmap1 = TargetMapData(1, 0, w_floor, w_ceil, w_poi, w_flags, w_vox)
            tmap2 = TargetMapData(2, 1, w_floor, w_ceil, w_poi, w_flags, w_vox)
            _, preds1 = cli.predict(all_frames[0:5], [tmap1, tmap2], maps_pre_rotated=False)
            assert len(preds1) == 2
            assert preds1[0].valid and preds1[0].history_ticks == 5
            assert preds1[1].valid and preds1[1].target_id == 2
            assert preds1[0].trajs_world.shape == (6, 22, 3)
            assert np.isfinite(preds1[0].trajs_world).all()

            cli.predict(all_frames[5:10], [tmap1], maps_pre_rotated=False)
            cli.notify_shot(9, 1)

            # DECIDE with cooldown > 0 strictly masks SHOOT -> action == 0
            _, dec_cd = cli.decide(9, [DecisionQueryData(1, 0.55, 0.0, 0.0, 1.0, 0.5, 0.2, True)])
            assert dec_cd[0].valid and dec_cd[0].hist_snapshots == 2 and dec_cd[0].action == 0

            # PREDICT_AND_DECIDE atomic RPC
            _, pad_p, pad_d = cli.predict_and_decide(
                all_frames[10:15],
                [tmap1],
                [DecisionQueryData(1, 0.6, 0.0, 0.1, 0.995, 0.0, 0.1, True)],
                maps_pre_rotated=False,
            )
            assert pad_p[0].history_ticks == 15
            assert pad_d[0].valid and pad_d[0].hist_snapshots == 3
            assert np.isfinite(pad_d[0].p_hit).all()
            assert abs(float(pad_d[0].action_probs.sum()) - 1.0) < 1e-4
    finally:
        tcp_srv.stop()
        tcp_thread.join(timeout=2.0)

    # Unix socket roundtrip
    sock_path = str(tmp_path / "test_infer.sock")
    unix_srv = InferenceServer(engine, transport="unix", socket_path=sock_path)
    unix_srv.start()
    unix_thread = threading.Thread(target=unix_srv.serve_forever, daemon=True)
    unix_thread.start()
    try:
        with EnshuuPythonClient(unix_path=sock_path) as ucli:
            upong = ucli.ping()
            assert upong["protocol_version"] == 1
            _, upreds = ucli.predict(all_frames[0:5], [TargetMapData(1, 0, w_floor, w_ceil, w_poi, w_flags, w_vox)])
            assert upreds[0].valid
    finally:
        unix_srv.stop()
        unix_thread.join(timeout=2.0)


def test_weighted_xflip_k8_anchors_and_bridging_detector():
    from data_pipeline import (
        ITEM_BLOCK_V2,
        compute_anchor_sample_weights,
        compute_kmeans_anchors,
        detect_bridging_mask_v2,
    )

    N = 100
    tc = np.zeros((N, 66, 33), dtype=np.float32)
    tm = np.zeros((N, 66), dtype=np.int8)
    fm = np.zeros((N, 41, 41), dtype=np.float32)
    gt = np.zeros((N, 22, 3), dtype=np.float32)

    # First 20 samples: active bridging (block, pitch=70d, void, moving -Z)
    tc[:20, -1, 7] = 1.0  # cos(rel_yaw=0)
    tc[:20, -1, 8] = np.sin(np.radians(70.0))
    tc[:20, -1, 9] = np.cos(np.radians(70.0))
    tm[:20, -1] = ITEM_BLOCK_V2
    fm[:20, :, :] = -10.0
    dt = np.linspace(0.1, 5.0, 22, dtype=np.float32)
    gt[:20, :, 2] = -2.0 * dt[None, :]

    # Remaining 80 samples: forward + diagonal PvP
    rng = np.random.default_rng(7)
    tc[20:, -1, 7] = 1.0
    tc[20:, -1, 9] = 1.0
    gt[20:, :, 0] = rng.uniform(-3.0, 3.0, size=(80, 1)) * dt[None, :]
    gt[20:, :, 2] = rng.uniform(1.0, 5.5, size=(80, 1)) * dt[None, :]

    br_mask = detect_bridging_mask_v2(tc, tm, fm, gt)
    assert br_mask[:20].all()
    assert not br_mask[20:].any()

    gms = np.array([1] * 20 + [0] * 80, dtype=np.int8)
    w = compute_anchor_sample_weights(gms, bridging_mask=br_mask, balance_gamemodes=True, bridging_weight=3.0)
    assert w[0] > w[50] * 5.0

    anchors = compute_kmeans_anchors(gt, num_modes=8, seed=42, include_x_flip=True, weights=w)
    assert anchors.shape == (8, 22, 3)
    assert np.isfinite(anchors).all()
    # Must contain a backward bridging anchor (z < -1.0 at 1s)
    assert (anchors[:, 9, 2] < -1.0).any()


def test_mtr_loss_bridging_regression_only_weighting():
    torch.manual_seed(0)
    B, K, T = 4, 8, 22
    outputs = {
        "layer_trajs": [torch.randn(B, K, T, 3, requires_grad=True) for _ in range(3)],
        "layer_sigmas": [torch.full((B, K, T, 3), 0.5, requires_grad=True) for _ in range(3)],
        "layer_rhos": [torch.zeros(B, K, T, requires_grad=True) for _ in range(3)],
        "layer_mode_logits": [torch.randn(B, K, requires_grad=True) for _ in range(3)],
        "behavior_logits": torch.randn(B, K, 6, requires_grad=True),
    }
    gt = torch.randn(B, T, 3)
    beh = torch.zeros(B, 6)
    beh[0, 2] = 1.0

    _, stats_unw = mtr_loss(outputs, gt, behavior_targets=beh, sample_reg_weights=None)
    w_same = torch.ones(B)
    _, stats_ones = mtr_loss(outputs, gt, behavior_targets=beh, sample_reg_weights=w_same)
    assert abs(stats_unw["reg_loss"] - stats_ones["reg_loss"]) < 1e-5
    assert abs(stats_unw["cls_loss"] - stats_ones["cls_loss"]) < 1e-6
    assert abs(stats_unw["beh_loss"] - stats_ones["beh_loss"]) < 1e-6

    # Upweighting sample 0 regression MUST change reg_loss while keeping cls_loss and beh_loss identical
    w_br = torch.tensor([2.5, 1.0, 1.0, 1.0])
    loss_br, stats_br = mtr_loss(outputs, gt, behavior_targets=beh, sample_reg_weights=w_br)
    assert torch.isfinite(loss_br)
    assert abs(stats_br["cls_loss"] - stats_unw["cls_loss"]) < 1e-6
    assert abs(stats_br["beh_loss"] - stats_unw["beh_loss"]) < 1e-6
    assert abs(stats_br["reg_loss"] - stats_unw["reg_loss"]) > 1e-5


def test_inference_service_k8_dynamic_modes_tcp(tmp_path):
    import dataclasses
    import threading
    from decision_model import BowDecisionNet, DecisionConfig
    from inference_service import (
        BIT_ON_GROUND,
        EnshuuInferenceEngine,
        EnshuuPythonClient,
        InferenceServer,
        PlayerTickData,
        TargetMapData,
        TickFrameData,
    )

    cfg8 = get_mtr_config(
        "base",
        d_model=64,
        n_heads=4,
        encoder_layers=2,
        decoder_layers=2,
        ffn_dim=128,
        num_modes=8,
        target_cont_dim=33,
        entity_feat_dim=31,
        num_behaviors=6,
        bev_size=41,
        bev_radius=20.5,
        use_voxel=True,
        poi_num_classes=25,
        voxel_num_classes=25,
        item_num_classes=18,
        entity_num_types=8,
        use_entity_item_embed=True,
        entity_input_norm=True,
    )
    mtr8 = MTRPlayerPredictor(cfg8)
    mtr_path = str(tmp_path / "mtr_k8.pt")
    torch.save({"epoch": 1, "config": dataclasses.asdict(cfg8), "model_state_dict": mtr8.state_dict()}, mtr_path)

    # Mismatched K=6 decision checkpoint should be skipped cleanly with warning (not crash)
    d_cfg6 = DecisionConfig(num_modes=6)
    dec6 = BowDecisionNet(d_cfg6)
    dec_path = str(tmp_path / "dec_k6.pt")
    torch.save({"config": dataclasses.asdict(d_cfg6), "model_state_dict": dec6.state_dict()}, dec_path)

    engine = EnshuuInferenceEngine(mtr_path, dec_path, device_str="cpu", max_batch=4)
    assert engine.num_modes == 8
    assert engine.decision_model is None

    srv = InferenceServer(engine, transport="tcp", host="127.0.0.1", port=0)
    srv.start()
    port = srv.port
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with EnshuuPythonClient(host="127.0.0.1", port=port) as cli:
            pong = cli.ping()
            assert pong["num_modes"] == 8
            assert pong["decision_loaded"] == 0
            assert cli.num_modes == 8

            frames = [
                TickFrameData(
                    tick=tk,
                    players=[PlayerTickData(1, 0.0, 64.0, tk * 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, BIT_ON_GROUND, 5, 0)],
                    entities=[],
                )
                for tk in range(5)
            ]
            tmap = TargetMapData(
                1,
                1,
                np.zeros((41, 41), dtype=np.int16),
                np.full((41, 41), 1024, dtype=np.int16),
                np.zeros((41, 41), dtype=np.uint8),
                np.zeros((41, 41), dtype=np.uint8),
                np.zeros((13, 9, 13), dtype=np.uint8),
            )
            _, preds = cli.predict(frames, [tmap], maps_pre_rotated=False)
            assert len(preds) == 1
            assert preds[0].valid
            assert preds[0].trajs_world.shape == (8, 22, 3)
            assert preds[0].sigmas_world.shape == (8, 22, 3)
            assert preds[0].rhos_world.shape == (8, 22)
            assert preds[0].mode_probs.shape == (8,)
            assert abs(float(preds[0].mode_probs.sum()) - 1.0) < 1e-4
    finally:
        srv.stop()
        t.join(timeout=2.0)


