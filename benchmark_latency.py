"""
FP32 Inference Latency Benchmark — Enshuu-Neo MTR Predictor

Profiles Batch Size = 1, FP32 forward pass on CUDA (GTX 1080 target: < 100 ms,
goal: 5-15 ms) for both current-collector mode (use_voxel=False, 15x15 BEV)
and full future-spec mode (use_voxel=True, 41x41 BEV + 13x9x13 Voxel).

Usage:
  python benchmark_latency.py
  python benchmark_latency.py --preset large --iters 200
"""

from __future__ import annotations

import argparse
import time

import torch
import numpy as np

from data_pipeline import HISTORY_DT_SEC
from model import MTRPlayerPredictor, get_mtr_config


def make_dummy_inputs(cfg, device: torch.device, batch_size: int = 1):
    B = batch_size
    inputs = {
        "target_cont": torch.randn(B, cfg.num_history_tokens, cfg.target_cont_dim, device=device),
        "target_main_hand": torch.randint(0, cfg.item_num_classes, (B, cfg.num_history_tokens), device=device),
        "target_off_hand": torch.randint(0, cfg.item_num_classes, (B, cfg.num_history_tokens), device=device),
        "target_mask": torch.zeros(B, cfg.num_history_tokens, dtype=torch.bool, device=device),
        "history_dt_sec": torch.from_numpy(HISTORY_DT_SEC).to(device),
        "entity_feats": torch.randn(B, cfg.max_entities, cfg.entity_steps, cfg.entity_feat_dim, device=device),
        "entity_types": torch.randint(0, cfg.entity_num_types, (B, cfg.max_entities), device=device),
        "entity_pos_t0": torch.randn(B, cfg.max_entities, 3, device=device),
        "entity_mask": torch.zeros(B, cfg.max_entities, dtype=torch.bool, device=device),
        "floor_map": torch.randn(B, cfg.bev_size, cfg.bev_size, device=device),
        "ceil_map": torch.rand(B, cfg.bev_size, cfg.bev_size, device=device) * 4.0,
        "poi_map": torch.randint(0, cfg.poi_num_classes, (B, cfg.bev_size, cfg.bev_size), device=device),
        "gamemode": torch.zeros(B, dtype=torch.long, device=device),
    }
    if cfg.use_voxel:
        vx, vy, vz = cfg.voxel_dims
        inputs["voxel_grid"] = torch.randint(0, cfg.voxel_num_classes, (B, vz, vy, vx), device=device)
    return inputs


@torch.no_grad()
def benchmark_config(name: str, cfg, device: torch.device, warmup: int = 50, iters: int = 200):
    model = MTRPlayerPredictor(cfg).to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    inputs = make_dummy_inputs(cfg, device, batch_size=1)

    for _ in range(warmup):
        _ = model(**inputs)
    if device.type == "cuda":
        torch.cuda.synchronize()

    latencies_ms = []
    if device.type == "cuda":
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        for _ in range(iters):
            start_ev.record()
            _ = model(**inputs)
            end_ev.record()
            torch.cuda.synchronize()
            latencies_ms.append(start_ev.elapsed_time(end_ev))
    else:
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = model(**inputs)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms, dtype=np.float64)
    print(
        f"[{name}] params={n_params:,} | FP32 B=1 | "
        f"mean={arr.mean():.2f} ms | p50={np.median(arr):.2f} ms | "
        f"p95={np.percentile(arr, 95):.2f} ms | p99={np.percentile(arr, 99):.2f} ms"
    )
    return arr


def main():
    parser = argparse.ArgumentParser(description="FP32 Latency Benchmark for MTR Model")
    parser.add_argument("--preset", choices=["base", "medium", "large"], default="base")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=200)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Benchmarking on: {dev_name} (PyTorch {torch.__version__}, FP32, Batch Size = 1)\n")

    cfg_current = get_mtr_config(args.preset, use_voxel=False, bev_size=15, bev_radius=7.5)
    benchmark_config(f"{args.preset} | current 15x15 BEV (107 tok)", cfg_current, device, args.warmup, args.iters)

    cfg_full = get_mtr_config(args.preset, use_voxel=True, bev_size=41, bev_radius=20.5)
    benchmark_config(f"{args.preset} | full 41x41 BEV + 3D Voxel (125 tok)", cfg_full, device, args.warmup, args.iters)


if __name__ == "__main__":
    main()
