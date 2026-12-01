# Enshuu-Neo

Real-time Multi-Modal Trajectory & Behavior Predictor (MTR) with an RL Bow-Shot Decision network and a low-latency binary inference service (4 Hz / 250 ms) for Minecraft PvP.

---

## Quickstart: Running the Inference Service with Docker & CUDA

Trained model checkpoints (`.pt`) are not tracked in Git and must be supplied manually before building the Docker image.

### Prerequisites
- **Docker** (with BuildKit)
- **NVIDIA GPU** with a recent NVIDIA driver (CUDA ≥ 12.6 compatible; the image uses PyTorch `cu126` supporting `sm_50`–`sm_90`, e.g., GTX 1080 through RTX 40xx/H100)
- **GPU passthrough for Docker**:
  - Standard Linux: [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) (`--gpus all`)
  - NixOS / CDI: enabled NVIDIA CDI (`--device nvidia.com/gpu=all`)

### 1. Clone the repository

```bash
git clone https://github.com/superblaubeere27/enshuu-neo.git
cd enshuu-neo
```

### 2. Provide model files manually

Place your trained MTR model checkpoint and (optionally) your Decision model checkpoint (`.pt`) inside the repository — for example under `models/`:

```bash
mkdir -p models
cp /path/to/your/best_model.pt models/best_model.pt
cp /path/to/your/best_decision.pt models/best_decision.pt
```

> **Notes:**
> - The Decision model must match the MTR model's number of modes `K` (e.g., both `K=6` or both `K=8`); otherwise it is automatically skipped at startup.
> - `models/` and `*.pt` are listed in `.gitignore` so model weights are never accidentally committed.

### 3. Build the Docker image

The build script bakes your provided model files directly into the CUDA image:

```bash
./build_inference_docker.sh \
  --tag enshuu-neo-inference:latest \
  --mtr-checkpoint models/best_model.pt \
  --decision-checkpoint models/best_decision.pt
```

Without a Decision model (MTR predictions only):

```bash
./build_inference_docker.sh --mtr-checkpoint models/best_model.pt
```

Alternatively, build directly with `docker build`:

```bash
DOCKER_BUILDKIT=1 docker build \
  -f Dockerfile.inference \
  -t enshuu-neo-inference:latest \
  --build-arg MTR_CHECKPOINT_SRC=models/best_model.pt \
  --build-arg DECISION_CHECKPOINT_SRC=models/best_decision.pt \
  .
```

*(Omitting `--build-arg DECISION_CHECKPOINT_SRC=...` builds the image with only the MTR model. If trained `checkpoints*/best_model.pt` or `checkpoints_decision*/best_decision.pt` exist locally, running `./build_inference_docker.sh` without arguments automatically selects the best checkpoint by `val_metrics['minADE6@5s']`.)*

### 4. Run the container with CUDA

**Standard (NVIDIA Container Toolkit):**
```bash
docker run --rm --gpus all -p 19420:19420 enshuu-neo-inference:latest
```

**NixOS / CDI:**
```bash
docker run --rm --device nvidia.com/gpu=all -p 19420:19420 enshuu-neo-inference:latest
```

The service listens over TCP (`TCP_NODELAY`) on port `19420` and runs a CUDA warmup automatically on startup.

### 5. Verify CUDA & connectivity

The image includes a built-in `HEALTHCHECK`. For a manual check against a running container:

```bash
docker exec <CONTAINER_ID> python3 -c "
from inference_service import EnshuuPythonClient
with EnshuuPythonClient(host='127.0.0.1', port=19420) as c:
    print(c.ping())
"
```

Expected output with an active GPU: `'cuda_active': 1` (and `'decision_loaded': 1` if a compatible Decision model was baked in).

---

## Runtime Configuration (Environment Variables)

All options can be overridden via `-e` when running the container:

| Variable | Default | Description |
|---|---|---|
| `HOST` | `0.0.0.0` | Bind address inside the container |
| `PORT` | `19420` | TCP port of the inference service |
| `DEVICE` | `cuda` | Target device (`cuda`, `auto`, `cpu`) |
| `MAX_BATCH` | `16` | Maximum batch size for GPU inference |
| `STATS_EVERY` | `200` | Log latency summary every N requests (`0` = disabled) |
| `PER_CONNECTION_STATE` | `0` | `1` isolates `WorldStateTracker` per client connection |
| `MTR_CHECKPOINT` | `/app/models/best_mtr.pt` | Path to the MTR checkpoint inside the container (e.g., for volume mounts) |
| `DECISION_CHECKPOINT` | `/app/models/best_decision.pt` | Optional path to the Decision checkpoint inside the container |

---

## Project Structure

- `inference_service.py` — Binary TCP/Unix inference service (wire protocol: see `INFERENCE_PROTOCOL.md`)
- `model.py`, `data_pipeline.py`, `train.py` — MTR architecture, feature pipeline & training
- `decision_model.py`, `decision_env.py`, `precompute_decision_data.py`, `train_decision.py` — RL Bow-Shot Decision network
- `eval_mtr.py`, `eval_clusters.py`, `benchmark_latency.py`, `visualize_dataset_3d.py`, `tests.py` — Evaluation, benchmarks, 3D viewer & tests
- `java_client/` — Java client & E2E benchmark for the binary protocol
- `extract_replays.py`, `replay_extractor/` — Replay extraction to Parquet
- `Dockerfile.inference`, `build_inference_docker.sh`, `docker/` — CUDA Docker build & entrypoint
- `new_spec.md`, `INFERENCE_PROTOCOL.md` — Model & wire protocol specifications
