# Enshuu-Neo

Echtzeitfähiger Multi-Modal Trajectory & Behavior Predictor (MTR) inkl. RL Bow-Shot Decision-Netzwerk und binärem Low-Latency Inference-Service (4 Hz / 250 ms) für Minecraft-PvP.

---

## Schnellstart: Inference-Service mit Docker & CUDA

Trainierte Modelldateien (`.pt`) sind nicht Teil des Git-Repositories und müssen vor dem Docker-Build manuell bereitgestellt werden.

### Voraussetzungen
- **Docker** (mit BuildKit)
- **NVIDIA-GPU** mit aktuellem NVIDIA-Treiber (CUDA ≥ 12.6 kompatibel; das Image nutzt PyTorch `cu126` mit Support für `sm_50`–`sm_90`, u. a. GTX 1080 bis RTX 40xx/H100)
- **GPU-Durchreichung für Docker**:
  - Standard-Linux: [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) (`--gpus all`)
  - NixOS / CDI: aktiviertes NVIDIA CDI (`--device nvidia.com/gpu=all`)

### 1. Repository klonen

```bash
git clone <REPO-URL>
cd enshuu-neo
```

### 2. Modelldatei manuell bereitstellen

Lege deine trainierte MTR-Modelldatei (`.pt`) im Repository ab — z. B. unter `models/best_model.pt`:

```bash
mkdir -p models
cp /pfad/zu/deinem/best_model.pt models/best_model.pt
```

*(Optional)* Falls du zusätzlich ein kompatibles Decision-Modell (mit passender Modus-Anzahl `K`) verwenden möchtest:

```bash
cp /pfad/zu/deinem/best_decision.pt models/best_decision.pt
```

> **Hinweis:** `models/` und `*.pt` stehen in `.gitignore` und werden nicht versehentlich mit committed.

### 3. Docker-Image bauen

Das Build-Skript bäckt deine angegebene Modelldatei direkt in das CUDA-Image ein:

```bash
./build_inference_docker.sh --mtr-checkpoint models/best_model.pt
```

Mit optionalem Decision-Modell und eigenem Image-Tag:

```bash
./build_inference_docker.sh \
  --tag enshuu-neo-inference:latest \
  --mtr-checkpoint models/best_model.pt \
  --decision-checkpoint models/best_decision.pt
```

Alternativ direkt über `docker build`:

```bash
DOCKER_BUILDKIT=1 docker build \
  -f Dockerfile.inference \
  -t enshuu-neo-inference:latest \
  --build-arg MTR_CHECKPOINT_SRC=models/best_model.pt \
  .
```

*(Wenn im lokalen Workspace trainierte `checkpoints*/best_model.pt` vorhanden sind, wählt `./build_inference_docker.sh` ohne `--mtr-checkpoint` automatisch das beste Modell anhand von `val_metrics['minADE6@5s']` aus.)*

### 4. Container mit CUDA starten

**Standard (NVIDIA Container Toolkit):**
```bash
docker run --rm --gpus all -p 19420:19420 enshuu-neo-inference:latest
```

**NixOS / CDI:**
```bash
docker run --rm --device nvidia.com/gpu=all -p 19420:19420 enshuu-neo-inference:latest
```

Der Service lauscht anschließend per TCP (`TCP_NODELAY`) auf Port `19420` und führt beim Start automatisch ein CUDA-Warmup durch.

### 5. Funktion & CUDA testen

Im laufenden Container prüft ein eingebauter `HEALTHCHECK` den Service automatisch. Für einen manuellen Test (mit `CONTAINER_NAME` oder Container-ID):

```bash
docker exec <CONTAINER_ID> python3 -c "
from inference_service import EnshuuPythonClient
with EnshuuPythonClient(host='127.0.0.1', port=19420) as c:
    print(c.ping())
"
```

Erwartete Ausgabe bei aktiver GPU: `'cuda_active': 1`.

---

## Laufzeit-Konfiguration (Umgebungsvariablen)

Alle Optionen lassen sich beim `docker run` über `-e` überschreiben:

| Variable | Standard | Beschreibung |
|---|---|---|
| `HOST` | `0.0.0.0` | Bind-Adresse im Container |
| `PORT` | `19420` | TCP-Port des Inference-Services |
| `DEVICE` | `cuda` | Zielgerät (`cuda`, `auto`, `cpu`) |
| `MAX_BATCH` | `16` | Maximale Batch-Größe für GPU-Inferenz |
| `STATS_EVERY` | `200` | Latenz-Summary alle N Requests (`0` = aus) |
| `PER_CONNECTION_STATE` | `0` | `1` isoliert den `WorldStateTracker` pro Client-Verbindung |
| `MTR_CHECKPOINT` | `/app/models/best_mtr.pt` | Pfad zur MTR-Modelldatei im Container (z. B. bei Volume-Mount) |
| `DECISION_CHECKPOINT` | `/app/models/best_decision.pt` | Optionaler Pfad zur Decision-Modelldatei im Container |

---

## Projektstruktur

- `inference_service.py` — Binärer TCP/Unix-Inference-Service (Protokoll: siehe `INFERENCE_PROTOCOL.md`)
- `model.py`, `data_pipeline.py`, `train.py` — MTR-Architektur, Feature-Pipeline & Training
- `decision_model.py`, `decision_env.py`, `precompute_decision_data.py`, `train_decision.py` — RL Bow-Shot Decision-Netzwerk
- `eval_mtr.py`, `eval_clusters.py`, `benchmark_latency.py`, `visualize_dataset_3d.py`, `tests.py` — Evaluation, Benchmarks, 3D-Viewer & Tests
- `java_client/` — Java-Client & E2E-Benchmark für das Binärprotokoll
- `extract_replays.py`, `replay_extractor/` — Replay-Extraktion nach Parquet
- `Dockerfile.inference`, `build_inference_docker.sh`, `docker/` — CUDA-Docker-Build & Entrypoint
- `new_spec.md`, `INFERENCE_PROTOCOL.md` — Modell- & Protokollspezifikation
