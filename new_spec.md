# Technische Spezifikation: Minecraft PvP Multi-Modal Trajectory & Behavior Predictor

**Ziel:** Entwicklung eines echtzeitfähigen ML-Modells zur multimodalen Vorhersage von Spieler-Trajektorien (bis $+5{,}0\text{ s}$) und diskretem PvP-Verhalten auf Basis rein clientseitiger Minecraft-Daten (20 Hz).

**Zielhardware & Latenz:** NVIDIA GTX 1080 (8 GB VRAM, Pascal-Architektur), End-to-End-Inferenz **< 100 ms** (Ziel: 5–15 ms), **FP32** (kein FP16-Speedup auf Pascal; optional TensorRT INT8 für Deployment).

**Parameter-Budget:** ~2–8 Mio. Parameter, Embedding-Dimension $d = 128$ (oder $256$).

---

## 1. Theoretische Basis & Explizite Abweichungen vom Paper

**Architektonische Basis:** **MTR – Motion Transformer** (Shi et al., NeurIPS 2022), aufbauend auf dem Query-Decoder-Prinzip von **DETR** (Carion et al., 2020) und der multimodalen Formulierung von **Wayformer** (Nayakanti et al., 2022).

Die folgende Tabelle definiert exakt, wo und warum wir von der Original-MTR-Implementierung abweichen:

| Komponente | Original MTR (Autonomes Fahren) | Unsere Spezifikation (Minecraft PvP) | Begründung |
| --- | --- | --- | --- |
| **Karten-Repräsentation** | Vektorisierte HD-Maps (Polylines via PointNet). | **Foveated Raster-Maps:** 3D-Voxel-Grid ($13 \times 9 \times 13$, 3D-CNN) + 2.5D-BEV-Map ($41 \times 41$, 2D-CNN) mit vollem Overlap. | Minecraft ist blockbasiert; 3D-Kollisionen (Slabs, Treppen, Abgründe) lassen sich nicht als 2D-Polylines abbilden. |
| **Lokales Map-Sampling** | Dynamische Sammlung von Polyline-Tokens im Radius um die Zwischen-Trajektorie. | Differenzierbares **`F.grid_sample`** (bilinear auf 2D-BEV, trilinear auf 3D-Voxel) direkt auf den CNN-Feature-Maps. | O(1)-Lookup pro Waypoint (< 0,5 ms), keine teure Nachbarschaftssuche. |
| **Koordinaten-Rotation** | Kontinuierliche Rotation auf den exakten Heading-Winkel des Zielagenten. | **Diskrete 90°-Schritte** (0°, 90°, 180°, 270°) + Hysterese (55° Schwellwert) in Live-Inferenz. | Verlustfreie Index-Permutation für Voxel-/BEV-Grids ohne Aliasing/Treppen-Artefakte; reduziert Yaw-Raum auf $[-45^\circ, +45^\circ]$. |
| **Encoder-Attention** | Lokale k-NN-Self-Attention (wegen tausender Map-Tokens). | **Volle globale Self-Attention** über alle ~125 Tokens. | Bei 125 Tokens ist volle Attention auf der GTX 1080 schneller und einfacher als k-NN-Indexing. |
| **Anzahl Modes ($K$)** | $K = 64$ Intention Queries + anschließendes NMS auf 6 Outputs. | Direkt **$K = 6$ Modes** mit k-Means-Ankern (ohne NMS-Stage im Netz; optionales Thresholding $\pi_k < 0{,}05$ im Client). | Geringerer Rechenaufwand, sauberere Latenz, ausreichend für PvP-Verzweigungen. |
| **Auxiliary Tasks** | Dense Future Prediction für alle Nachbar-Agenten im Encoder. | **Diskreter PvP-Verhaltens-Head** (Multi-Label-Klassifikation für Sprung, Block-Place, Angriff, Item-Use, Rückzug). *Dense Future Prediction für Nachbarn ist optional (v2).* | Erzwingt taktisches Verständnis und liefert direkt nutzbare PvP-Signale. |
| **Zeit-Sampling** | Uniformes Sampling (z. B. 10 Hz). | **Multi-Scale Sampling** (hohe Auflösung nahe $t_0$, ausgedünnt für ferne Vergangenheit/Zukunft). | Deckt 15 s Vergangenheit und 5 s Zukunft mit minimaler Token- und Output-Zahl ab. |

---

## 2. Koordinatensystem, Normalisierung & Augmentation

Das Modell ist pro Inferenz-Aufruf **vollständig zustandslos (stateless)**.

1. **Anchor-Frame bei $t_0$:**
* Ursprung $(0, 0, 0)$ ist die Position des Zielspielers zum aktuellen Tick $t_0$.
* Die gesamte Szene (Historie, Entitäten, Voxel, BEV, Ground-Truth-Zukunft) wird einmalig in dieses starre System transformiert. Schwerkraft bleibt immer $-Y$.


2. **Diskrete 90°-Rotation:**
* Runde den aktuellen Yaw des Zielspielers auf das nächste Vielfache von 90°, sodass die grobe Blickrichtung immer auf $+Z$ zeigt (verbleibender relativer Yaw $\in [-45^\circ, +45^\circ]$).
* **Live-Hysterese:** Im Client-Deployment wird der 90°-Sektor erst gewechselt, wenn der Yaw um mehr als **55°** von der aktuell aktiven Sektor-Achse abweicht.


3. **Sub-Block-Genauigkeit:**
* Das Target-Token bei $t_0$ erhält zwingend den fraktionalen Offset innerhalb des aktuellen Blocks: `(x % 1.0, y % 1.0, z % 1.0)` $\in [0, 1)^3$.


4. **Data Augmentation (Training):**
* **X-Achsen-Spiegelung (Links $\leftrightarrow$ Rechts):** Spiegele $x$-Koordinaten, $v_x$, Yaw-Vorzeichen, Voxel-/BEV-X-Achse und eventuelle richtungsabhängige Labels mit $p = 0{,}5$.



---

## 3. Zeitliche Diskretisierung (20 Hz Basis)

* **Input-Historie (15 s $\rightarrow$ 66 Tokens):**
* **Nahbereich ($t_0$ bis $-2{,}0\text{ s}$):** Volle 20 Hz = **40 Tokens** (alle 1 Tick).
* **Fernbereich ($-2{,}5\text{ s}$ bis $-15{,}0\text{ s}$):** 2 Hz = **26 Tokens** (alle 10 Ticks).
* Jedes Historien-Token erhält ein **kontinuierliches Zeit-Encoding** auf Basis von $\Delta t \in [-15{,}0,\; 0{,}0]$ in Sekunden.


* **Output-Horizont ($+5{,}0\text{ s}$ $\rightarrow$ $T = 22$ Waypoints):**
* **0,1 s – 1,0 s:** alle 2 Ticks (**10 Punkte**) – Aim-Prediction & Strafing.
* **1,25 s – 3,0 s:** alle 5 Ticks (**8 Punkte**) – Ausweichen & Parkour.
* **3,5 s – 5,0 s:** alle 10 Ticks (**4 Punkte**) – Makro-Ziel / Fluchtweg.



---

## 4. Clientseitiges Datenschema & Feature-Engineering

Es dürfen ausschließlich Daten verwendet werden, die ein Standard-Client empfängt (keine versteckten Server-HP oder Inventare). Training und Live-Inferenz müssen exakt dieselbe Positionsquelle nutzen (entweder konsistent rohe Paket-Positionen oder konsistent Client-Tick-interpolierte Positionen).

### 4.1 Target-Historie (`[B, 66, F_target]`)

* **Kontinuierlich:** Relatives $(\Delta x, \Delta y, \Delta z)$ zu $t_0$, Velocity $(v_x, v_y, v_z)$, $\sin/\cos(\text{yaw})$, $\sin/\cos(\text{pitch})$, `hurtTime` (normalisiert), `swingProgress`, sichtbare Rüstungspunkte, Sub-Block-Offset bei $t_0$.
* **Binär/Diskret (Embeddings):** `onGround`, `isSprinting`, `isSneaking`, `isUsingItem`, `heldItemCategory` (z. B. `None`, `Sword`, `Axe`, `Bow/Crossbow`, `Block`, `EnderPearl`, `Potion/Food`, `Shield`, `Other`), sichtbare Statuseffekte (Speed, Slowness, Jump Boost).

### 4.2 Andere Entitäten (`[B, 16, F_ent]`, mit Padding-Maske)

* Die $N = 16$ nächsten relevanten Entitäten (andere Spieler, Pfeile, Enderperlen, Splash Potions).
* Pro Entität: Typ-Embedding, `isEgo`-Flag, relative Position/Velocity & Blickrichtung über die letzten 1–2 s. Ein kleines 1D-CNN/MLP komprimiert die Historie jeder Entität auf **1 Token**.

### 4.3 Lokales 3D-Voxel-Grid (`[B, C_vox, 13, 9, 13]`)

* Zentriert auf Target bei $t_0$, Auflösung 1 Block.
* **Keine rohen Block-IDs.** Mapping aller Minecraft-Blöcke im Client auf **15–25 funktionale Klassen** (als Multi-Hot-Kanäle oder Klassen-ID $\rightarrow$ `nn.Embedding(num_classes, 8)`):
* *Physik:* `Air`, `Solid_Full`, `Slab_Bottom`, `Slab_Top`, `Stairs`, `Fence/Wall` (1,5 Blöcke), `Water`, `Lava`, `Cobweb`, `Ice`, `SoulSand`, `Ladder/Vine`, `Door/Trapdoor`, `Hazard` (Feuer/Kaktus).
* *Taktik (modusabhängig):* z. B. `Obsidian/Bedrock`, `Chest`, `Bed`.



### 4.4 Fernbereich 2.5D-BEV-Map (`[B, C_bev, 41, 41]`)

* Zentriert auf Target bei $t_0$, **voller Overlap** mit dem 3D-Voxel-Grid (kein Loch in der Mitte), Auflösung 1 Block (oder 2 Blöcke für $82 \times 82$ Reichweite).
* Kanäle pro $(x, z)$-Spalte:
* `rel_ground_y`: Relative Höhe des begehbaren Bodens zu $y(t_0)$ (geclampt & normalisiert).
* `ceiling_clearance`: Freie Höhe über dem Boden (Tunnel vs. offen).
* `is_blocked_eye_level`: Wand auf Kopfhöhe des Spielers.
* `hazard_flags`: Abgrund (Drop > 4 Blöcke), Wasser, Lava.



---

## 5. Modell-Architektur (PyTorch)

### 5.1 Eingangs-Encoder & Token-Fusion

Alle Modalitäten werden auf Dimension $d = 128$ projiziert und erhalten ein gelerntes **Modality-Embedding** sowie ein **gemeinsames 3D-Positional-Encoding** (`MLP(x_rel, y_rel, z_rel)` im selben relativen Block-Koordinatensystem):

1. **Target-Encoder:** `MLP(2 Layer)` $\rightarrow$ **66 Tokens** `[B, 66, d]`.
2. **Entity-Encoder:** `Temporal-MLP / 1D-CNN` $\rightarrow$ **16 Tokens** `[B, 16, d]` (mit Padding-Maske).
3. **3D-Voxel-CNN:** 3 Residual-`Conv3d`-Blöcke (mit Strides) $\rightarrow$ Feature-Map `voxel_feat` `[B, C_v, 13, 9, 13]` (für `grid_sample` aufbewahren!) + gepoolt/gestridet auf `[B, d, 3, 2, 3]` $\rightarrow$ **18 Tokens**.
4. **2.5D-BEV-CNN:** 3 Residual-`Conv2d`-Blöcke $\rightarrow$ Feature-Map `bev_feat` `[B, C_b, 41, 41]` (für `grid_sample` aufbewahren!) + gepoolt auf `[B, d, 5, 5]` $\rightarrow$ **25 Tokens**.
5. **Scene Transformer Encoder:** 4–6 Standard-Transformer-Encoder-Layer (Pre-LayerNorm, volle Self-Attention) über alle **125 Tokens** $\rightarrow$ `memory` `[B, 125, d]`.

### 5.2 MTR-Decoder mit Iterative Refinement ($L = 3$ Layer, $K = 6$ Modes)

* **Feste k-Means-Anker (`anchors`):** Shape `[K=6, T=22, 3]`, vor dem Training per k-Means auf dem Trainingsdatensatz bestimmt, als **`register_buffer` (nicht trainierbar)** gespeichert.
* **Initialisierung vor Layer 1:**
* Content-Query: `c = torch.zeros(B, K, d)`
* Aktuelle Trajektorie: `traj = anchors.unsqueeze(0).expand(B, -1, -1, -1)`


* **Ablauf in jedem Decoder-Layer $l \in \{1, 2, 3\}$:**
1. **Dynamisches Query-Positional-Encoding:**
`p = pos_mlp(traj.flatten(-2))` $\rightarrow$ `[B, K, d]`
2. **Lokales Map-Sampling (`grid_sample`) (ab Layer 2, optional auch Layer 1):**
* Normalisiere `traj[..., [0, 2]]` auf $[-1, 1]$ relativ zum BEV-Radius und sample aus `bev_feat` via `F.grid_sample(..., align_corners=False)`.
* Normalisiere `traj` auf $[-1, 1]$ relativ zum Voxel-Radius und sample aus `voxel_feat` via `F.grid_sample(..., padding_mode="zeros")`.
* *Stabilitäts-Option:* `grid.detach()` auf den Sampling-Koordinaten, falls Gradienten an harten Blockkanten instabil sind.
* Projiziere die $T=22$ gesampelten Features pro Mode via `Flatten + Linear` (oder 1D-CNN) auf `[B, K, d]` und addiere auf den Residual Stream: `c = c + map_proj(sampled_feats)`.


3. **Self-Attention (zwischen den $K=6$ Modes):**
* `Q = c + p`, `K = c + p`, `V = c` (Identitäts-Anker auf Q und K, **nicht** auf V).


4. **Cross-Attention (auf `memory`):**
* `Q = c + p`, `K = memory + memory_pos`, `V = memory`.


5. **FFN:** Standard Pre-LN Feed-Forward Network auf `c`.
6. **Refinement-Head:**
* `delta_mu, log_sigma = traj_head_l(c)` $\rightarrow$ `[B, K, T, 3]`
* `traj = traj + delta_mu` (Residual-Update der Kurve)
* `mode_logits = score_head_l(c)` $\rightarrow$ `[B, K]`




* **Finaler Verhaltens-Head (nach Layer $L$):**
* `behavior_logits = behavior_head(c)` $\rightarrow$ Multi-Label-Logits (pro Mode oder global gepoolt) für diskrete PvP-Events (z. B. `jump_0.5s`, `strafe_flip`, `block_place`, `attack_swing`, `use_pearl_or_potion`, `retreat`).



---

## 6. Trainings- & Loss-Spezifikation

Training erfolgt **End-to-End** (kein separates Pretraining nötig, da Replays volle Supervision liefern).

1. **Deep Supervision:** Berechne den Trajektorien- und Mode-Loss nach **jedem** Decoder-Layer $l \in \{1, 2, 3\}$:

$$\mathcal{L}_{\text{traj\_total}} = 0{,}25\,\mathcal{L}^{(1)} + 0{,}5\,\mathcal{L}^{(2)} + 1{,}0\,\mathcal{L}^{(3)}$$


2. **Winner-Takes-All (WTA) / Min-of-K Loss pro Layer:**
* Berechne für jeden Mode $k \in \{1..6\}$ den Fehler über alle $T = 22$ Waypoints gegen die Ground Truth $y \in \mathbb{R}^{22 \times 3}$ (Gaussian NLL für $(\mu, \sigma)$ oder Smooth-L1/Huber auf $\mu$).
* Bestimme Gewinner $k^* = \arg\min_k L_k$.
* **Regressions-Loss:** Nur $L_{k^*}$ erhält Gradienten.
* **Loss-Warmup (Epochen 1–3):** Optional weiches WTA (Softmax-gewichtete Summe über alle $K$ Modes) in den ersten Epochen, dann Umschalten auf hartes Min-of-K, um Mode Collapse zusätzlich abzusichern.


3. **Mode-Classification Loss:**
* `CrossEntropyLoss(mode_logits, k*)` (kalibriert $\pi_k$ auf die empirischen Häufigkeiten).


4. **Behavior Loss:**
* **Focal Loss** ($\gamma = 2$) oder **BCEWithLogitsLoss mit `pos_weight**` für seltene Events (Enderperle, Block-Clutch).


5. **Gesamt-Loss:**

$$\mathcal{L} = \mathcal{L}_{\text{traj\_total}} + \lambda_{\text{cls}} \mathcal{L}_{\text{cls}} + \lambda_{\text{beh}} \mathcal{L}_{\text{beh}}$$



---

## 7. System- & Deployment-Architektur

* **Entkopplung (Java $\leftrightarrow$ GPU):** Keine ML-Inferenz in der JVM.
* **Fabric-Mod (Client):** Erfasst pro Tick (20 Hz) Zielspieler, Entitäten, 3D-Voxel und 2.5D-BEV; führt das Block-Klassen-Mapping durch.
* *Logging-Modus:* Schreibt komprimierte binäre Replay-Frames (z. B. Parquet / Zstd-Binary) inkl. lokalem Tick-Timestamp.
* *Live-Modus:* Sendet den aktuellen Zustand über **Unix Domain Socket / Shared Memory (ZeroMQ)** an den Inferenz-Prozess (< 1 ms IPC-Overhead).


* **Inferenz-Service (Python/PyTorch oder Rust + ONNX Runtime):** Führt 90°-Transformation (mit 55°-Hysterese) und Forward-Pass in **FP32** auf der GTX 1080 aus, rotiert die $K=6$ Trajektorien zurück ins Weltkoordinatensystem und liefert JSON/Binary-Ergebnis zurück.



---

## 8. Empfohlene Implementierungs-Reihenfolge für den Agenten

1. **Daten-Pipeline & k-Means:** Binary/Parquet-Dataset-Loader + 90°-Transform + X-Flip-Augmentation + Skript zur Berechnung der $K=6$ k-Means-Anker.
2. **Modell-Kern (Unit-Tests auf Dummy-Tensoren):** Implementierung der 4 Eingangs-Encoder, des Scene-Encoders und des MTR-Decoders mit `F.grid_sample`; Verifikation der Tensor-Shapes und Gradientenflüsse.
3. **Loss & Training-Loop:** Implementierung von Deep Supervision, WTA-MDN-Loss, Focal-Behavior-Loss und Logging (ADE/FDE@1s, ADE/FDE@5s, minADE6, minFDE6, Brier/Calibration für $\pi_k$).
4. **Latenz-Benchmark:** Profiling auf der GTX 1080 (Batch Size 1, FP32) zur Verifikation des < 100 ms Budgets (Ziel: < 15 ms).
5. **IPC-Bridge & Fabric-Mod-Anbindung.**
