# Enshuu-Neo Inference Wire Protocol Specification (v1)

Compact **Little-Endian binary framing protocol** for low-latency (`4 Hz` / every `250 ms`) communication between the Minecraft Java/Kotlin client and the local Python GPU service (`inference_service.py`).

- **Default Transport**: TCP Localhost `127.0.0.1:19420` (`TCP_NODELAY = true`)
- **Optional Transport**: Unix Domain Socket (`/tmp/enshuu_infer.sock` via `--transport unix`)
- **Byte Order**: Little-Endian (`<` in Python `struct`, `ByteOrder.LITTLE_ENDIAN` in Java `ByteBuffer`)

---

## 1. Frame Envelope (16 Bytes)

Every request and response starts with a 16-byte header immediately followed by `payload_len` bytes:

| Offset | Size | Type | Name | Description |
|---:|---:|---|---|---|
| 0 | 4 | `char[4]` | `magic` | ASCII `"ENSH"` (`0x45, 0x4E, 0x53, 0x48`) |
| 4 | 1 | `uint8` | `version` | `1` |
| 5 | 1 | `uint8` | `msg_type` | Message ID (see Section 2) |
| 6 | 2 | `uint16` | `flags` | Bitmask (`0x0001` = `FLAG_MAPS_PRE_ROTATED`) |
| 8 | 4 | `uint32` | `req_id` | Client-chosen ID echoed verbatim in response |
| 12 | 4 | `uint32` | `payload_len` | Payload size in bytes (excluding this 16 B header) |

---

## 2. Message Types

### Requests (Client → Server)

| `msg_type` | Name | Description |
|---:|---|---|
| `1` | `MSG_PING` | Health & capabilities check |
| `2` | `MSG_RESET` | Reset tracked state (`target_id = -1` clears all, `>= 0` clears one player) |
| `3` | `MSG_NOTIFY_SHOT` | Inform server of shooter's own arrow release (`tick`, `target_id`) |
| `4` | `MSG_PREDICT` | Ingest 1..N tick frames (normal 5-tick 250ms bundle) + run MTR for `1..K` targets |
| `5` | `MSG_DECIDE` | Query RL Bow Decision model (`1..K` targets) using recent MTR snapshots |
| `6` | `MSG_PREDICT_AND_DECIDE` | Atomic 1-roundtrip `PREDICT` + `DECIDE` when analytic solver runs server/fixed or params are known |

### Responses (Server → Client)

| `msg_type` | Name | Description |
|---:|---|---|
| `129` (`0x81`) | `RESP_PONG` | Server metadata & tracked entity counts (16 B) |
| `130` (`0x82`) | `RESP_ACK` | Acknowledgement with `(tracked_players, tracked_entities)` (8 B) |
| `132` (`0x84`) | `RESP_PREDICT` | World-frame 6-mode MTR predictions |
| `133` (`0x85`) | `RESP_DECIDE` | Action decisions (`WAIT` / `SHOOT_k`), aim positions, hit probabilities |
| `134` (`0x86`) | `RESP_PREDICT_AND_DECIDE` | Combined predictions followed by decisions |
| `255` (`0xFF`) | `RESP_ERROR` | UTF-8 error description string |

---

## 3. Shared Data Records

### 3.1 `PlayerTickRecord` (52 Bytes)

All living players in tracking range on a single 20 Hz tick (including the ego/local player marked via `BIT_RECORDING_PLAYER` so `entity_feats` encodes ego interactions identically to training).

| Offset | Size | Type | Name | Units / Notes |
|---:|---:|---|---|---|
| 0 | 4 | `int32` | `player_id` | Entity ID (`Entity.getId()`) |
| 4 | 8 | `float64` | `pos_x` | World feet X |
| 12 | 8 | `float64` | `pos_y` | World feet Y |
| 20 | 8 | `float64` | `pos_z` | World feet Z |
| 28 | 4 | `float32` | `yaw_deg` | Minecraft head yaw in **degrees** (`+Z=0`, `-X=+90` / standard MC `yHeadRot`) |
| 32 | 4 | `float32` | `pitch_deg` | Minecraft pitch in **degrees** (`-90..+90`) |
| 36 | 4 | `float32` | `swing_progress` | Hand swing animation progress `[0, 1]` |
| 40 | 4 | `float32` | `hurt_time` | Damage flash `hurtTime` (ticks `>= 0`) |
| 44 | 4 | `float32` | `armor_points` | Visible armor points `[0..20]` |
| 48 | 2 | `uint16` | `state_bits` | Bitmask (see table below) |
| 50 | 1 | `uint8` | `main_hand_cat` | Held item category `0..17` (Section 6.2) |
| 51 | 1 | `uint8` | `off_hand_cat` | Off-hand item category `0..17` (Section 6.2) |

#### `state_bits` Bitmask (`uint16`)

| Bit | Mask | Flag |
|---:|---|---|
| 0 | `0x0001` | `onGround` |
| 1 | `0x0002` | `isSneaking` |
| 2 | `0x0004` | `isSprinting` |
| 3 | `0x0008` | `isUsingItem` |
| 4 | `0x0010` | `isSwinging` |
| 5 | `0x0020` | `wasHit` |
| 6 | `0x0040` | `didPlaceBlock` |
| 7 | `0x0080` | `isRecordingPlayer` (1 if local shooter / ego client, 0 otherwise) |
| 8 | `0x0100` | `effectSpeed` |
| 9 | `0x0200` | `effectSlowness` |
| 10 | `0x0400` | `effectJumpBoost` |
| 11..15 | — | Reserved (`0`) |

### 3.2 `EntityTickRecord` (49 Bytes)

Nearby non-player entities (projectiles `<= 64` blocks, dropped items `<= 24` blocks):

| Offset | Size | Type | Name | Units / Notes |
|---:|---:|---|---|---|
| 0 | 4 | `int32` | `entity_id` | Entity ID |
| 4 | 1 | `uint8` | `entity_type` | `2=Arrow, 3=EnderPearl, 4=Potion, 5=Throwable, 6=ItemResource, 7=ItemEquip` |
| 5 | 8 | `float64` | `pos_x` | World X |
| 13 | 8 | `float64` | `pos_y` | World Y |
| 21 | 8 | `float64` | `pos_z` | World Z |
| 29 | 4 | `float32` | `vel_x` | Velocity in **blocks/sec** (`mcDeltaX * 20`, fallback if single tick) |
| 33 | 4 | `float32` | `vel_y` | Velocity in **blocks/sec** |
| 37 | 4 | `float32` | `vel_z` | Velocity in **blocks/sec** |
| 41 | 4 | `float32` | `yaw_deg` | Entity yaw in **degrees** |
| 45 | 4 | `float32` | `pitch_deg` | Entity pitch in **degrees** |

### 3.3 `TickBundle` (Variable Length)

Normally 5 consecutive 20 Hz ticks accumulated over 250 ms:

| Offset | Size | Type | Name |
|---:|---:|---|---|
| 0 | 2 | `uint16` | `num_ticks` |
| 2 | 2 | `uint16` | `reserved` (`0`) |

Followed by `num_ticks` × `TickFrame`:
- `tick`: `int32` (monotonic 20 Hz game tick)
- `num_players`: `uint16`
- `num_entities`: `uint16`
- `num_players` × `PlayerTickRecord` (52 B each)
- `num_entities` × `EntityTickRecord` (49 B each)

### 3.4 `TargetMapInput` (11,615 Bytes per Target)

| Offset | Size | Type | Name | Description |
|---:|---:|---|---|---|
| 0 | 4 | `int32` | `target_id` | Player entity ID to predict |
| 4 | 1 | `uint8` | `gamemode` | `0=PvP, 1=SkyWars, 2=MurderMystery, 3=BedWars` |
| 5 | 3 | `uint8[3]` | `reserved` | `0` |
| 8 | 3362 | `int16[41, 41]` | `floor_map` | Fixed-point `round(dy * 256.0)`, clamped `[-10, 14]` bl after `/256` |
| 3370 | 3362 | `int16[41, 41]` | `ceil_map` | Fixed-point `round(dy * 256.0)`, clamped `[0, 4]` bl after `/256` |
| 6732 | 1681 | `uint8[41, 41]` | `poi_map` | POI class `0..24` (Section 6.1) |
| 8413 | 1681 | `uint8[41, 41]` | `bev_flags` | Bit 0: water, Bit 1: lava, Bit 2: blocked at eye height |
| 10094 | 1521 | `uint8[13, 9, 13]` | `voxel_grid` | Block class `0..24` (`dy in -4..+4`, see Section 5) |

### 3.5 `DecisionQuery` (32 Bytes per Target)

| Offset | Size | Type | Name | Description |
|---:|---:|---|---|---|
| 0 | 4 | `int32` | `target_id` | Player entity ID |
| 4 | 4 | `float32` | `delta_t_impact` | Estimated full-bow arrow flight time to aim region (s) |
| 8 | 4 | `float32` | `ray_dir_x` | Unit arrow ray X (shooter eye → aim) |
| 12 | 4 | `float32` | `ray_dir_y` | Unit arrow ray Y |
| 16 | 4 | `float32` | `ray_dir_z` | Unit arrow ray Z |
| 20 | 4 | `float32` | `bow_cooldown_sec` | Remaining bow charge/cooldown time (`0.0` = ready; `> 0` masks SHOOT) |
| 24 | 4 | `float32` | `miss_penalty` | Desired miss penalty vs hit reward (default `0.2`, trained `0.0..0.3`) |
| 28 | 1 | `uint8` | `deterministic` | `1` = argmax action (recommended for live aim), `0` = categorical sample |
| 29 | 3 | `uint8[3]` | `reserved` | `0` |

---

## 4. Request & Response Payload Layouts

### `MSG_PING (1)` → `RESP_PONG (0x81)`
- Request payload: empty (`0 B`).
- Response payload (`16 B`):
  `protocol_version(u8), cuda_active(u8), decision_loaded(u8), history_tokens(u8=66), future_waypoints(u8=22), num_modes(u8=6), max_batch(u16), tracked_players(u32), tracked_entities(u32)`.

### `MSG_RESET (2)` → `RESP_ACK (0x82)`
- Request payload: `target_id(i32)` (`-1` resets everything, `>= 0` resets that player).
- Response payload (`8 B`): `tracked_players(u32), tracked_entities(u32)`.

### `MSG_NOTIFY_SHOT (3)` → `RESP_ACK (0x82)`
- Request payload (`8 B`): `tick(i32), target_id(i32)` (`-1` broadcasts to all tracked targets).
- Server records the release time in the target's 10-second arrow counter and automatically links any matching projectile entering `<= 6.0` blocks within the next `5.0 s` to prevent double counting.
- Response payload (`8 B`): `tracked_players(u32), tracked_entities(u32)`.

### `MSG_PREDICT (4)` → `RESP_PREDICT (0x84)`
- Request payload:
  `TickBundle` + `num_targets(u16)` + `reserved(u16=0)` + `TargetMapInput[num_targets]`.
- Response payload:
  `server_infer_us(u32)` + `num_targets(u16)` + `reserved(u16=0)` + `PredictionOutput[num_targets]`.

#### `PredictionOutput` (3,780 Bytes per Target)

| Offset | Size | Type | Name | Description |
|---:|---:|---|---|---|
| 0 | 4 | `int32` | `target_id` | Player entity ID |
| 4 | 1 | `uint8` | `valid` | `1` if player was tracked, `0` otherwise |
| 5 | 1 | `uint8` | `yaw_sector` | Quantized 90° sector `0..3` |
| 6 | 2 | `uint16` | `history_ticks` | Contiguous ticks currently buffered (`>= 40` = full warmup) |
| 8 | 4 | `float32` | `anchor_yaw_rad` | `yaw_sector * (pi / 2)` radians |
| 12 | 24 | `float64[3]` | `anchor_pos` | Exact `(x0, y0, z0)` feet origin at `t0` in world coordinates |
| 36 | 1584 | `float32[6, 22, 3]` | `trajs_world_offset` | World-axis-aligned `(dx, dy, dz)` relative to `anchor_pos` |
| 1620 | 1584 | `float32[6, 22, 3]` | `sigmas_world` | World-axis-aligned Gaussian std `(sx, sy, sz)` |
| 3204 | 528 | `float32[6, 22]` | `rhos_world` | World XZ correlation coefficient `rho_xz` |
| 3732 | 24 | `float32[6]` | `mode_probs` | Softmax mixture weights summing to `1.0` |
| 3756 | 24 | `float32[6]` | `behavior_probs` | Multi-label probs `[jump_0.5s, strafe_flip_1s, block_place_1s, attack_swing_1s, use_item_1s, retreat_1s]` |

Waypoints `T = 22` correspond to future deltas (in seconds):
`[0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 2.75, 3.00, 3.50, 4.00, 4.50, 5.00]`.

### `MSG_DECIDE (5)` → `RESP_DECIDE (0x85)`
- Request payload:
  `current_tick(i32)` + `num_targets(u16)` + `reserved(u16=0)` + `DecisionQuery[num_targets]`.
- Response payload:
  `server_infer_us(u32)` + `num_targets(u16)` + `reserved(u16=0)` + `DecisionOutput[num_targets]`.

#### `DecisionOutput` (184 Bytes per Target)

| Offset | Size | Type | Name | Description |
|---:|---:|---|---|---|
| 0 | 4 | `int32` | `target_id` | Player entity ID |
| 4 | 1 | `uint8` | `valid` | `1` if snapshots exist, `0` if unknown (`action=0`) |
| 5 | 1 | `uint8` | `action` | `0 = WAIT`, `1..6 = SHOOT(mode = action - 1)` |
| 6 | 1 | `uint8` | `best_mode` | Chosen mode `0..5` (highest raw shoot logit when `action=0`) |
| 7 | 1 | `uint8` | `hist_snapshots` | Number of valid historical snapshots (`1..8`) used |
| 8 | 4 | `float32` | `value` | RL Critic expected return `V(s)` |
| 12 | 24 | `float64[3]` | `aim_pos_world` | World feet target position `anchor_pos(t0) + mode_aim_offsets[best_mode]` |
| 36 | 72 | `float32[6, 3]` | `mode_aim_offsets` | World `(dx, dy, dz)` from `anchor_pos(t0)` for modes `0..5` at `delta_t_impact` |
| 108 | 24 | `float32[6]` | `p_hit` | Auxiliary network-predicted per-mode hit probability `sigmoid(hit_logit)` |
| 132 | 24 | `float32[6]` | `analytic_p_hit` | Exact analytical 2D Gaussian-mixture hitbox integral per mode |
| 156 | 28 | `float32[7]` | `action_probs` | Softmax probabilities `[WAIT, SHOOT_0 .. SHOOT_5]` (0 on cooldown-masked slots) |

### `MSG_PREDICT_AND_DECIDE (6)` → `RESP_PREDICT_AND_DECIDE (0x86)`
- Request payload:
  `TickBundle` + `num_targets(u16)` + `reserved(u16=0)` + `TargetMapInput[num_targets]` + `DecisionQuery[num_targets]`.
- Response payload:
  `server_infer_us(u32)` + `num_targets(u16)` + `reserved(u16=0)` + `PredictionOutput[num_targets]` + `DecisionOutput[num_targets]`.

---

## 5. Coordinate & Map Indexing Conventions

- **Default World-Axis-Aligned Upload (`flags & 0x0001 == 0`, Recommended)**:
  Java samples directly around target's block `(bx, by, bz) = floor(posX, posY, posZ)` without manual rotation:
  - **2D BEV (`[Z=41, X=41]`)**: outer `dz in [-20..20]`, inner `dx in [-20..20]` (`index = (dz + 20) * 41 + (dx + 20)`).
  - **3D Voxel (`[Z=13, Y=9, X=13]`)**: `dz in [-6..6]`, `dy in [-4..4]`, `dx in [-6..6]` (`index = ((dz + 6) * 9 + (dy + 4)) * 13 + (dx + 6)`).
  Python applies strict training-conformant `sector = floorMod(round(yaw_rad / (pi/2)), 4)` (`±45°`, no hysteresis) via `np.rot90` (`axes=(0,1)` for BEV, `axes=(0,2)` for Voxel).
- **Pre-Rotated Upload (`flags & 0x0001 != 0`)**:
  Set `FLAG_MAPS_PRE_ROTATED` only if Java already rotated `(lx, lz) -> (wx, wz)` using `sector = floorMod(round(yaw_rad / (pi/2)), 4)` identically to `WorldState.java`.

---

## 6. Class ID Palettes (`Classifiers.java`)

### 6.1 Unified Block / Voxel / BEV-POI Classes (`0..24`)

| ID | Name | Context |
|---:|---|---|
| `0` | `AIR_NONE` | Air / normal passable |
| `1` | `SOLID_FULL` | Full solid block (Voxel only; `0` in `poi_map`) |
| `2` | `SLAB_BOTTOM` | Bottom slab (Voxel only; `0` in `poi_map`) |
| `3` | `SLAB_TOP` | Top slab (Voxel only; `0` in `poi_map`) |
| `4` | `STAIRS` | Stairs |
| `5` | `FENCE_WALL` | Fences / walls |
| `6` | `ICE` | Ice / packed / blue ice |
| `7` | `SOUL_SAND` | Soul sand / honey |
| `8` | `PRESSURE_PLATE` | Pressure plates / tripwire |
| `9` | `DOOR_GATE_TRAPDOOR` | Doors / fence gates / trapdoors |
| `10` | `CLIMBABLE` | Ladders / vines / scaffolding |
| `11` | `WATER` | Water |
| `12` | `COBWEB` | Cobweb / berry bush |
| `13` | `HAZARD` | Fire / magma / cactus / campfire |
| `14` | `LAVA` | Lava |
| `15` | `OBSIDIAN_BEDROCK` | Obsidian / crying obsidian / bedrock |
| `16` | `WORKSTATION` | Crafting / furnace / enchanting / anvil |
| `17` | `CHEST_STORAGE` | Chest / ender chest / shulker |
| `18` | `IRON_GOLD_BLOCK` | Iron / gold block |
| `19` | `DIAMOND_BLOCK` | Diamond block |
| `20` | `EMERALD_BLOCK` | Emerald block |
| `21` | `BED` | Bed (BedWars) |
| `22` | `ITEM_OTHER_EQUIP` | Dropped gear/utility item (BEV `poi_map`) |
| `23` | `ITEM_RESOURCE` | Dropped ingot/gem resource (BEV `poi_map`) |
| `24` | `OTHER_PLAYER` | Other living player nearby (BEV `poi_map`) |

### 6.2 Held Item Classes (`0..17`)

`0=NONE_OTHER`, `1=BOW`, `2=CROSSBOW`, `3=FISHING_ROD`, `4=SHIELD`, `5=BLOCK`, `6=WATER_BUCKET`, `7=LAVA_BUCKET`, `8=GOOD_POTION`, `9=BAD_POTION`, `10=ENDER_PEARL`, `11=THROWABLE`, `12=FOOD`, `13=SWORD`, `14=AXE`, `15=MINING_TOOL`, `16=TNT_SPECIAL`, `17=ARMOR_EQUIP`.

---

## 7. Recommended 250 ms Java/Kotlin Client Workflow

1. **Every Minecraft Client Tick (`20 Hz`)**: push all tracked living players + nearby projectiles/items to `client.tickBuffer().addFrame(tick, players, entities)`.
2. **Immediately when Local Player Releases Bow Arrow**: call `client.notifyShot(tick, targetId)`.
3. **Every 5th Tick (`4 Hz` / `250 ms`)**:
   - Sample `41x41` BEV + `13x9x13` Voxel maps for the active target(s) (`TargetMapInput`).
   - Call `preds = client.predict(client.tickBuffer().drainFrames(), targetMaps, false)` (~`15 ms` E2E over TCP / ~`14 ms` Unix p50 on GTX 1080).
   - Run your projectile ballistic solver against `preds.get(i).interpolateModeWorldPos(mode, dt)` (`mode 0..5`) to get `(deltaTImpact, rayDirX/Y/Z)`.
   - Call `decs = client.decide(currentTick, decisionQueries)` (~`3.7 ms` E2E) -> if `d.shouldShoot()`, aim toward `d.aimPosWorld` (center/chest offset `+0.9` in your bow aimer!) and release bow!
   - Alternatively, if you already have a good ballistic approximation before the step, use `client.predictAndDecide(...)` to complete everything in a single `~17–18 ms` roundtrip.
