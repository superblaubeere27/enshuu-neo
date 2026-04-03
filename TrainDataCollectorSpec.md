# Train Data Collector — Output File Specification

This document specifies the exact structure, semantics, and conventions used by the Parquet files produced by the Train Data Collector module. It is intended for engineers and data scientists who will consume the output for model training, evaluation or visualization.

Location & Format
- Files are written under: `config/debug-recorder/train-data/v1` (or `train-data/v1` under the LiquidBounce root config folder).
- File format: Parquet (Avro schema used for records)
- Compression: ZSTD
- File naming: `train_data_<YYYY_MM_DD_HH_mm_ss>.parquet` (wall-clock time used for file save naming)

General Row Semantics
- Each Parquet row represents the observed state of one remote player for a single game tick (recorded at 20Hz while the module is enabled and the player exists).
- A single recording session produces many rows for multiple players. Rows are not grouped or partitioned by player in the file; the `playerId` column identifies the player for each row.

Timestamp
- `timestamp` (long): Frame timestamp defined as: `session_start_seconds + ticks_since_session_start`.
  - `session_start_seconds` is the module activation time in UNIX seconds (System.currentTimeMillis() / 1000) at enable time.
  - `ticks_since_session_start` is the integer count of ticks since the module was enabled (0, 1, 2, ...). Because Minecraft runs at 20 ticks per second, timestamp increments by 1 for every tick.
  - Using this representation ensures an integer-second baseline plus tick-level indexing to avoid clock jitter or floating timestamps.

Columns (Avro/Parquet schema)
- `timestamp: long` — See above.
- `playerId: string` — UUID string of the observed player.
- `posX, posY, posZ: double` — Absolute world coordinates of the player (feet position).
- `yaw: float` — Player yaw, in radians.
- `pitch: float` — Player pitch, in radians.
- `isSneaking: boolean` — True when the player is sneaking.
- `isOnGround: boolean` — True when the player is on the ground.
- `isUsingItem: boolean` — True when the player is using an item (e.g., eating, charging bow).
- `isSwinging: boolean` — True on the frame after a swing animation was observed for the player.
- `wasHit: boolean` — True if the player was hit (took damage) in this frame. Derived from damage event packets and the player's hurtTime fallback.
- `closestArrowX, closestArrowY, closestArrowZ: double` — Coordinates of the closest flying projectile to the player on that tick, expressed relative to the player's position (i.e., `proj.x - player.x`, ...). If no projectile is present, these values are `0.0`.
- `mainHandCategory: int` — Integer category of the item held in the main hand. A utility function `ItemCategoryProvider.getCategory(ItemStack)` should convert ItemStack → int. (Left for the client implementation.)
- `offHandCategory: int` — Same as `mainHandCategory` but for off-hand.
- `floorMap: int[]` — 15×15 grid flattened into a 225-element array (row-major), representing floor distances sampled relative to the player's feet.
- `ceilMap: int[]` — 15×15 grid flattened into a 225-element array, representing ceiling distances sampled relative to the player's head.
- `poiMap: int[]` — 15×15 grid flattened into a 225-element array containing POI type integers (priority-based).

Map Spatial Layout & Ordering
- Each map (floorMap, ceilMap, poiMap) is conceptually a 15×15 grid centered on the player with offsets X: [-7..+7], Z: [-7..+7].
- The grid is rotated to the player's yaw; i.e., indices always align with the player's forward direction.
- Flatten order: iterate `zOffset` from -7 to +7 (outer loop) and `xOffset` from -7 to +7 (inner loop). The central index (player position) is at array index `7*15 + 7 = 112`.

Floor / Ceiling Sampling
- Floor sampling:
  - Cast a block-collision ray from `(worldX, player.y + 1.5, worldZ)` down to `(worldX, player.y - 10.0, worldZ)`.
  - If a hit occurs, record `hit_y - player.y` as the distance; otherwise use `-10.0`.
- Ceiling sampling:
  - Cast a block-collision ray from `(worldX, player.y + eyeHeight, worldZ)` up to `(worldX, player.y + eyeHeight + 4.0, worldZ)`.
  - If a hit occurs, record `hit_y - (player.y + eyeHeight)`; otherwise use `4.0`.

Fixed-point encoding
- Both floorMap and ceilMap are stored as 16-bit fixed-point values (i16 semantics) scaled by a factor of 256:
  - stored_value = (short) (real_distance * 256.0)
  - To decode: real_distance = stored_value / 256.0
- This gives ~0.0039 block resolution and fits into signed 16-bit ranges for the expected sampling ranges.
- The Parquet/Avro writer stores these arrays as integer arrays (int[]). Consumers should convert to signed 16-bit if desired, or simply divide by 256.0 to get float distances.

POI Map & Priorities
- `poiMap` stores a single integer per cell representing the highest-priority POI observed in the vertical column from `y - 3` to `y + 3` (player-relative).
- Priority rules:
  - Other players present in that column are assigned a reserved high-priority ID (currently `100`). This allows training models to detect nearby players in the surrounds.
  - Block-based POIs are derived from a POI registry mapping `Block` → `poiId`. Larger `poiId` indicates higher priority when multiple POIs were found in the vertical column.
  - `0` indicates no POI found.
- POI value ranges and reserved IDs:
  - `0` — none
  - `1..n` — block-derived POIs (project-defined categories)
  - `100` — reserved for ‘other player’ (highest priority)

Schema / Avro Notes
- Avro record name: `TrainDataSample`
- Namespace: `net.ccbluex.liquidbounce.traindata`
- The implementation stores the fixed-point short arrays by serializing them as integer arrays in Avro (because Avro lacks a short[] type). Consumers should expect `floorMap` and `ceilMap` to be arrays of ints representing fixed-point i16 values.

Writing & Logging
- Files are written using `AvroParquetWriter` with ZSTD compression. The module suppresses noisy Parquet/Hadoop logging via programmatic logger level adjustments. If you still see warnings about argument placeholders, they indicate the Parquet/Avro library logging at a lower layer; those are informational and not fatal but should be suppressed by the application logger configuration.

Loading Example (Python / pandas)
```py
import pandas as pd
# Requires pyarrow or fastparquet
df = pd.read_parquet('train_data_2026_03_31_12_00_00.parquet')
# Filter by player
player_id = df['playerId'].iloc[0]
player_rows = df[df['playerId'] == player_id].sort_values('timestamp')
# Decode a floor value
floor_fixed = player_rows.iloc[0]['floorMap'][112]  # center cell
floor_distance = floor_fixed / 256.0
```

Privacy & Safety
- Files contain UUIDs and world-relative positions — treat them as sensitive.
- Do not share recorded files containing real player UUIDs or locations without consent.

Backward / Forward Compatibility
- New columns may be added in future versions. Consumers should ignore unknown columns.
- The module uses Avro/Parquet — readers that support Avro-backed Parquet should correctly deserialize schema-evolved files.

Appendix: Example Record (conceptual)
```json
{
  "timestamp": 1680283200,
  "playerId": "uuid-string",
  "posX": 123.45,
  "posY": 64.00,
  "posZ": -20.5,
  "yaw": 1.5708,
  "pitch": 0.0,
  "isSneaking": false,
  "isOnGround": true,
  "isUsingItem": false,
  "isSwinging": false,
  "wasHit": false,
  "closestArrowX": 1.2,
  "closestArrowY": -0.3,
  "closestArrowZ": 0.5,
  "mainHandCategory": 3,
  "offHandCategory": 0,
  "floorMap": [ ... 225 ints ... ],
  "ceilMap": [ ... 225 ints ... ],
  "poiMap": [ ... 225 ints ... ]
}
```

If you want, I can also produce a short Python utility that converts the fixed-point floor/ceil arrays into float grids and renders them as numbers or heatmaps using ASCII/ANSI color for quick inspection.