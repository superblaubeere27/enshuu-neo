"""
MC 26.3 ReplayMod (.mcpr) -> v2 Parquet Extractor Orchestrator

Compiles the headless Java ReplayExtractor against PrismLauncher's MC 26.3 client JAR
and libraries, runs parallel extraction across top-level *.mcpr files (ignoring raw/ and
recording/ subdirs and skipping hoplite.gg), converts per-match binary streams into
ZSTD-compressed v2 Parquet files, and generates replay_segments_report.json.

Usage:
  python extract_replays.py --output-dir ./replay_parquet_v2 --workers 4 --map-interval 5
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import struct
import subprocess
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


DEFAULT_REPLAY_DIRS = [
    "/home/yaraksan/.local/share/PrismLauncher/instances/26.3 - Replaymod/minecraft/replay_recordings",
    "/home/yaraksan/.local/share/PrismLauncher/instances/26.3 - Replaymod Beta/minecraft/replay_recordings",
]

DEFAULT_JAVA_BIN = "/nix/store/iyhgi5f1xs5rxzh4c4hi7v5gns25ivip-openjdk-25.0.4.1+1/bin/java"
DEFAULT_JAVAC_BIN = "/nix/store/iyhgi5f1xs5rxzh4c4hi7v5gns25ivip-openjdk-25.0.4.1+1/bin/javac"
MC_META_JSON = "/home/yaraksan/.local/share/PrismLauncher/meta/net.minecraft/26.3.json"
MC_LIB_ROOT = "/home/yaraksan/.local/share/PrismLauncher/libraries"
MC_CLIENT_JAR = os.path.join(MC_LIB_ROOT, "com/mojang/minecraft/26.3/minecraft-26.3-client.jar")

REPO_ROOT = Path(__file__).resolve().parent
EXTRACTOR_SRC_DIR = REPO_ROOT / "replay_extractor" / "src"
EXTRACTOR_BUILD_DIR = REPO_ROOT / "replay_extractor" / "build"

PLAYER_FIXED_BYTES = 74
BEV_CELLS = 41 * 41        # 1681
VOXEL_CELLS = 13 * 9 * 13  # 1521
FLOOR_BYTES = BEV_CELLS * 2
CEIL_BYTES = BEV_CELLS * 2
POI_BYTES = BEV_CELLS
BFLAG_BYTES = BEV_CELLS
VOXEL_BYTES = VOXEL_CELLS
PLAYER_MAPS_BYTES = FLOOR_BYTES + CEIL_BYTES + POI_BYTES + BFLAG_BYTES + VOXEL_BYTES

ENTITY_DTYPE = np.dtype([
    ("tick", "<i4"),
    ("entityId", "<i4"),
    ("entityType", "u1"),
    ("posX", "<f8"),
    ("posY", "<f8"),
    ("posZ", "<f8"),
    ("vx", "<f4"),
    ("vy", "<f4"),
    ("vz", "<f4"),
    ("yaw", "<f4"),
    ("pitch", "<f4"),
])

PLAYER_PARQUET_SCHEMA = pa.schema([
    ("tick", pa.int32()),
    ("gamemode", pa.int8()),
    ("playerId", pa.string()),
    ("isRecordingPlayer", pa.bool_()),
    ("posX", pa.float64()),
    ("posY", pa.float64()),
    ("posZ", pa.float64()),
    ("yaw", pa.float32()),
    ("pitch", pa.float32()),
    ("isOnGround", pa.bool_()),
    ("isSneaking", pa.bool_()),
    ("isSprinting", pa.bool_()),
    ("isUsingItem", pa.bool_()),
    ("isSwinging", pa.bool_()),
    ("wasHit", pa.bool_()),
    ("didPlaceBlock", pa.bool_()),
    ("hasMaps", pa.bool_()),
    ("swingProgress", pa.float32()),
    ("hurtTime", pa.float32()),
    ("armorPoints", pa.float32()),
    ("effectSpeed", pa.bool_()),
    ("effectSlowness", pa.bool_()),
    ("effectJumpBoost", pa.bool_()),
    ("mainHandCategory", pa.uint8()),
    ("offHandCategory", pa.uint8()),
    ("yawSector", pa.uint8()),
    ("floorMap", pa.binary()),
    ("ceilMap", pa.binary()),
    ("poiMap", pa.binary()),
    ("bevFlags", pa.binary()),
    ("voxelGrid", pa.binary()),
])

ENTITY_PARQUET_SCHEMA = pa.schema([
    ("tick", pa.int32()),
    ("entityId", pa.int32()),
    ("entityType", pa.uint8()),
    ("posX", pa.float64()),
    ("posY", pa.float64()),
    ("posZ", pa.float64()),
    ("vx", pa.float32()),
    ("vy", pa.float32()),
    ("vz", pa.float32()),
    ("yaw", pa.float32()),
    ("pitch", pa.float32()),
])


def resolve_mc_classpath() -> str:
    """Resolve MC 26.3 client JAR + all Linux runtime dependencies from PrismLauncher."""
    if not os.path.exists(MC_CLIENT_JAR):
        raise FileNotFoundError(f"Missing MC 26.3 client JAR: {MC_CLIENT_JAR}")
    with open(MC_META_JSON, "r", encoding="utf-8") as f:
        meta = json.load(f)

    jars = [MC_CLIENT_JAR]
    for lib in meta.get("libraries", []):
        rules = lib.get("rules", [])
        allowed = True
        if rules:
            allowed = False
            for r in rules:
                os_name = r.get("os", {}).get("name")
                if r["action"] == "allow" and (os_name is None or os_name == "linux"):
                    allowed = True
                elif r["action"] == "disallow" and os_name == "linux":
                    allowed = False
        if not allowed:
            continue

        dl = lib.get("downloads", {}).get("artifact")
        if dl and dl.get("path"):
            p = os.path.join(MC_LIB_ROOT, dl["path"])
        elif lib.get("name"):
            parts = lib["name"].split(":")
            g, a, v = parts[0], parts[1], parts[2]
            clf = f"-{parts[3]}" if len(parts) > 3 else ""
            p = os.path.join(MC_LIB_ROOT, g.replace(".", "/"), a, v, f"{a}-{v}{clf}.jar")
        else:
            continue

        if os.path.exists(p):
            jars.append(p)
        else:
            raise FileNotFoundError(f"Missing MC library JAR: {p}")

    return ":".join(jars)


def compile_java_extractor(classpath: str, javac_bin: str = DEFAULT_JAVAC_BIN) -> None:
    """Compile replay_extractor Java sources if needed."""
    srcs = sorted(Path(EXTRACTOR_SRC_DIR).rglob("*.java"))
    if not srcs:
        raise FileNotFoundError(f"No Java sources found in {EXTRACTOR_SRC_DIR}")

    EXTRACTOR_BUILD_DIR.mkdir(parents=True, exist_ok=True)
    classes = list(EXTRACTOR_BUILD_DIR.rglob("*.class"))
    src_mtime = max(p.stat().st_mtime for p in srcs)
    cls_mtime = max((p.stat().st_mtime for p in classes), default=0.0)

    if cls_mtime >= src_mtime and classes:
        return

    print(f"Compiling {len(srcs)} Java extractor files -> {EXTRACTOR_BUILD_DIR} ...")
    subprocess.check_call([javac_bin, "-cp", classpath, "-d", str(EXTRACTOR_BUILD_DIR)] + [str(s) for s in srcs])


def discover_mcpr_files(replay_dirs: List[str]) -> List[Path]:
    """Find top-level *.mcpr files ONLY (ignores raw/ and recording/ subdirectories)."""
    files: List[Path] = []
    for d in replay_dirs:
        p = Path(d)
        if not p.is_dir():
            print(f"WARNING: Replay directory not found: {d}")
            continue
        for item in sorted(p.glob("*.mcpr")):
            if item.is_file():
                files.append(item)
    return files


def _run_java_worker(
    worker_id: int,
    mcpr_paths: List[str],
    tmp_bin_dir: str,
    classpath: str,
    java_bin: str,
    map_interval: int,
) -> List[str]:
    cmd = [
        java_bin, "-Xmx3G",
        "-cp", f"{EXTRACTOR_BUILD_DIR}:{classpath}",
        "enshuu.replay.ReplayExtractor",
        "--output-dir", tmp_bin_dir,
        "--map-interval", str(map_interval),
    ] + mcpr_paths
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"Java worker {worker_id} failed (exit {res.returncode}):\n{res.stdout}\n{res.stderr}"
        )
    out_lines = [ln for ln in res.stdout.splitlines() if ln.startswith("[DONE]") or ln.startswith("[SKIP]")]
    return out_lines


def convert_match_bins_to_parquet(
    match_meta: Dict,
    tmp_bin_dir: Path,
    players_out_dir: Path,
    entities_out_dir: Path,
    replay_stem: str,
) -> Tuple[str, str]:
    """Convert one match's binary streams into ZSTD Parquet and delete the .bin intermediates."""
    gamemode = int(match_meta["gamemode"])
    gm_name = str(match_meta["gamemode_name"])
    match_id = int(match_meta["match_id"])
    tag = f"{replay_stem}_m{match_id:03d}_{gm_name}"

    p_bin = tmp_bin_dir / match_meta["players_bin"]
    e_bin = tmp_bin_dir / match_meta["entities_bin"]
    p_pq = players_out_dir / f"players_{tag}.parquet"
    e_pq = entities_out_dir / f"entities_{tag}.parquet"

    # 1. Convert player stream
    raw = p_bin.read_bytes()
    n = len(raw)
    off = 0

    ticks: List[int] = []
    pids: List[str] = []
    is_rec_list: List[bool] = []
    px_l: List[float] = []
    py_l: List[float] = []
    pz_l: List[float] = []
    yaw_l: List[float] = []
    pitch_l: List[float] = []
    on_g: List[bool] = []
    sneak: List[bool] = []
    sprint: List[bool] = []
    use_i: List[bool] = []
    swing: List[bool] = []
    hit: List[bool] = []
    place: List[bool] = []
    has_m: List[bool] = []
    swp_l: List[float] = []
    ht_l: List[float] = []
    arm_l: List[float] = []
    eff_spd: List[bool] = []
    eff_slw: List[bool] = []
    eff_jmp: List[bool] = []
    mh_l: List[int] = []
    oh_l: List[int] = []
    sec_l: List[int] = []
    fl_l: List[bytes | None] = []
    ce_l: List[bytes | None] = []
    poi_l: List[bytes | None] = []
    bfl_l: List[bytes | None] = []
    vox_l: List[bytes | None] = []

    hdr_struct = struct.Struct("<iiqqBdddffBfffBBBB")
    uuid_cache: Dict[Tuple[int, int], str] = {}

    while off + PLAYER_FIXED_BYTES <= n:
        (tick, _eid, msb, lsb, is_rec, px, py, pz, yaw, pitch,
         flags, swp, ht, arm, eff, mh, oh, sec) = hdr_struct.unpack_from(raw, off)
        off += PLAYER_FIXED_BYTES

        u_key = (msb, lsb)
        pid_str = uuid_cache.get(u_key)
        if pid_str is None:
            u_int = ((msb & 0xFFFFFFFFFFFFFFFF) << 64) | (lsb & 0xFFFFFFFFFFFFFFFF)
            pid_str = str(uuid.UUID(int=u_int))
            uuid_cache[u_key] = pid_str

        hm = bool((flags >> 7) & 1)
        ticks.append(tick)
        pids.append(pid_str)
        is_rec_list.append(bool(is_rec))
        px_l.append(px)
        py_l.append(py)
        pz_l.append(pz)
        yaw_l.append(yaw)
        pitch_l.append(pitch)
        on_g.append(bool(flags & 1))
        sneak.append(bool((flags >> 1) & 1))
        sprint.append(bool((flags >> 2) & 1))
        use_i.append(bool((flags >> 3) & 1))
        swing.append(bool((flags >> 4) & 1))
        hit.append(bool((flags >> 5) & 1))
        place.append(bool((flags >> 6) & 1))
        has_m.append(hm)
        swp_l.append(swp)
        ht_l.append(ht)
        arm_l.append(arm)
        eff_spd.append(bool(eff & 1))
        eff_slw.append(bool((eff >> 1) & 1))
        eff_jmp.append(bool((eff >> 2) & 1))
        mh_l.append(mh)
        oh_l.append(oh)
        sec_l.append(sec)

        if hm:
            fl_l.append(raw[off : off + FLOOR_BYTES])
            off += FLOOR_BYTES
            ce_l.append(raw[off : off + CEIL_BYTES])
            off += CEIL_BYTES
            poi_l.append(raw[off : off + POI_BYTES])
            off += POI_BYTES
            bfl_l.append(raw[off : off + BFLAG_BYTES])
            off += BFLAG_BYTES
            vox_l.append(raw[off : off + VOXEL_BYTES])
            off += VOXEL_BYTES
        else:
            fl_l.append(None)
            ce_l.append(None)
            poi_l.append(None)
            bfl_l.append(None)
            vox_l.append(None)

    if off != n:
        raise ValueError(f"Unconsumed trailing bytes in {p_bin}: {off} != {n}")

    n_rows = len(ticks)
    p_table = pa.table(
        {
            "tick": pa.array(ticks, type=pa.int32()),
            "gamemode": pa.array(np.full(n_rows, gamemode, dtype=np.int8), type=pa.int8()),
            "playerId": pa.array(pids, type=pa.string()),
            "isRecordingPlayer": pa.array(is_rec_list, type=pa.bool_()),
            "posX": pa.array(px_l, type=pa.float64()),
            "posY": pa.array(py_l, type=pa.float64()),
            "posZ": pa.array(pz_l, type=pa.float64()),
            "yaw": pa.array(yaw_l, type=pa.float32()),
            "pitch": pa.array(pitch_l, type=pa.float32()),
            "isOnGround": pa.array(on_g, type=pa.bool_()),
            "isSneaking": pa.array(sneak, type=pa.bool_()),
            "isSprinting": pa.array(sprint, type=pa.bool_()),
            "isUsingItem": pa.array(use_i, type=pa.bool_()),
            "isSwinging": pa.array(swing, type=pa.bool_()),
            "wasHit": pa.array(hit, type=pa.bool_()),
            "didPlaceBlock": pa.array(place, type=pa.bool_()),
            "hasMaps": pa.array(has_m, type=pa.bool_()),
            "swingProgress": pa.array(swp_l, type=pa.float32()),
            "hurtTime": pa.array(ht_l, type=pa.float32()),
            "armorPoints": pa.array(arm_l, type=pa.float32()),
            "effectSpeed": pa.array(eff_spd, type=pa.bool_()),
            "effectSlowness": pa.array(eff_slw, type=pa.bool_()),
            "effectJumpBoost": pa.array(eff_jmp, type=pa.bool_()),
            "mainHandCategory": pa.array(mh_l, type=pa.uint8()),
            "offHandCategory": pa.array(oh_l, type=pa.uint8()),
            "yawSector": pa.array(sec_l, type=pa.uint8()),
            "floorMap": pa.array(fl_l, type=pa.binary()),
            "ceilMap": pa.array(ce_l, type=pa.binary()),
            "poiMap": pa.array(poi_l, type=pa.binary()),
            "bevFlags": pa.array(bfl_l, type=pa.binary()),
            "voxelGrid": pa.array(vox_l, type=pa.binary()),
        },
        schema=PLAYER_PARQUET_SCHEMA,
    )
    pq.write_table(p_table, p_pq, compression="ZSTD", compression_level=3)

    # 2. Convert entity stream
    if e_bin.exists() and e_bin.stat().st_size > 0:
        earr = np.fromfile(e_bin, dtype=ENTITY_DTYPE)
    else:
        earr = np.zeros(0, dtype=ENTITY_DTYPE)

    e_table = pa.table(
        {col: pa.array(earr[col]) for col in ENTITY_PARQUET_SCHEMA.names},
        schema=ENTITY_PARQUET_SCHEMA,
    )
    pq.write_table(e_table, e_pq, compression="ZSTD", compression_level=3)

    p_bin.unlink(missing_ok=True)
    e_bin.unlink(missing_ok=True)
    return str(p_pq.relative_to(players_out_dir.parent)), str(e_pq.relative_to(entities_out_dir.parent))


def main():
    parser = argparse.ArgumentParser(description="Extract MC 26.3 .mcpr replays to v2 Parquet")
    parser.add_argument("--replay-dirs", nargs="+", default=DEFAULT_REPLAY_DIRS)
    parser.add_argument("--output-dir", type=str, default="./replay_parquet_v2")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--map-interval", type=int, default=5, help="Spatial map emit interval in ticks (5 = 4Hz)")
    parser.add_argument("--java-bin", type=str, default=DEFAULT_JAVA_BIN)
    parser.add_argument("--javac-bin", type=str, default=DEFAULT_JAVAC_BIN)
    parser.add_argument("--keep-tmp", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    classpath = resolve_mc_classpath()
    compile_java_extractor(classpath, javac_bin=args.javac_bin)

    mcpr_files = discover_mcpr_files(args.replay_dirs)
    if not mcpr_files:
        raise FileNotFoundError(f"No top-level .mcpr files found in {args.replay_dirs}")
    print(f"Discovered {len(mcpr_files)} top-level .mcpr file(s)")

    out_dir = Path(args.output_dir).resolve()
    players_out_dir = out_dir / "players"
    entities_out_dir = out_dir / "entities"
    tmp_bin_dir = out_dir / "_tmp_bin"
    players_out_dir.mkdir(parents=True, exist_ok=True)
    entities_out_dir.mkdir(parents=True, exist_ok=True)
    tmp_bin_dir.mkdir(parents=True, exist_ok=True)

    # Balance files across worker JVMs by file size (largest first -> round-robin)
    sorted_files = sorted(mcpr_files, key=lambda p: p.stat().st_size, reverse=True)
    n_workers = min(max(1, args.workers), len(sorted_files))
    buckets: List[List[str]] = [[] for _ in range(n_workers)]
    for i, f in enumerate(sorted_files):
        buckets[i % n_workers].append(str(f))

    print(f"Running ReplayExtractor across {n_workers} worker JVM(s) (map_interval={args.map_interval}) ...")
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = [
            pool.submit(
                _run_java_worker, w_i, buckets[w_i], str(tmp_bin_dir),
                classpath, args.java_bin, args.map_interval
            )
            for w_i in range(n_workers)
        ]
        for fut in as_completed(futs):
            for ln in fut.result():
                print(" ", ln)

    # Convert binary streams -> ZSTD Parquet and build segment report
    seg_jsons = sorted(tmp_bin_dir.glob("segments_*.json"))
    all_replays = []
    gm_totals: Dict[str, Dict[str, float | int]] = {}
    total_raw_sec = 0.0
    total_kept_sec = 0.0
    total_skipped_sec = 0.0

    print("\nConverting binary streams -> ZSTD Parquet...")
    for sj in seg_jsons:
        info = json.loads(sj.read_text(encoding="utf-8"))
        total_raw_sec += float(info.get("duration_sec", 0.0))
        if info.get("skipped"):
            total_skipped_sec += float(info.get("duration_sec", 0.0))
        stem = info["replay"]
        for m in info.get("matches", []):
            pq_p, pq_e = convert_match_bins_to_parquet(
                m, tmp_bin_dir, players_out_dir, entities_out_dir, stem
            )
            m["players_parquet"] = pq_p
            m["entities_parquet"] = pq_e
            m.pop("players_bin", None)
            m.pop("entities_bin", None)

            gm_name = m["gamemode_name"]
            total_kept_sec += float(m["duration_sec"])
            agg = gm_totals.setdefault(gm_name, {
                "gamemode": m["gamemode"], "matches": 0, "duration_sec": 0.0,
                "ticks": 0, "player_rows": 0, "entity_rows": 0,
            })
            agg["matches"] += 1
            agg["duration_sec"] += float(m["duration_sec"])
            agg["ticks"] += int(m["ticks"])
            agg["player_rows"] += int(m["player_rows"])
            agg["entity_rows"] += int(m["entity_rows"])
        all_replays.append(info)

    if not args.keep_tmp:
        shutil.rmtree(tmp_bin_dir, ignore_errors=True)

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "map_interval_ticks": args.map_interval,
        "summary": {
            "total_files": len(all_replays),
            "total_raw_duration_sec": round(total_raw_sec, 2),
            "skipped_duration_sec": round(total_skipped_sec, 2),
            "kept_in_match_duration_sec": round(total_kept_sec, 2),
            "by_gamemode": gm_totals,
        },
        "replays": sorted(all_replays, key=lambda r: r["replay"]),
    }

    report_path = out_dir / "replay_segments_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 88)
    print(f"EXTRACTION COMPLETE in {time.perf_counter() - t_start:.1f}s -> {out_dir}")
    print(f"Raw duration: {total_raw_sec/60:.1f}m | Skipped: {total_skipped_sec/60:.1f}m | Kept in-match: {total_kept_sec/60:.1f}m")
    print("-" * 88)
    print(f"{'Gamemode':15s} | {'Matches':>7s} | {'Duration':>10s} | {'PlayerRows':>11s} | {'EntityRows':>11s}")
    print("-" * 88)
    for gm_name, agg in sorted(gm_totals.items(), key=lambda kv: kv[1]["gamemode"]):
        print(
            f"{gm_name:15s} | {agg['matches']:7d} | {agg['duration_sec']/60:8.2f} m | "
            f"{agg['player_rows']:11,d} | {agg['entity_rows']:11,d}"
        )
    print("=" * 88)
    print(f"Report saved: {report_path}")


if __name__ == "__main__":
    main()
