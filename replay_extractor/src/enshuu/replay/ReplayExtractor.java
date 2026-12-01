package enshuu.replay;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import io.netty.buffer.ByteBuf;
import io.netty.buffer.Unpooled;
import net.minecraft.SharedConstants;
import net.minecraft.client.multiplayer.KnownPacksManager;
import net.minecraft.client.multiplayer.RegistryDataCollector;
import net.minecraft.core.RegistryAccess;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.network.ProtocolInfo;
import net.minecraft.network.RegistryFriendlyByteBuf;
import net.minecraft.network.codec.StreamCodec;
import net.minecraft.network.protocol.Packet;
import net.minecraft.network.protocol.common.ClientboundUpdateTagsPacket;
import net.minecraft.network.protocol.configuration.*;
import net.minecraft.network.protocol.game.*;
import net.minecraft.network.protocol.login.ClientLoginPacketListener;
import net.minecraft.network.protocol.login.ClientboundLoginFinishedPacket;
import net.minecraft.network.protocol.login.LoginProtocols;
import net.minecraft.server.Bootstrap;
import net.minecraft.server.packs.resources.CloseableResourceManager;
import net.minecraft.world.level.chunk.PalettedContainerFactory;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;

/**
 * Headless MC 26.3 (protocol 777) ReplayMod (.mcpr) extractor.
 *
 * Uses Mojang's own LoginProtocols / ConfigurationProtocols / GameProtocols codecs
 * and PalettedContainerFactory to reconstruct 20 Hz player & entity states and
 * discrete 90-degree rotated 41x41 BEV + 13x9x13 Voxel grids.
 */
public final class ReplayExtractor {

    private enum ConnState { LOGIN, CONFIG, GAME }

    private static final Gson GSON = new GsonBuilder().setPrettyPrinting().create();

    private static int readVarIntPreview(byte[] payload) {
        int val = 0;
        int shift = 0;
        for (int i = 0; i < payload.length && i < 5; i++) {
            int b = payload[i] & 0xFF;
            val |= (b & 0x7F) << shift;
            if ((b & 0x80) == 0) return val;
            shift += 7;
        }
        return -1;
    }

    public static void main(String[] args) throws Exception {
        String outputDirPath = null;
        int mapInterval = 5;
        List<String> inputFiles = new ArrayList<>();

        for (int i = 0; i < args.length; i++) {
            if ("--output-dir".equals(args[i]) && i + 1 < args.length) {
                outputDirPath = args[++i];
            } else if ("--map-interval".equals(args[i]) && i + 1 < args.length) {
                mapInterval = Integer.parseInt(args[++i]);
            } else {
                inputFiles.add(args[i]);
            }
        }

        if (outputDirPath == null || inputFiles.isEmpty()) {
            System.err.println("Usage: ReplayExtractor --output-dir <dir> [--map-interval 5] <file1.mcpr> ...");
            System.exit(1);
        }

        File outDir = new File(outputDirPath);
        if (!outDir.exists() && !outDir.mkdirs()) {
            throw new IOException("Cannot create output directory: " + outDir);
        }

        // Headless Minecraft registry/block/item bootstrap (no GLFW/LWJGL)
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();
        Classifiers classifiers = new Classifiers();

        for (String path : inputFiles) {
            File mcprFile = new File(path);
            processMcpr(mcprFile, outDir, mapInterval, classifiers);
        }
    }

    private static void processMcpr(File mcprFile, File outDir, int mapInterval, Classifiers classifiers) throws Exception {
        String fname = mcprFile.getName();
        String stem = fname.endsWith(".mcpr") ? fname.substring(0, fname.length() - 5) : fname;

        try (ZipFile zip = new ZipFile(mcprFile)) {
            ZipEntry metaEntry = zip.getEntry("metaData.json");
            if (metaEntry == null) {
                System.out.println("[SKIP] " + fname + ": missing metaData.json");
                return;
            }
            JsonObject meta;
            try (InputStream is = zip.getInputStream(metaEntry)) {
                meta = JsonParser.parseReader(new InputStreamReader(is, StandardCharsets.UTF_8)).getAsJsonObject();
            }

            String serverName = meta.has("serverName") && !meta.get("serverName").isJsonNull()
                ? meta.get("serverName").getAsString() : "";
            long durationMs = meta.has("duration") ? meta.get("duration").getAsLong() : 0L;

            if (serverName.toLowerCase().contains("hoplite")) {
                System.out.println("[SKIP] " + fname + " (server=" + serverName + ")");
                writeSegmentJson(outDir, stem, mcprFile.getAbsolutePath(), serverName, durationMs, true,
                    List.of(), Map.of(), 0L, 0L);
                return;
            }

            ZipEntry recEntry = zip.getEntry("recording.tmcpr");
            if (recEntry == null) {
                System.out.println("[SKIP] " + fname + ": missing recording.tmcpr");
                return;
            }

            WorldState world = new WorldState(classifiers);
            Map<Integer, Integer> decodeErrors = new TreeMap<>();

            final BinaryWriter[] activeWriter = { null };
            final File[] activePlayerFile = { null };
            final File[] activeEntityFile = { null };
            final Set<UUID> activeMatchPlayers = new HashSet<>();

            MatchSegmenter segmenter = new MatchSegmenter(serverName, new MatchSegmenter.Listener() {
                @Override
                public void onMatchStart(int matchId, int gamemode, long tsMs, String reason) {
                    try {
                        activeMatchPlayers.clear();
                        activePlayerFile[0] = new File(outDir, String.format("players_%s_m%03d.bin", stem, matchId));
                        activeEntityFile[0] = new File(outDir, String.format("entities_%s_m%03d.bin", stem, matchId));
                        activeWriter[0] = new BinaryWriter(activePlayerFile[0], activeEntityFile[0]);
                    } catch (IOException e) {
                        throw new UncheckedIOException(e);
                    }
                }

                @Override
                public void onMatchEnd(MatchSegmenter.Segment seg) {
                    if (activeWriter[0] != null) {
                        try {
                            seg.playerRows = activeWriter[0].playerRows;
                            seg.entityRows = activeWriter[0].entityRows;
                            seg.uniquePlayers = activeMatchPlayers.size();
                            activeWriter[0].close();
                        } catch (IOException e) {
                            throw new UncheckedIOException(e);
                        } finally {
                            activeWriter[0] = null;
                        }
                        // Discard very short/empty segments (< 5s = 100 ticks or 0 player rows)
                        if (seg.ticks < 100 || seg.playerRows == 0) {
                            if (activePlayerFile[0] != null) activePlayerFile[0].delete();
                            if (activeEntityFile[0] != null) activeEntityFile[0].delete();
                        }
                    }
                }
            });

            StreamCodec<ByteBuf, Packet<? super ClientLoginPacketListener>> loginCodec =
                LoginProtocols.CLIENTBOUND.codec();
            StreamCodec<ByteBuf, Packet<? super ClientConfigurationPacketListener>> configCodec =
                ConfigurationProtocols.CLIENTBOUND.codec();
            StreamCodec<ByteBuf, Packet<? super ClientGamePacketListener>> gameCodec = null;

            ConnState connState = ConnState.LOGIN;
            RegistryDataCollector regCollector = new RegistryDataCollector();
            KnownPacksManager knownPacks = new KnownPacksManager();
            RegistryAccess.Frozen frozenRegistries = RegistryAccess.fromRegistryOfRegistries(BuiltInRegistries.REGISTRY);

            long nextTickMs = 50L;
            int tickInMatch = 0;
            int prevMatchId = 0;
            long lastTsMs = 0L;

            try (DataInputStream dis = new DataInputStream(new BufferedInputStream(zip.getInputStream(recEntry), 1 << 20))) {
                while (true) {
                    int tsMs;
                    try {
                        tsMs = dis.readInt();
                    } catch (EOFException eof) {
                        break;
                    }
                    int len = dis.readInt();
                    if (len < 0 || len > 32_000_000) {
                        throw new IOException("Corrupt packet length " + len + " in " + fname);
                    }
                    byte[] payload = dis.readNBytes(len);
                    if (payload.length < len) break;
                    lastTsMs = tsMs;

                    // Advance 20 Hz simulation clock up to packet timestamp
                    while (tsMs >= nextTickMs) {
                        segmenter.onTickAdvance(nextTickMs);
                        if (segmenter.isInMatch()) {
                            if (segmenter.getCurrentMatchId() != prevMatchId) {
                                prevMatchId = segmenter.getCurrentMatchId();
                                tickInMatch = 0;
                            }
                            world.stepTick(true, tickInMatch, nextTickMs, mapInterval,
                                segmenter, activeWriter[0], activeMatchPlayers);
                            segmenter.incrementTick();
                            tickInMatch++;
                        } else {
                            world.stepTick(false, 0, nextTickMs, mapInterval,
                                segmenter, null, activeMatchPlayers);
                        }
                        nextTickMs += 50L;
                    }

                    // Decode & apply packet
                    if (connState == ConnState.LOGIN) {
                        ByteBuf buf = Unpooled.wrappedBuffer(payload);
                        try {
                            Packet<? super ClientLoginPacketListener> pkt = loginCodec.decode(buf);
                            if (pkt instanceof ClientboundLoginFinishedPacket fin) {
                                world.recordingPlayerUuid = fin.gameProfile().id();
                                connState = ConnState.CONFIG;
                                regCollector = new RegistryDataCollector();
                                knownPacks = new KnownPacksManager();
                            }
                        } catch (Throwable t) {
                            decodeErrors.merge(readVarIntPreview(payload), 1, Integer::sum);
                        }
                    } else if (connState == ConnState.CONFIG) {
                        ByteBuf buf = Unpooled.wrappedBuffer(payload);
                        try {
                            Packet<? super ClientConfigurationPacketListener> pkt = configCodec.decode(buf);
                            if (pkt instanceof ClientboundSelectKnownPacks kp) {
                                knownPacks.trySelectingPacks(kp.knownPacks());
                            } else if (pkt instanceof ClientboundRegistryDataPacket rd) {
                                regCollector.appendContents(rd.registry(), rd.entries());
                            } else if (pkt instanceof ClientboundUpdateTagsPacket ut) {
                                regCollector.appendTags(ut.tags());
                            } else if (pkt instanceof ClientboundFinishConfigurationPacket) {
                                try (CloseableResourceManager rm = knownPacks.createResourceManager()) {
                                    frozenRegistries = regCollector.collectGameRegistries(
                                        rm,
                                        RegistryAccess.fromRegistryOfRegistries(BuiltInRegistries.REGISTRY),
                                        false
                                    );
                                }
                                ProtocolInfo<ClientGamePacketListener> gameInfo =
                                    GameProtocols.CLIENTBOUND_TEMPLATE.bind(RegistryFriendlyByteBuf.decorator(frozenRegistries));
                                gameCodec = gameInfo.codec();
                                world.setPalettedContainerFactory(PalettedContainerFactory.create(frozenRegistries));
                                connState = ConnState.GAME;
                            }
                        } catch (Throwable t) {
                            decodeErrors.merge(readVarIntPreview(payload), 1, Integer::sum);
                        }
                    } else if (connState == ConnState.GAME && gameCodec != null) {
                        // Skip CLIENTBOUND_BUNDLE delimiter (1-byte 0x00)
                        if (payload.length == 1 && payload[0] == 0x00) {
                            continue;
                        }
                        ByteBuf buf = Unpooled.wrappedBuffer(payload);
                        try {
                            Packet<? super ClientGamePacketListener> pkt = gameCodec.decode(buf);
                            if (pkt instanceof ClientboundBundlePacket bundle) {
                                for (Packet<? super ClientGamePacketListener> sub : bundle.subPackets()) {
                                    ConnState next = handleGamePacket(sub, tsMs, world, segmenter);
                                    if (next != connState) {
                                        connState = next;
                                        regCollector = new RegistryDataCollector();
                                        knownPacks = new KnownPacksManager();
                                        break;
                                    }
                                }
                            } else {
                                ConnState next = handleGamePacket(pkt, tsMs, world, segmenter);
                                if (next != connState) {
                                    connState = next;
                                    regCollector = new RegistryDataCollector();
                                    knownPacks = new KnownPacksManager();
                                }
                            }
                        } catch (Throwable t) {
                            decodeErrors.merge(readVarIntPreview(payload), 1, Integer::sum);
                        }
                    }
                }
            } finally {
                segmenter.onEndOfFile(lastTsMs);
                if (activeWriter[0] != null) {
                    activeWriter[0].close();
                }
            }

            List<MatchSegmenter.Segment> kept = new ArrayList<>();
            for (MatchSegmenter.Segment s : segmenter.finishedSegments) {
                if (s.ticks >= 100 && s.playerRows > 0) {
                    kept.add(s);
                }
            }

            writeSegmentJson(outDir, stem, mcprFile.getAbsolutePath(), serverName, durationMs, false,
                kept, decodeErrors, world.excludedNpcCount, world.excludedSpectatorCount);

            System.out.printf("[DONE] %-30s | srv=%-13s | dur=%6.1fs | matches=%2d | errs=%s%n",
                fname, serverName, durationMs / 1000.0, kept.size(), decodeErrors);
        }
    }

    private static ConnState handleGamePacket(
        Packet<? super ClientGamePacketListener> pkt,
        long tsMs,
        WorldState world,
        MatchSegmenter segmenter
    ) {
        if (pkt instanceof ClientboundStartConfigurationPacket) {
            segmenter.onStartConfiguration(tsMs);
            world.clearWorld();
            return ConnState.CONFIG;
        }
        if (pkt instanceof ClientboundLoginPacket login) {
            segmenter.onLoginPacket(tsMs);
            world.onLogin(login);
        } else if (pkt instanceof ClientboundRespawnPacket respawn) {
            segmenter.onRespawnPacket(tsMs);
            world.onRespawn(respawn);
        } else if (pkt instanceof ClientboundGameEventPacket ge) {
            world.onGameEvent(ge);
        } else if (pkt instanceof ClientboundPlayerAbilitiesPacket ab) {
            world.onPlayerAbilities(ab);
        } else if (pkt instanceof ClientboundSetObjectivePacket obj) {
            if (obj.getMethod() == ClientboundSetObjectivePacket.METHOD_ADD
                || obj.getMethod() == ClientboundSetObjectivePacket.METHOD_CHANGE) {
                segmenter.onObjective(tsMs, obj.getObjectiveName(), obj.getDisplayName().getString());
            }
        } else if (pkt instanceof ClientboundSetTitleTextPacket title) {
            segmenter.onTitleOrSubtitle(tsMs, true, title.text().getString());
        } else if (pkt instanceof ClientboundSetSubtitleTextPacket sub) {
            segmenter.onTitleOrSubtitle(tsMs, false, sub.text().getString());
        } else if (pkt instanceof ClientboundSystemChatPacket chat) {
            segmenter.onSystemChat(tsMs, chat.content().getString(), chat.overlay());
        } else if (pkt instanceof ClientboundPlayerInfoUpdatePacket piu) {
            world.onPlayerInfoUpdate(piu);
        } else if (pkt instanceof ClientboundPlayerInfoRemovePacket pir) {
            world.onPlayerInfoRemove(pir);
        } else if (pkt instanceof ClientboundLevelChunkWithLightPacket chunk) {
            world.onChunkWithLight(chunk);
        } else if (pkt instanceof ClientboundForgetLevelChunkPacket forget) {
            world.onForgetChunk(forget);
        } else if (pkt instanceof ClientboundBlockUpdatePacket bu) {
            world.onBlockUpdate(bu);
        } else if (pkt instanceof ClientboundSectionBlocksUpdatePacket sbu) {
            world.onSectionBlocksUpdate(sbu);
        } else if (pkt instanceof ClientboundAddEntityPacket add) {
            world.onAddEntity(add);
        } else if (pkt instanceof ClientboundRemoveEntitiesPacket rem) {
            world.onRemoveEntities(rem);
        } else if (pkt instanceof ClientboundMoveEntityPacket mv) {
            world.onMoveEntity(mv);
        } else if (pkt instanceof ClientboundRotateHeadPacket rh) {
            world.onRotateHead(rh);
        } else if (pkt instanceof ClientboundTeleportEntityPacket tp) {
            world.onTeleportEntity(tp);
        } else if (pkt instanceof ClientboundEntityPositionSyncPacket ps) {
            world.onPositionSync(ps);
        } else if (pkt instanceof ClientboundSetEntityMotionPacket mot) {
            world.onSetEntityMotion(mot);
        } else if (pkt instanceof ClientboundSwingAnimationPacket sw) {
            world.onSwingAnimation(sw);
        } else if (pkt instanceof ClientboundAnimatePacket anim) {
            world.onAnimate(anim);
        } else if (pkt instanceof ClientboundHurtAnimationPacket ha) {
            world.onHurtAnimation(ha);
        } else if (pkt instanceof ClientboundDamageEventPacket dmg) {
            world.onDamageEvent(dmg);
        } else if (pkt instanceof ClientboundSetEquipmentPacket eq) {
            world.onSetEquipment(eq);
        } else if (pkt instanceof ClientboundSetEntityDataPacket ed) {
            world.onSetEntityData(ed);
        } else if (pkt instanceof ClientboundUpdateMobEffectPacket ume) {
            world.onUpdateMobEffect(ume);
        } else if (pkt instanceof ClientboundRemoveMobEffectPacket rme) {
            world.onRemoveMobEffect(rme);
        }
        return ConnState.GAME;
    }

    private static void writeSegmentJson(
        File outDir, String stem, String sourceFile, String serverName, long durationMs,
        boolean skipped, List<MatchSegmenter.Segment> segments, Map<Integer, Integer> decodeErrors,
        long excludedNpcCount, long excludedSpectatorCount
    ) throws IOException {
        Map<String, Object> root = new LinkedHashMap<>();
        root.put("replay", stem);
        root.put("source_file", sourceFile);
        root.put("server", serverName);
        root.put("duration_sec", durationMs / 1000.0);
        root.put("skipped", skipped);
        root.put("excluded_npc_frames", excludedNpcCount);
        root.put("excluded_spectator_frames", excludedSpectatorCount);

        Map<String, Integer> errStr = new LinkedHashMap<>();
        for (var e : decodeErrors.entrySet()) {
            errStr.put(String.format("0x%02x", e.getKey()), e.getValue());
        }
        root.put("decode_errors", errStr);

        List<Map<String, Object>> segList = new ArrayList<>();
        for (MatchSegmenter.Segment s : segments) {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("match_id", s.matchId);
            m.put("gamemode", s.gamemode);
            m.put("gamemode_name", gamemodeName(s.gamemode));
            m.put("start_sec", s.startMs / 1000.0);
            m.put("end_sec", s.endMs / 1000.0);
            m.put("duration_sec", (s.endMs - s.startMs) / 1000.0);
            m.put("ticks", s.ticks);
            m.put("start_reason", s.startReason);
            m.put("end_reason", s.endReason);
            m.put("player_rows", s.playerRows);
            m.put("entity_rows", s.entityRows);
            m.put("unique_players", s.uniquePlayers);
            m.put("players_bin", String.format("players_%s_m%03d.bin", stem, s.matchId));
            m.put("entities_bin", String.format("entities_%s_m%03d.bin", stem, s.matchId));
            segList.add(m);
        }
        root.put("matches", segList);

        File jsonFile = new File(outDir, "segments_" + stem + ".json");
        try (Writer w = new OutputStreamWriter(new FileOutputStream(jsonFile), StandardCharsets.UTF_8)) {
            GSON.toJson(root, w);
        }
    }

    private static String gamemodeName(int gm) {
        return switch (gm) {
            case MatchSegmenter.GM_PVP -> "PvP";
            case MatchSegmenter.GM_SKYWARS -> "SkyWars";
            case MatchSegmenter.GM_MURDER_MYSTERY -> "MurderMystery";
            case MatchSegmenter.GM_BEDWARS -> "BedWars";
            default -> "Unknown(" + gm + ")";
        };
    }
}
