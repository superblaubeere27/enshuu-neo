package enshuu.replay;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Pattern;

/**
 * Segments raw server recordings into clean active matches with exact gamemode labels:
 *   0 = PvP (CubeCraft FFA)
 *   1 = SkyWars (Hypixel SkyWars + CubeCraft Solo SkyWars)
 *   2 = MurderMystery (Hypixel Murder Mystery)
 *   3 = BedWars (Hypixel Bed Wars)
 */
public final class MatchSegmenter {

    public static final int GM_PVP = 0;
    public static final int GM_SKYWARS = 1;
    public static final int GM_MURDER_MYSTERY = 2;
    public static final int GM_BEDWARS = 3;

    public static final class Segment {
        public final int matchId;
        public final int gamemode;
        public final long startMs;
        public final long endMs;
        public final String startReason;
        public final String endReason;
        public final int ticks;
        public long playerRows;
        public long entityRows;
        public int uniquePlayers;

        public Segment(int matchId, int gamemode, long startMs, long endMs,
                       String startReason, String endReason, int ticks) {
            this.matchId = matchId;
            this.gamemode = gamemode;
            this.startMs = startMs;
            this.endMs = endMs;
            this.startReason = startReason;
            this.endReason = endReason;
            this.ticks = ticks;
        }
    }

    public interface Listener {
        void onMatchStart(int matchId, int gamemode, long tsMs, String reason);
        void onMatchEnd(Segment segment);
    }

    private static final Pattern PUA_GLYPHS = Pattern.compile("[\\uE000-\\uF8FF]");
    private static final Pattern CC_WINNER_BANNER = Pattern.compile("^-{10,}[^-\\s].*-{10,}$");

    private final boolean isHypixel;
    private final boolean isCubeCraft;
    private final Listener listener;

    private boolean inMatch = false;
    private int matchId = 0;
    private int currentGamemode = -1;
    private long currentStartMs = 0L;
    private String currentStartReason = "";
    private int currentTicks = 0;

    // Initial ts==0 state for split replays
    private boolean initializedPostZero = false;
    private String initObjName = "";
    private String initObjTitle = "";

    // Server-specific tracking flags
    private long mmObjSinceMs = -1L;
    private boolean cubecraftSkywarsLobby = false;
    private long recordingAfkUntilMs = -1L;

    public final List<Segment> finishedSegments = new ArrayList<>();

    public MatchSegmenter(String serverName, Listener listener) {
        String low = serverName == null ? "" : serverName.toLowerCase();
        this.isHypixel = low.contains("hypixel");
        this.isCubeCraft = low.contains("cubecraft");
        this.listener = listener;
    }

    public boolean isInMatch() {
        return inMatch;
    }

    public int getCurrentMatchId() {
        return matchId;
    }

    public int getCurrentGamemode() {
        return currentGamemode;
    }

    public boolean isRecordingAfk(long nowMs) {
        return nowMs < recordingAfkUntilMs;
    }

    public void incrementTick() {
        if (inMatch) currentTicks++;
    }

    public static String cleanText(String s) {
        if (s == null) return "";
        return s.replaceAll("§.", "").trim();
    }

    private static String stripPua(String s) {
        return PUA_GLYPHS.matcher(s).replaceAll("").trim();
    }

    /** Called once when the clock moves past ts == 0. */
    public void ensurePostZeroInitialized() {
        if (initializedPostZero) return;
        initializedPostZero = true;
        if (inMatch) return;

        if (isHypixel) {
            if ("BForeboard".equals(initObjName)) {
                startMatch(GM_BEDWARS, 0L, "MID_GAME_INIT:BForeboard");
            } else if ("SForeboard".equals(initObjName)) {
                startMatch(GM_SKYWARS, 0L, "MID_GAME_INIT:SForeboard");
            } else if ("MurderMystery".equals(initObjName)) {
                mmObjSinceMs = 0L;
            }
        } else if (isCubeCraft) {
            String t = stripPua(initObjTitle);
            if (t.toLowerCase().contains("ffa")) {
                startMatch(GM_PVP, 0L, "MID_GAME_INIT:FFA");
            } else if (t.toLowerCase().contains("skywars")) {
                cubecraftSkywarsLobby = true;
            }
        }
    }

    public void onTickAdvance(long tickMs) {
        ensurePostZeroInitialized();
        // Hypixel MurderMystery mid-game rejoin fallback: objective persists > 2s without PreScoreboard
        if (isHypixel && !inMatch && mmObjSinceMs >= 0L && (tickMs - mmObjSinceMs) >= 2000L) {
            startMatch(GM_MURDER_MYSTERY, mmObjSinceMs, "OBJ:MurderMystery_2s");
        }
    }

    public void onStartConfiguration(long tsMs) {
        mmObjSinceMs = -1L;
        if (tsMs > 0 && inMatch) {
            endMatch(tsMs, "START_CONFIG");
        }
    }

    public void onLoginPacket(long tsMs) {
        mmObjSinceMs = -1L;
        if (tsMs > 0 && inMatch) {
            endMatch(tsMs, "LOGIN_WORLD_SWITCH");
        }
    }

    public void onRespawnPacket(long tsMs) {
        mmObjSinceMs = -1L;
        if (tsMs > 0 && inMatch && isCubeCraft && currentGamemode == GM_SKYWARS) {
            // Next SkyWars game cage starts on respawn; keep cubecraftSkywarsLobby = true
            endMatch(tsMs, "RESPAWN_NEXT_GAME");
        }
        // CubeCraft FFA respawns happen within FFA; Hypixel ends via LOGIN or PreScoreboard/lobby obj.
    }

    public void onObjective(long tsMs, String objName, String rawTitle) {
        if (objName == null) return;
        if ("health".equals(objName) || "health_tab".equals(objName)
            || "list".equals(objName) || "HEALTH_MODULE_LIST".equals(objName)) {
            return;
        }
        String title = cleanText(rawTitle);
        if (title.isEmpty() || title.equals(objName)) return;

        if (tsMs == 0) {
            initObjName = objName;
            initObjTitle = title;
            return;
        }
        ensurePostZeroInitialized();

        if (isHypixel) {
            if ("Prototype".equals(objName) || "skyLobby".equals(objName)
                || "MMLobby".equals(objName) || "PreScoreboard".equals(objName)) {
                mmObjSinceMs = -1L;
                if (inMatch) {
                    endMatch(tsMs, "LOBBY_OBJECTIVE:" + objName);
                }
            } else if ("BForeboard".equals(objName)) {
                mmObjSinceMs = -1L;
                if (!inMatch) {
                    startMatch(GM_BEDWARS, tsMs, "OBJ:BForeboard");
                }
            } else if ("SForeboard".equals(objName)) {
                mmObjSinceMs = -1L;
                if (!inMatch) {
                    startMatch(GM_SKYWARS, tsMs, "OBJ:SForeboard");
                }
            } else if ("MurderMystery".equals(objName)) {
                if (!inMatch && mmObjSinceMs < 0L) {
                    mmObjSinceMs = tsMs;
                }
            }
        } else if (isCubeCraft) {
            String clean = stripPua(title);
            String low = clean.toLowerCase();
            if ("cubecraft".equalsIgnoreCase(clean)) {
                cubecraftSkywarsLobby = false;
                if (inMatch) {
                    endMatch(tsMs, "CUBECRAFT_LOBBY");
                }
            } else if (low.contains("ffa")) {
                cubecraftSkywarsLobby = false;
                if (!inMatch) {
                    startMatch(GM_PVP, tsMs, "OBJ:FFA");
                }
            } else if (low.contains("skywars")) {
                cubecraftSkywarsLobby = true;
            }
        }
    }

    public void onTitleOrSubtitle(long tsMs, boolean isTitle, String rawText) {
        if (tsMs <= 0) return;
        ensurePostZeroInitialized();
        String txt = cleanText(rawText);
        if (txt.isEmpty()) return;

        if (isCubeCraft) {
            if (isTitle && txt.contains("You're AFK")) {
                recordingAfkUntilMs = tsMs + 3000L;
            }
            if (isTitle && cubecraftSkywarsLobby && !inMatch && "Go!".equalsIgnoreCase(txt)) {
                startMatch(GM_SKYWARS, tsMs, "TITLE:Go!");
            }
            return;
        }

        if (isHypixel) {
            if (isTitle && !inMatch && txt.startsWith("ROLE:")) {
                mmObjSinceMs = -1L;
                startMatch(GM_MURDER_MYSTERY, tsMs, "TITLE:" + txt);
            }
            if (inMatch && isTitle) {
                if (txt.contains("VICTORY") || txt.contains("GAME END") || txt.contains("GAME OVER")) {
                    endMatch(tsMs, "TITLE:" + txt);
                } else if (currentGamemode == GM_MURDER_MYSTERY
                    && (txt.contains("YOU WIN") || txt.contains("YOU LOSE"))) {
                    endMatch(tsMs, "TITLE:" + txt);
                }
                // Deliberately ignore "YOU DIED!" and "Exiting Spectator mode"
            }
        }
    }

    public void onSystemChat(long tsMs, String rawMsg, boolean overlay) {
        if (overlay || tsMs <= 0) return;
        ensurePostZeroInitialized();
        String msg = cleanText(rawMsg);
        if (msg.isEmpty()) return;

        if (isHypixel) {
            if (!inMatch) {
                if (msg.contains("Protect your bed and destroy the enemy beds.")) {
                    startMatch(GM_BEDWARS, tsMs, "CHAT:BedWarsStart");
                } else if (msg.contains("Cages opened! FIGHT!")) {
                    startMatch(GM_SKYWARS, tsMs, "CHAT:CagesOpened");
                } else if (msg.contains("Teaming with the Murderer is not allowed!")) {
                    mmObjSinceMs = -1L;
                    startMatch(GM_MURDER_MYSTERY, tsMs, "CHAT:MMStart");
                }
            } else {
                if (msg.startsWith("1st Killer -") || msg.contains("Rewards Summary")
                    || (currentGamemode == GM_MURDER_MYSTERY && msg.startsWith("Winner:"))) {
                    String preview = msg.replace('\n', ' ');
                    if (preview.length() > 48) preview = preview.substring(0, 48);
                    endMatch(tsMs, "CHAT:" + preview);
                }
                // Deliberately ignore "You have been eliminated!" & "You died! Want to play again?"
            }
        } else if (isCubeCraft) {
            if (msg.contains("Welcome to CubeCraft!")) {
                cubecraftSkywarsLobby = false;
                if (inMatch) {
                    endMatch(tsMs, "CHAT:CubeCraftLobby");
                }
                return;
            }
            if (cubecraftSkywarsLobby && !inMatch) {
                if (msg.contains("Let the games begin!") || "Solo SkyWars".equals(msg)) {
                    startMatch(GM_SKYWARS, tsMs, "CHAT:CubeCraftSWStart");
                    return;
                }
            }
            if (inMatch && currentGamemode == GM_SKYWARS) {
                if (CC_WINNER_BANNER.matcher(msg).matches()
                    && !msg.contains("Thank you for playing")
                    && !msg.contains("Play Again")) {
                    endMatch(tsMs, "CHAT:WinnerBanner");
                }
                // Deliberately ignore "Thank you for playing SkyWars" / "Play Again"
            }
        }
    }

    public void onEndOfFile(long lastTsMs) {
        if (inMatch) {
            endMatch(lastTsMs, "EOF");
        }
    }

    private void startMatch(int gamemode, long tsMs, String reason) {
        inMatch = true;
        matchId++;
        currentGamemode = gamemode;
        currentStartMs = tsMs;
        currentStartReason = reason;
        currentTicks = 0;
        mmObjSinceMs = -1L;
        listener.onMatchStart(matchId, gamemode, tsMs, reason);
    }

    private void endMatch(long tsMs, String reason) {
        if (!inMatch) return;
        Segment seg = new Segment(
            matchId, currentGamemode, currentStartMs, tsMs,
            currentStartReason, reason, currentTicks
        );
        inMatch = false;
        currentGamemode = -1;
        finishedSegments.add(seg);
        listener.onMatchEnd(seg);
    }
}
