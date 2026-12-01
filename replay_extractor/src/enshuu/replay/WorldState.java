package enshuu.replay;

import it.unimi.dsi.fastutil.ints.Int2ObjectOpenHashMap;
import it.unimi.dsi.fastutil.longs.Long2IntOpenHashMap;
import it.unimi.dsi.fastutil.longs.Long2ObjectOpenHashMap;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Holder;
import net.minecraft.core.particles.ColorParticleOption;
import net.minecraft.core.particles.ParticleOptions;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.network.protocol.game.*;
import net.minecraft.network.syncher.EntityDataAccessor;
import net.minecraft.network.syncher.SynchedEntityData;
import net.minecraft.resources.Identifier;
import net.minecraft.world.effect.MobEffect;
import net.minecraft.world.effect.MobEffects;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.PositionMoveRotation;
import net.minecraft.world.entity.Relative;
import net.minecraft.world.entity.item.ItemEntity;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.GameType;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.minecraft.world.level.chunk.PalettedContainerFactory;
import net.minecraft.world.phys.Vec3;

import java.io.IOException;
import java.lang.reflect.Field;
import java.util.*;

/**
 * Maintains reconstructed chunk blocks, entities, player metadata, combat/swing/block-place
 * state, and emits 20 Hz snapshots with discrete 90-degree rotated 41x41 BEV + 13x9x13 Voxel grids.
 */
public final class WorldState {

    // Entity types matching enshuu-neo v2
    public static final int ENT_PLAYER = 1;
    public static final int ENT_ARROW = 2;
    public static final int ENT_ENDER_PEARL = 3;
    public static final int ENT_POTION = 4;
    public static final int ENT_THROWABLE = 5;
    public static final int ENT_ITEM_RESOURCE = 6;
    public static final int ENT_ITEM_EQUIP = 7;

    private static final double ITEM_RADIUS_SQ = 24.0 * 24.0;
    private static final double PROJ_RADIUS_SQ = 64.0 * 64.0;

    // Reflection-resolved EntityDataAccessor IDs for MC 26.3 (never hardcode magic numbers)
    private static final int ID_SHARED_FLAGS;
    private static final int ID_LIVING_FLAGS;
    private static final int ID_EFFECT_PARTICLES;
    private static final int ID_ITEM_STACK;
    private static final Field FIELD_MOVE_ENTITY_ID;
    private static final Field FIELD_ROTATE_HEAD_ENTITY_ID;
    private static final int SPEED_RGB;
    private static final int SLOWNESS_RGB;
    private static final int JUMP_BOOST_RGB;

    static {
        try {
            ID_SHARED_FLAGS = resolveAccessorId(Entity.class, "DATA_SHARED_FLAGS_ID");
            ID_LIVING_FLAGS = resolveAccessorId(LivingEntity.class, "DATA_LIVING_ENTITY_FLAGS");
            ID_EFFECT_PARTICLES = resolveAccessorId(LivingEntity.class, "DATA_EFFECT_PARTICLES");
            ID_ITEM_STACK = resolveAccessorId(ItemEntity.class, "DATA_ITEM");

            FIELD_MOVE_ENTITY_ID = ClientboundMoveEntityPacket.class.getDeclaredField("entityId");
            FIELD_MOVE_ENTITY_ID.setAccessible(true);
            FIELD_ROTATE_HEAD_ENTITY_ID = ClientboundRotateHeadPacket.class.getDeclaredField("entityId");
            FIELD_ROTATE_HEAD_ENTITY_ID.setAccessible(true);

            SPEED_RGB = MobEffects.SPEED.value().getColor() & 0xFFFFFF;
            SLOWNESS_RGB = MobEffects.SLOWNESS.value().getColor() & 0xFFFFFF;
            JUMP_BOOST_RGB = MobEffects.JUMP_BOOST.value().getColor() & 0xFFFFFF;
        } catch (ReflectiveOperationException e) {
            throw new ExceptionInInitializerError(e);
        }
    }

    private static int resolveAccessorId(Class<?> cls, String fieldName) throws ReflectiveOperationException {
        Field f = cls.getDeclaredField(fieldName);
        f.setAccessible(true);
        EntityDataAccessor<?> acc = (EntityDataAccessor<?>) f.get(null);
        return acc.id();
    }

    public static final class PlayerInfo {
        public final UUID uuid;
        public GameType gameMode = GameType.SURVIVAL;
        public boolean listed = true;

        public PlayerInfo(UUID uuid) {
            this.uuid = uuid;
        }
    }

    public static final class TrackedEntity {
        public final int entityId;
        public final UUID uuid;
        public int entityType; // 1..7
        public double x, y, z;
        public float vx, vy, vz;
        public float yawDeg, pitchDeg; // MC degrees
        public final VecDeltaCodec posCodec = new VecDeltaCodec();

        public boolean onGround = true;
        public boolean isSneaking = false;
        public boolean isSprinting = false;
        public boolean isInvisible = false;
        public boolean isUsingItem = false;
        public boolean holdingSpectatorItem = false;
        public boolean isDeadSpectator = false;
        public int invisAirNonFallTicks = 0;
        public double invisAirStartY = 0.0;

        public boolean isSwinging = false;
        public float swingProgress = 0.0f;
        public long lastSwingTick = -1000L;
        public boolean lastSwingHeldBlock = false;

        public boolean wasHit = false;
        public float hurtTime = 0.0f;
        public boolean didPlaceBlock = false;

        // Equipment
        public ItemStack mainHand = ItemStack.EMPTY;
        public ItemStack offHand = ItemStack.EMPTY;
        public ItemStack head = ItemStack.EMPTY;
        public ItemStack chest = ItemStack.EMPTY;
        public ItemStack legs = ItemStack.EMPTY;
        public ItemStack feet = ItemStack.EMPTY;
        public int mainHandCategory = 0;
        public int offHandCategory = 0;
        public float armorPoints = 0.0f;

        // Effects (from particles for remote players, or MobEffect packets for local player)
        public int particleEffectMask = 0;
        public int directEffectMask = 0;

        public TrackedEntity(int entityId, UUID uuid, int entityType,
                             double x, double y, double z, float yawDeg, float pitchDeg,
                             Vec3 movement) {
            this.entityId = entityId;
            this.uuid = uuid;
            this.entityType = entityType;
            this.x = x;
            this.y = y;
            this.z = z;
            this.yawDeg = yawDeg;
            this.pitchDeg = pitchDeg;
            this.vx = (float) movement.x * 20.0f;
            this.vy = (float) movement.y * 20.0f;
            this.vz = (float) movement.z * 20.0f;
            this.posCodec.setBase(new Vec3(x, y, z));
        }

        public int effectiveEffectMask(boolean isRecordingPlayer) {
            return isRecordingPlayer ? (directEffectMask | particleEffectMask) : particleEffectMask;
        }
    }

    private static final class RecentPlacement {
        final long tick;
        final int x, y, z;
        boolean consumed = false;

        RecentPlacement(long tick, int x, int y, int z) {
            this.tick = tick;
            this.x = x;
            this.y = y;
            this.z = z;
        }
    }

    private final Classifiers classifiers;
    private PalettedContainerFactory palettedContainerFactory;

    private int minY = -64;
    private int height = 384;
    private int numSections = 24;

    public int recordingEntityId = -1;
    public UUID recordingPlayerUuid = null;
    public GameType recordingGameMode = GameType.SURVIVAL;
    public boolean recordingCanFly = false;
    public boolean recordingIsFlying = false;

    private long globalTick = 0L;
    private final Long2ObjectOpenHashMap<LevelChunkSection[]> chunks = new Long2ObjectOpenHashMap<>();
    private final Int2ObjectOpenHashMap<TrackedEntity> entities = new Int2ObjectOpenHashMap<>();
    private final Map<UUID, PlayerInfo> playerInfos = new HashMap<>();
    private final Deque<RecentPlacement> recentPlacements = new ArrayDeque<>();

    // Reusable per-tick spatial map buffers & lookup tables
    private final short[] floorBuf = new short[BinaryWriter.BEV_CELLS];
    private final short[] ceilBuf = new short[BinaryWriter.BEV_CELLS];
    private final byte[] poiBuf = new byte[BinaryWriter.BEV_CELLS];
    private final byte[] bevFlagsBuf = new byte[BinaryWriter.BEV_CELLS];
    private final byte[] voxelBuf = new byte[BinaryWriter.VOXEL_CELLS];

    private final List<TrackedEntity> livingPlayersScratch = new ArrayList<>(64);
    private final List<TrackedEntity> nonPlayerEntitiesScratch = new ArrayList<>(256);
    private final Long2IntOpenHashMap columnPlayerPoi = new Long2IntOpenHashMap();
    private final Long2IntOpenHashMap blockItemPoi = new Long2IntOpenHashMap();
    private final Long2IntOpenHashMap columnItemPoi = new Long2IntOpenHashMap();

    public long excludedNpcCount = 0L;
    public long excludedSpectatorCount = 0L;

    public WorldState(Classifiers classifiers) {
        this.classifiers = classifiers;
        this.columnPlayerPoi.defaultReturnValue(0);
        this.blockItemPoi.defaultReturnValue(0);
        this.columnItemPoi.defaultReturnValue(0);
    }

    public void setPalettedContainerFactory(PalettedContainerFactory factory) {
        this.palettedContainerFactory = factory;
    }

    public void clearWorld() {
        chunks.clear();
        entities.clear();
        recentPlacements.clear();
    }

    public void resetDimension(int minY, int height, GameType gameType) {
        this.minY = minY;
        this.height = height;
        this.numSections = Math.max(1, height >> 4);
        if (gameType != null) {
            this.recordingGameMode = gameType;
        }
        this.recordingCanFly = false;
        this.recordingIsFlying = false;
        clearWorld();
    }

    // -------------------------------------------------------------------------
    // Packet handlers
    // -------------------------------------------------------------------------

    public void onLogin(ClientboundLoginPacket pkt) {
        this.recordingEntityId = pkt.playerId();
        var info = pkt.commonPlayerSpawnInfo();
        var dim = info.dimensionType().value();
        resetDimension(dim.minY(), dim.height(), info.gameType());
    }

    public void onRespawn(ClientboundRespawnPacket pkt) {
        var info = pkt.commonPlayerSpawnInfo();
        var dim = info.dimensionType().value();
        resetDimension(dim.minY(), dim.height(), info.gameType());
    }

    public void onGameEvent(ClientboundGameEventPacket pkt) {
        if (pkt.getEvent() == ClientboundGameEventPacket.CHANGE_GAME_MODE) {
            int gmId = Math.round(pkt.getParam());
            if (GameType.isValidId(gmId)) {
                this.recordingGameMode = GameType.byId(gmId);
            }
        }
    }

    public void onPlayerAbilities(ClientboundPlayerAbilitiesPacket pkt) {
        this.recordingCanFly = pkt.canFly();
        this.recordingIsFlying = pkt.isFlying();
    }

    public void onPlayerInfoUpdate(ClientboundPlayerInfoUpdatePacket pkt) {
        EnumSet<ClientboundPlayerInfoUpdatePacket.Action> actions = pkt.actions();
        for (ClientboundPlayerInfoUpdatePacket.Entry e : pkt.entries()) {
            PlayerInfo info = playerInfos.computeIfAbsent(e.profileId(), PlayerInfo::new);
            if (actions.contains(ClientboundPlayerInfoUpdatePacket.Action.UPDATE_GAME_MODE)
                || actions.contains(ClientboundPlayerInfoUpdatePacket.Action.ADD_PLAYER)) {
                if (e.gameMode() != null) info.gameMode = e.gameMode();
            }
            if (actions.contains(ClientboundPlayerInfoUpdatePacket.Action.UPDATE_LISTED)
                || actions.contains(ClientboundPlayerInfoUpdatePacket.Action.ADD_PLAYER)) {
                info.listed = e.listed();
            }
        }
    }

    public void onPlayerInfoRemove(ClientboundPlayerInfoRemovePacket pkt) {
        for (UUID id : pkt.profileIds()) {
            playerInfos.remove(id);
        }
    }

    private static long packXZ(int x, int z) {
        return ((long) x & 0xFFFFFFFFL) | (((long) z & 0xFFFFFFFFL) << 32);
    }

    public void onChunkWithLight(ClientboundLevelChunkWithLightPacket pkt) {
        if (palettedContainerFactory == null) return;
        LevelChunkSection[] sections = new LevelChunkSection[numSections];
        var buf = pkt.chunkData().getReadBuffer();
        try {
            for (int i = 0; i < numSections; i++) {
                LevelChunkSection sec = new LevelChunkSection(palettedContainerFactory);
                sec.read(buf);
                sections[i] = sec;
            }
            chunks.put(packXZ(pkt.x(), pkt.z()), sections);
        } catch (Throwable ignored) {
            // Skip malformed/partial chunks if dimension height mismatches briefly
        }
    }

    public void onForgetChunk(ClientboundForgetLevelChunkPacket pkt) {
        chunks.remove(packXZ(pkt.pos().x(), pkt.pos().z()));
    }

    public void onBlockUpdate(ClientboundBlockUpdatePacket pkt) {
        BlockPos pos = pkt.getPos();
        applyBlockChange(pos.getX(), pos.getY(), pos.getZ(), pkt.getBlockState());
    }

    public void onSectionBlocksUpdate(ClientboundSectionBlocksUpdatePacket pkt) {
        pkt.runUpdates((pos, state) -> applyBlockChange(pos.getX(), pos.getY(), pos.getZ(), state));
    }

    private void applyBlockChange(int wx, int wy, int wz, BlockState newState) {
        int secIdx = (wy - minY) >> 4;
        if (secIdx < 0 || secIdx >= numSections) return;
        LevelChunkSection[] sections = chunks.get(packXZ(wx >> 4, wz >> 4));
        if (sections == null) return;
        LevelChunkSection sec = sections[secIdx];
        if (sec == null) return;

        BlockState oldState = sec.getBlockState(wx & 15, wy & 15, wz & 15);
        sec.setBlockState(wx & 15, wy & 15, wz & 15, newState, false);

        if ((oldState.isAir() || oldState.liquid()) && (!newState.isAir() && !newState.liquid())) {
            recentPlacements.addLast(new RecentPlacement(globalTick, wx, wy, wz));
        }
    }

    public void onAddEntity(ClientboundAddEntityPacket pkt) {
        Identifier key = BuiltInRegistries.ENTITY_TYPE.getKey(pkt.getType());
        String path = key != null ? key.getPath() : "";
        int et = classifyEntityPath(path);
        if (et == 0) return;

        TrackedEntity te = new TrackedEntity(
            pkt.getId(), pkt.getUUID(), et,
            pkt.getX(), pkt.getY(), pkt.getZ(),
            pkt.getType().getBaseClass() == net.minecraft.world.entity.player.Player.class
                ? pkt.getYHeadRot() : pkt.getYRot(),
            pkt.getXRot(),
            pkt.getMovement()
        );
        entities.put(pkt.getId(), te);
    }

    private static int classifyEntityPath(String path) {
        return switch (path) {
            case "player" -> ENT_PLAYER;
            case "arrow", "spectral_arrow", "trident" -> ENT_ARROW;
            case "ender_pearl" -> ENT_ENDER_PEARL;
            case "splash_potion", "lingering_potion" -> ENT_POTION;
            case "snowball", "egg", "wind_charge", "fireball", "small_fireball", "tnt" -> ENT_THROWABLE;
            case "item" -> ENT_ITEM_EQUIP; // refined when DATA_ITEM metadata arrives
            default -> 0;
        };
    }

    public void onRemoveEntities(ClientboundRemoveEntitiesPacket pkt) {
        var ids = pkt.entityIds();
        for (int i = 0; i < ids.size(); i++) {
            entities.remove(ids.getInt(i));
        }
    }

    public void onMoveEntity(ClientboundMoveEntityPacket pkt) {
        int entityId;
        try {
            entityId = FIELD_MOVE_ENTITY_ID.getInt(pkt);
        } catch (IllegalAccessException e) {
            return;
        }
        TrackedEntity te = entities.get(entityId);
        if (te == null) return;

        if (pkt.hasPosition()) {
            Vec3 end = pkt.getPositionDelta().decode(te.posCodec).endPosition();
            te.posCodec.setBase(end);
            te.x = end.x;
            te.y = end.y;
            te.z = end.z;
        }
        if (pkt.hasRotation()) {
            // ReplayMod PosRot uses yRot on LocalPlayer alongside RotateHead; non-players use yRot
            if (te.entityType != ENT_PLAYER) {
                te.yawDeg = pkt.getYRot();
            }
            te.pitchDeg = pkt.getXRot();
        }
        te.onGround = pkt.isOnGround();
    }

    public void onRotateHead(ClientboundRotateHeadPacket pkt) {
        int entityId;
        try {
            entityId = FIELD_ROTATE_HEAD_ENTITY_ID.getInt(pkt);
        } catch (IllegalAccessException e) {
            return;
        }
        TrackedEntity te = entities.get(entityId);
        if (te != null) {
            te.yawDeg = pkt.getYHeadRot();
        }
    }

    public void onTeleportEntity(ClientboundTeleportEntityPacket pkt) {
        TrackedEntity te = entities.get(pkt.id());
        if (te == null) return;
        PositionMoveRotation ch = pkt.change();
        Set<Relative> rel = pkt.relatives();

        Vec3 oldPos = new Vec3(te.x, te.y, te.z);
        Vec3 oldVel = new Vec3(te.vx / 20.0, te.vy / 20.0, te.vz / 20.0);
        PositionMoveRotation cur = new PositionMoveRotation(oldPos, oldVel, te.yawDeg, te.pitchDeg);
        PositionMoveRotation abs = PositionMoveRotation.calculateAbsolute(cur, ch, rel);

        te.x = abs.position().x;
        te.y = abs.position().y;
        te.z = abs.position().z;
        te.posCodec.setBase(abs.position());
        te.vx = (float) abs.deltaMovement().x * 20.0f;
        te.vy = (float) abs.deltaMovement().y * 20.0f;
        te.vz = (float) abs.deltaMovement().z * 20.0f;
        te.yawDeg = abs.yRot();
        te.pitchDeg = abs.xRot();
        te.onGround = pkt.onGround();
    }

    public void onPositionSync(ClientboundEntityPositionSyncPacket pkt) {
        TrackedEntity te = entities.get(pkt.id());
        if (te == null) return;
        if (pkt.hasPosition()) {
            Vec3 end = pkt.position().endPosition();
            te.x = end.x;
            te.y = end.y;
            te.z = end.z;
            te.posCodec.setBase(end);
        }
        if (pkt.hasRotation()) {
            te.yawDeg = pkt.yRot();
            te.pitchDeg = pkt.xRot();
        }
        te.onGround = pkt.onGround();
    }

    public void onSetEntityMotion(ClientboundSetEntityMotionPacket pkt) {
        TrackedEntity te = entities.get(pkt.id());
        if (te == null) return;
        Vec3 m = pkt.movement();
        te.vx = (float) m.x * 20.0f;
        te.vy = (float) m.y * 20.0f;
        te.vz = (float) m.z * 20.0f;
    }

    public void onSwingAnimation(ClientboundSwingAnimationPacket pkt) {
        markSwing(pkt.entityId());
    }

    public void onAnimate(ClientboundAnimatePacket pkt) {
        if (pkt.getAction() == 0 || pkt.getAction() == 3) {
            markSwing(pkt.getId());
        }
    }

    private void markSwing(int entityId) {
        TrackedEntity te = entities.get(entityId);
        if (te == null) return;
        te.isSwinging = true;
        te.swingProgress = 1.0f;
        te.lastSwingTick = globalTick;
        te.lastSwingHeldBlock = (te.mainHandCategory == Classifiers.ITEM_BLOCK
            || te.offHandCategory == Classifiers.ITEM_BLOCK
            || te.mainHandCategory == Classifiers.ITEM_TNT_SPECIAL);
    }

    public void onHurtAnimation(ClientboundHurtAnimationPacket pkt) {
        markHurt(pkt.id());
    }

    public void onDamageEvent(ClientboundDamageEventPacket pkt) {
        markHurt(pkt.entityId());
    }

    public void onEntityEvent(ClientboundEntityEventPacket pkt) {
        if (pkt.getEventId() == 2) {
            // Event 2 = hurt animation
            // Note: getEntity(Level) requires Level; use reflection or skip since HurtAnimation/DamageEvent cover 26.3
        }
    }

    private void markHurt(int entityId) {
        TrackedEntity te = entities.get(entityId);
        if (te != null) {
            te.wasHit = true;
            te.hurtTime = 1.0f;
        }
    }

    private static boolean isSpectatorUtilityItem(ItemStack stack) {
        if (stack == null || stack.isEmpty()) return false;
        Identifier key = BuiltInRegistries.ITEM.getKey(stack.getItem());
        if (key == null) return false;
        return switch (key.getPath()) {
            case "compass", "recovery_compass", "clock", "comparator", "paper", "written_book" -> true;
            default -> false;
        };
    }

    public void onSetEquipment(ClientboundSetEquipmentPacket pkt) {
        TrackedEntity te = entities.get(pkt.getEntity());
        if (te == null) return;
        for (var pair : pkt.getSlots()) {
            EquipmentSlot slot = pair.getFirst();
            ItemStack stack = pair.getSecond();
            switch (slot) {
                case MAINHAND -> {
                    te.mainHand = stack;
                    te.mainHandCategory = Classifiers.classifyHeldItem(stack);
                    te.holdingSpectatorItem = isSpectatorUtilityItem(stack);
                }
                case OFFHAND -> {
                    te.offHand = stack;
                    te.offHandCategory = Classifiers.classifyHeldItem(stack);
                }
                case HEAD -> te.head = stack;
                case CHEST -> te.chest = stack;
                case LEGS -> te.legs = stack;
                case FEET -> te.feet = stack;
                default -> {}
            }
        }
        te.armorPoints = Classifiers.computeArmorPoints(te.head, te.chest, te.legs, te.feet);
        if (te.isInvisible && te.holdingSpectatorItem) {
            te.isDeadSpectator = true;
        } else if (!te.isInvisible && (te.armorPoints > 0.0f || te.mainHandCategory != 0)) {
            te.isDeadSpectator = false;
        }
    }

    @SuppressWarnings("unchecked")
    public void onSetEntityData(ClientboundSetEntityDataPacket pkt) {
        TrackedEntity te = entities.get(pkt.id());
        if (te == null) return;
        for (SynchedEntityData.DataValue<?> dv : pkt.packedItems()) {
            int id = dv.id();
            Object val = dv.value();
            if (id == ID_SHARED_FLAGS && val instanceof Byte b) {
                int flags = b & 0xFF;
                te.isSneaking = (flags & (1 << 1)) != 0;
                te.isSprinting = (flags & (1 << 3)) != 0;
                te.isInvisible = (flags & (1 << 5)) != 0;
                if (!te.isInvisible) {
                    te.isDeadSpectator = false;
                    te.invisAirNonFallTicks = 0;
                } else if (te.holdingSpectatorItem) {
                    te.isDeadSpectator = true;
                }
            } else if (id == ID_LIVING_FLAGS && val instanceof Byte b) {
                int flags = b & 0xFF;
                te.isUsingItem = (flags & 1) != 0;
            } else if (id == ID_EFFECT_PARTICLES && val instanceof List<?> list) {
                int mask = 0;
                for (Object elem : list) {
                    if (elem instanceof ColorParticleOption cpo) {
                        int r = Math.round(cpo.getRed() * 255.0f);
                        int g = Math.round(cpo.getGreen() * 255.0f);
                        int b = Math.round(cpo.getBlue() * 255.0f);
                        if (rgbMatch(r, g, b, SPEED_RGB)) mask |= 1;
                        if (rgbMatch(r, g, b, SLOWNESS_RGB)) mask |= 2;
                        if (rgbMatch(r, g, b, JUMP_BOOST_RGB)) mask |= 4;
                    }
                }
                te.particleEffectMask = mask;
            } else if (id == ID_ITEM_STACK && val instanceof ItemStack stack
                && (te.entityType == ENT_ITEM_EQUIP || te.entityType == ENT_ITEM_RESOURCE)) {
                te.entityType = Classifiers.isResourceItem(stack) ? ENT_ITEM_RESOURCE : ENT_ITEM_EQUIP;
            }
        }
    }

    private static boolean rgbMatch(int r, int g, int b, int targetRgb) {
        int tr = (targetRgb >> 16) & 0xFF;
        int tg = (targetRgb >> 8) & 0xFF;
        int tb = targetRgb & 0xFF;
        return Math.abs(r - tr) <= 12 && Math.abs(g - tg) <= 12 && Math.abs(b - tb) <= 12;
    }

    public void onUpdateMobEffect(ClientboundUpdateMobEffectPacket pkt) {
        TrackedEntity te = entities.get(pkt.getEntityId());
        if (te == null) return;
        Holder<MobEffect> eff = pkt.getEffect();
        if (eff.value() == MobEffects.SPEED.value()) te.directEffectMask |= 1;
        else if (eff.value() == MobEffects.SLOWNESS.value()) te.directEffectMask |= 2;
        else if (eff.value() == MobEffects.JUMP_BOOST.value()) te.directEffectMask |= 4;
    }

    public void onRemoveMobEffect(ClientboundRemoveMobEffectPacket pkt) {
        TrackedEntity te = entities.get(pkt.entityId());
        if (te == null) return;
        Holder<MobEffect> eff = pkt.effect();
        if (eff.value() == MobEffects.SPEED.value()) te.directEffectMask &= ~1;
        else if (eff.value() == MobEffects.SLOWNESS.value()) te.directEffectMask &= ~2;
        else if (eff.value() == MobEffects.JUMP_BOOST.value()) te.directEffectMask &= ~4;
    }

    // -------------------------------------------------------------------------
    // Per-tick emission & spatial sampling
    // -------------------------------------------------------------------------

    private boolean isInLiquidOrClimbable(TrackedEntity te) {
        int bx = fastFloor(te.x);
        int by = fastFloor(te.y);
        int bz = fastFloor(te.z);
        for (int dy = 0; dy <= 1; dy++) {
            int sid = getBlockStateId(bx, by + dy, bz);
            if (sid != 0 && (classifiers.stateIsWater[sid]
                || classifiers.stateIsLava[sid]
                || classifiers.stateToVoxelClass[sid] == Classifiers.CLIMBABLE
                || classifiers.stateToVoxelClass[sid] == Classifiers.COBWEB)) {
                return true;
            }
        }
        return false;
    }

    public void stepTick(boolean inMatch, int tickInMatch, long tickMs, int mapInterval,
                         MatchSegmenter segmenter, BinaryWriter writer,
                         Set<UUID> matchPlayersSeen) throws IOException {
        // Expire old block placements (> 4 ticks)
        while (!recentPlacements.isEmpty() && (globalTick - recentPlacements.peekFirst().tick) > 4) {
            recentPlacements.removeFirst();
        }

        // Track sustained invisible mid-air flight/hovering for Hypixel spectator detection
        for (TrackedEntity te : entities.values()) {
            if (te.entityType == ENT_PLAYER) {
                if (te.isInvisible && !te.onGround && !isInLiquidOrClimbable(te)) {
                    if (te.invisAirNonFallTicks == 0) {
                        te.invisAirStartY = te.y;
                    }
                    te.invisAirNonFallTicks++;
                    if (te.invisAirNonFallTicks >= 15 && (te.y - te.invisAirStartY) > -2.5) {
                        te.isDeadSpectator = true;
                    }
                } else {
                    te.invisAirNonFallTicks = 0;
                }
            }
        }

        if (inMatch && writer != null) {
            emitFrame(tickInMatch, tickMs, mapInterval, segmenter, writer, matchPlayersSeen);
        }

        // Decay combat/animation timers after emitting snapshot
        for (TrackedEntity te : entities.values()) {
            te.hurtTime = Math.max(0.0f, te.hurtTime - 0.1f);
            te.swingProgress = Math.max(0.0f, te.swingProgress - (1.0f / 6.0f));
            te.isSwinging = false;
            te.wasHit = false;
            te.didPlaceBlock = false;
        }
        globalTick++;
    }

    private void emitFrame(int tickInMatch, long tickMs, int mapInterval,
                           MatchSegmenter segmenter, BinaryWriter writer,
                           Set<UUID> matchPlayersSeen) throws IOException {
        livingPlayersScratch.clear();
        nonPlayerEntitiesScratch.clear();

        for (TrackedEntity te : entities.values()) {
            if (te.entityType == ENT_PLAYER) {
                if (isLivingPlayer(te, tickMs, segmenter)) {
                    livingPlayersScratch.add(te);
                }
            } else {
                nonPlayerEntitiesScratch.add(te);
            }
        }

        if (livingPlayersScratch.isEmpty()) return;

        // Attribute recent block placements to closest matching swinging block-holder
        if (!recentPlacements.isEmpty()) {
            for (RecentPlacement rp : recentPlacements) {
                if (rp.consumed) continue;
                TrackedEntity best = null;
                double bestDistSq = 5.5 * 5.5;
                double bx = rp.x + 0.5;
                double by = rp.y + 0.5;
                double bz = rp.z + 0.5;
                for (TrackedEntity p : livingPlayersScratch) {
                    if ((globalTick - p.lastSwingTick) > 2) continue;
                    boolean heldBlock = p.lastSwingHeldBlock
                        || p.mainHandCategory == Classifiers.ITEM_BLOCK
                        || p.offHandCategory == Classifiers.ITEM_BLOCK
                        || p.mainHandCategory == Classifiers.ITEM_TNT_SPECIAL;
                    if (!heldBlock) continue;

                    double eyeY = p.y + (p.isSneaking ? 1.27 : 1.62);
                    double dx = bx - p.x;
                    double dy = by - eyeY;
                    double dz = bz - p.z;
                    double dSq = dx * dx + dy * dy + dz * dz;
                    if (dSq > bestDistSq || dSq < 1e-6) continue;

                    double yawRad = Math.toRadians(p.yawDeg);
                    double pitchRad = Math.toRadians(p.pitchDeg);
                    double cosP = Math.cos(pitchRad);
                    double lookX = -Math.sin(yawRad) * cosP;
                    double lookY = -Math.sin(pitchRad);
                    double lookZ = Math.cos(yawRad) * cosP;
                    double dot = (dx * lookX + dy * lookY + dz * lookZ) / Math.sqrt(dSq);
                    if (dot > 0.3 && dSq < bestDistSq) {
                        bestDistSq = dSq;
                        best = p;
                    }
                }
                if (best != null) {
                    best.didPlaceBlock = true;
                    rp.consumed = true;
                }
            }
        }

        boolean computeMaps = (mapInterval <= 1) || (tickInMatch % mapInterval == 0);

        if (computeMaps) {
            blockItemPoi.clear();
            columnItemPoi.clear();
            for (TrackedEntity ne : nonPlayerEntitiesScratch) {
                if (ne.entityType == ENT_ITEM_RESOURCE || ne.entityType == ENT_ITEM_EQUIP) {
                    int bx = fastFloor(ne.x);
                    int by = fastFloor(ne.y);
                    int bz = fastFloor(ne.z);
                    int cls = (ne.entityType == ENT_ITEM_RESOURCE)
                        ? Classifiers.ITEM_RESOURCE : Classifiers.ITEM_OTHER_EQUIP;
                    long bKey = BlockPos.asLong(bx, by, bz);
                    if (cls > blockItemPoi.get(bKey)) {
                        blockItemPoi.put(bKey, cls);
                    }
                    long colKey = packXZ(bx, bz);
                    if (cls > columnItemPoi.get(colKey)) {
                        columnItemPoi.put(colKey, cls);
                    }
                }
            }
            columnPlayerPoi.clear();
            for (TrackedEntity p : livingPlayersScratch) {
                long colKey = packXZ(fastFloor(p.x), fastFloor(p.z));
                columnPlayerPoi.put(colKey, 1);
            }
        }

        // Write living players
        for (TrackedEntity p : livingPlayersScratch) {
            matchPlayersSeen.add(p.uuid);
            boolean isRec = (p.entityId == recordingEntityId)
                || (recordingPlayerUuid != null && recordingPlayerUuid.equals(p.uuid));

            float yawRad = (float) Math.toRadians(p.yawDeg);
            float pitchRad = (float) Math.toRadians(p.pitchDeg);
            int sector = Math.floorMod((int) Math.round(yawRad / (Math.PI / 2.0)), 4);

            if (computeMaps) {
                sampleMapsForPlayer(p, sector);
            }

            int flags = 0;
            if (p.onGround) flags |= 1;
            if (p.isSneaking) flags |= (1 << 1);
            if (p.isSprinting) flags |= (1 << 2);
            if (p.isUsingItem) flags |= (1 << 3);
            if (p.isSwinging) flags |= (1 << 4);
            if (p.wasHit) flags |= (1 << 5);
            if (p.didPlaceBlock) flags |= (1 << 6);
            if (computeMaps) flags |= (1 << 7);

            writer.writePlayer(
                tickInMatch,
                p.entityId,
                p.uuid.getMostSignificantBits(),
                p.uuid.getLeastSignificantBits(),
                isRec,
                p.x, p.y, p.z,
                yawRad, pitchRad,
                flags,
                p.swingProgress,
                p.hurtTime,
                p.armorPoints,
                p.effectiveEffectMask(isRec),
                p.mainHandCategory,
                p.offHandCategory,
                sector,
                computeMaps,
                floorBuf, ceilBuf, poiBuf, bevFlagsBuf, voxelBuf
            );
        }

        // Write nearby projectiles & items
        for (TrackedEntity ne : nonPlayerEntitiesScratch) {
            boolean isItem = (ne.entityType == ENT_ITEM_RESOURCE || ne.entityType == ENT_ITEM_EQUIP);
            double maxSq = isItem ? ITEM_RADIUS_SQ : PROJ_RADIUS_SQ;
            boolean nearAny = false;
            for (TrackedEntity p : livingPlayersScratch) {
                double dx = ne.x - p.x;
                double dy = ne.y - p.y;
                double dz = ne.z - p.z;
                if (dx * dx + dy * dy + dz * dz <= maxSq) {
                    nearAny = true;
                    break;
                }
            }
            if (!nearAny) continue;

            writer.writeEntity(
                tickInMatch,
                ne.entityId,
                ne.entityType,
                ne.x, ne.y, ne.z,
                ne.vx, ne.vy, ne.vz,
                (float) Math.toRadians(ne.yawDeg),
                (float) Math.toRadians(ne.pitchDeg)
            );
        }
    }

    private boolean isLivingPlayer(TrackedEntity te, long tickMs, MatchSegmenter segmenter) {
        if (te.uuid.version() == 2) {
            excludedNpcCount++;
            return false;
        }
        boolean isRec = (te.entityId == recordingEntityId)
            || (recordingPlayerUuid != null && recordingPlayerUuid.equals(te.uuid));
        if (isRec) {
            if (recordingGameMode == GameType.SPECTATOR
                || recordingCanFly
                || recordingIsFlying
                || segmenter.isRecordingAfk(tickMs)) {
                excludedSpectatorCount++;
                return false;
            }
            return true;
        }
        PlayerInfo info = playerInfos.get(te.uuid);
        if (info == null) {
            excludedNpcCount++;
            return false;
        }
        if (info.gameMode == GameType.SPECTATOR || te.isDeadSpectator) {
            excludedSpectatorCount++;
            return false;
        }
        if (te.isInvisible && te.armorPoints == 0.0f
            && te.mainHandCategory == 0 && te.offHandCategory == 0) {
            excludedSpectatorCount++;
            return false;
        }
        return true;
    }

    private int getBlockStateId(int wx, int wy, int wz) {
        int secIdx = (wy - minY) >> 4;
        if (secIdx < 0 || secIdx >= numSections) return 0;
        LevelChunkSection[] sections = chunks.get(packXZ(wx >> 4, wz >> 4));
        if (sections == null) return 0;
        LevelChunkSection sec = sections[secIdx];
        if (sec == null || sec.hasOnlyAir()) return 0;
        BlockState st = sec.getBlockState(wx & 15, wy & 15, wz & 15);
        int id = Block.BLOCK_STATE_REGISTRY.getId(st);
        return (id >= 0 && id < classifiers.stateToVoxelClass.length) ? id : 0;
    }

    private boolean hasWalkableHeadroom(
        int wx, int wz, double topY,
        boolean[] sCol, float[] sMinY, float[] sMaxY, byte[] sToVox
    ) {
        int startCy = fastFloor(topY + 0.02);
        int endCy = fastFloor(topY + 1.45);
        for (int cy = startCy; cy <= endCy; cy++) {
            int csid = getBlockStateId(wx, cy, wz);
            if (csid == 0 || !sCol[csid]) continue;
            int vcls = sToVox[csid] & 0xFF;
            if (vcls == Classifiers.DOOR_GATE_TRAPDOOR || vcls == Classifiers.CLIMBABLE) {
                continue;
            }
            double bot = cy + sMinY[csid];
            double top = cy + sMaxY[csid];
            if (top > topY + 0.02 && bot < topY + 1.45) {
                return false;
            }
        }
        return true;
    }

    private void sampleMapsForPlayer(TrackedEntity p, int sector) {
        int bx = fastFloor(p.x);
        int by = fastFloor(p.y);
        int bz = fastFloor(p.z);
        double py = p.y;
        double sneakEyeOff = p.isSneaking ? 1.27 : 1.62;
        double headY = py + sneakEyeOff;
        int eyeBlockY = fastFloor(headY);

        int floorStart = fastFloor(py + 1.5);
        int floorEnd = fastFloor(py - 10.0);
        int elevEnd = fastFloor(py + 14.0);

        byte[] sToVox = classifiers.stateToVoxelClass;
        byte[] sToPoi = classifiers.stateToBevPoi;
        boolean[] sWater = classifiers.stateIsWater;
        boolean[] sLava = classifiers.stateIsLava;
        boolean[] sCol = classifiers.stateHasCollision;
        float[] sMinY = classifiers.stateMinY;
        float[] sMaxY = classifiers.stateMaxY;

        // 1. 2.5D BEV 41x41 (lz = -20..+20 outer, lx = -20..+20 inner)
        int bevIdx = 0;
        for (int lz = -20; lz <= 20; lz++) {
            for (int lx = -20; lx <= 20; lx++) {
                int wx, wz;
                switch (sector) {
                    case 0 -> { wx = bx + lx; wz = bz + lz; }
                    case 1 -> { wx = bx - lz; wz = bz + lx; }
                    case 2 -> { wx = bx - lx; wz = bz - lz; }
                    default -> { wx = bx + lz; wz = bz - lx; }
                }

                // Primary indoor-safe surface scan top-down from floorStart to floorEnd
                double floorDist = -10.0;
                boolean foundFloor = false;
                boolean hitAnySolid = false;
                for (int y = floorStart; y >= floorEnd; y--) {
                    int sid = getBlockStateId(wx, y, wz);
                    if (sid != 0 && sCol[sid]) {
                        hitAnySolid = true;
                        double topY = y + sMaxY[sid];
                        if (topY <= py + 1.501
                            && hasWalkableHeadroom(wx, wz, topY, sCol, sMinY, sMaxY, sToVox)) {
                            floorDist = topY - py;
                            foundFloor = true;
                            break;
                        }
                    }
                }
                // Secondary upward surface scan: capture hills, staircases & bridges (+1.5..+14.0)
                if (!foundFloor) {
                    for (int y = floorStart; y <= elevEnd; y++) {
                        int sid = getBlockStateId(wx, y, wz);
                        if (sid != 0 && sCol[sid]) {
                            hitAnySolid = true;
                            double topY = y + sMaxY[sid];
                            if (topY > py + 1.5 && topY <= py + 14.001
                                && hasWalkableHeadroom(wx, wz, topY, sCol, sMinY, sMaxY, sToVox)) {
                                floorDist = topY - py;
                                foundFloor = true;
                                break;
                            }
                        }
                    }
                }
                if (!foundFloor && hitAnySolid) {
                    floorDist = 14.0; // tall sheer wall sentinel (> +14 bl)
                }
                if (floorDist < -10.0) floorDist = -10.0;
                if (floorDist > 14.0) floorDist = 14.0;
                floorBuf[bevIdx] = toFixed16(floorDist);

                // Surface-relative ceiling scan
                double ceilDist = 4.0;
                if (foundFloor) {
                    double localHeadY = (py + floorDist) + sneakEyeOff;
                    int localCeilStart = fastFloor(localHeadY);
                    int localCeilEnd = fastFloor(localHeadY + 4.0);
                    for (int y = localCeilStart; y <= localCeilEnd; y++) {
                        int sid = getBlockStateId(wx, y, wz);
                        if (sid != 0 && sCol[sid]) {
                            double botY = y + sMinY[sid];
                            if (botY >= localHeadY - 0.001) {
                                ceilDist = botY - localHeadY;
                                break;
                            } else if (y + sMaxY[sid] > localHeadY) {
                                ceilDist = 0.0;
                                break;
                            }
                        }
                    }
                } else if (hitAnySolid) {
                    ceilDist = 0.0;
                }
                if (ceilDist < 0.0) ceilDist = 0.0;
                if (ceilDist > 4.0) ceilDist = 4.0;
                ceilBuf[bevIdx] = toFixed16(ceilDist);

                // Surface-following POI & fluid flags over [poiCenterY-2 .. poiCenterY+2]
                int bestPoi = 0;
                int bflags = 0;
                long colKey = packXZ(wx, wz);

                if ((lx != 0 || lz != 0) && columnPlayerPoi.get(colKey) != 0) {
                    bestPoi = Classifiers.OTHER_PLAYER;
                } else {
                    int itemPoi = columnItemPoi.get(colKey);
                    if (itemPoi > bestPoi) bestPoi = itemPoi;
                }

                int poiCenterY = foundFloor ? fastFloor(py + floorDist) : by;
                for (int dy = -2; dy <= 2; dy++) {
                    int y = poiCenterY + dy;
                    int sid = getBlockStateId(wx, y, wz);
                    if (sid == 0) continue;
                    if (sWater[sid]) bflags |= 1;
                    if (sLava[sid]) bflags |= 2;
                    int poi = sToPoi[sid] & 0xFF;
                    if (poi > bestPoi) bestPoi = poi;
                }

                int eyeSid = getBlockStateId(wx, eyeBlockY, wz);
                if (eyeSid != 0 && sCol[eyeSid]) {
                    bflags |= 4;
                }

                poiBuf[bevIdx] = (byte) bestPoi;
                bevFlagsBuf[bevIdx] = (byte) bflags;
                bevIdx++;
            }
        }

        // 2. 3D Voxel Grid 13x9x13 [Z=13, Y=9, X=13] (lz=-6..6, ly=-4..4, lx=-6..6)
        int voxIdx = 0;
        for (int lz = -6; lz <= 6; lz++) {
            for (int ly = -4; ly <= 4; ly++) {
                int wy = by + ly;
                for (int lx = -6; lx <= 6; lx++) {
                    int wx, wz;
                    switch (sector) {
                        case 0 -> { wx = bx + lx; wz = bz + lz; }
                        case 1 -> { wx = bx - lz; wz = bz + lx; }
                        case 2 -> { wx = bx - lx; wz = bz - lz; }
                        default -> { wx = bx + lz; wz = bz - lx; }
                    }
                    int sid = getBlockStateId(wx, wy, wz);
                    int cls = sToVox[sid] & 0xFF;
                    if (cls == Classifiers.AIR_NONE) {
                        int itemPoi = blockItemPoi.get(BlockPos.asLong(wx, wy, wz));
                        if (itemPoi != 0) cls = itemPoi;
                    }
                    voxelBuf[voxIdx++] = (byte) cls;
                }
            }
        }
    }

    private static short toFixed16(double dist) {
        int scaled = (int) Math.round(dist * 256.0);
        if (scaled > Short.MAX_VALUE) scaled = Short.MAX_VALUE;
        if (scaled < Short.MIN_VALUE) scaled = Short.MIN_VALUE;
        return (short) scaled;
    }

    private static int fastFloor(double v) {
        int i = (int) v;
        return v < i ? i - 1 : i;
    }
}
