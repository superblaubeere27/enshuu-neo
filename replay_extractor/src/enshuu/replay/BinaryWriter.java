package enshuu.replay;

import java.io.BufferedOutputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * Fast little-endian binary writer for per-match player & entity streams.
 *
 * Player record (fixed 74 bytes + optional 11,607-byte map block when hasMaps=true):
 *   int32  tickInMatch
 *   int32  entityId
 *   int64  uuidMsb
 *   int64  uuidLsb
 *   uint8  isRecordingPlayer
 *   float64 posX, posY, posZ
 *   float32 yawRad, pitchRad
 *   uint8  flags (bit0:onGround, bit1:sneaking, bit2:sprinting, bit3:usingItem,
 *                 bit4:swinging, bit5:wasHit, bit6:didPlaceBlock, bit7:hasMaps)
 *   float32 swingProgress
 *   float32 hurtTime
 *   float32 armorPoints
 *   uint8  effectMask (bit0:speed, bit1:slowness, bit2:jumpBoost)
 *   uint8  mainHandCategory
 *   uint8  offHandCategory
 *   uint8  yawSector (0..3)
 *   [if hasMaps]:
 *     int16[1681] floorMap  (3362 bytes)
 *     int16[1681] ceilMap   (3362 bytes)
 *     uint8[1681] poiMap    (1681 bytes)
 *     uint8[1681] bevFlags  (1681 bytes)
 *     uint8[1521] voxelGrid (1521 bytes)
 *
 * Entity record (fixed 53 bytes):
 *   int32  tickInMatch
 *   int32  entityId
 *   uint8  entityType (2..7)
 *   float64 posX, posY, posZ
 *   float32 vx, vy, vz
 *   float32 yawRad, pitchRad
 */
public final class BinaryWriter implements AutoCloseable {

    public static final int PLAYER_FIXED_BYTES = 74;
    public static final int BEV_CELLS = 41 * 41;       // 1681
    public static final int VOXEL_CELLS = 13 * 9 * 13; // 1521
    public static final int PLAYER_MAPS_BYTES = BEV_CELLS * 2 + BEV_CELLS * 2 + BEV_CELLS + BEV_CELLS + VOXEL_CELLS; // 11607
    public static final int ENTITY_BYTES = 53;

    private final BufferedOutputStream playerOut;
    private final BufferedOutputStream entityOut;
    private final ByteBuffer playerBuf = ByteBuffer.allocate(PLAYER_FIXED_BYTES + PLAYER_MAPS_BYTES).order(ByteOrder.LITTLE_ENDIAN);
    private final ByteBuffer entityBuf = ByteBuffer.allocate(ENTITY_BYTES).order(ByteOrder.LITTLE_ENDIAN);

    public long playerRows = 0L;
    public long entityRows = 0L;

    public BinaryWriter(File playerFile, File entityFile) throws IOException {
        this.playerOut = new BufferedOutputStream(new FileOutputStream(playerFile), 1 << 20);
        this.entityOut = new BufferedOutputStream(new FileOutputStream(entityFile), 1 << 18);
    }

    public void writePlayer(
        int tickInMatch,
        int entityId,
        long uuidMsb,
        long uuidLsb,
        boolean isRecordingPlayer,
        double posX, double posY, double posZ,
        float yawRad, float pitchRad,
        int flags,
        float swingProgress,
        float hurtTime,
        float armorPoints,
        int effectMask,
        int mainHandCategory,
        int offHandCategory,
        int yawSector,
        boolean hasMaps,
        short[] floorMap,
        short[] ceilMap,
        byte[] poiMap,
        byte[] bevFlags,
        byte[] voxelGrid
    ) throws IOException {
        playerBuf.clear();
        playerBuf.putInt(tickInMatch);
        playerBuf.putInt(entityId);
        playerBuf.putLong(uuidMsb);
        playerBuf.putLong(uuidLsb);
        playerBuf.put((byte) (isRecordingPlayer ? 1 : 0));
        playerBuf.putDouble(posX);
        playerBuf.putDouble(posY);
        playerBuf.putDouble(posZ);
        playerBuf.putFloat(yawRad);
        playerBuf.putFloat(pitchRad);
        playerBuf.put((byte) flags);
        playerBuf.putFloat(swingProgress);
        playerBuf.putFloat(hurtTime);
        playerBuf.putFloat(armorPoints);
        playerBuf.put((byte) effectMask);
        playerBuf.put((byte) mainHandCategory);
        playerBuf.put((byte) offHandCategory);
        playerBuf.put((byte) yawSector);

        if (hasMaps) {
            for (int i = 0; i < BEV_CELLS; i++) playerBuf.putShort(floorMap[i]);
            for (int i = 0; i < BEV_CELLS; i++) playerBuf.putShort(ceilMap[i]);
            playerBuf.put(poiMap, 0, BEV_CELLS);
            playerBuf.put(bevFlags, 0, BEV_CELLS);
            playerBuf.put(voxelGrid, 0, VOXEL_CELLS);
            playerOut.write(playerBuf.array(), 0, PLAYER_FIXED_BYTES + PLAYER_MAPS_BYTES);
        } else {
            playerOut.write(playerBuf.array(), 0, PLAYER_FIXED_BYTES);
        }
        playerRows++;
    }

    public void writeEntity(
        int tickInMatch,
        int entityId,
        int entityType,
        double posX, double posY, double posZ,
        float vx, float vy, float vz,
        float yawRad, float pitchRad
    ) throws IOException {
        entityBuf.clear();
        entityBuf.putInt(tickInMatch);
        entityBuf.putInt(entityId);
        entityBuf.put((byte) entityType);
        entityBuf.putDouble(posX);
        entityBuf.putDouble(posY);
        entityBuf.putDouble(posZ);
        entityBuf.putFloat(vx);
        entityBuf.putFloat(vy);
        entityBuf.putFloat(vz);
        entityBuf.putFloat(yawRad);
        entityBuf.putFloat(pitchRad);
        entityOut.write(entityBuf.array(), 0, ENTITY_BYTES);
        entityRows++;
    }

    @Override
    public void close() throws IOException {
        try {
            playerOut.close();
        } finally {
            entityOut.close();
        }
    }
}
