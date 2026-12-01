package enshuu.replay;

import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.core.component.DataComponents;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.resources.Identifier;
import net.minecraft.world.effect.MobEffectInstance;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.ai.attributes.AttributeModifier;
import net.minecraft.world.entity.ai.attributes.Attributes;
import net.minecraft.world.item.*;
import net.minecraft.world.item.alchemy.PotionContents;
import net.minecraft.world.item.component.ItemAttributeModifiers;
import net.minecraft.world.item.equipment.Equippable;
import net.minecraft.world.level.EmptyBlockGetter;
import net.minecraft.world.level.block.*;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.block.state.properties.SlabType;
import net.minecraft.world.level.material.FluidState;
import net.minecraft.world.level.material.Fluids;
import net.minecraft.world.phys.shapes.VoxelShape;

import java.util.Set;

/**
 * Unified Block/Voxel/POI (0..24) and Held Item (0..17) classifiers matching
 * enshuu-neo v2 specification (merged old LiquidBounce collector + new_spec.md + new POIs).
 */
public final class Classifiers {

    // Unified 25-class Block / Voxel / BEV-POI palette
    public static final int AIR_NONE = 0;
    public static final int SOLID_FULL = 1;         // Voxel only (0 in BEV poiMap)
    public static final int SLAB_BOTTOM = 2;        // Voxel only (0 in BEV poiMap)
    public static final int SLAB_TOP = 3;           // Voxel only (0 in BEV poiMap)
    public static final int STAIRS = 4;
    public static final int FENCE_WALL = 5;
    public static final int ICE = 6;
    public static final int SOUL_SAND = 7;
    public static final int PRESSURE_PLATE = 8;
    public static final int DOOR_GATE_TRAPDOOR = 9;
    public static final int CLIMBABLE = 10;
    public static final int WATER = 11;
    public static final int COBWEB = 12;
    public static final int HAZARD = 13;
    public static final int LAVA = 14;
    public static final int OBSIDIAN_BEDROCK = 15;
    public static final int WORKSTATION = 16;
    public static final int CHEST_STORAGE = 17;
    public static final int IRON_GOLD_BLOCK = 18;
    public static final int DIAMOND_BLOCK = 19;
    public static final int EMERALD_BLOCK = 20;
    public static final int BED = 21;
    public static final int ITEM_OTHER_EQUIP = 22;
    public static final int ITEM_RESOURCE = 23;
    public static final int OTHER_PLAYER = 24;
    public static final int NUM_POI_CLASSES = 25;

    // Unified 18-class Held Item palette
    public static final int ITEM_NONE_OTHER = 0;
    public static final int ITEM_BOW = 1;
    public static final int ITEM_CROSSBOW = 2;
    public static final int ITEM_FISHING_ROD = 3;
    public static final int ITEM_SHIELD = 4;
    public static final int ITEM_BLOCK = 5;
    public static final int ITEM_WATER_BUCKET = 6;
    public static final int ITEM_LAVA_BUCKET = 7;
    public static final int ITEM_GOOD_POTION = 8;
    public static final int ITEM_BAD_POTION = 9;
    public static final int ITEM_ENDER_PEARL = 10;
    public static final int ITEM_THROWABLE = 11;
    public static final int ITEM_FOOD = 12;
    public static final int ITEM_SWORD = 13;
    public static final int ITEM_AXE = 14;
    public static final int ITEM_MINING_TOOL = 15;
    public static final int ITEM_TNT_SPECIAL = 16;
    public static final int ITEM_ARMOR_EQUIP = 17;

    private static final Set<String> RESOURCE_ITEM_PATHS = Set.of(
        "iron_ingot", "gold_ingot", "diamond", "emerald",
        "iron_nugget", "gold_nugget", "raw_iron", "raw_gold",
        "netherite_ingot", "netherite_scrap"
    );

    public final byte[] stateToVoxelClass;
    public final byte[] stateToBevPoi;
    public final boolean[] stateIsWater;
    public final boolean[] stateIsLava;
    public final boolean[] stateHasCollision;
    public final float[] stateMinY;
    public final float[] stateMaxY;

    public Classifiers() {
        int nStates = Block.BLOCK_STATE_REGISTRY.size();
        this.stateToVoxelClass = new byte[nStates];
        this.stateToBevPoi = new byte[nStates];
        this.stateIsWater = new boolean[nStates];
        this.stateIsLava = new boolean[nStates];
        this.stateHasCollision = new boolean[nStates];
        this.stateMinY = new float[nStates];
        this.stateMaxY = new float[nStates];

        for (int id = 0; id < nStates; id++) {
            BlockState state = Block.BLOCK_STATE_REGISTRY.byId(id);
            if (state == null) continue;

            FluidState fs = state.getFluidState();
            boolean isWater = !fs.isEmpty() && (fs.is(Fluids.WATER) || fs.is(Fluids.FLOWING_WATER));
            boolean isLava = !fs.isEmpty() && (fs.is(Fluids.LAVA) || fs.is(Fluids.FLOWING_LAVA));
            stateIsWater[id] = isWater;
            stateIsLava[id] = isLava;

            boolean hasCol = false;
            float minY = 0.0f;
            float maxY = 1.0f;
            try {
                VoxelShape shape = state.getCollisionShape(EmptyBlockGetter.INSTANCE, BlockPos.ZERO);
                if (shape != null && !shape.isEmpty()) {
                    hasCol = true;
                    minY = (float) shape.min(Direction.Axis.Y);
                    maxY = (float) shape.max(Direction.Axis.Y);
                }
            } catch (Throwable ignored) {
                hasCol = !state.isAir() && !state.liquid() && state.isSolid();
            }
            stateHasCollision[id] = hasCol;
            stateMinY[id] = minY;
            stateMaxY[id] = maxY;

            int cls = classifyBlockState(state, isWater, isLava, hasCol);
            stateToVoxelClass[id] = (byte) cls;
            // Geometric primitives (0..3) are captured by floorMap/ceilMap in BEV and voxelGrid in 3D;
            // only true POIs (>= 4) populate bev poiMap so they don't clutter 2D BEV.
            stateToBevPoi[id] = (byte) (cls >= 4 ? cls : 0);
        }
    }

    private static int classifyBlockState(BlockState state, boolean isWater, boolean isLava, boolean hasCol) {
        Block block = state.getBlock();
        Identifier key = BuiltInRegistries.BLOCK.getKey(block);
        String path = key != null ? key.getPath() : "";

        // Highest-priority tactical & movement blocks first
        if (block instanceof BedBlock) return BED;
        if (path.equals("emerald_block") || path.equals("emerald_ore") || path.equals("deepslate_emerald_ore")) {
            return EMERALD_BLOCK;
        }
        if (path.equals("diamond_block") || path.equals("diamond_ore") || path.equals("deepslate_diamond_ore")) {
            return DIAMOND_BLOCK;
        }
        if (path.equals("iron_block") || path.equals("gold_block")
            || path.equals("raw_iron_block") || path.equals("raw_gold_block")
            || path.equals("iron_ore") || path.equals("deepslate_iron_ore")
            || path.equals("gold_ore") || path.equals("deepslate_gold_ore")) {
            return IRON_GOLD_BLOCK;
        }
        if (block == Blocks.CHEST || block == Blocks.TRAPPED_CHEST || block == Blocks.ENDER_CHEST
            || block == Blocks.BARREL || block instanceof ShulkerBoxBlock) {
            return CHEST_STORAGE;
        }
        if (block == Blocks.CRAFTING_TABLE || block == Blocks.FURNACE || block == Blocks.BLAST_FURNACE
            || block == Blocks.SMOKER || block == Blocks.ANVIL || block == Blocks.CHIPPED_ANVIL
            || block == Blocks.DAMAGED_ANVIL || block == Blocks.ENCHANTING_TABLE || block == Blocks.BREWING_STAND) {
            return WORKSTATION;
        }
        if (block == Blocks.OBSIDIAN || block == Blocks.CRYING_OBSIDIAN
            || block == Blocks.BEDROCK || block == Blocks.REINFORCED_DEEPSLATE) {
            return OBSIDIAN_BEDROCK;
        }
        if (isLava || block == Blocks.LAVA) return LAVA;
        if (block == Blocks.CACTUS || block == Blocks.SWEET_BERRY_BUSH
            || block == Blocks.FIRE || block == Blocks.SOUL_FIRE || block == Blocks.MAGMA_BLOCK
            || path.equals("campfire") || path.equals("soul_campfire")) {
            return HAZARD;
        }
        if (block == Blocks.COBWEB) return COBWEB;
        if (isWater || block == Blocks.WATER) return WATER;
        if (block instanceof LadderBlock || block instanceof VineBlock || block instanceof ScaffoldingBlock
            || path.equals("weeping_vines") || path.equals("weeping_vines_plant")
            || path.equals("twisting_vines") || path.equals("twisting_vines_plant")
            || path.equals("cave_vines") || path.equals("cave_vines_plant")) {
            return CLIMBABLE;
        }
        if (block instanceof DoorBlock || block instanceof TrapDoorBlock || block instanceof FenceGateBlock) {
            return DOOR_GATE_TRAPDOOR;
        }
        if (block instanceof BasePressurePlateBlock) return PRESSURE_PLATE;
        if (block == Blocks.SOUL_SAND || block == Blocks.SOUL_SOIL) return SOUL_SAND;
        if (path.equals("ice") || path.equals("packed_ice") || path.equals("blue_ice") || path.equals("frosted_ice")) {
            return ICE;
        }
        if (block instanceof FenceBlock || block instanceof WallBlock) return FENCE_WALL;
        if (block instanceof StairBlock) return STAIRS;

        if (block instanceof SlabBlock) {
            SlabType st = state.getValue(SlabBlock.TYPE);
            if (st == SlabType.BOTTOM) return SLAB_BOTTOM;
            if (st == SlabType.TOP) return SLAB_TOP;
            return SOLID_FULL;
        }

        if (state.isAir() || !hasCol) return AIR_NONE;
        return SOLID_FULL;
    }

    public static boolean isResourceItem(ItemStack stack) {
        if (stack == null || stack.isEmpty()) return false;
        Identifier key = BuiltInRegistries.ITEM.getKey(stack.getItem());
        return key != null && RESOURCE_ITEM_PATHS.contains(key.getPath());
    }

    public static int classifyHeldItem(ItemStack stack) {
        if (stack == null || stack.isEmpty()) return ITEM_NONE_OTHER;
        Item item = stack.getItem();
        Identifier key = BuiltInRegistries.ITEM.getKey(item);
        String path = key != null ? key.getPath() : "";

        if (item instanceof BowItem) return ITEM_BOW;
        if (item instanceof CrossbowItem) return ITEM_CROSSBOW;
        if (item instanceof FishingRodItem) return ITEM_FISHING_ROD;
        if (item instanceof ShieldItem) return ITEM_SHIELD;
        if (item instanceof BucketItem bucket) {
            if (bucket.getContent() == Fluids.WATER) return ITEM_WATER_BUCKET;
            if (bucket.getContent() == Fluids.LAVA) return ITEM_LAVA_BUCKET;
            return ITEM_NONE_OTHER;
        }
        if (item instanceof PotionItem) {
            PotionContents pc = stack.get(DataComponents.POTION_CONTENTS);
            if (pc != null) {
                boolean anyEffect = false;
                boolean allGood = true;
                for (MobEffectInstance inst : pc.getAllEffects()) {
                    anyEffect = true;
                    if (!inst.getEffect().value().isBeneficial()) {
                        allGood = false;
                        break;
                    }
                }
                if (anyEffect && !allGood) return ITEM_BAD_POTION;
            }
            return ITEM_GOOD_POTION;
        }
        if (item instanceof EnderpearlItem) return ITEM_ENDER_PEARL;
        if (item instanceof EggItem || item instanceof SnowballItem
            || item instanceof WindChargeItem || item instanceof FireChargeItem) {
            return ITEM_THROWABLE;
        }
        if (path.equals("tnt") || path.equals("flint_and_steel") || path.equals("mace")) {
            return ITEM_TNT_SPECIAL;
        }
        if (item instanceof BlockItem) return ITEM_BLOCK;
        if (stack.has(DataComponents.FOOD)) return ITEM_FOOD;
        if (path.endsWith("_sword")) return ITEM_SWORD;
        if (path.endsWith("_axe")) return ITEM_AXE;
        if (path.endsWith("_pickaxe") || path.endsWith("_shovel")
            || path.endsWith("_hoe") || path.equals("shears")) {
            return ITEM_MINING_TOOL;
        }
        Equippable eq = stack.get(DataComponents.EQUIPPABLE);
        if (eq != null) return ITEM_ARMOR_EQUIP;

        return ITEM_NONE_OTHER;
    }

    public static float computeArmorPoints(
        ItemStack head, ItemStack chest, ItemStack legs, ItemStack feet
    ) {
        double total = 0.0;
        total += slotArmor(head, EquipmentSlot.HEAD);
        total += slotArmor(chest, EquipmentSlot.CHEST);
        total += slotArmor(legs, EquipmentSlot.LEGS);
        total += slotArmor(feet, EquipmentSlot.FEET);
        float norm = (float) (total / 20.0);
        if (norm < 0.0f) return 0.0f;
        if (norm > 1.0f) return 1.0f;
        return norm;
    }

    private static double slotArmor(ItemStack stack, EquipmentSlot slot) {
        if (stack == null || stack.isEmpty()) return 0.0;
        final double[] sum = {0.0};
        ItemAttributeModifiers mods = stack.get(DataComponents.ATTRIBUTE_MODIFIERS);
        if (mods != null) {
            for (ItemAttributeModifiers.Entry e : mods.modifiers()) {
                if (e.attribute().equals(Attributes.ARMOR) && e.slot().test(slot)) {
                    if (e.modifier().operation() == AttributeModifier.Operation.ADD_VALUE) {
                        sum[0] += e.modifier().amount();
                    }
                }
            }
        }
        if (sum[0] == 0.0) {
            // Fallback using default item modifiers if custom DataComponent is absent
            stack.forEachModifier(slot, (attr, mod) -> {
                if (attr.equals(Attributes.ARMOR)
                    && mod.operation() == AttributeModifier.Operation.ADD_VALUE) {
                    sum[0] += mod.amount();
                }
            });
        }
        return sum[0];
    }
}
