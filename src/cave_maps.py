# Script to create caves of varying difficulties and templates for agents to navigate
# Converting numerical integer block numbers into Minecraft block types and constructing the Minecraft code for maps

from dataclasses import dataclass
from enum import IntEnum
import numpy as np


class BlockType(IntEnum):
    """ Integer IDs for block types tracked in our 3D cave state. """
    # keep numbers small (0 to 4) so we can easily divide by 4.0 to normalize observations into [0, 1]
    AIR = 0
    STONE = 1
    LAVA = 2
    DIAMOND_ORE = 3
    BEDROCK = 4


# map numerical integer IDs to minecraft command block names (uses colon format "minecraft:<name>")
# we need this dictionary when sending /fill and /setblock commands TO minecraft
BLOCK_TO_MC_ID = {
    BlockType.AIR: "minecraft:air",
    BlockType.STONE: "minecraft:stone",
    BlockType.LAVA: "minecraft:lava",
    BlockType.DIAMOND_ORE: "minecraft:diamond_ore",
    BlockType.BEDROCK: "minecraft:bedrock",
}

# map block short names to our BlockType enum when reading surrounding_blocks BACK from craftground
# note: craftground's java fabric mod calls block.getTranslationKey(), which returns dot-separated
# strings like "block.minecraft.diamond_ore" instead of "minecraft:diamond_ore"
# which is why the translation_key_to_block_type function splits by "." for short_name
TRANSLATION_KEY_TO_BLOCK = {
    "air": BlockType.AIR,
    "cave_air": BlockType.AIR,
    "void_air": BlockType.AIR,
    "stone": BlockType.STONE,
    "cobblestone": BlockType.STONE,
    "deepslate": BlockType.STONE,
    "lava": BlockType.LAVA,
    "diamond_ore": BlockType.DIAMOND_ORE,
    "deepslate_diamond_ore": BlockType.DIAMOND_ORE,
    "bedrock": BlockType.BEDROCK,
}


def translation_key_to_block_type(translation_key):
    """ Convert a CraftGround block translation key into a BlockType enum. """
    if not translation_key:
        return BlockType.AIR  # failsafe for no input key at all = default air

    # craftground observations return java translation keys with dots ("block.minecraft.diamond_ore"),
    # minecraft commands use colons ("minecraft:diamond_ore").
    # without testing, splitting on both ":" and "." grabs just the final block name ("diamond_ore") either way
    short_name = translation_key.split(":")[-1].split(".")[-1].lower()
    return TRANSLATION_KEY_TO_BLOCK.get(short_name, BlockType.STONE)  # failsafe for unrecognized block = treat as solid stone


@dataclass
class CaveMapSpec:
    """
    Bounded 3D cave map layout.
    x = east (+x) / west (-x), y = height (0=floor, 1=feet, 2=head, 3=ceiling), z = south (+z) / north (-z).
    """
    name: str
    difficulty: str
    width: int # size along x-axis (0 to width - 1)
    length: int # size along z-axis (0 to length - 1)
    height: int # size along y-axis (0 to height - 1; player is 2 blocks tall so occupies y=1 and y=2)
    spawn: tuple # starting (x, y, z) grid coordinate; y=1 means standing on top of the y=0 floor
    spawn_yaw: float # starting camera yaw in degrees (0=south/+z, 180=north/-z, -90=east/+x, 90=west/-x)
    grid: np.ndarray # 3d numpy array of shape (width, height, length) storing BlockType ints

    @property
    def total_diamonds(self):
        """ Total number of diamond ore blocks in this map at reset. """
        return int(np.sum(self.grid == BlockType.DIAMOND_ORE))

    def copy_grid(self):
        """ Return a copy of the 3D grid so mining during an episode doesn't mutate the template. """
        # if we didn't copy here, mining a diamond in episode 1 would perma-delete it for episode 2
        return self.grid.copy()


# alias so either CaveMap or CaveMapSpec works across modules
CaveMap = CaveMapSpec


def _create_empty_cave_grid(width, height, length):
    """ Create an air-filled grid with a solid stone floor at y=0. """
    # step 1 (python grid): fill the whole (width x height x length) interior with air
    grid = np.full((width, height, length), BlockType.AIR, dtype=np.int32)
    # step 2 (python grid): put a 1-block-thick stone floor across the bottom slice (y=0) so the agent can stand at y=1
    grid[:, 0, :] = BlockType.STONE
    return grid


def make_easy_cave():
    """ 7x4x7 starter cave with a small lava pool and 1 exposed diamond at (5, 1, 5). """
    w, h, l = 7, 4, 7
    grid = _create_empty_cave_grid(w, h, l)

    # replace 2 floor stone blocks at x=3, y=0, z=(3 to 4) with lava so the agent can't walk straight diagonally
    grid[3, 0, 3:5] = BlockType.LAVA
    # place 1 exposed diamond ore at foot level (y=1) near the opposite corner
    grid[5, 1, 5] = BlockType.DIAMOND_ORE

    return CaveMapSpec(
        name="easy_cave",
        difficulty="easy",
        width=w,
        length=l,
        height=h,
        spawn=(1, 1, 1),
        spawn_yaw=0.0,
        grid=grid,
    )


def make_medium_cave():
    """ 10x4x10 cave with a wider lava trench and a 2-high stone wall blocking the diamond. """
    w, h, l = 10, 4, 10
    grid = _create_empty_cave_grid(w, h, l)

    # 5-block lava trench cut into the floor (y=0) across z=4
    grid[2:7, 0, 4] = BlockType.LAVA
    # 2-block-tall stone wall (y=1 feet and y=2 head) at z=7 so the agent must mine through instead of jumping over
    grid[6:9, 1:3, 7] = BlockType.STONE
    # diamond ore hidden behind the stone wall at (7, 1, 8)
    grid[7, 1, 8] = BlockType.DIAMOND_ORE

    return CaveMapSpec(
        name="medium_cave",
        difficulty="medium",
        width=w,
        length=l,
        height=h,
        spawn=(1, 1, 1),
        spawn_yaw=0.0,
        grid=grid,
    )


def make_hard_cave():
    """ 12x4x12 cave with 2 diamonds, multiple lava pools, and stone walls. """
    w, h, l = 12, 4, 12
    grid = _create_empty_cave_grid(w, h, l)

    # two separate lava pools in the y=0 floor
    grid[3:8, 0, 3:5] = BlockType.LAVA
    grid[5:10, 0, 8] = BlockType.LAVA

    # two 2-block-tall stone walls (y=1 to 2) blocking direct routes
    grid[2:6, 1:3, 6] = BlockType.STONE
    grid[8, 1:3, 4:8] = BlockType.STONE

    # two diamonds in opposite regions so the agent has to collect both to finish the episode
    grid[2, 1, 9] = BlockType.DIAMOND_ORE
    grid[10, 1, 10] = BlockType.DIAMOND_ORE

    return CaveMapSpec(
        name="hard_cave",
        difficulty="hard",
        width=w,
        length=l,
        height=h,
        spawn=(1, 1, 1),
        spawn_yaw=0.0,
        grid=grid,
    )


# lookup table so MCEnv can load maps by string name (e.g. map_name="easy_cave")
CAVE_MAPS = {
    "easy_cave": make_easy_cave(),
    "medium_cave": make_medium_cave(),
    "hard_cave": make_hard_cave(),
}


def get_cave_map(name="easy_cave"):
    """ Look up a registered CaveMapSpec by name. """
    if name not in CAVE_MAPS:
        raise KeyError(f"Unknown cave map {name!r}. Available: {list(CAVE_MAPS.keys())}")
    return CAVE_MAPS[name]


def compile_map_to_mc_commands(cave_map, origin=(0, -58, 0)):
    """ Compile a CaveMapSpec into Minecraft 1.21 /fill, /setblock, and spawn setup commands. 
    Upgraded to handle cave_map specs from procedural random generation rather than just easy, medium, hard."""
    # origin (ox, oy, oz) is where grid (0, 0, 0) gets anchored in the actual 3d minecraft world.
    # our interior map spans x in [ox to ox+w-1], y in [oy to oy+h-1], z in [oz to oz+l-1].
    ox, oy, oz = origin
    w, h, l = cave_map.width, cave_map.height, cave_map.length
    grid = cave_map.grid

    cmds = [
        # lock world rules so mobs, weather, chat, or darkness don't mess up training
        "gamerule sendCommandFeedback false",
        "gamerule doMobSpawning false",
        "gamerule doDaylightCycle false",
        "gamerule doWeatherCycle false",
        "gamerule keepInventory false",
        "difficulty peaceful",
        # solid outer bedrock cube (1 block outside map bounds on floor, ceiling, and all 4 walls)
        f"fill {ox - 1} {oy - 1} {oz - 1} {ox + w} {oy + h} {oz + l} minecraft:bedrock",
        # delete any floating item drops left over on the ground from the previous episode reset
        "kill @e[type=item]",
    ]

    # pick the most common block per y-layer so a single /fill covers most of each slice.
    # never use lava as a layer fill because we want solid basin walls placed before any lava.
    layer_bg = []
    for y in range(h):
        slice_y = grid[:, y, :]
        counts = np.bincount(slice_y.ravel(), minlength=len(BlockType))
        counts[int(BlockType.LAVA)] = -1
        layer_bg.append(BlockType(int(np.argmax(counts))))

    # coalesce consecutive y-layers that share the same background block into one /fill command
    y = 0
    while y < h:
        bg = layer_bg[y]
        y_end = y
        while y_end + 1 < h and layer_bg[y_end + 1] == bg:
            y_end += 1
        cmds.append(
            f"fill {ox} {oy + y} {oz} {ox + w - 1} {oy + y_end} {oz + l - 1} {BLOCK_TO_MC_ID[bg]}"
        )
        y = y_end + 1

    # write remaining non-background blocks using contiguous z-run /fill coalescing.
    # queue lava commands separately so every basin wall is already solid before lava spawns.
    solid_cmds = []
    lava_cmds = []
    for y in range(h):
        bg = int(layer_bg[y])
        for x in range(w):
            col = grid[x, y, :]
            z = 0
            while z < l:
                bval = int(col[z])
                if bval == bg:
                    z += 1
                    continue
                z_end = z
                while z_end + 1 < l and int(col[z_end + 1]) == bval:
                    z_end += 1
                mc_id = BLOCK_TO_MC_ID[BlockType(bval)]
                if z == z_end:
                    cmd = f"setblock {ox + x} {oy + y} {oz + z} {mc_id}"
                else:
                    cmd = f"fill {ox + x} {oy + y} {oz + z} {ox + x} {oy + y} {oz + z_end} {mc_id}"
                if bval == int(BlockType.LAVA):
                    lava_cmds.append(cmd)
                else:
                    solid_cmds.append(cmd)
                z = z_end + 1

    cmds.extend(solid_cmds)
    cmds.extend(lava_cmds)

    # reset player inventory, put iron pickaxe in hotbar slot 0, add night vision so caves aren't pitch black,
    # heal/feed player, and teleport to the center (+0.5, +0.5) of the spawn block
    sx, sy, sz = cave_map.spawn
    cmds.extend(
        [
            "clear @p",
            "item replace entity @p hotbar.0 with minecraft:iron_pickaxe 1",
            "effect give @p minecraft:night_vision infinite 1 true",
            "effect give @p minecraft:instant_health 1 10 true",
            "effect give @p minecraft:saturation 1 10 true",
            f"tp @p {ox + sx + 0.5} {oy + sy} {oz + sz + 0.5} {cave_map.spawn_yaw} 0.0",
        ]
    )
    return cmds
