# Gymnasium wrapper (MCEnv) connecting our cave maps in cave_maps.py to RL agents
# Supports two modes sharing the same 34-float state vector and 6 discrete actions:
# - fast_sim: pure numpy 3d grid so training and debugging run fast
# - craftground: boots actual 3d minecraft 1.21 offline with the same cave layout for visual testing / videos

from enum import IntEnum
import math
import os
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from src.cave_maps import (
    BlockType,
    compile_map_to_mc_commands,
    get_cave_map,
    translation_key_to_block_type,
)


class DiscreteAction(IntEnum):
    """ Discrete actions for our 3D cave agent. """
    MOVE_NORTH = 0 # -z (yaw = 180)
    MOVE_SOUTH = 1 # +z (yaw = 0)
    MOVE_EAST = 2 # +x (yaw = -90)
    MOVE_WEST = 3 # -x (yaw = 90)
    JUMP = 4 # jump forward 1 block in current facing direction
    MINE = 5 # mine block in front with iron pickaxe + step forward onto cleared tile


ACTION_NAMES = {
    int(DiscreteAction.MOVE_NORTH): "Move North (-Z)",
    int(DiscreteAction.MOVE_SOUTH): "Move South (+Z)",
    int(DiscreteAction.MOVE_EAST): "Move East (+X)",
    int(DiscreteAction.MOVE_WEST): "Move West (-X)",
    int(DiscreteAction.JUMP): "Jump Forward",
    int(DiscreteAction.MINE): "Mine (Iron Pickaxe)",
}

ACTION_SPACE_SIZE = len(ACTION_NAMES)
# 34 features total: 3 norm (x,y,z) + 2 (sin/cos yaw) + 27 (3x3x3 nearby blocks) + 2 (diamond progress)
STATE_DIM = 34

# map the 4 cardinal move actions to (dx, dz, minecraft_yaw_degrees)
# in minecraft coordinates: south is +z (yaw 0), north is -z (yaw 180), east is +x (yaw -90), west is -x (yaw 90)
CARDINAL_DELTAS = {
    int(DiscreteAction.MOVE_NORTH): (0, -1, 180.0),
    int(DiscreteAction.MOVE_SOUTH): (0, 1, 0.0),
    int(DiscreteAction.MOVE_EAST): (1, 0, -90.0),
    int(DiscreteAction.MOVE_WEST): (-1, 0, 90.0),
}


def ensure_java_21():
    """ Point JAVA_HOME to OpenJDK 21 so CraftGround's Gradle 8.8 build doesn't use Java 25. """
    if "21" in os.environ.get("JAVA_HOME", ""):
        return os.environ["JAVA_HOME"]

    # check local .jdk21 folder or default mac homebrew path (edit path here if your java 21 is somewhere else)
    local_jdk = Path(__file__).resolve().parents[2] / ".jdk21" / "Contents" / "Home"
    brew_jdk = Path("/opt/homebrew/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home")
    for path in (local_jdk, brew_jdk):
        if (path / "bin" / "java").exists():
            os.environ["JAVA_HOME"] = str(path)
            os.environ["PATH"] = f"{path / 'bin'}:{os.environ.get('PATH', '')}"
            return str(path)

    return os.environ.get("JAVA_HOME")


class MCEnv(gym.Env):
    """
    Bounded 3D Minecraft cave Gymnasium environment.
    Supports mode='fast_sim' (NumPy grid for fast training) and mode='craftground' (live 3D Minecraft 1.21).
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(
        self,
        map_name="easy_cave",
        mode="fast_sim",
        max_steps=200,
        port=8023,
        image_width=640,
        image_height=360,
        origin=(0, -58, 0),
        render_mode="rgb_array",
        diamond_reward=100.0,
        lava_penalty=-100.0,
        step_penalty=-1.0,
        use_distance_bonus=False,
        distance_bonus_weight=1.0,
    ):
        super().__init__()

        # load CaveMapSpec by name ("easy_cave", "medium_cave", "hard_cave")
        self.cave_map = get_cave_map(map_name)
        self.width = self.cave_map.width
        self.length = self.cave_map.length
        self.height = self.cave_map.height

        self.mode = mode.lower()
        self.max_steps = max_steps
        self.port = port
        self.image_width = image_width
        self.image_height = image_height
        self.origin = origin # world (x, y, z) where cave (0, 0, 0) gets built in minecraft
        self.render_mode = render_mode

        # reward settings from our proposal (+100 diamond, -100 lava death, -1 per step)
        self.diamond_reward = diamond_reward
        self.lava_penalty = lava_penalty
        self.step_penalty = step_penalty
        self.use_distance_bonus = use_distance_bonus
        self.distance_bonus_weight = distance_bonus_weight

        # gymnasium spaces: 6 discrete actions and a 34-float state vector bounded in [-1, 1]
        self.action_space = spaces.Discrete(len(DiscreteAction))
        self.obs_dim = STATE_DIM
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.obs_dim,), dtype=np.float32
        )

        # internal episode tracking state (kept synced whether we run fast_sim or live craftground)
        self.env = None
        self._grid = self.cave_map.copy_grid()
        self._agent_pos = list(self.cave_map.spawn) # [x, y, z]
        self._agent_yaw = float(self.cave_map.spawn_yaw)
        self._diamonds_collected = 0
        self._total_diamonds = max(1, self.cave_map.total_diamonds)
        self._steps = 0
        self._last_craftground_obs = None
        self._baseline_mined_diamonds = 0

        # only launch the heavy java minecraft client if craftground mode was requested
        if self.mode == "craftground":
            self._init_craftground()

    def _init_craftground(self):
        """ Launch CraftGround 1.21 in peaceful survival mode with our cave commands. """
        # import craftground lazily so fast_sim works on colab without craftground or java
        import craftground
        from craftground import ActionSpaceVersion, InitialEnvironmentConfig
        from craftground.initial_environment_config import DaylightMode, Difficulty, GameMode, WorldType
        from craftground.screen_encoding_modes import ScreenEncodingMode

        ensure_java_21()

        # compile our CaveMapSpec numpy grid into /fill and /setblock commands that run when the world boots
        init_commands = compile_map_to_mc_commands(self.cave_map, origin=self.origin)
        config = (
            InitialEnvironmentConfig(
                image_width=self.image_width,
                image_height=self.image_height,
                gamemode=GameMode.SURVIVAL,
                difficulty=Difficulty.PEACEFUL,
                world_type=WorldType.SUPERFLAT,
                seed="175",
                generate_structures=False,
                bonus_chest=False,
                initial_extra_commands=init_commands,
                # track mined block stats so we still catch mined diamonds even if the item drop falls in lava
                mined_stat_keys=["diamond_ore", "deepslate_diamond_ore", "stone"],
                hud_hidden=False,
                render_distance=6,
                simulation_distance=6,
                request_raycast=True,
                requires_surrounding_blocks=True, # needed so craftground sends back nearby block types
                screen_encoding_mode=ScreenEncodingMode.RAW,
            )
            .set_allow_mob_spawn(False)
            .set_daylight_cycle_mode(DaylightMode.ALWAYS_DAY)
            .freeze_weather(True)
        )

        self.env = craftground.make(
            initial_env_config=config,
            action_space_version=ActionSpaceVersion.V2_MINERL_HUMAN,
            port=self.port,
            mc_version="1.21",
            verbose=False,
        )

    @property
    def state_space_size(self):
        """ Number of discrete states (x, y, z, diamonds_collected) for tabular Q-learning. """
        # similar to taxi-v3 (5*5*5*4 = 500 states):
        # every (x, y, z) cell paired with how many diamonds we've collected so far (0 to total_diamonds)
        return self.width * self.height * self.length * (self._total_diamonds + 1)

    def obs_to_state_id(self, obs=None):
        """ Flatten (x, y, z, diamonds_collected) into an integer state index. """
        # packs 4 coordinates (x, y, z, d) into one unique row index in [0, state_space_size - 1] for a Q-table
        x = int(np.clip(self._agent_pos[0], 0, self.width - 1))
        y = int(np.clip(self._agent_pos[1], 0, self.height - 1))
        z = int(np.clip(self._agent_pos[2], 0, self.length - 1))
        d = int(np.clip(self._diamonds_collected, 0, self._total_diamonds))
        return ((x * self.height + y) * self.length + z) * (self._total_diamonds + 1) + d

    def reset(self, *, seed=None, options=None):
        """ Reset the cave layout and agent position, returning (obs, info). """
        super().reset(seed=seed)

        # restore fresh un-mined cave grid and put agent back at spawn
        self._grid = self.cave_map.copy_grid()
        self._agent_pos = list(self.cave_map.spawn)
        self._agent_yaw = float(self.cave_map.spawn_yaw)
        self._diamonds_collected = 0
        self._total_diamonds = max(1, self.cave_map.total_diamonds)
        self._steps = 0

        if self.mode == "craftground":
            # fast_reset re-runs our /fill and /setblock commands inside the existing server
            # instead of restarting the whole java minecraft process every episode
            rebuild_cmds = compile_map_to_mc_commands(self.cave_map, origin=self.origin)
            cg_obs, _ = self.env.reset(
                seed=seed,
                options={"fast_reset": True, "extra_commands": rebuild_cmds},
            )
            self._last_craftground_obs = cg_obs
            # minecraft's mined_statistics counter persists across fast_reset, so save the starting count
            # at episode start and subtract it later to get diamonds mined in THIS episode
            self._baseline_mined_diamonds = int(
                cg_obs["full"].mined_statistics.get("diamond_ore", 0)
            )
            self._sync_craftground_state(cg_obs)

        return self._get_obs(), self._build_info()

    def step(self, action):
        """ Execute one action and return (obs, reward, terminated, truncated, info). """
        self._steps += 1
        prev_min_dist = self._min_manhattan_dist_to_diamond()

        # compatibility for ryan's craftground_test.py: if someone passes a raw no_op_v2() dict
        # instead of an integer action 0 to 5, forward it straight to craftground and return raw cg_obs (with "pov")
        if isinstance(action, dict) and self.mode == "craftground":
            prev_diamonds = self._diamonds_collected
            cg_obs, _, _, _, _ = self.env.step(action)
            self._last_craftground_obs = cg_obs
            self._sync_craftground_state(cg_obs)
            full = cg_obs["full"]
            in_lava = bool(full.is_in_lava or full.submerged_in_lava)
            is_dead = bool(full.is_dead)
            mined_diamond = self._diamonds_collected > prev_diamonds
            all_diamonds_mined = self._diamonds_collected >= self._total_diamonds
            terminated = bool(in_lava or is_dead or all_diamonds_mined)
            truncated = bool(self._steps >= self.max_steps and not terminated)
            step_reward = self.reward(
                state=self._get_obs(),
                mined_diamond=mined_diamond,
                in_lava=in_lava or is_dead,
                prev_dist=prev_min_dist,
                new_dist=self._min_manhattan_dist_to_diamond(),
            )
            info = self._build_info(mined_diamond, in_lava or is_dead, all_diamonds_mined)
            return cg_obs, float(step_reward), terminated, truncated, info

        # normal RL path: action is an integer in 0 to 5
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action {action}, expected 0 to {self.action_space.n - 1}")
        if self.mode == "craftground":
            obs, mined_diamond, in_lava, is_dead = self._step_craftground(action)
        else:
            obs, mined_diamond, in_lava, is_dead = self._step_fast_sim(action)

        new_min_dist = self._min_manhattan_dist_to_diamond()
        all_diamonds_mined = self._diamonds_collected >= self._total_diamonds

        # terminated = died in lava or collected all diamonds; truncated = hit max_steps timeout
        terminated = bool(in_lava or is_dead or all_diamonds_mined)
        truncated = bool(self._steps >= self.max_steps and not terminated)

        step_reward = self.reward(
            state=obs,
            mined_diamond=mined_diamond,
            in_lava=in_lava or is_dead,
            prev_dist=prev_min_dist,
            new_dist=new_min_dist,
        )
        info = self._build_info(mined_diamond, in_lava or is_dead, all_diamonds_mined)
        return obs, float(step_reward), terminated, truncated, info

    def render(self):
        """ Render either the 3D CraftGround camera POV or a 2D top-down RGB map array. """
        if self.render_mode is None:
            return None

        # in 3d mode, grab the first-person RGB frame directly from craftground
        if self.mode == "craftground" and self._last_craftground_obs is not None:
            return np.asarray(self._last_craftground_obs["rgb"], dtype=np.uint8)

        # in fast_sim mode, draw a simple top-down 2d grid image (32x32 pixels per block so imageio/ffmpeg doesn't complain)
        cell_px = 32
        img = np.zeros((self.length * cell_px, self.width * cell_px, 3), dtype=np.uint8)
        colors = {
            BlockType.AIR: np.array([220, 224, 230], dtype=np.uint8), # light gray floor
            BlockType.STONE: np.array([110, 115, 125], dtype=np.uint8), # dark gray wall
            BlockType.LAVA: np.array([235, 85, 30], dtype=np.uint8), # orange lava
            BlockType.DIAMOND_ORE: np.array([45, 220, 235], dtype=np.uint8), # cyan diamond
            BlockType.BEDROCK: np.array([40, 40, 45], dtype=np.uint8),
        }

        for x in range(self.width):
            for z in range(self.length):
                # check foot level (y=1) first so walls and diamonds show up on top of the stone floor;
                # if y=1 is empty air, check whether the floor block underneath (y=0) is lava
                foot_b = BlockType(self._grid[x, 1, z])
                floor_b = BlockType(self._grid[x, 0, z])
                if foot_b != BlockType.AIR:
                    shown = foot_b
                elif floor_b == BlockType.LAVA:
                    shown = BlockType.LAVA
                else:
                    shown = BlockType.AIR

                z0, z1 = z * cell_px, (z + 1) * cell_px
                x0, x1 = x * cell_px, (x + 1) * cell_px
                img[z0:z1, x0:x1] = colors.get(shown, colors[BlockType.STONE])
                # draw thin 1px border lines on top and left of each cell
                img[z0, x0:x1] = [180, 185, 190]
                img[z0:z1, x0] = [180, 185, 190]

        # draw agent on top as a green square
        ax, _, az = self._agent_pos
        pad = 5
        img[
            az * cell_px + pad : (az + 1) * cell_px - pad,
            ax * cell_px + pad : (ax + 1) * cell_px - pad,
        ] = [40, 200, 75]
        return img

    def close(self):
        """ Shut down the underlying CraftGround process if running. """
        if self.env is not None:
            self.env.close()
            self.env = None

    def reward(self, state, mined_diamond=False, in_lava=False, prev_dist=None, new_dist=None):
        """ Compute immediate scalar reward (+diamond, -lava, -step, optional distance shaping). """
        # default: -1 per step to encourage shortest path, -100 for lava, +100 per diamond
        r = float(self.step_penalty)
        if in_lava:
            r += float(self.lava_penalty)
        if mined_diamond:
            r += float(self.diamond_reward)

        # optional shaping reward for getting closer to nearest diamond (off by default because kinda cheating)
        if (
            self.use_distance_bonus
            and not in_lava
            and not mined_diamond
            and prev_dist is not None
            and new_dist is not None
        ):
            r += float(self.distance_bonus_weight * (prev_dist - new_dist))
        return r

    def _facing_delta(self):
        # convert agent's continuous yaw angle (degrees) into the nearest cardinal grid step (dx, dz)
        yaw = ((self._agent_yaw + 180.0) % 360.0) - 180.0
        if -45.0 <= yaw < 45.0:
            return (0, 1) # south (+z)
        if 45.0 <= yaw < 135.0:
            return (-1, 0) # west (-x)
        if -135.0 <= yaw < -45.0:
            return (1, 0) # east (+x)
        return (0, -1) # north (-z)

    def _is_inside(self, x, y, z):
        return 0 <= x < self.width and 0 <= y < self.height and 0 <= z < self.length

    def _get_block(self, x, y, z):
        # treat anything outside [0 to width-1, 0 to height-1, 0 to length-1] as solid unbreakable bedrock
        if not self._is_inside(x, y, z):
            return BlockType.BEDROCK
        return BlockType(self._grid[x, y, z])

    def _step_fast_sim(self, action):
        """ Step the NumPy cave grid simulator for one discrete action. """
        x, y, z = self._agent_pos
        mined_diamond = False

        if action in CARDINAL_DELTAS:
            # rotate to face that cardinal direction and move 1 cell if both feet (y) and head (y+1) are clear
            dx, dz, target_yaw = CARDINAL_DELTAS[action]
            self._agent_yaw = target_yaw
            nx, nz = x + dx, z + dz
            foot_block = self._get_block(nx, y, nz)
            head_block = self._get_block(nx, y + 1, nz)
            # note: walking over a lava pit has air at y=1 and lava at y=0, so agent moves onto (nx, nz) and falls in
            if foot_block in (BlockType.AIR, BlockType.LAVA) and head_block == BlockType.AIR:
                x, z = nx, nz

        elif action == int(DiscreteAction.JUMP):
            dx, dz = self._facing_delta()
            nx, nz = x + dx, z + dz
            # climb up onto a 1-block-high stone ledge if the 2 blocks above that ledge are clear air
            if (
                self._get_block(nx, y, nz) == BlockType.STONE
                and self._get_block(nx, y + 1, nz) == BlockType.AIR
                and self._get_block(nx, y + 2, nz) == BlockType.AIR
            ):
                x, y, z = nx, y + 1, nz
            # otherwise if flat ground ahead is clear, hop forward 1 cell
            elif (
                self._get_block(nx, y, nz) in (BlockType.AIR, BlockType.LAVA)
                and self._get_block(nx, y + 1, nz) == BlockType.AIR
            ):
                x, z = nx, nz

        elif action == int(DiscreteAction.MINE):
            # mine the column directly in front of the agent (both foot level y and head level y+1)
            # bedrock is ignored so the agent can never break out of the boundary walls
            dx, dz = self._facing_delta()
            tx, tz = x + dx, z + dz
            for ty in (y, y + 1):
                target = self._get_block(tx, ty, tz)
                if target == BlockType.DIAMOND_ORE:
                    self._grid[tx, ty, tz] = BlockType.AIR
                    self._diamonds_collected += 1
                    mined_diamond = True
                elif target == BlockType.STONE:
                    self._grid[tx, ty, tz] = BlockType.AIR

            # walk forward onto the mined spot if it's now clear and has solid stone floor under it
            # (prevents auto-stepping into lava if there was lava hiding underneath)
            if (
                self._get_block(tx, y, tz) == BlockType.AIR
                and self._get_block(tx, y + 1, tz) == BlockType.AIR
                and self._get_block(tx, max(0, y - 1), tz) == BlockType.STONE
            ):
                x, z = tx, tz

        # basic gravity: drop down if the agent walked off a 1-block ledge into air
        while y > 1 and self._get_block(x, y - 1, z) == BlockType.AIR:
            y -= 1

        self._agent_pos = [x, y, z]
        # agent dies in lava if standing on a y=0 lava floor tile or inside a lava block
        in_lava = (
            self._get_block(x, max(0, y - 1), z) == BlockType.LAVA
            or self._get_block(x, y, z) == BlockType.LAVA
        )
        return self._get_obs(), mined_diamond, in_lava, in_lava

    def _get_obs(self):
        """ Build the 34-float observation vector: norm (x,y,z), sin/cos yaw, 3x3x3 blocks, diamond ratios. """
        # normalized position coords in [0, 1]
        x, y, z = self._agent_pos
        norm_x = float(np.clip(x / max(1, self.width - 1), 0.0, 1.0))
        norm_y = float(np.clip(y / max(1, self.height - 1), 0.0, 1.0))
        norm_z = float(np.clip(z / max(1, self.length - 1), 0.0, 1.0))

        # sin(yaw) and cos(yaw) in [-1, 1] (avoids wrap-around jump between -180 and +180)
        yaw_rad = math.radians(self._agent_yaw)

        # 3x3x3 local block cube centered at agent's feet (dx, dy, dz each in -1, 0, +1)
        # divided by 4.0 (BlockType.BEDROCK) so block IDs 0 to 4 scale cleanly into [0.0, 1.0]
        local_blocks = [
            float(self._get_block(x + dx, y + dy, z + dz)) / float(BlockType.BEDROCK)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
        ]

        # fraction of diamonds collected and fraction still remaining
        collected_ratio = min(1.0, self._diamonds_collected / float(self._total_diamonds))
        remaining_ratio = max(0.0, 1.0 - collected_ratio)
        return np.array(
            [
                norm_x,
                norm_y,
                norm_z,
                math.sin(yaw_rad),
                math.cos(yaw_rad),
                *local_blocks,
                collected_ratio,
                remaining_ratio,
            ],
            dtype=np.float32,
        )

    def _step_craftground(self, action):
        """ Translate one discrete action into multi-tick CraftGround controls. """
        from craftground.environment.action_space import no_op_v2

        # in actual 3d minecraft, actions take multiple game ticks (1 tick = 0.05s):
        # walking 1 block takes ~4 ticks, and breaking stone/diamond_ore with an iron pickaxe takes ~25-30 ticks
        prev_diamonds = self._diamonds_collected

        if action in CARDINAL_DELTAS:
            # snap yaw to exact cardinal angle (pitch=0) so movement stays aligned with the block grid
            _, _, target_yaw = CARDINAL_DELTAS[action]
            self.env.add_command(f"tp @p ~ ~ ~ {target_yaw} 0.0")
            for _ in range(4):
                act_dict = no_op_v2()
                act_dict["forward"] = True
                cg_obs, _, _, _, _ = self.env.step(act_dict)
        elif action == int(DiscreteAction.JUMP):
            for _ in range(4):
                act_dict = no_op_v2()
                act_dict["forward"] = True
                act_dict["jump"] = True
                cg_obs, _, _, _, _ = self.env.step(act_dict)
        elif action == int(DiscreteAction.MINE):
            # player camera eyes sit at y + 1.62 (head height y+1).
            # so if there's a wall block at head level (y+1), look straight ahead (pitch=0) and hold attack 25 ticks.
            x, y, z = self._agent_pos
            dx, dz = self._facing_delta()
            tx, tz = x + dx, z + dz
            if self._get_block(tx, y + 1, tz) not in (BlockType.AIR, BlockType.BEDROCK):
                self.env.add_command("tp @p ~ ~ ~ ~ 0.0")
                for _ in range(25):
                    act_dict = no_op_v2()
                    act_dict["attack"] = True
                    cg_obs, _, _, _, _ = self.env.step(act_dict)

            # tilt camera down 45 degrees so crosshair hits the foot-level block (y=1) where diamond_ore sits,
            # then hold attack for 30 ticks (~1.5s) to break it with the iron pickaxe
            self.env.add_command("tp @p ~ ~ ~ ~ 45.0")
            for _ in range(30):
                act_dict = no_op_v2()
                act_dict["attack"] = True
                cg_obs, _, _, _, _ = self.env.step(act_dict)

            # level camera back to pitch=0 and step forward to grab the dropped item if the floor ahead is safe stone
            self.env.add_command("tp @p ~ ~ ~ ~ 0.0")
            if self._get_block(tx, max(0, y - 1), tz) == BlockType.STONE:
                for _ in range(4):
                    act_dict = no_op_v2()
                    act_dict["forward"] = True
                    cg_obs, _, _, _, _ = self.env.step(act_dict)
        else:
            cg_obs, _, _, _, _ = self.env.step(no_op_v2())

        self._last_craftground_obs = cg_obs
        self._sync_craftground_state(cg_obs)
        full = cg_obs["full"]
        in_lava = bool(full.is_in_lava or full.submerged_in_lava)
        is_dead = bool(full.is_dead)
        mined_diamond = self._diamonds_collected > prev_diamonds
        return self._get_obs(), mined_diamond, in_lava, is_dead

    def _sync_craftground_state(self, cg_obs):
        """ Sync position, yaw, nearby blocks, and diamond count from CraftGround observations. """
        full = cg_obs["full"]
        ox, oy, oz = self.origin

        # subtract cave world origin (ox, oy, oz) to convert minecraft world coords back into local grid (x, y, z)
        self._agent_pos = [
            int(np.clip(math.floor(float(full.x) - ox), 0, self.width - 1)),
            int(np.clip(math.floor(float(full.y) - oy), 0, self.height - 1)),
            int(np.clip(math.floor(float(full.z) - oz), 0, self.length - 1)),
        ]
        self._agent_yaw = float(full.yaw)

        # update our local _grid with craftground's surrounding_blocks so broken stone/diamond turns to AIR
        for binfo in full.surrounding_blocks:
            gx, gy, gz = binfo.x - ox, binfo.y - oy, binfo.z - oz
            if self._is_inside(gx, gy, gz):
                self._grid[gx, gy, gz] = translation_key_to_block_type(binfo.translation_key)

        # check both inventory items and mined_statistics for collected diamonds
        inv_diamonds = sum(
            int(item.count)
            for item in full.inventory
            if "diamond" in item.translation_key and "pickaxe" not in item.translation_key
        )
        stat_diamonds = max(
            0, int(full.mined_statistics.get("diamond_ore", 0)) - self._baseline_mined_diamonds
        )
        self._diamonds_collected = max(inv_diamonds, stat_diamonds)

    def _min_manhattan_dist_to_diamond(self):
        # L1 grid distance |dx| + |dy| + |dz| to closest un-mined diamond (used only if use_distance_bonus=True)
        diamond_coords = np.argwhere(self._grid == BlockType.DIAMOND_ORE)
        if len(diamond_coords) == 0:
            return None
        ax, ay, az = self._agent_pos
        dists = (
            np.abs(diamond_coords[:, 0] - ax)
            + np.abs(diamond_coords[:, 1] - ay)
            + np.abs(diamond_coords[:, 2] - az)
        )
        return float(np.min(dists))

    def _build_info(self, mined_diamond=False, in_lava=False, all_diamonds_mined=False):
        return {
            "state_id": self.obs_to_state_id(),
            "pos": tuple(self._agent_pos),
            "yaw": self._agent_yaw,
            "steps": self._steps,
            "diamonds_collected": self._diamonds_collected,
            "diamonds_remaining": max(0, self._total_diamonds - self._diamonds_collected),
            "mined_diamond": mined_diamond,
            "in_lava": in_lava,
            "is_success": bool(all_diamonds_mined and not in_lava),
            "all_diamonds_mined": all_diamonds_mined,
        }
