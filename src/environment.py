# Gymnasium wrapper (MCEnv) connecting our cave maps in cave_maps.py and procedural_caves.py to RL agents
# Supports two runtime backends:
# - fast_sim: pure numpy 3d grid so training and debugging run fast
# - craftground: boots actual 3d minecraft 1.21 offline with the same cave layout for visual testing / videos
# Supports two action modes (cardinal 6-action and egocentric 5-action) and three obs modes
# (legacy 34-float vector, voxel_5x5x5 dict, and voxel_7x5x7 dict).

from enum import IntEnum
import inspect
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
from src.procedural_caves import (
    TRAIN_SEED_END,
    TRAIN_SEED_START,
    sample_procedural_cave,
)


class DiscreteAction(IntEnum):
    """ Cardinal discrete actions for our 3D cave agent (default mode). """
    MOVE_NORTH = 0 # -z (yaw = 180)
    MOVE_SOUTH = 1 # +z (yaw = 0)
    MOVE_EAST = 2 # +x (yaw = -90)
    MOVE_WEST = 3 # -x (yaw = 90)
    JUMP = 4 # jump forward 1 block in current facing direction
    MINE = 5 # mine block in front with iron pickaxe + step forward onto cleared tile


class EgocentricAction(IntEnum):
    """ Heading-relative discrete actions for rotational invariance and smooth 3D turning. """
    TURN_LEFT = 0 # rotate yaw -90 degrees in place
    TURN_RIGHT = 1 # rotate yaw +90 degrees in place
    MOVE_FORWARD = 2 # move 1 block forward in current facing direction
    JUMP_FORWARD = 3 # climb 1-block ledge or hop forward in current facing direction
    MINE_FRONT = 4 # mine foot and head block in front without auto-stepping forward


ACTION_NAMES = {
    int(DiscreteAction.MOVE_NORTH): "Move North (-Z)",
    int(DiscreteAction.MOVE_SOUTH): "Move South (+Z)",
    int(DiscreteAction.MOVE_EAST): "Move East (+X)",
    int(DiscreteAction.MOVE_WEST): "Move West (-X)",
    int(DiscreteAction.JUMP): "Jump Forward",
    int(DiscreteAction.MINE): "Mine (Iron Pickaxe)",
}

EGO_ACTION_NAMES = {
    int(EgocentricAction.TURN_LEFT): "Turn Left 90",
    int(EgocentricAction.TURN_RIGHT): "Turn Right 90",
    int(EgocentricAction.MOVE_FORWARD): "Move Forward",
    int(EgocentricAction.JUMP_FORWARD): "Jump Forward",
    int(EgocentricAction.MINE_FRONT): "Mine Front",
}

ACTION_SPACE_SIZE = len(ACTION_NAMES)
# 34 features total: 3 norm (x,y,z) + 2 (sin/cos yaw) + 27 (3x3x3 nearby blocks) + 2 (diamond progress)
STATE_DIM = 34
# 5 vertical levels (dy in -2 to +2) x 6 binary channels (air, stone, lava, diamond, bedrock, visited)
VOXEL_LEVELS = 5
VOXEL_CHANNELS = 6
VOXEL_TOTAL_CHANNELS = VOXEL_LEVELS * VOXEL_CHANNELS
SCALAR_DIM = 6

# map the 4 cardinal move actions to (dx, dz, minecraft_yaw_degrees)
# in minecraft coordinates: south is +z (yaw 0), north is -z (yaw 180), east is +x (yaw -90), west is -x (yaw 90)
CARDINAL_DELTAS = {
    int(DiscreteAction.MOVE_NORTH): (0, -1, 180.0),
    int(DiscreteAction.MOVE_SOUTH): (0, 1, 0.0),
    int(DiscreteAction.MOVE_EAST): (1, 0, -90.0),
    int(DiscreteAction.MOVE_WEST): (-1, 0, 90.0),
}

# padding radius around _grid for fast numpy slicing (covers up to 7x5x7 windows)
GRID_PAD = 3


def _wrap_yaw(yaw):
    """ Wrap a Minecraft yaw angle cleanly into (-180.0, 180.0]. """
    wrapped = ((float(yaw) + 180.0) % 360.0) - 180.0
    if wrapped <= -180.0:
        return 180.0
    return wrapped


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
        action_mode="cardinal",
        obs_mode="legacy",
        turn_penalty=-0.2,
        explore_bonus=0.0,
        cave_map=None,
        cave_generator=None,
        procedural_tier=None,
        procedural_seed_range=(TRAIN_SEED_START, TRAIN_SEED_END),
        record_frames=False,
    ):
        super().__init__()

        self.action_mode = action_mode.lower()
        if self.action_mode not in ("cardinal", "egocentric"):
            raise ValueError(f"Unknown action_mode {action_mode!r}, expected 'cardinal' or 'egocentric'")

        self.obs_mode = obs_mode.lower()
        if self.obs_mode not in ("legacy", "voxel_5x5x5", "voxel_7x5x7"):
            raise ValueError(
                f"Unknown obs_mode {obs_mode!r}, expected 'legacy', 'voxel_5x5x5', or 'voxel_7x5x7'"
            )

        self.map_name = map_name
        self.cave_generator = cave_generator
        self.procedural_tier = procedural_tier
        self.procedural_seed_range = (int(procedural_seed_range[0]), int(procedural_seed_range[1]))
        self._current_cave_seed = None

        # load initial cave map from explicit CaveMapSpec, procedural generator, or named starter map
        if cave_map is not None:
            initial_cave = cave_map
        elif self.cave_generator is not None:
            initial_cave = self._call_cave_generator(self.procedural_seed_range[0])
        elif self.procedural_tier is not None:
            self._current_cave_seed = self.procedural_seed_range[0]
            initial_cave = sample_procedural_cave(
                tier=self.procedural_tier, seed=self._current_cave_seed
            )
        else:
            initial_cave = get_cave_map(map_name)

        self.mode = mode.lower()
        self.max_steps = int(max_steps)
        self.port = port
        self.image_width = image_width
        self.image_height = image_height
        self.origin = origin # world (x, y, z) where cave (0, 0, 0) gets built in minecraft
        self.render_mode = render_mode
        self.record_frames = bool(record_frames)

        # reward settings (+100 diamond, -100 lava death, -1 per move/mine, smaller turn cost in egocentric)
        self.diamond_reward = float(diamond_reward)
        self.lava_penalty = float(lava_penalty)
        self.step_penalty = float(step_penalty)
        self.turn_penalty = float(turn_penalty)
        self.explore_bonus = float(explore_bonus)
        self.use_distance_bonus = bool(use_distance_bonus)
        self.distance_bonus_weight = float(distance_bonus_weight)

        # configure action space based on action_mode
        if self.action_mode == "egocentric":
            self._n_actions = len(EgocentricAction)
            self.action_names = EGO_ACTION_NAMES
        else:
            self._n_actions = len(DiscreteAction)
            self.action_names = ACTION_NAMES
        self.action_space = spaces.Discrete(self._n_actions)

        # configure observation space based on obs_mode
        if self.obs_mode == "legacy":
            self._voxel_radius = 1
            self.obs_dim = STATE_DIM
            self.observation_space = spaces.Box(
                low=-1.0, high=1.0, shape=(self.obs_dim,), dtype=np.float32
            )
        else:
            self._voxel_radius = 2 if self.obs_mode == "voxel_5x5x5" else 3
            horiz = 2 * self._voxel_radius + 1
            self.obs_dim = (VOXEL_TOTAL_CHANNELS, horiz, horiz)
            self.observation_space = spaces.Dict(
                {
                    "voxels": spaces.Box(
                        low=0.0,
                        high=1.0,
                        shape=(VOXEL_TOTAL_CHANNELS, horiz, horiz),
                        dtype=np.float32,
                    ),
                    "scalars": spaces.Box(
                        low=-1.0,
                        high=1.0,
                        shape=(SCALAR_DIM,),
                        dtype=np.float32,
                    ),
                }
            )

        # internal episode tracking state (kept synced whether we run fast_sim or live craftground)
        self.env = None
        self._last_craftground_obs = None
        self._baseline_mined_diamonds = 0
        self.recorded_frames = []
        self._step_frames = []
        self._load_cave_map(initial_cave)

        # only launch the heavy java minecraft client if craftground mode was requested
        if self.mode == "craftground":
            self._init_craftground()

    def _call_cave_generator(self, seed_val):
        """ Invoke a user-supplied cave_generator whether it accepts (seed) or zero arguments. """
        params = inspect.signature(self.cave_generator).parameters
        if len(params) == 0:
            return self.cave_generator()
        return self.cave_generator(seed_val)

    def _load_cave_map(self, cave_map):
        """ Install a CaveMapSpec and allocate pre-padded grid and visited views. """
        self.cave_map = cave_map
        self.width = int(cave_map.width)
        self.length = int(cave_map.length)
        self.height = int(cave_map.height)

        pad = GRID_PAD
        # _grid is a direct slice view into _padded_grid so edits stay automatically synced
        self._padded_grid = np.full(
            (self.width + 2 * pad, self.height + 2 * pad, self.length + 2 * pad),
            int(BlockType.BEDROCK),
            dtype=np.int32,
        )
        self._grid = self._padded_grid[
            pad : pad + self.width,
            pad : pad + self.height,
            pad : pad + self.length,
        ]
        self._grid[:] = cave_map.grid

        # _visited is a slice view into _padded_visited so local window slicing stays zero-copy
        self._padded_visited = np.zeros(
            (self.width + 2 * pad, self.height + 2 * pad, self.length + 2 * pad),
            dtype=np.float32,
        )
        self._visited = self._padded_visited[
            pad : pad + self.width,
            pad : pad + self.height,
            pad : pad + self.length,
        ]

        self._agent_pos = [int(v) for v in cave_map.spawn]
        self._agent_yaw = _wrap_yaw(cave_map.spawn_yaw)
        self._diamonds_collected = 0
        self._total_diamonds = max(1, int(cave_map.total_diamonds))
        self._steps = 0
        self._visited_count = 0
        self._mark_visited(*self._agent_pos)

    def _mark_visited(self, x, y, z):
        """ Mark (x, y, z) as visited and return True if this cell is newly visited. """
        if 0 <= x < self.width and 0 <= y < self.height and 0 <= z < self.length:
            if self._visited[x, y, z] == 0.0:
                self._visited[x, y, z] = 1.0
                self._visited_count += 1
                return True
        return False

    def get_recorded_frames(self):
        """ Return a shallow list copy of tick-by-tick RGB frames recorded since last reset. """
        return list(self.recorded_frames)

    def clear_recorded_frames(self):
        """ Clear stored tick-by-tick RGB frames. """
        self.recorded_frames.clear()
        self._step_frames.clear()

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
        # every (x, y, z) cell paired with how many diamonds we've collected so far (0 to total_diamonds)
        return self.width * self.height * self.length * (self._total_diamonds + 1)

    def obs_to_state_id(self, obs=None):
        """ Flatten (x, y, z, diamonds_collected) into an integer state index. """
        # packs 4 coordinates (x, y, z, d) into one unique row index in [0, state_space_size - 1]
        x = max(0, min(self.width - 1, int(self._agent_pos[0])))
        y = max(0, min(self.height - 1, int(self._agent_pos[1])))
        z = max(0, min(self.length - 1, int(self._agent_pos[2])))
        d = max(0, min(self._total_diamonds, int(self._diamonds_collected)))
        return ((x * self.height + y) * self.length + z) * (self._total_diamonds + 1) + d

    def reset(self, *, seed=None, options=None):
        """ Reset the cave layout and agent position, returning (obs, info). """
        super().reset(seed=seed)

        opts = options or {}
        if "cave_map" in opts and opts["cave_map"] is not None:
            next_cave = opts["cave_map"]
            self._current_cave_seed = opts.get("cave_seed", None)
        elif "cave_seed" in opts and self.procedural_tier is not None:
            self._current_cave_seed = int(opts["cave_seed"])
            next_cave = sample_procedural_cave(
                tier=self.procedural_tier, seed=self._current_cave_seed
            )
        elif self.cave_generator is not None:
            low, high = self.procedural_seed_range
            self._current_cave_seed = int(self.np_random.integers(low, high))
            next_cave = self._call_cave_generator(self._current_cave_seed)
        elif self.procedural_tier is not None:
            low, high = self.procedural_seed_range
            self._current_cave_seed = int(self.np_random.integers(low, high))
            next_cave = sample_procedural_cave(
                tier=self.procedural_tier, seed=self._current_cave_seed
            )
        else:
            next_cave = self.cave_map

        self._load_cave_map(next_cave)
        self.recorded_frames = []
        self._step_frames = []

        if self.mode == "craftground":
            from craftground.environment.action_space import no_op_v2

            # fast_reset re-runs our /fill and /setblock commands inside the existing server
            # instead of restarting the whole java minecraft process every episode
            rebuild_cmds = compile_map_to_mc_commands(self.cave_map, origin=self.origin)
            cg_obs, _ = self.env.reset(
                seed=seed,
                options={"fast_reset": True, "extra_commands": rebuild_cmds},
            )
            # settle up to 3 ticks so spawn tp, night vision, and is_on_ground finish cleanly
            for _ in range(3):
                cg_obs, _, _, _, _ = self.env.step(no_op_v2())
                if cg_obs["full"].is_on_ground:
                    break
            self._last_craftground_obs = cg_obs
            # minecraft's mined_statistics counter persists across fast_reset, so save the starting count
            # at episode start and subtract it later to get diamonds mined in THIS episode
            self._baseline_mined_diamonds = int(
                cg_obs["full"].mined_statistics.get("diamond_ore", 0)
            )
            self._sync_craftground_state(cg_obs)
            self._mark_visited(*self._agent_pos)
            if self.record_frames and cg_obs.get("rgb") is not None:
                self.recorded_frames.append(np.asarray(cg_obs["rgb"], dtype=np.uint8))
        elif self.record_frames:
            frame = self.render()
            if frame is not None:
                self.recorded_frames.append(frame)

        return self._get_obs(), self._build_info()

    def step(self, action):
        """ Execute one action and return (obs, reward, terminated, truncated, info). """
        self._steps += 1
        prev_min_dist = self._min_manhattan_dist_to_diamond() if self.use_distance_bonus else None

        # compatibility for raw craftground test scripts passing a no_op_v2() dict directly
        if isinstance(action, dict) and self.mode == "craftground":
            self._step_frames = []
            prev_diamonds = self._diamonds_collected
            cg_obs = self._cg_tick(action)
            self._sync_craftground_state(cg_obs)
            full = cg_obs["full"]
            in_lava = bool(full.is_in_lava or full.submerged_in_lava)
            is_dead = bool(full.is_dead)
            new_cell = False if (in_lava or is_dead) else self._mark_visited(*self._agent_pos)
            mined_diamond = self._diamonds_collected > prev_diamonds
            all_diamonds_mined = self._diamonds_collected >= self._total_diamonds
            terminated = bool(in_lava or is_dead or all_diamonds_mined)
            truncated = bool(self._steps >= self.max_steps and not terminated)
            new_min_dist = self._min_manhattan_dist_to_diamond() if self.use_distance_bonus else None
            step_reward = self.reward(
                state=self._get_obs(),
                mined_diamond=mined_diamond,
                in_lava=in_lava or is_dead,
                prev_dist=prev_min_dist,
                new_dist=new_min_dist,
                is_turn=False,
                new_cell=new_cell,
            )
            info = self._build_info(
                mined_diamond, in_lava or is_dead, all_diamonds_mined, new_cell=new_cell
            )
            return cg_obs, float(step_reward), terminated, truncated, info

        # normal RL path: action is an integer in 0 to n_actions - 1
        action = int(action)
        if action < 0 or action >= self._n_actions:
            raise ValueError(f"invalid action {action}, expected 0 to {self._n_actions - 1}")

        if self.mode == "craftground":
            obs, mined_diamond, in_lava, is_dead, is_turn, new_cell = self._step_craftground(action)
        else:
            obs, mined_diamond, in_lava, is_dead, is_turn, new_cell = self._step_fast_sim(action)

        new_min_dist = self._min_manhattan_dist_to_diamond() if self.use_distance_bonus else None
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
            is_turn=is_turn,
            new_cell=new_cell,
        )
        info = self._build_info(
            mined_diamond, in_lava or is_dead, all_diamonds_mined, new_cell=new_cell
        )
        return obs, float(step_reward), terminated, truncated, info

    def render(self):
        """ Render either the 3D CraftGround camera POV or a multi-elevation top-down 2D RGB map. """
        if self.render_mode is None:
            return None

        # in 3d mode, grab the first-person RGB frame directly from craftground
        if self.mode == "craftground" and self._last_craftground_obs is not None:
            return np.asarray(self._last_craftground_obs["rgb"], dtype=np.uint8)

        return self.render_minimap()

    def render_minimap(self, cell_px=32):
        """ Render a top-down multi-elevation 2D RGB minimap showing ledges, lava, diamonds, and facing arrow. """
        img = np.zeros((self.length * cell_px, self.width * cell_px, 3), dtype=np.uint8)
        elev_grid = np.full((self.width, self.length), -1, dtype=np.int32)
        grid = self._grid
        h = self.height

        # color palette: brighter floor tones for higher walkable terraces so 3d ledges pop clearly
        floor_palette = (
            np.array([168, 176, 188], dtype=np.uint8), # y=0 floor (walkable y=1)
            np.array([202, 210, 222], dtype=np.uint8), # y=1 terrace (walkable y=2)
            np.array([230, 236, 245], dtype=np.uint8), # y=2 upper terrace (walkable y=3)
            np.array([245, 248, 252], dtype=np.uint8), # y>=3 high terrace
        )
        wall_color = np.array([94, 100, 112], dtype=np.uint8)
        bedrock_color = np.array([50, 52, 60], dtype=np.uint8)
        lava_color = np.array([235, 82, 26], dtype=np.uint8)
        lava_core = np.array([255, 168, 45], dtype=np.uint8)
        diamond_color = np.array([42, 222, 238], dtype=np.uint8)
        diamond_sparkle = np.array([212, 252, 255], dtype=np.uint8)
        visited_tint = np.array([120, 195, 235], dtype=np.float32)

        # pass 1: classify each column and determine walkable elevation
        cell_kind = np.zeros((self.width, self.length), dtype=np.int32) # 0=floor, 1=wall, 2=lava, 3=diamond, 4=bedrock
        for x in range(self.width):
            for z in range(self.length):
                col = grid[x, :, z]
                has_diamond = False
                top_non_air = -1
                top_block = 0
                for y in range(h - 1, -1, -1):
                    bv = int(col[y])
                    if bv == int(BlockType.DIAMOND_ORE):
                        has_diamond = True
                    if top_non_air == -1 and bv != int(BlockType.AIR):
                        top_non_air = y
                        top_block = bv

                if has_diamond:
                    cell_kind[x, z] = 3
                    # track elevation under diamond for shading consistency
                    for y in range(h - 2, -1, -1):
                        if int(col[y]) == int(BlockType.DIAMOND_ORE):
                            elev_grid[x, z] = max(0, y - 1)
                            break
                elif top_block == int(BlockType.LAVA):
                    cell_kind[x, z] = 2
                    elev_grid[x, z] = top_non_air
                else:
                    # find highest solid-supported walkable floor (ignore floating ceiling arches)
                    walk_y = -1
                    for y in range(h - 3, -1, -1):
                        supported = (y == 0) or (
                            int(col[y - 1]) in (int(BlockType.STONE), int(BlockType.BEDROCK))
                        )
                        if (
                            supported
                            and int(col[y]) in (int(BlockType.STONE), int(BlockType.BEDROCK))
                            and int(col[y + 1]) == int(BlockType.AIR)
                            and int(col[y + 2]) == int(BlockType.AIR)
                        ):
                            walk_y = y
                            break
                    if walk_y >= 0:
                        elev_grid[x, z] = walk_y
                        if int(col[walk_y]) == int(BlockType.BEDROCK):
                            cell_kind[x, z] = 4
                        else:
                            cell_kind[x, z] = 0
                    else:
                        cell_kind[x, z] = 4 if top_block == int(BlockType.BEDROCK) else 1
                        elev_grid[x, z] = h

        # pass 2: paint cells, subtle visited shading, and crisp ledge drop shadows
        for x in range(self.width):
            for z in range(self.length):
                z0, z1 = z * cell_px, (z + 1) * cell_px
                x0, x1 = x * cell_px, (x + 1) * cell_px
                kind = int(cell_kind[x, z])
                ev = int(elev_grid[x, z])

                if kind == 3:
                    img[z0:z1, x0:x1] = diamond_color
                    p = max(4, cell_px // 4)
                    img[z0 + p : z1 - p, x0 + p : x1 - p] = diamond_sparkle
                elif kind == 2:
                    img[z0:z1, x0:x1] = lava_color
                    p = max(4, cell_px // 4)
                    img[z0 + p : z1 - p, x0 + p : x1 - p] = lava_core
                elif kind == 1:
                    img[z0:z1, x0:x1] = wall_color
                elif kind == 4:
                    img[z0:z1, x0:x1] = bedrock_color
                else:
                    base = floor_palette[min(max(0, ev), len(floor_palette) - 1)]
                    if np.any(self._visited[x, :, z] > 0.0):
                        blended = (0.82 * base.astype(np.float32) + 0.18 * visited_tint).astype(np.uint8)
                        img[z0:z1, x0:x1] = blended
                    else:
                        img[z0:z1, x0:x1] = base

                # thin 1px cell gridlines
                img[z0, x0:x1] = [148, 154, 164]
                img[z0:z1, x0] = [148, 154, 164]

                # draw darker 2px cliff rim on edges dropping down to a lower walkable level
                if kind in (0, 4) and cell_px >= 8:
                    rim = [78, 84, 96]
                    if x > 0 and cell_kind[x - 1, z] in (0, 2, 4) and elev_grid[x - 1, z] < ev:
                        img[z0:z1, x0 : x0 + 2] = rim
                    if x + 1 < self.width and cell_kind[x + 1, z] in (0, 2, 4) and elev_grid[x + 1, z] < ev:
                        img[z0:z1, x1 - 2 : x1] = rim
                    if z > 0 and cell_kind[x, z - 1] in (0, 2, 4) and elev_grid[x, z - 1] < ev:
                        img[z0 : z0 + 2, x0:x1] = rim
                    if z + 1 < self.length and cell_kind[x, z + 1] in (0, 2, 4) and elev_grid[x, z + 1] < ev:
                        img[z1 - 2 : z1, x0:x1] = rim

        # draw agent body (green square with dark outline) and bright yellow facing indicator
        ax, _, az = self._agent_pos
        ax = max(0, min(self.width - 1, ax))
        az = max(0, min(self.length - 1, az))
        pad = max(3, cell_px // 6)
        az0, az1 = az * cell_px + pad, (az + 1) * cell_px - pad
        ax0, ax1 = ax * cell_px + pad, (ax + 1) * cell_px - pad
        img[az0:az1, ax0:ax1] = [18, 115, 42]
        if az1 - az0 > 4 and ax1 - ax0 > 4:
            img[az0 + 2 : az1 - 2, ax0 + 2 : ax1 - 2] = [40, 205, 78]

        # facing arrow tip along (dx, dz) so heading is obvious in top-down view
        dx, dz = self._facing_delta()
        cz = (az0 + az1) // 2
        cx = (ax0 + ax1) // 2
        tip = max(2, cell_px // 8)
        arrow_color = [255, 245, 120]
        if dz > 0: # south (+z, down)
            img[az1 - tip - 2 : az1, cx - tip : cx + tip + 1] = arrow_color
        elif dz < 0: # north (-z, up)
            img[az0 : az0 + tip + 2, cx - tip : cx + tip + 1] = arrow_color
        elif dx > 0: # east (+x, right)
            img[cz - tip : cz + tip + 1, ax1 - tip - 2 : ax1] = arrow_color
        else: # west (-x, left)
            img[cz - tip : cz + tip + 1, ax0 : ax0 + tip + 2] = arrow_color

        return img

    def close(self):
        """ Shut down the underlying CraftGround process if running. """
        if self.env is not None:
            self.env.close()
            self.env = None

    def reward(
        self,
        state,
        mined_diamond=False,
        in_lava=False,
        prev_dist=None,
        new_dist=None,
        is_turn=False,
        new_cell=False,
    ):
        """ Compute immediate scalar reward (+diamond, -lava, step/turn cost, optional exploration bonus). """
        r = self.turn_penalty if is_turn else self.step_penalty
        if in_lava:
            r += self.lava_penalty
        if mined_diamond:
            r += self.diamond_reward
        if new_cell and not in_lava and self.explore_bonus != 0.0:
            r += self.explore_bonus

        # optional shaping reward for getting closer to nearest diamond (off by default)
        if (
            self.use_distance_bonus
            and not in_lava
            and not mined_diamond
            and prev_dist is not None
            and new_dist is not None
        ):
            r += self.distance_bonus_weight * (prev_dist - new_dist)
        return r

    def _facing_delta(self):
        """ Convert agent's continuous yaw angle (degrees) into the nearest cardinal step (dx, dz). """
        yaw = ((self._agent_yaw + 180.0) % 360.0) - 180.0
        if -45.0 <= yaw < 45.0:
            return (0, 1) # south (+z)
        if 45.0 <= yaw < 135.0:
            return (-1, 0) # west (-x)
        if -135.0 <= yaw < -45.0:
            return (1, 0) # east (+x)
        return (0, -1) # north (-z)

    def _nearest_cardinal_yaw(self):
        """ Snap current yaw to the nearest exact cardinal angle (0, 90, 180, -90). """
        dx, dz = self._facing_delta()
        if dz == 1:
            return 0.0
        if dx == -1:
            return 90.0
        if dx == 1:
            return -90.0
        return 180.0

    def _is_inside(self, x, y, z):
        return 0 <= x < self.width and 0 <= y < self.height and 0 <= z < self.length

    def _get_block(self, x, y, z):
        # treat anything outside [0 to width-1, 0 to height-1, 0 to length-1] as solid unbreakable bedrock
        if not self._is_inside(x, y, z):
            return BlockType.BEDROCK
        return BlockType(int(self._grid[x, y, z]))

    def _step_fast_sim(self, action):
        """ Step the NumPy cave grid simulator for one discrete action. """
        # block ids: 0=air, 1=stone, 2=lava, 3=diamond, 4=bedrock
        x, y, z = self._agent_pos
        pad = GRID_PAD
        padded = self._padded_grid
        mined_diamond = False
        is_turn = False

        if self.action_mode == "egocentric":
            if action == int(EgocentricAction.TURN_LEFT):
                self._agent_yaw = _wrap_yaw(self._agent_yaw - 90.0)
                is_turn = True
            elif action == int(EgocentricAction.TURN_RIGHT):
                self._agent_yaw = _wrap_yaw(self._agent_yaw + 90.0)
                is_turn = True
            elif action == int(EgocentricAction.MOVE_FORWARD):
                dx, dz = self._facing_delta()
                nx, nz = x + dx, z + dz
                foot_b = int(padded[nx + pad, y + pad, nz + pad])
                head_b = int(padded[nx + pad, y + 1 + pad, nz + pad])
                if (foot_b == 0 or foot_b == 2) and head_b == 0:
                    x, z = nx, nz
            elif action == int(EgocentricAction.JUMP_FORWARD):
                dx, dz = self._facing_delta()
                nx, nz = x + dx, z + dz
                # require ceiling headroom above current head to climb onto any solid 1-block ledge
                ledge_b = int(padded[nx + pad, y + pad, nz + pad])
                if (
                    int(padded[x + pad, y + 2 + pad, z + pad]) == 0
                    and (ledge_b == 1 or ledge_b == 3 or ledge_b == 4)
                    and int(padded[nx + pad, y + 1 + pad, nz + pad]) == 0
                    and int(padded[nx + pad, y + 2 + pad, nz + pad]) == 0
                ):
                    x, y, z = nx, y + 1, nz
                elif (ledge_b == 0 or ledge_b == 2) and int(padded[nx + pad, y + 1 + pad, nz + pad]) == 0:
                    x, z = nx, nz
            elif action == int(EgocentricAction.MINE_FRONT):
                # mine front foot and head blocks in place without auto-stepping forward
                dx, dz = self._facing_delta()
                tx, tz = x + dx, z + dz
                for ty in (y, y + 1):
                    if 0 <= tx < self.width and 0 <= ty < self.height and 0 <= tz < self.length:
                        target = int(padded[tx + pad, ty + pad, tz + pad])
                        if target == 3:
                            padded[tx + pad, ty + pad, tz + pad] = 0
                            self._diamonds_collected += 1
                            mined_diamond = True
                        elif target == 1:
                            padded[tx + pad, ty + pad, tz + pad] = 0
        else:
            if action in CARDINAL_DELTAS:
                # rotate to face that cardinal direction and move 1 cell if feet and head are clear
                dx, dz, target_yaw = CARDINAL_DELTAS[action]
                self._agent_yaw = target_yaw
                nx, nz = x + dx, z + dz
                foot_b = int(padded[nx + pad, y + pad, nz + pad])
                head_b = int(padded[nx + pad, y + 1 + pad, nz + pad])
                if (foot_b == 0 or foot_b == 2) and head_b == 0:
                    x, z = nx, nz

            elif action == int(DiscreteAction.JUMP):
                dx, dz = self._facing_delta()
                nx, nz = x + dx, z + dz
                ledge_b = int(padded[nx + pad, y + pad, nz + pad])
                # verify ceiling headroom at (x, y+2, z) and allow climbing onto stone, diamond, or bedrock
                if (
                    int(padded[x + pad, y + 2 + pad, z + pad]) == 0
                    and (ledge_b == 1 or ledge_b == 3 or ledge_b == 4)
                    and int(padded[nx + pad, y + 1 + pad, nz + pad]) == 0
                    and int(padded[nx + pad, y + 2 + pad, nz + pad]) == 0
                ):
                    x, y, z = nx, y + 1, nz
                elif (ledge_b == 0 or ledge_b == 2) and int(padded[nx + pad, y + 1 + pad, nz + pad]) == 0:
                    x, z = nx, nz

            elif action == int(DiscreteAction.MINE):
                # mine the column directly in front of the agent (foot y and head y+1)
                dx, dz = self._facing_delta()
                tx, tz = x + dx, z + dz
                for ty in (y, y + 1):
                    if 0 <= tx < self.width and 0 <= ty < self.height and 0 <= tz < self.length:
                        target = int(padded[tx + pad, ty + pad, tz + pad])
                        if target == 3:
                            padded[tx + pad, ty + pad, tz + pad] = 0
                            self._diamonds_collected += 1
                            mined_diamond = True
                        elif target == 1:
                            padded[tx + pad, ty + pad, tz + pad] = 0

                # walk forward onto the mined spot if it is now clear and has solid floor under it
                floor_b = int(padded[tx + pad, y - 1 + pad, tz + pad])
                if (
                    int(padded[tx + pad, y + pad, tz + pad]) == 0
                    and int(padded[tx + pad, y + 1 + pad, tz + pad]) == 0
                    and (floor_b == 1 or floor_b == 4)
                ):
                    x, z = tx, tz

        # gravity: drop down to y = 0 through air, stopping on any solid block or lava
        while y > 0 and int(padded[x + pad, y - 1 + pad, z + pad]) == 0:
            y -= 1

        self._agent_pos = [x, y, z]
        # agent dies in lava if standing directly on a lava block or inside a lava block
        below_y = y - 1 if y > 0 else 0
        in_lava = (
            int(padded[x + pad, below_y + pad, z + pad]) == 2
            or int(padded[x + pad, y + pad, z + pad]) == 2
        )
        new_cell = False if in_lava else self._mark_visited(x, y, z)

        if self.record_frames:
            frame = self.render()
            self._step_frames = [frame] if frame is not None else []
            if frame is not None:
                self.recorded_frames.append(frame)

        return self._get_obs(), mined_diamond, in_lava, in_lava, is_turn, new_cell

    def _rotate_ego_patch(self, arr):
        """ Rotate a (5, S, S) world (y, x, z) patch so row 0 is always forward and col S-1 is right. """
        dx, dz = self._facing_delta()
        if dx == 1: # east (+x)
            return arr[:, ::-1, :]
        if dz == 1: # south (+z)
            return arr[:, ::-1, ::-1].transpose(0, 2, 1)
        if dx == -1: # west (-x)
            return arr[:, :, ::-1]
        # north (-z)
        return arr.transpose(0, 2, 1)

    def _get_obs(self):
        """ Build either the legacy 34-float vector or a (voxels, scalars) spatial Dict observation. """
        x, y, z = self._agent_pos
        pad = GRID_PAD
        px, py, pz = x + pad, y + pad, z + pad
        yaw_rad = math.radians(self._agent_yaw)

        if self.obs_mode == "legacy":
            # vectorized slice of 3x3x3 neighborhood around feet (dx, dy, dz in -1 to +1)
            patch = self._padded_grid[px - 1 : px + 2, py - 1 : py + 2, pz - 1 : pz + 2]
            obs = np.empty(STATE_DIM, dtype=np.float32)
            obs[0] = max(0.0, min(1.0, x / max(1, self.width - 1)))
            obs[1] = max(0.0, min(1.0, y / max(1, self.height - 1)))
            obs[2] = max(0.0, min(1.0, z / max(1, self.length - 1)))
            obs[3] = math.sin(yaw_rad)
            obs[4] = math.cos(yaw_rad)
            obs[5:32] = patch.reshape(27) * 0.25
            collected_ratio = min(1.0, self._diamonds_collected / float(self._total_diamonds))
            obs[32] = collected_ratio
            obs[33] = max(0.0, 1.0 - collected_ratio)
            return obs

        # spatial voxel mode: 5 vertical levels (dy in -2 to +2) x 6 binary channels folded into (30, S, S)
        r = self._voxel_radius
        s = 2 * r + 1
        raw_blocks = self._padded_grid[
            px - r : px + r + 1, py - 2 : py + 3, pz - r : pz + r + 1
        ].transpose(1, 0, 2)
        raw_visited = self._padded_visited[
            px - r : px + r + 1, py - 2 : py + 3, pz - r : pz + r + 1
        ].transpose(1, 0, 2)

        if self.action_mode == "egocentric":
            raw_blocks = self._rotate_ego_patch(raw_blocks)
            raw_visited = self._rotate_ego_patch(raw_visited)

        voxels = np.empty((VOXEL_LEVELS, VOXEL_CHANNELS, s, s), dtype=np.float32)
        voxels[:, 0, :, :] = raw_blocks == 0
        voxels[:, 1, :, :] = raw_blocks == 1
        voxels[:, 2, :, :] = raw_blocks == 2
        voxels[:, 3, :, :] = raw_blocks == 3
        voxels[:, 4, :, :] = raw_blocks == 4
        voxels[:, 5, :, :] = raw_visited

        # 6 non-oracle scalar features (no global x/z, no diamond coords, no remaining diamond counts)
        norm_elev = max(0.0, min(1.0, y / max(1, self.height - 1)))
        headroom_clear = 1.0 if int(self._padded_grid[px, py + 2, pz]) == 0 else 0.0
        below = int(self._padded_grid[px, py - 1, pz])
        on_solid_ground = 1.0 if (below == 1 or below == 3 or below == 4) else 0.0
        step_progress = max(0.0, min(1.0, self._steps / max(1, self.max_steps)))
        scalars = np.array(
            [
                math.sin(yaw_rad),
                math.cos(yaw_rad),
                norm_elev,
                headroom_clear,
                on_solid_ground,
                step_progress,
            ],
            dtype=np.float32,
        )
        return {"voxels": voxels.reshape(VOXEL_TOTAL_CHANNELS, s, s), "scalars": scalars}

    def _cg_tick(self, act_dict):
        """ Step CraftGround by 1 game tick and capture RGB frame when record_frames is enabled. """
        cg_obs, _, _, _, _ = self.env.step(act_dict)
        self._last_craftground_obs = cg_obs
        if self.record_frames and cg_obs.get("rgb") is not None:
            frame = np.asarray(cg_obs["rgb"], dtype=np.uint8)
            self._step_frames.append(frame)
            self.recorded_frames.append(frame)
        return cg_obs

    def _cg_tp_and_settle(self, tx, ty, tz, target_yaw, pitch=0.0, force=False, require_ground=True):
        """ Teleport player to exact cell center/angles and wait out CraftGround's 2 to 3 tick tp lag. """
        from craftground.environment.action_space import no_op_v2

        cg_obs = self._last_craftground_obs
        full = cg_obs["full"]
        if not force and pitch == 0.0:
            aligned = (
                abs(float(full.x) - tx) < 0.04
                and abs(float(full.y) - ty) < 0.05
                and abs(float(full.z) - tz) < 0.04
                and abs(_wrap_yaw(float(full.yaw) - target_yaw)) < 0.5
            )
            if aligned and (not require_ground or full.is_on_ground):
                return cg_obs

        self.env.add_command(f"tp @p {tx} {ty} {tz} {target_yaw} {pitch}")
        # tp takes ~2 ticks to apply pos/yaw and 1 extra tick for is_on_ground to recover
        for tick in range(4):
            cg_obs = self._cg_tick(no_op_v2())
            full = cg_obs["full"]
            if full.is_in_lava or full.submerged_in_lava or full.is_dead:
                break
            arrived = (
                abs(float(full.x) - tx) < 0.05
                and abs(float(full.z) - tz) < 0.05
                and abs(_wrap_yaw(float(full.yaw) - target_yaw)) < 1.0
            )
            if tick >= 1 and arrived and (not require_ground or full.is_on_ground):
                break
        return cg_obs

    def _cg_settle_and_snap(self, target_yaw, max_settle_ticks=18):
        """ Let gravity/lava drops trigger cleanly, wait until landed, then snap to exact cell center. """
        from craftground.environment.action_space import no_op_v2

        ox, oy, oz = self.origin
        cg_obs = self._last_craftground_obs
        full = cg_obs["full"]

        # take 1 coast tick before checking is_on_ground so ledge drops and lava falls always trigger
        if not (full.is_in_lava or full.submerged_in_lava or full.is_dead):
            cg_obs = self._cg_tick(no_op_v2())
            full = cg_obs["full"]

        # let free-falls off ledges finish cleanly before reading final cell coordinates
        for _ in range(max_settle_ticks):
            if full.is_on_ground or full.is_in_lava or full.submerged_in_lava or full.is_dead:
                break
            cg_obs = self._cg_tick(no_op_v2())
            full = cg_obs["full"]

        if not (full.is_in_lava or full.submerged_in_lava or full.is_dead):
            gx = max(0, min(self.width - 1, math.floor(float(full.x) - ox)))
            gy = max(0, min(self.height - 1, math.floor(float(full.y) - oy + 1e-3)))
            gz = max(0, min(self.length - 1, math.floor(float(full.z) - oz)))
            cg_obs = self._cg_tp_and_settle(
                ox + gx + 0.5, oy + gy, oz + gz + 0.5, target_yaw, pitch=0.0, force=False
            )
        return cg_obs

    def _cg_walk_forward(self, dx, dz, target_yaw):
        """ Walk forward 1 grid cell in CraftGround, clearing the 0.30 hitbox edge before settling. """
        from craftground.environment.action_space import no_op_v2

        ox, oy, oz = self.origin
        x, y, z = self._agent_pos
        nx, nz = x + dx, z + dz
        self._cg_tp_and_settle(ox + x + 0.5, oy + y, oz + z + 0.5, target_yaw, pitch=0.0, force=False)

        # walk up to 7 ticks and pass 0.40 into the next cell so drops off ledges clear the hitbox edge
        for _ in range(7):
            act = no_op_v2()
            act["forward"] = True
            cg_obs = self._cg_tick(act)
            full = cg_obs["full"]
            if full.is_in_lava or full.submerged_in_lava or full.is_dead:
                return cg_obs
            fx = float(full.x) - ox
            fz = float(full.z) - oz
            gx, gz = math.floor(fx), math.floor(fz)
            if gx == nx and gz == nz:
                frac_x, frac_z = fx - gx, fz - gz
                past_edge = (
                    (dx > 0 and frac_x >= 0.40)
                    or (dx < 0 and frac_x <= 0.60)
                    or (dz > 0 and frac_z >= 0.40)
                    or (dz < 0 and frac_z <= 0.60)
                )
                if past_edge:
                    break

        return self._cg_settle_and_snap(target_yaw)

    def _cg_jump_forward(self, dx, dz, target_yaw):
        """ Jump forward onto a 1-block ledge or across flat ground after confirming grounded start. """
        from craftground.environment.action_space import no_op_v2

        ox, oy, oz = self.origin
        x, y, z = self._agent_pos
        nx, nz = x + dx, z + dz
        # make sure player is centered, facing target_yaw, and is_on_ground before pressing jump
        self._cg_tp_and_settle(
            ox + x + 0.5, oy + y, oz + z + 0.5, target_yaw, pitch=0.0, force=False, require_ground=True
        )

        is_ledge = self._get_block(nx, y, nz) in (
            BlockType.STONE,
            BlockType.DIAMOND_ORE,
            BlockType.BEDROCK,
        )
        total_ticks = 10 if is_ledge else 7

        # hold jump on ticks 0 to 1 and forward starting on tick 1 so shins clear 1-block ledges cleanly
        for tick in range(total_ticks):
            act = no_op_v2()
            if tick < 2:
                act["jump"] = True
            if tick >= 1:
                act["forward"] = True
            cg_obs = self._cg_tick(act)
            full = cg_obs["full"]
            if full.is_in_lava or full.submerged_in_lava or full.is_dead:
                return cg_obs
            gx = math.floor(float(full.x) - ox)
            gz = math.floor(float(full.z) - oz)
            if tick >= 3 and gx == nx and gz == nz and full.is_on_ground:
                break

        return self._cg_settle_and_snap(target_yaw)

    def _cg_mine_target(self, tx, ty, tz, target_yaw, pitch):
        """ Aim at a mineable block, wait for pitch tp to apply, and swing until it breaks. """
        from craftground.environment.action_space import no_op_v2

        target_b = self._get_block(tx, ty, tz)
        if target_b not in (BlockType.STONE, BlockType.DIAMOND_ORE):
            return None

        ox, oy, oz = self.origin
        x, y, z = self._agent_pos
        # wait out 2-tick tp lag so camera pitch is aimed at target block before first swing
        self._cg_tp_and_settle(
            ox + x + 0.5, oy + y, oz + z + 0.5, target_yaw, pitch=pitch, force=True, require_ground=True
        )

        cg_obs = self._last_craftground_obs
        max_ticks = 32 if target_b == BlockType.DIAMOND_ORE else 22
        for tick in range(max_ticks):
            act = no_op_v2()
            act["attack"] = True
            cg_obs = self._cg_tick(act)
            if tick >= 2:
                # stop swinging right when craftground reports the target block turned to air
                broken = False
                for binfo in cg_obs["full"].surrounding_blocks:
                    if binfo.x - ox == tx and binfo.y - oy == ty and binfo.z - oz == tz:
                        if translation_key_to_block_type(binfo.translation_key) == BlockType.AIR:
                            broken = True
                            break
                if broken:
                    break
        return cg_obs

    def _cg_turn_smooth(self, delta_yaw):
        """ Smoothly turn 90 degrees via 3 camera_yaw ticks (30 deg/tick) plus exact cardinal snap. """
        from craftground.environment.action_space import no_op_v2

        ox, oy, oz = self.origin
        x, y, z = self._agent_pos
        start_yaw = self._nearest_cardinal_yaw()
        target_yaw = _wrap_yaw(start_yaw + float(delta_yaw))
        step_deg = float(delta_yaw) / 3.0

        # use camera_yaw ticks for smooth 30 deg/tick rotation without tp lag or on_ground glitches
        for _ in range(3):
            act = no_op_v2()
            act["camera_yaw"] = step_deg
            cg_obs = self._cg_tick(act)

        # let final camera_yaw tick settle, then snap to exact cardinal angle so sin/cos never drift
        cg_obs = self._cg_tick(no_op_v2())
        return self._cg_tp_and_settle(
            ox + x + 0.5, oy + y, oz + z + 0.5, target_yaw, pitch=0.0, force=True, require_ground=True
        )

    def _step_craftground(self, action):
        """ Translate one discrete action into multi-tick CraftGround controls. """
        from craftground.environment.action_space import no_op_v2

        self._step_frames = []
        prev_diamonds = self._diamonds_collected
        is_turn = False
        cg_obs = self._last_craftground_obs

        if self.action_mode == "egocentric":
            if action == int(EgocentricAction.TURN_LEFT):
                cg_obs = self._cg_turn_smooth(-90.0)
                is_turn = True
            elif action == int(EgocentricAction.TURN_RIGHT):
                cg_obs = self._cg_turn_smooth(90.0)
                is_turn = True
            elif action == int(EgocentricAction.MOVE_FORWARD):
                dx, dz = self._facing_delta()
                target_yaw = self._nearest_cardinal_yaw()
                cg_obs = self._cg_walk_forward(dx, dz, target_yaw)
            elif action == int(EgocentricAction.JUMP_FORWARD):
                dx, dz = self._facing_delta()
                target_yaw = self._nearest_cardinal_yaw()
                cg_obs = self._cg_jump_forward(dx, dz, target_yaw)
            elif action == int(EgocentricAction.MINE_FRONT):
                x, y, z = self._agent_pos
                dx, dz = self._facing_delta()
                tx, tz = x + dx, z + dz
                target_yaw = self._nearest_cardinal_yaw()
                ox, oy, oz = self.origin
                mined_any = False

                # head-level block (y + 1) at pitch 0
                res = self._cg_mine_target(tx, y + 1, tz, target_yaw, 0.0)
                if res is not None:
                    cg_obs = res
                    mined_any = True

                # guarded foot-level block (y) at pitch 45 so we never dig into the floor beneath empty air
                res = self._cg_mine_target(tx, y, tz, target_yaw, 45.0)
                if res is not None:
                    cg_obs = res
                    mined_any = True

                if mined_any:
                    # wait out tp lag so camera finishes leveling back to pitch 0 before step returns
                    cg_obs = self._cg_tp_and_settle(
                        ox + x + 0.5, oy + y, oz + z + 0.5, target_yaw, pitch=0.0, force=True
                    )
                else:
                    cg_obs = self._cg_tick(no_op_v2())
            else:
                cg_obs = self._cg_tick(no_op_v2())
        else:
            if action in CARDINAL_DELTAS:
                dx, dz, target_yaw = CARDINAL_DELTAS[action]
                cg_obs = self._cg_walk_forward(dx, dz, target_yaw)
            elif action == int(DiscreteAction.JUMP):
                dx, dz = self._facing_delta()
                target_yaw = self._nearest_cardinal_yaw()
                cg_obs = self._cg_jump_forward(dx, dz, target_yaw)
            elif action == int(DiscreteAction.MINE):
                x, y, z = self._agent_pos
                dx, dz = self._facing_delta()
                tx, tz = x + dx, z + dz
                target_yaw = self._nearest_cardinal_yaw()
                ox, oy, oz = self.origin
                mined_any = False

                # head-level block (y + 1) at pitch 0
                res = self._cg_mine_target(tx, y + 1, tz, target_yaw, 0.0)
                if res is not None:
                    cg_obs = res
                    mined_any = True

                # guarded foot-level block (y) at pitch 45 so empty air never digs a hole in the floor
                res = self._cg_mine_target(tx, y, tz, target_yaw, 45.0)
                if res is not None:
                    cg_obs = res
                    mined_any = True

                if mined_any:
                    # level camera back to pitch 0 and wait out tp lag before syncing grid
                    cg_obs = self._cg_tp_and_settle(
                        ox + x + 0.5, oy + y, oz + z + 0.5, target_yaw, pitch=0.0, force=True
                    )
                else:
                    cg_obs = self._cg_tick(no_op_v2())

                self._sync_craftground_state(cg_obs)

                # step forward onto cleared tile only if floor underneath is safe solid stone or bedrock
                if (
                    self._get_block(tx, y, tz) == BlockType.AIR
                    and self._get_block(tx, y + 1, tz) == BlockType.AIR
                    and self._get_block(tx, y - 1, tz) in (BlockType.STONE, BlockType.BEDROCK)
                ):
                    cg_obs = self._cg_walk_forward(dx, dz, target_yaw)
            else:
                cg_obs = self._cg_tick(no_op_v2())

        self._last_craftground_obs = cg_obs
        self._sync_craftground_state(cg_obs)
        full = cg_obs["full"]
        in_lava = bool(full.is_in_lava or full.submerged_in_lava)
        is_dead = bool(full.is_dead)
        new_cell = False if (in_lava or is_dead) else self._mark_visited(*self._agent_pos)
        mined_diamond = self._diamonds_collected > prev_diamonds
        return self._get_obs(), mined_diamond, in_lava, is_dead, is_turn, new_cell

    def _sync_craftground_state(self, cg_obs):
        """ Sync position, yaw, nearby blocks, and diamond count from CraftGround observations. """
        full = cg_obs["full"]
        ox, oy, oz = self.origin

        # subtract cave world origin (ox, oy, oz) to convert minecraft world coords back into local grid (x, y, z)
        self._agent_pos = [
            max(0, min(self.width - 1, math.floor(float(full.x) - ox))),
            max(0, min(self.height - 1, math.floor(float(full.y) - oy + 1e-3))),
            max(0, min(self.length - 1, math.floor(float(full.z) - oz))),
        ]
        self._agent_yaw = _wrap_yaw(float(full.yaw))

        # update our local _grid with craftground's surrounding_blocks so broken stone/diamond turns to AIR
        for binfo in full.surrounding_blocks:
            gx, gy, gz = binfo.x - ox, binfo.y - oy, binfo.z - oz
            if self._is_inside(gx, gy, gz):
                self._grid[gx, gy, gz] = int(translation_key_to_block_type(binfo.translation_key))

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
        diamond_coords = np.argwhere(self._grid == int(BlockType.DIAMOND_ORE))
        if len(diamond_coords) == 0:
            return None
        ax, ay, az = self._agent_pos
        dists = (
            np.abs(diamond_coords[:, 0] - ax)
            + np.abs(diamond_coords[:, 1] - ay)
            + np.abs(diamond_coords[:, 2] - az)
        )
        return float(np.min(dists))

    def _build_info(self, mined_diamond=False, in_lava=False, all_diamonds_mined=False, new_cell=False):
        info = {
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
            "new_cell_visited": bool(new_cell),
            "visited_count": self._visited_count,
            "cave_name": self.cave_map.name,
        }
        if self._current_cave_seed is not None:
            info["cave_seed"] = self._current_cave_seed
        if self.record_frames:
            info["frames"] = list(self._step_frames)
        return info
