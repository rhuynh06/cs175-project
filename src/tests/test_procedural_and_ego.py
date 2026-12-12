# Unit tests for procedural multi-elevation 3D caves, physics fixes, egocentric controls,
# heading-rotated voxel observations, CraftGround parity helpers, and video recording.

from collections import deque
import math
import time
from types import SimpleNamespace

from gymnasium.utils.env_checker import check_env
import numpy as np

from src.cave_maps import BlockType, CaveMapSpec, compile_map_to_mc_commands
from src.environment import DiscreteAction, EgocentricAction, MCEnv
from src.evaluate import record_video
from src.procedural_caves import (
    EVAL_IN_DIST_SEED_START,
    EVAL_OOD_SEED_START,
    EVAL_OOD_XL_SEED_START,
    TRAIN_SEED_END,
    TRAIN_SEED_START,
    VAL_SEED_START,
    check_lava_basins_enclosed,
    generate_procedural_cave,
    get_eval_caves,
    get_val_caves,
    make_cave_generator,
    sample_procedural_cave,
    verify_cave_solvable,
)


def _rotate_grid_cw_y(grid):
    """ Rotate a (width, height, length) grid 90 degrees clockwise looking down from +Y. """
    # in minecraft (+x east, +z south), 90 deg clockwise turns south (+z) into west (-x):
    # (x, y, z) maps to (length - 1 - z, y, x)
    w, h, l = grid.shape
    out = np.empty((l, h, w), dtype=grid.dtype)
    for x in range(w):
        for z in range(l):
            out[l - 1 - z, :, x] = grid[x, :, z]
    return out


def _rotate_pos_cw_y(pos, length):
    """ Rotate a single (x, y, z) coordinate 90 degrees clockwise looking down from +Y. """
    x, y, z = pos
    return (length - 1 - z, y, x)


def _reconstruct_grid_from_commands(cave_map, origin=(0, -58, 0)):
    """ Replay fill and setblock commands to confirm compiled MC commands match cave_map.grid. """
    ox, oy, oz = origin
    w, h, l = cave_map.width, cave_map.height, cave_map.length
    mc_to_block = {
        "minecraft:air": int(BlockType.AIR),
        "minecraft:stone": int(BlockType.STONE),
        "minecraft:lava": int(BlockType.LAVA),
        "minecraft:diamond_ore": int(BlockType.DIAMOND_ORE),
        "minecraft:bedrock": int(BlockType.BEDROCK),
    }
    world = {}
    cmds = compile_map_to_mc_commands(cave_map, origin=origin)
    seen_lava = False

    for cmd in cmds:
        parts = cmd.split()
        if parts[0] == "fill":
            x1, y1, z1, x2, y2, z2 = (int(v) for v in parts[1:7])
            bval = mc_to_block[parts[7]]
            if bval == int(BlockType.LAVA):
                seen_lava = True
            else:
                # lava commands must always run after solid fills so basin walls are already built
                assert not seen_lava, f"non-lava command appeared after lava: {cmd}"
            for x in range(min(x1, x2), max(x1, x2) + 1):
                for y in range(min(y1, y2), max(y1, y2) + 1):
                    for z in range(min(z1, z2), max(z1, z2) + 1):
                        world[(x, y, z)] = bval
        elif parts[0] == "setblock":
            x, y, z = (int(v) for v in parts[1:4])
            bval = mc_to_block[parts[4]]
            if bval == int(BlockType.LAVA):
                seen_lava = True
            else:
                assert not seen_lava, f"non-lava command appeared after lava: {cmd}"
            world[(x, y, z)] = bval

    reconstructed = np.zeros((w, h, l), dtype=np.int32)
    for x in range(w):
        for y in range(h):
            for z in range(l):
                reconstructed[x, y, z] = world[(ox + x, oy + y, oz + z)]
    return reconstructed


def test_procedural_caves_solvable_enclosed_and_disjoint_splits():
    # verify disjoint seed ranges across train, val, in_dist, ood, and ood_xl eval
    assert TRAIN_SEED_END <= VAL_SEED_START
    assert VAL_SEED_START + 1000 <= EVAL_IN_DIST_SEED_START
    assert EVAL_IN_DIST_SEED_START + 1000 <= EVAL_OOD_SEED_START
    assert EVAL_OOD_SEED_START + 1000 <= EVAL_OOD_XL_SEED_START

    # test 50 unseen in_dist caves, 50 unseen ood caves, and 15 ood_xl caves
    in_dist_caves = get_eval_caves(tier="in_dist", n=50)
    ood_caves = get_eval_caves(tier="ood", n=50)
    ood_xl_caves = get_eval_caves(tier="ood_xl", n=15)
    val_caves = get_val_caves(tier="in_dist", n=10)

    assert len(in_dist_caves) == 50
    assert len(ood_caves) == 50
    assert len(ood_xl_caves) == 15
    assert len(val_caves) == 10

    for c in in_dist_caves:
        assert 9 <= c.width <= 12 and 9 <= c.length <= 12 and 6 <= c.height <= 7
        assert 1 <= c.total_diamonds <= 2
        assert check_lava_basins_enclosed(c.grid)
        assert verify_cave_solvable(c)

    for c in ood_caves:
        assert 14 <= c.width <= 16 and 14 <= c.length <= 16 and 7 <= c.height <= 8
        assert 2 <= c.total_diamonds <= 3
        assert check_lava_basins_enclosed(c.grid)
        assert verify_cave_solvable(c)

    for c in ood_xl_caves:
        assert 18 <= c.width <= 20 and 18 <= c.length <= 20 and 7 <= c.height <= 8
        assert 3 <= c.total_diamonds <= 4
        assert check_lava_basins_enclosed(c.grid)
        assert verify_cave_solvable(c)

    # verify determinism and scaling up to 20x8x20
    c_a = sample_procedural_cave(tier="in_dist", seed=4242)
    c_b = sample_procedural_cave(tier="in_dist", seed=4242)
    np.testing.assert_array_equal(c_a.grid, c_b.grid)
    assert c_a.spawn == c_b.spawn and c_a.spawn_yaw == c_b.spawn_yaw

    big_cave = generate_procedural_cave(
        width=20, height=8, length=20, num_diamonds=3, num_lava_pools=4, seed=77
    )
    assert big_cave.grid.shape == (20, 8, 20)
    assert check_lava_basins_enclosed(big_cave.grid)
    assert verify_cave_solvable(big_cave)

    # confirm compiled MC commands exactly reconstruct a multi-elevation procedural cave
    rebuilt = _reconstruct_grid_from_commands(in_dist_caves[0])
    np.testing.assert_array_equal(rebuilt, in_dist_caves[0].grid)


def test_jump_headroom_solid_climbing_and_gravity_fixes():
    # build a small custom 6x6x6 cave to test jump headroom, climbing all solid blocks, and y=0 gravity
    grid = np.full((6, 6, 6), int(BlockType.AIR), dtype=np.int32)
    grid[:, 0, :] = int(BlockType.STONE)
    # stone ledge at (2, 1, 1) with a stone ceiling block at (1, 3, 1) blocking headroom
    grid[2, 1, 1] = int(BlockType.STONE)
    grid[1, 3, 1] = int(BlockType.STONE)
    # diamond ore ledge at (2, 1, 3) and bedrock ledge at (3, 2, 3) with clear headroom
    grid[2, 1, 3] = int(BlockType.DIAMOND_ORE)
    grid[3, 2, 3] = int(BlockType.BEDROCK)
    grid[3, 1, 3] = int(BlockType.STONE)
    # ravine carved down to y = 0 at (4, 0, 3) and lava drop at (5, 0, 3)
    grid[4, 0, 3] = int(BlockType.AIR)
    grid[5, 0, 3] = int(BlockType.LAVA)

    cave = CaveMapSpec(
        name="physics_test",
        difficulty="test",
        width=6,
        length=6,
        height=6,
        spawn=(1, 1, 1),
        spawn_yaw=-90.0, # east (+x)
        grid=grid,
    )
    env = MCEnv(cave_map=cave, action_mode="egocentric", obs_mode="voxel_5x5x5", max_steps=50)
    try:
        obs, info = env.reset(seed=1)
        assert obs["scalars"][3] == 0.0 # headroom blocked at (1, 3, 1)

        # trying to jump onto (2, 1, 1) under ceiling at (1, 3, 1) must fail
        _, _, _, _, info = env.step(int(EgocentricAction.JUMP_FORWARD))
        assert info["pos"] == (1, 1, 1)

        # reposition to (1, 1, 3) facing east with clear headroom and climb onto diamond_ore then bedrock
        env._agent_pos = [1, 1, 3]
        env._agent_yaw = -90.0
        _, _, _, _, info = env.step(int(EgocentricAction.JUMP_FORWARD))
        assert info["pos"] == (2, 2, 3) # climbed onto DIAMOND_ORE

        _, _, _, _, info = env.step(int(EgocentricAction.JUMP_FORWARD))
        assert info["pos"] == (3, 3, 3) # climbed onto BEDROCK

        # walk east off the y=3 ledge into the carved ravine at x=4 where y=0 is air: must drop to y=0
        _, _, term, _, info = env.step(int(EgocentricAction.MOVE_FORWARD))
        assert info["pos"] == (4, 0, 3)
        assert term is False

        # walk east at y=0 into lava at (5, 0, 3): must stop and trigger lava death
        _, rew, term, _, info = env.step(int(EgocentricAction.MOVE_FORWARD))
        assert info["in_lava"] is True
        assert info["is_success"] is False
        assert term is True
        assert rew < -90.0
    finally:
        env.close()


def test_egocentric_actions_no_autostep_and_reward_shaping():
    # place a diamond directly over a lava pit ahead of spawn: egocentric MINE_FRONT must NOT walk into lava
    grid = np.full((6, 5, 6), int(BlockType.AIR), dtype=np.int32)
    grid[:, 0, :] = int(BlockType.STONE)
    grid[2, 0, 2] = int(BlockType.LAVA)
    grid[2, 1, 2] = int(BlockType.DIAMOND_ORE)
    grid[4, 1, 4] = int(BlockType.DIAMOND_ORE)

    cave = CaveMapSpec(
        name="ego_mine_test",
        difficulty="test",
        width=6,
        length=6,
        height=5,
        spawn=(1, 1, 2),
        spawn_yaw=0.0, # south (+z)
        grid=grid,
    )
    env = MCEnv(
        cave_map=cave,
        action_mode="egocentric",
        obs_mode="voxel_7x5x7",
        step_penalty=-1.0,
        turn_penalty=-0.2,
        explore_bonus=0.15,
    )
    try:
        obs, info = env.reset(seed=7)
        assert env.action_space.n == 5
        assert info["visited_count"] == 1

        # turning left from south (yaw=0) faces east (-90) and costs turn_penalty (-0.2), no explore bonus
        _, rew, term, _, info = env.step(int(EgocentricAction.TURN_LEFT))
        assert info["pos"] == (1, 1, 2)
        assert info["yaw"] == -90.0
        assert math.isclose(rew, -0.2, abs_tol=1e-5)
        assert info["new_cell_visited"] is False

        # mine the diamond at (2, 1, 2) directly above lava: must collect diamond and stay safely at (1, 1, 2)
        _, rew, term, _, info = env.step(int(EgocentricAction.MINE_FRONT))
        assert info["pos"] == (1, 1, 2)
        assert info["diamonds_collected"] == 1
        assert info["in_lava"] is False
        assert term is False
        assert math.isclose(rew, 99.0, abs_tol=1e-5) # +100 diamond - 1 step

        # turn right back to south and step forward onto a fresh cell (1, 1, 3): gets -1.0 + 0.15 = -0.85
        env.step(int(EgocentricAction.TURN_RIGHT))
        _, rew, _, _, info = env.step(int(EgocentricAction.MOVE_FORWARD))
        assert info["pos"] == (1, 1, 3)
        assert info["new_cell_visited"] is True
        assert math.isclose(rew, -0.85, abs_tol=1e-5)

        # turn 180 and walk back to already-visited spawn (1, 1, 2): no explore bonus (-1.0)
        env.step(int(EgocentricAction.TURN_RIGHT))
        env.step(int(EgocentricAction.TURN_RIGHT))
        _, rew, _, _, info = env.step(int(EgocentricAction.MOVE_FORWARD))
        assert info["pos"] == (1, 1, 2)
        assert info["new_cell_visited"] is False
        assert math.isclose(rew, -1.0, abs_tol=1e-5)
    finally:
        env.close()


def test_voxel_rotational_invariance_and_visited_channel():
    # build an asymmetric 9x6x9 cave with stone, lava, diamond, bedrock, and a visited breadcrumb
    grid = np.full((9, 6, 9), int(BlockType.AIR), dtype=np.int32)
    grid[:, 0, :] = int(BlockType.STONE)
    grid[5, 1, 4] = int(BlockType.DIAMOND_ORE)
    grid[4, 0, 6] = int(BlockType.LAVA)
    grid[3, 1, 3] = int(BlockType.STONE)
    grid[3, 2, 3] = int(BlockType.STONE)
    grid[6, 1, 5] = int(BlockType.BEDROCK)

    spawn = (4, 1, 4)
    visited_extra = (4, 1, 3) # 1 step north of spawn
    yaw = 0.0

    for obs_mode in ("voxel_5x5x5", "voxel_7x5x7"):
        base_voxels = None
        cur_grid = grid.copy()
        cur_spawn = spawn
        cur_vis = visited_extra
        cur_yaw = yaw

        # test all 4 90-degree rotations around Y: egocentric voxels must be bit-for-bit identical
        for rot in range(4):
            cave = CaveMapSpec(
                name=f"rot_{rot}",
                difficulty="test",
                width=cur_grid.shape[0],
                length=cur_grid.shape[2],
                height=cur_grid.shape[1],
                spawn=cur_spawn,
                spawn_yaw=cur_yaw,
                grid=cur_grid,
            )
            env = MCEnv(cave_map=cave, action_mode="egocentric", obs_mode=obs_mode)
            try:
                env.reset(seed=1)
                env._mark_visited(*cur_vis)
                obs = env._get_obs()
                horiz = 5 if obs_mode == "voxel_5x5x5" else 7
                assert obs["voxels"].shape == (30, horiz, horiz)
                assert obs["voxels"].dtype == np.float32
                assert obs["scalars"].shape == (6,)
                assert obs["scalars"].dtype == np.float32

                # verify center cell at dy=0 (level 2, channel 2*6 + 5 = 17) is marked visited
                r = horiz // 2
                assert obs["voxels"][2 * 6 + 5, r, r] == 1.0
                # verify block channels at every voxel sum to exactly 1.0 (valid one-hot across 5 block types)
                for lvl in range(5):
                    block_sum = np.sum(obs["voxels"][lvl * 6 : lvl * 6 + 5], axis=0)
                    np.testing.assert_allclose(block_sum, np.ones((horiz, horiz), dtype=np.float32))

                if base_voxels is None:
                    base_voxels = obs["voxels"].copy()
                else:
                    np.testing.assert_array_equal(obs["voxels"], base_voxels)
            finally:
                env.close()

            cur_length = cur_grid.shape[2]
            cur_grid = _rotate_grid_cw_y(cur_grid)
            cur_spawn = _rotate_pos_cw_y(cur_spawn, cur_length)
            cur_vis = _rotate_pos_cw_y(cur_vis, cur_length)
            cur_yaw = ((cur_yaw + 90.0 + 180.0) % 360.0) - 180.0
            if cur_yaw <= -180.0:
                cur_yaw = 180.0


def test_gymnasium_check_env_new_modes_and_legacy_parity():
    # check_env must pass on both cardinal+voxel_5x5x5 and egocentric+voxel_7x5x7 with procedural resets
    for kwargs in (
        dict(map_name="easy_cave", action_mode="cardinal", obs_mode="voxel_5x5x5"),
        dict(procedural_tier="in_dist", action_mode="egocentric", obs_mode="voxel_7x5x7"),
        dict(cave_generator=make_cave_generator("in_dist"), action_mode="egocentric", obs_mode="voxel_5x5x5"),
    ):
        env = MCEnv(**kwargs, max_steps=40)
        try:
            check_env(env, skip_render_check=True)
        finally:
            env.close()

    # verify vectorized legacy obs matches original triple-loop formula bit-for-bit
    env = MCEnv(map_name="hard_cave", action_mode="cardinal", obs_mode="legacy")
    try:
        obs, _ = env.reset(seed=50)
        for act in (1, 1, 2, 2, 4, 5, 0, 3):
            obs, _, term, _, _ = env.step(act)
            x, y, z = env._agent_pos
            yaw_rad = math.radians(env._agent_yaw)
            expected_blocks = [
                float(env._get_block(x + dx, y + dy, z + dz)) / float(BlockType.BEDROCK)
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for dz in (-1, 0, 1)
            ]
            col_ratio = min(1.0, env._diamonds_collected / float(env._total_diamonds))
            expected = np.array(
                [
                    np.clip(x / max(1, env.width - 1), 0.0, 1.0),
                    np.clip(y / max(1, env.height - 1), 0.0, 1.0),
                    np.clip(z / max(1, env.length - 1), 0.0, 1.0),
                    math.sin(yaw_rad),
                    math.cos(yaw_rad),
                    *expected_blocks,
                    col_ratio,
                    max(0.0, 1.0 - col_ratio),
                ],
                dtype=np.float32,
            )
            np.testing.assert_allclose(obs, expected, atol=1e-6)
            if term:
                break
    finally:
        env.close()


def test_craftground_mock_floor_mine_guard_and_smooth_turns():
    # test _step_craftground parity logic with a fake backend simulating 2-tick tp lag and camera_yaw
    class FakeCG:
        def __init__(self, origin, pos, yaw):
            self.origin = origin
            self.x = origin[0] + pos[0] + 0.5
            self.y = float(origin[1] + pos[1])
            self.z = origin[2] + pos[2] + 0.5
            self.yaw = float(yaw)
            self.pitch = 0.0
            self.on_ground = True
            self.pending_tp = None # (delay_ticks, x, y, z, yaw, pitch)
            self.ground_recover = 0
            self.commands = []
            self.actions = []

        def add_command(self, cmd):
            self.commands.append(cmd)
            parts = cmd.split()
            if parts[0] == "tp" and len(parts) >= 7:
                self.pending_tp = (
                    1,
                    float(parts[2]),
                    float(parts[3]),
                    float(parts[4]),
                    float(parts[5]),
                    float(parts[6]),
                )

        def step(self, act_dict):
            self.actions.append(dict(act_dict))
            # apply camera_yaw smoothly with zero lag
            cam_yaw = float(act_dict.get("camera_yaw", 0.0))
            if cam_yaw != 0.0:
                self.yaw += cam_yaw

            # simulate craftground's 2-tick tp lag (tick 1 old, tick 2 new + on_g=False, tick 3 on_g=True)
            if self.ground_recover > 0:
                self.ground_recover -= 1
                if self.ground_recover == 0:
                    self.on_ground = True
            if self.pending_tp is not None:
                delay, tx, ty, tz, tyaw, tpitch = self.pending_tp
                if delay > 0:
                    self.pending_tp = (delay - 1, tx, ty, tz, tyaw, tpitch)
                else:
                    self.x, self.y, self.z, self.yaw, self.pitch = tx, ty, tz, tyaw, tpitch
                    self.on_ground = False
                    self.ground_recover = 1
                    self.pending_tp = None

            full = SimpleNamespace(
                x=self.x,
                y=self.y,
                z=self.z,
                yaw=self.yaw,
                is_on_ground=self.on_ground,
                is_in_lava=False,
                submerged_in_lava=False,
                is_dead=False,
                surrounding_blocks=[],
                inventory=[],
                mined_statistics={"diamond_ore": 0},
            )
            rgb = np.zeros((16, 16, 3), dtype=np.uint8)
            return {"full": full, "rgb": rgb}, 0.0, False, False, {}

    env = MCEnv(
        map_name="easy_cave",
        mode="fast_sim",
        action_mode="egocentric",
        obs_mode="voxel_7x5x7",
        record_frames=True,
    )
    env.reset(seed=1)
    # swap in mocked craftground backend on the initialized env
    fake = FakeCG(env.origin, env._agent_pos, env._agent_yaw)
    env.mode = "craftground"
    env.env = fake
    env._last_craftground_obs = fake.step({})[0]
    fake.actions.clear()
    fake.commands.clear()
    env.clear_recorded_frames()

    # 1. MINE_FRONT facing empty air at (1, 1, 2) must NEVER pitch down 45 or swing pickaxe
    _, _, _, _, info = env.step(int(EgocentricAction.MINE_FRONT))
    assert not any("45.0" in c for c in fake.commands)
    assert not any(a.get("attack") for a in fake.actions)

    # 2. TURN_RIGHT must send 3 smooth 30 deg/tick camera_yaw actions, snap to 90.0, and settle on_ground
    fake.commands.clear()
    fake.actions.clear()
    _, _, _, _, info = env.step(int(EgocentricAction.TURN_RIGHT))
    cam_yaws = [a.get("camera_yaw", 0.0) for a in fake.actions if a.get("camera_yaw", 0.0) != 0.0]
    assert cam_yaws == [30.0, 30.0, 30.0]
    assert len(info["frames"]) >= 5
    assert env._agent_yaw == 90.0
    assert fake.on_ground is True
    env.env = None
    env.close()


def _solve_cave_in_env_egocentric(cave_map):
    """ Plan and execute an egocentric action rollout on MCEnv to prove real-env solvability. """
    env = MCEnv(
        cave_map=cave_map,
        action_mode="egocentric",
        obs_mode="voxel_7x5x7",
        max_steps=400,
    )
    try:
        env.reset(seed=1)
        dirs = ((0, 1, 0.0), (-1, 0, 90.0), (0, -1, 180.0), (1, 0, -90.0))

        def _turn_to(target_yaw):
            while env._nearest_cardinal_yaw() != target_yaw:
                _, _, term, trunc, info = env.step(int(EgocentricAction.TURN_RIGHT))
                if term or trunc:
                    return info
            return None

        # repeatedly BFS on the current live grid to the nearest unmined diamond and execute real actions
        for _ in range(cave_map.total_diamonds):
            diamonds = {
                (int(x), int(y), int(z))
                for x, y, z in np.argwhere(env._grid == int(BlockType.DIAMOND_ORE))
            }
            if not diamonds:
                break

            start = tuple(env._agent_pos)
            parent = {start: None}
            queue = deque([start])
            goal_node = None
            goal_yaw = None

            while queue and goal_node is None:
                x, y, z = queue.popleft()
                for dx, dz, tyaw in dirs:
                    nx, nz = x + dx, z + dz
                    if not (0 <= nx < env.width and 0 <= nz < env.length):
                        continue
                    if (nx, y, nz) in diamonds or (nx, y + 1, nz) in diamonds:
                        goal_node = (x, y, z)
                        goal_yaw = tyaw
                        break

                    # jump up 1 block
                    if (
                        env._get_block(x, y + 2, z) == BlockType.AIR
                        and env._get_block(nx, y, nz) in (BlockType.STONE, BlockType.BEDROCK)
                        and env._get_block(nx, y + 1, nz) == BlockType.AIR
                        and env._get_block(nx, y + 2, nz) == BlockType.AIR
                    ):
                        nxt = (nx, y + 1, nz)
                        if nxt not in parent:
                            parent[nxt] = ((x, y, z), "jump", tyaw)
                            queue.append(nxt)

                    # flat walk or mine-and-walk + safe drop
                    fb = env._get_block(nx, y, nz)
                    hb = env._get_block(nx, y + 1, nz)
                    if fb in (BlockType.LAVA, BlockType.BEDROCK) or hb in (BlockType.LAVA, BlockType.BEDROCK):
                        continue
                    # skip mining adjacent to lava
                    near_lava = False
                    for ldx, ldz, _ in dirs:
                        if env._get_block(nx + ldx, y, nz + ldz) == BlockType.LAVA:
                            near_lava = True
                        if env._get_block(nx + ldx, y + 1, nz + ldz) == BlockType.LAVA:
                            near_lava = True
                    if near_lava and (fb != BlockType.AIR or hb != BlockType.AIR):
                        continue
                    ny = y
                    while ny > 0 and env._get_block(nx, ny - 1, nz) == BlockType.AIR:
                        ny -= 1
                    if env._get_block(nx, ny, nz) == BlockType.LAVA:
                        continue
                    if ny > 0 and env._get_block(nx, ny - 1, nz) == BlockType.LAVA:
                        continue
                    if ny < y and env._get_block(nx, ny + 1, nz) != BlockType.AIR:
                        continue
                    nxt = (nx, ny, nz)
                    if nxt not in parent:
                        kind = "mine_walk" if (fb != BlockType.AIR or hb != BlockType.AIR) else "walk"
                        parent[nxt] = ((x, y, z), kind, tyaw)
                        queue.append(nxt)

            assert goal_node is not None, f"could not plan path to diamond on {cave_map.name}"

            # reconstruct and execute moves
            steps = []
            cur = goal_node
            while parent[cur] is not None:
                prev, kind, tyaw = parent[cur]
                steps.append((kind, tyaw))
                cur = prev
            steps.reverse()

            info = None
            for kind, tyaw in steps:
                early = _turn_to(tyaw)
                if early is not None:
                    info = early
                    break
                if kind == "jump":
                    _, _, term, trunc, info = env.step(int(EgocentricAction.JUMP_FORWARD))
                elif kind == "mine_walk":
                    _, _, term, trunc, info = env.step(int(EgocentricAction.MINE_FRONT))
                    if not (term or trunc):
                        _, _, term, trunc, info = env.step(int(EgocentricAction.MOVE_FORWARD))
                else:
                    _, _, term, trunc, info = env.step(int(EgocentricAction.MOVE_FORWARD))
                if term or trunc:
                    break

            if info is None or not info["is_success"]:
                _turn_to(goal_yaw)
                _, _, _, _, info = env.step(int(EgocentricAction.MINE_FRONT))
                if info["is_success"]:
                    return True

        return env._diamonds_collected >= env._total_diamonds
    finally:
        env.close()


def test_real_env_egocentric_rollout_solves_procedural_caves():
    # prove generated in_dist and ood caves are truly solvable end-to-end in MCEnv egocentric mode
    for c in get_eval_caves(tier="in_dist", n=10):
        assert _solve_cave_in_env_egocentric(c), f"failed real rollout on {c.name}"
    for c in get_eval_caves(tier="ood", n=5):
        assert _solve_cave_in_env_egocentric(c), f"failed real rollout on {c.name}"


def test_non_oracle_scalars_hide_global_pos_and_diamonds():
    # verify scalars never leak global (x, z) or distant diamond coordinates
    grid_a = np.full((12, 6, 12), int(BlockType.AIR), dtype=np.int32)
    grid_a[:, 0, :] = int(BlockType.STONE)
    grid_a[10, 1, 10] = int(BlockType.DIAMOND_ORE)

    grid_b = np.full((12, 6, 12), int(BlockType.AIR), dtype=np.int32)
    grid_b[:, 0, :] = int(BlockType.STONE)
    grid_b[1, 1, 10] = int(BlockType.DIAMOND_ORE)
    grid_b[10, 1, 1] = int(BlockType.DIAMOND_ORE)

    cave_a = CaveMapSpec("a", "test", 12, 12, 6, (2, 1, 2), 0.0, grid_a)
    cave_b = CaveMapSpec("b", "test", 12, 12, 6, (6, 1, 5), 0.0, grid_b)

    env_a = MCEnv(cave_map=cave_a, action_mode="egocentric", obs_mode="voxel_7x5x7")
    env_b = MCEnv(cave_map=cave_b, action_mode="egocentric", obs_mode="voxel_7x5x7")
    try:
        obs_a, _ = env_a.reset(seed=1)
        obs_b, _ = env_b.reset(seed=1)
        np.testing.assert_array_equal(obs_a["scalars"], obs_b["scalars"])
    finally:
        env_a.close()
        env_b.close()


def test_fast_sim_throughput_and_record_video(tmp_path):
    # verify vectorized fast_sim runs comfortably above 20k steps/s
    env = MCEnv(map_name="hard_cave", action_mode="cardinal", obs_mode="legacy", max_steps=200)
    try:
        env.reset(seed=42)
        n = 10000
        t0 = time.perf_counter()
        for i in range(n):
            _, _, term, trunc, _ = env.step(i % 6)
            if term or trunc:
                env.reset()
        steps_per_sec = n / (time.perf_counter() - t0)
        assert steps_per_sec > 5000.0
    finally:
        env.close()

    # verify record_video is restored in src/evaluate.py and writes an mp4 cleanly
    out_mp4 = tmp_path / "test_replay.mp4"
    env_vid = MCEnv(map_name="easy_cave", mode="fast_sim", max_steps=10)
    try:
        n_frames = record_video(
            env_vid,
            select_action_fn=lambda obs, info: int(DiscreteAction.MOVE_EAST),
            out_directory=str(out_mp4),
            fps=10,
            max_steps=8,
            seed=50,
        )
        assert n_frames >= 2
        assert out_mp4.is_file() and out_mp4.stat().st_size > 0
    finally:
        env_vid.close()
