# Parameterized multi-elevation 3D procedural cave generator with strict lava-basin enclosure
# and deterministic 3D BFS solvability verification.

from collections import deque
import numpy as np

from src.cave_maps import BlockType, CaveMapSpec


# disjoint seed ranges so training, validation, and held-out evaluation caves never overlap
TRAIN_SEED_START = 0
TRAIN_SEED_END = 100000
VAL_SEED_START = 100000
EVAL_IN_DIST_SEED_START = 200000
EVAL_OOD_SEED_START = 300000
EVAL_OOD_XL_SEED_START = 400000

CARDINAL_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))
CARDINAL_YAWS = (0.0, 90.0, 180.0, -90.0)

# tier presets matching the local voxel observation window and larger zero-shot scaling tests
PROCEDURAL_TIERS = {
    "in_dist": {
        "width_range": (9, 12),
        "height_range": (6, 7),
        "length_range": (9, 12),
        "diamonds_range": (1, 2),
        "lava_pools_range": (1, 2),
        "pool_size_range": (2, 4),
        "max_elevation": 2,
        "walls_range": (1, 2),
        "pillars_range": (2, 4),
    },
    "ood": {
        "width_range": (14, 16),
        "height_range": (7, 8),
        "length_range": (14, 16),
        "diamonds_range": (2, 3),
        "lava_pools_range": (2, 4),
        "pool_size_range": (3, 6),
        "max_elevation": 2,
        "walls_range": (2, 4),
        "pillars_range": (4, 7),
    },
    "ood_xl": {
        "width_range": (18, 20),
        "height_range": (7, 8),
        "length_range": (18, 20),
        "diamonds_range": (3, 4),
        "lava_pools_range": (3, 5),
        "pool_size_range": (3, 6),
        "max_elevation": 2,
        "walls_range": (3, 5),
        "pillars_range": (6, 9),
    },
}


def check_lava_basins_enclosed(grid):
    """ Verify every lava block has solid/lava support beneath and on all 4 horizontal sides. """
    w, h, l = grid.shape
    lava_coords = np.argwhere(grid == int(BlockType.LAVA))
    if len(lava_coords) == 0:
        return True

    base_solid = (int(BlockType.STONE), int(BlockType.BEDROCK))
    rim_ground = (int(BlockType.STONE), int(BlockType.BEDROCK), int(BlockType.LAVA))
    # elevated lava rims must be bedrock or lava so mining stone can never cause a lava flood
    rim_elevated = (int(BlockType.BEDROCK), int(BlockType.LAVA))

    for x, y, z in lava_coords:
        x, y, z = int(x), int(y), int(z)
        # bottom check: y=0 sits directly on the outer bedrock shell
        if y > 0 and int(grid[x, y - 1, z]) not in base_solid:
            return False

        allowed_rim = rim_ground if y == 0 else rim_elevated
        for dx, dz in CARDINAL_DIRS:
            nx, nz = x + dx, z + dz
            # outside grid bounds is solid outer bedrock
            if 0 <= nx < w and 0 <= nz < l:
                if int(grid[nx, y, nz]) not in allowed_rim:
                    return False

    return True

# block ids: 0=air, 1=stone, 2=lava, 3=diamond, 4=bedrock
def _is_safe_mineable_fast(g, w, h, l, x, y, z):
    """ Check if a block can be safely mined without breaking bedrock or opening a lava basin. """
    if not (0 <= x < w and 0 <= y < h and 0 <= z < l):
        return False
    bval = g[x][y][z]
    if bval != 1 and bval != 3:
        return False
    if y + 1 < h and g[x][y + 1][z] == 2:
        return False
    if x + 1 < w and g[x + 1][y][z] == 2:
        return False
    if x - 1 >= 0 and g[x - 1][y][z] == 2:
        return False
    if z + 1 < l and g[x][y][z + 1] == 2:
        return False
    if z - 1 >= 0 and g[x][y][z - 1] == 2:
        return False
    return True


def verify_cave_solvable(cave_map, min_reachable=10):
    """ Run a deterministic 3D BFS confirming every diamond is reachable without touching lava. """
    grid = cave_map.grid
    w, h, l = grid.shape

    if not check_lava_basins_enclosed(grid):
        return False

    diamonds = {
        (int(x), int(y), int(z))
        for x, y, z in np.argwhere(grid == int(BlockType.DIAMOND_ORE))
    }
    if not diamonds:
        return False

    g = grid.tolist()
    sx, sy, sz = (int(v) for v in cave_map.spawn)
    if not (0 <= sx < w and 0 <= sy < h and 0 <= sz < l):
        return False
    if g[sx][sy][sz] != 0:
        return False
    if sy + 1 >= h or g[sx][sy + 1][sz] != 0:
        return False
    spawn_floor = 4 if sy == 0 else g[sx][sy - 1][sz]
    if spawn_floor == 0 or spawn_floor == 2:
        return False

    visited = {(sx, sy, sz)}
    queue = deque([(sx, sy, sz)])
    reached_diamonds = set()

    while queue:
        x, y, z = queue.popleft()
        cur_headroom_air = (y + 2 < h and g[x][y + 2][z] == 0)

        for dx, dz in CARDINAL_DIRS:
            nx, nz = x + dx, z + dz
            if not (0 <= nx < w and 0 <= nz < l):
                continue

            # check if facing (nx, nz) from (x, y, z) lets the agent mine a diamond at foot or head level
            if (nx, y, nz) in diamonds:
                reached_diamonds.add((nx, y, nz))
            if (nx, y + 1, nz) in diamonds:
                reached_diamonds.add((nx, y + 1, nz))

            # transition 1: 1-block climbable jump up with verified ceiling headroom at (x, y + 2, z)
            if cur_headroom_air:
                ledge_b = g[nx][y][nz]
                if (
                    (ledge_b == 1 or ledge_b == 4)
                    and g[nx][y + 1][nz] == 0
                    and g[nx][y + 2][nz] == 0
                ):
                    nxt = (nx, y + 1, nz)
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)

            # transition 2: flat walk, mine-and-walk through non-bedrock blocks, or safe drop down
            foot_b = g[nx][y][nz]
            head_b = g[nx][y + 1][nz] if y + 1 < h else 4
            foot_ok = foot_b == 0 or _is_safe_mineable_fast(g, w, h, l, nx, y, nz)
            head_ok = head_b == 0 or _is_safe_mineable_fast(g, w, h, l, nx, y + 1, nz)
            if not (foot_ok and head_ok):
                continue

            # apply gravity down to y = 0, stopping on solid floor or lava
            ny = y
            while ny > 0 and g[nx][ny - 1][nz] == 0:
                ny -= 1

            # reject landing in or directly on top of lava
            if g[nx][ny][nz] == 2:
                continue
            if ny > 0 and g[nx][ny - 1][nz] == 2:
                continue

            # if we dropped down, landing head space must already be air
            if ny < y and (ny + 1 >= h or g[nx][ny + 1][nz] != 0):
                continue

            nxt = (nx, ny, nz)
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)

    return len(reached_diamonds) == len(diamonds) and len(visited) >= min(min_reachable, w * l // 3)


def _add_terraces(floor_y, rng, max_floor_y):
    """ Sculpt 2 to 3 walkable elevation levels with guaranteed 1-block climbable ramps. """
    w, l = floor_y.shape
    if max_floor_y < 1:
        return

    # add 1 to 3 mid-level plateaus (floor_y = 1, walkable y = 2)
    n_mid = int(rng.integers(1, 4))
    for _ in range(n_mid):
        pw = int(rng.integers(max(2, w // 3), max(3, int(w * 0.65)) + 1))
        pl = int(rng.integers(max(2, l // 3), max(3, int(l * 0.65)) + 1))
        x0 = int(rng.integers(0, max(1, w - pw + 1)))
        z0 = int(rng.integers(0, max(1, l - pl + 1)))
        floor_y[x0 : x0 + pw, z0 : z0 + pl] = np.maximum(
            floor_y[x0 : x0 + pw, z0 : z0 + pl], 1
        )

    # add 1 to 2 upper terraces (floor_y = 2, walkable y = 3) when room height supports it
    if max_floor_y >= 2:
        n_high = int(rng.integers(1, 3))
        for _ in range(n_high):
            pw = int(rng.integers(2, max(3, int(w * 0.45)) + 1))
            pl = int(rng.integers(2, max(3, int(l * 0.45)) + 1))
            x0 = int(rng.integers(0, max(1, w - pw + 1)))
            z0 = int(rng.integers(0, max(1, l - pl + 1)))
            floor_y[x0 : x0 + pw, z0 : z0 + pl] = np.maximum(
                floor_y[x0 : x0 + pw, z0 : z0 + pl], 2
            )

    # keep at least some base-level floor (floor_y = 0) so the room always has multi-level contrast
    if not np.any(floor_y == 0):
        x0 = int(rng.integers(0, max(1, w - 3)))
        z0 = int(rng.integers(0, max(1, l - 3)))
        floor_y[x0 : x0 + 3, z0 : z0 + 3] = 0

    # smooth any pure 2-block cliffs by adding a couple 1-block stepping stones next to level-2 blocks
    for level in range(2, max_floor_y + 1):
        cells = np.argwhere(floor_y == level)
        if len(cells) == 0:
            continue
        has_ramp = False
        candidates = []
        for cx, cz in cells:
            cx, cz = int(cx), int(cz)
            for dx, dz in CARDINAL_DIRS:
                nx, nz = cx + dx, cz + dz
                if 0 <= nx < w and 0 <= nz < l:
                    if floor_y[nx, nz] == level - 1:
                        has_ramp = True
                    elif floor_y[nx, nz] < level - 1:
                        candidates.append((nx, nz))
        if not has_ramp and candidates:
            rng.shuffle(candidates)
            for rx, rz in candidates[:2]:
                floor_y[rx, rz] = level - 1


def _place_lava_pools(grid, floor_y, rng, spawn, num_pools, pool_size_range):
    """ Carve strictly basin-enclosed lava pools (stone-rimmed at y=0, bedrock-rimmed if elevated). """
    w, h, l = grid.shape
    sx, _, sz = spawn
    placed_pools = 0

    for _ in range(num_pools * 12):
        if placed_pools >= num_pools:
            break

        # pick a seed tile at least 2 cells away from spawn with clear air above it
        cx = int(rng.integers(0, w))
        cz = int(rng.integers(0, l))
        if abs(cx - sx) + abs(cz - sz) < 2:
            continue
        ly = int(floor_y[cx, cz])
        # allow lava mostly on main floor (y=0) and occasionally on level-1 terraces (y=1)
        if ly > 1:
            continue
        if ly == 1 and rng.random() > 0.35:
            continue
        if grid[cx, ly, cz] != int(BlockType.STONE):
            continue
        if ly + 1 >= h or grid[cx, ly + 1, cz] != int(BlockType.AIR):
            continue

        target_size = int(rng.integers(pool_size_range[0], pool_size_range[1] + 1))
        pool = [(cx, cz)]
        pool_set = {(cx, cz)}

        # grow a contiguous organic pool shape on the same floor elevation
        for _ in range(target_size * 4):
            if len(pool) >= target_size:
                break
            bx, bz = pool[int(rng.integers(0, len(pool)))]
            dx, dz = CARDINAL_DIRS[int(rng.integers(0, 4))]
            nx, nz = bx + dx, bz + dz
            if not (0 <= nx < w and 0 <= nz < l):
                continue
            if (nx, nz) in pool_set:
                continue
            if abs(nx - sx) + abs(nz - sz) < 2:
                continue
            if int(floor_y[nx, nz]) != ly:
                continue
            if grid[nx, ly, nz] != int(BlockType.STONE):
                continue
            if grid[nx, ly + 1, nz] != int(BlockType.AIR):
                continue
            pool.append((nx, nz))
            pool_set.add((nx, nz))

        # verify every horizontal boundary neighbor is solid at y=ly (never air) so lava never leaks
        rim_cells = []
        valid_basin = True
        for px, pz in pool:
            if ly > 0 and grid[px, ly - 1, pz] not in (int(BlockType.STONE), int(BlockType.BEDROCK)):
                valid_basin = False
                break
            for dx, dz in CARDINAL_DIRS:
                nx, nz = px + dx, pz + dz
                if not (0 <= nx < w and 0 <= nz < l):
                    continue
                if (nx, nz) in pool_set:
                    continue
                # boundary block must be solid stone/bedrock or existing lava (never air)
                if grid[nx, ly, nz] not in (
                    int(BlockType.STONE),
                    int(BlockType.BEDROCK),
                    int(BlockType.LAVA),
                ):
                    valid_basin = False
                    break
                if grid[nx, ly, nz] != int(BlockType.LAVA):
                    rim_cells.append((nx, nz))
            if not valid_basin:
                break

        if not valid_basin:
            continue

        # stamp lava blocks and lock elevated basin walls with bedrock so mining cannot cause a flood
        for px, pz in pool:
            grid[px, ly, pz] = int(BlockType.LAVA)
        if ly >= 1:
            for rx, rz in rim_cells:
                grid[rx, ly, rz] = int(BlockType.BEDROCK)

        placed_pools += 1


def _place_walls_pillars_arches(grid, floor_y, rng, spawn, num_walls, num_pillars):
    """ Add 2-high stone walls, full-height pillars, and occasional cave arches for 3D structure. """
    w, h, l = grid.shape
    sx, _, sz = spawn

    # short floor-to-ceiling cave partition walls that agents can route around or tunnel through
    for _ in range(num_walls):
        horizontal = bool(rng.integers(0, 2))
        wall_len = int(rng.integers(2, min(5, max(3, min(w, l) // 2))))
        x0 = int(rng.integers(1, max(2, w - 1)))
        z0 = int(rng.integers(1, max(2, l - 1)))
        for k in range(wall_len):
            wx = x0 + (k if horizontal else 0)
            wz = z0 + (0 if horizontal else k)
            if not (0 <= wx < w and 0 <= wz < l):
                break
            if abs(wx - sx) + abs(wz - sz) <= 1:
                continue
            fy = int(floor_y[wx, wz])
            if grid[wx, fy, wz] == int(BlockType.LAVA):
                continue
            grid[wx, fy + 1 : h, wz] = int(BlockType.STONE)

    # vertical cave pillars spanning floor to ceiling
    placed_pillars = 0
    for _ in range(num_pillars * 5):
        if placed_pillars >= num_pillars:
            break
        px = int(rng.integers(1, max(2, w - 1)))
        pz = int(rng.integers(1, max(2, l - 1)))
        if abs(px - sx) + abs(pz - sz) <= 1:
            continue
        fy = int(floor_y[px, pz])
        if grid[px, fy, pz] == int(BlockType.LAVA):
            continue
        grid[px, fy + 1 : h, pz] = int(BlockType.STONE)
        placed_pillars += 1

    # optional ceiling beam / cave arch on ~45% of rooms (keeps 2-block walking height clear below)
    if h >= 6 and rng.random() < 0.45:
        horizontal = bool(rng.integers(0, 2))
        arch_len = int(rng.integers(2, 4))
        x0 = int(rng.integers(1, max(2, w - 2)))
        z0 = int(rng.integers(1, max(2, l - 2)))
        for k in range(arch_len):
            ax = x0 + (k if horizontal else 0)
            az = z0 + (0 if horizontal else k)
            if not (0 <= ax < w and 0 <= az < l):
                break
            fy = int(floor_y[ax, az])
            beam_y = fy + 3
            if beam_y < h and abs(ax - sx) + abs(az - sz) > 1:
                grid[ax, beam_y, az] = int(BlockType.STONE)


def _place_diamonds(grid, floor_y, rng, spawn, num_diamonds):
    """ Place diamonds across multiple elevations, mixing open ledges and stone-tucked alcoves. """
    w, h, l = grid.shape
    sx, sy, sz = spawn

    # gather candidate floor tiles that are clear of spawn and not adjacent to lava
    candidates_elevated = []
    candidates_ground = []

    for x in range(w):
        for z in range(l):
            if abs(x - sx) + abs(z - sz) < 3:
                continue
            fy = int(floor_y[x, z])
            dy = fy + 1
            if dy >= h - 1:
                continue
            if grid[x, fy, z] not in (int(BlockType.STONE), int(BlockType.BEDROCK)):
                continue
            # make sure the diamond position isn't horizontally touching any lava
            touches_lava = False
            for dx, dz in CARDINAL_DIRS:
                nx, nz = x + dx, z + dz
                if 0 <= nx < w and 0 <= nz < l and grid[nx, dy, nz] == int(BlockType.LAVA):
                    touches_lava = True
                    break
            if touches_lava:
                continue
            # require at least one non-lava adjacent floor tile so the agent can stand next to it
            has_approach = False
            for dx, dz in CARDINAL_DIRS:
                nx, nz = x + dx, z + dz
                if 0 <= nx < w and 0 <= nz < l:
                    nfy = int(floor_y[nx, nz])
                    if grid[nx, nfy, nz] != int(BlockType.LAVA) and abs(nfy - fy) <= 1:
                        has_approach = True
                        break
            if not has_approach:
                continue
            if fy >= 1:
                candidates_elevated.append((x, dy, z))
            else:
                candidates_ground.append((x, dy, z))

    rng.shuffle(candidates_elevated)
    rng.shuffle(candidates_ground)

    # prioritize at least one elevated diamond so multi-level climbing gets exercised
    ordered = []
    if num_diamonds == 1:
        if rng.random() < 0.65 and candidates_elevated:
            ordered = candidates_elevated + candidates_ground
        else:
            ordered = candidates_ground + candidates_elevated
    else:
        # interleave elevated and ground candidates for height diversity
        i, j = 0, 0
        while i < len(candidates_elevated) or j < len(candidates_ground):
            if i < len(candidates_elevated):
                ordered.append(candidates_elevated[i])
                i += 1
            if j < len(candidates_ground):
                ordered.append(candidates_ground[j])
                j += 1

    placed = []
    for cand in ordered:
        if len(placed) >= num_diamonds:
            break
        cx, cy, cz = cand
        # keep diamonds reasonably spread out across the cave
        if any(abs(cx - px) + abs(cz - pz) < 3 for px, _, pz in placed):
            continue
        grid[cx, cy, cz] = int(BlockType.DIAMOND_ORE)
        # clear block directly above diamond so it stands out visually in 3d
        if cy + 1 < h:
            grid[cx, cy + 1, cz] = int(BlockType.AIR)
        # tuck roughly 40% of diamonds behind a 1-block stone screen so agents practice mining through stone
        if rng.random() < 0.40:
            side_dirs = list(CARDINAL_DIRS)
            rng.shuffle(side_dirs)
            for dx, dz in side_dirs:
                nx, nz = cx + dx, cz + dz
                if not (0 <= nx < w and 0 <= nz < l):
                    continue
                if abs(nx - sx) + abs(nz - sz) <= 1:
                    continue
                if int(floor_y[nx, nz]) != cy - 1:
                    continue
                if grid[nx, cy - 1, nz] == int(BlockType.LAVA):
                    continue
                if grid[nx, cy, nz] == int(BlockType.AIR):
                    grid[nx, cy : h, nz] = int(BlockType.STONE)
                    break
        placed.append(cand)

    # fallback if spacing constraint was too tight
    if len(placed) < num_diamonds:
        for cand in ordered:
            if len(placed) >= num_diamonds:
                break
            if cand in placed:
                continue
            cx, cy, cz = cand
            grid[cx, cy, cz] = int(BlockType.DIAMOND_ORE)
            if cy + 1 < h:
                grid[cx, cy + 1, cz] = int(BlockType.AIR)
            placed.append(cand)

    return len(placed) == num_diamonds


def generate_procedural_cave(
    width=10,
    height=6,
    length=10,
    num_diamonds=2,
    num_lava_pools=2,
    pool_size_range=(2, 4),
    max_elevation=2,
    num_walls=2,
    num_pillars=3,
    seed=None,
    name=None,
    difficulty="procedural",
    max_attempts=60,
):
    """ Generate a solvable, basin-enclosed, multi-elevation 3D CaveMapSpec. """
    if width < 6 or length < 6 or height < 5:
        raise ValueError("Procedural caves require width >= 6, length >= 6, and height >= 5")

    rng = np.random.default_rng(seed)
    # leave at least 3 blocks above highest walkable floor (feet, head, jump headroom)
    max_floor_y = max(0, min(int(max_elevation), height - 4))
    cave_name = name if name is not None else f"proc_{width}x{height}x{length}_s{seed}"

    for _ in range(max_attempts):
        floor_y = np.zeros((width, length), dtype=np.int32)
        _add_terraces(floor_y, rng, max_floor_y)

        # build solid stone terrain up to floor_y[x, z] and air above
        grid = np.full((width, height, length), int(BlockType.AIR), dtype=np.int32)
        ys = np.arange(height, dtype=np.int32)[None, :, None]
        grid[ys <= floor_y[:, None, :]] = int(BlockType.STONE)

        # pick a spawn cell (prefer lower or mid level so agent climbs up during the episode)
        spawn_candidates = np.argwhere(floor_y <= min(1, max_floor_y))
        if len(spawn_candidates) == 0:
            spawn_candidates = np.argwhere(floor_y >= 0)
        pick = spawn_candidates[int(rng.integers(0, len(spawn_candidates)))]
        sx, sz = int(pick[0]), int(pick[1])
        sy = int(floor_y[sx, sz]) + 1
        spawn = (sx, sy, sz)
        spawn_yaw = float(CARDINAL_YAWS[int(rng.integers(0, len(CARDINAL_YAWS)))])

        _place_walls_pillars_arches(grid, floor_y, rng, spawn, num_walls, num_pillars)
        _place_lava_pools(grid, floor_y, rng, spawn, num_lava_pools, pool_size_range)
        ok_diamonds = _place_diamonds(grid, floor_y, rng, spawn, num_diamonds)
        if not ok_diamonds:
            continue

        # guarantee spawn cell and headroom are open air
        grid[sx, sy, sz] = int(BlockType.AIR)
        if sy + 1 < height:
            grid[sx, sy + 1, sz] = int(BlockType.AIR)

        cave = CaveMapSpec(
            name=cave_name,
            difficulty=difficulty,
            width=width,
            length=length,
            height=height,
            spawn=spawn,
            spawn_yaw=spawn_yaw,
            grid=grid,
        )
        if verify_cave_solvable(cave):
            return cave

    # guaranteed solvable fallback terrace layout if random attempts ever hit an unlucky corner case
    grid = np.full((width, height, length), int(BlockType.AIR), dtype=np.int32)
    grid[:, 0, :] = int(BlockType.STONE)
    mid_x = width // 2
    grid[mid_x:, 1, :] = int(BlockType.STONE)
    if max_floor_y >= 2 and width >= 8:
        grid[width - 3 :, 2, :] = int(BlockType.STONE)
    # enclosed lava pool at y=0 away from spawn
    if num_lava_pools >= 1:
        grid[2:4, 0, max(2, length // 2)] = int(BlockType.LAVA)
    # place diamonds on upper terrace and ground corner
    grid[width - 2, 3 if max_floor_y >= 2 and width >= 8 else 2, length - 2] = int(
        BlockType.DIAMOND_ORE
    )
    if num_diamonds >= 2:
        grid[1, 1, length - 2] = int(BlockType.DIAMOND_ORE)
    if num_diamonds >= 3:
        grid[mid_x + 1, 2, 1] = int(BlockType.DIAMOND_ORE)
    if num_diamonds >= 4 and mid_x >= 3:
        grid[mid_x - 2, 1, 1] = int(BlockType.DIAMOND_ORE)

    return CaveMapSpec(
        name=cave_name,
        difficulty=difficulty,
        width=width,
        length=length,
        height=height,
        spawn=(1, 1, 1),
        spawn_yaw=0.0,
        grid=grid,
    )


def sample_procedural_cave(tier="in_dist", seed=None):
    """ Sample a procedural multi-elevation cave from 'in_dist', 'ood', or 'ood_xl'. """
    if tier not in PROCEDURAL_TIERS:
        raise ValueError(f"Unknown procedural tier {tier!r}. Expected one of {list(PROCEDURAL_TIERS)}")

    cfg = PROCEDURAL_TIERS[tier]
    rng = np.random.default_rng(seed)

    width = int(rng.integers(cfg["width_range"][0], cfg["width_range"][1] + 1))
    height = int(rng.integers(cfg["height_range"][0], cfg["height_range"][1] + 1))
    length = int(rng.integers(cfg["length_range"][0], cfg["length_range"][1] + 1))
    num_diamonds = int(rng.integers(cfg["diamonds_range"][0], cfg["diamonds_range"][1] + 1))
    num_lava_pools = int(rng.integers(cfg["lava_pools_range"][0], cfg["lava_pools_range"][1] + 1))
    num_walls = int(rng.integers(cfg["walls_range"][0], cfg["walls_range"][1] + 1))
    num_pillars = int(rng.integers(cfg["pillars_range"][0], cfg["pillars_range"][1] + 1))
    inner_seed = int(rng.integers(0, 2**31 - 1))

    tag = f"s{seed}" if seed is not None else "rand"
    return generate_procedural_cave(
        width=width,
        height=height,
        length=length,
        num_diamonds=num_diamonds,
        num_lava_pools=num_lava_pools,
        pool_size_range=cfg["pool_size_range"],
        max_elevation=cfg["max_elevation"],
        num_walls=num_walls,
        num_pillars=num_pillars,
        seed=inner_seed,
        name=f"proc_{tier}_{tag}",
        difficulty=tier,
    )


def get_val_caves(tier="in_dist", n=25, start_seed=None):
    """ Return a deterministic list of held-out validation caves disjoint from train and eval sets. """
    base = VAL_SEED_START if start_seed is None else int(start_seed)
    return [sample_procedural_cave(tier=tier, seed=base + i) for i in range(n)]


def get_eval_caves(tier="in_dist", n=50, start_seed=None):
    """ Return a deterministic list of unseen evaluation caves for 'in_dist', 'ood', or 'ood_xl'. """
    if start_seed is None:
        tier_seeds = {
            "in_dist": EVAL_IN_DIST_SEED_START,
            "ood": EVAL_OOD_SEED_START,
            "ood_xl": EVAL_OOD_XL_SEED_START,
        }
        base = tier_seeds.get(tier, EVAL_OOD_SEED_START)
    else:
        base = int(start_seed)
    return [sample_procedural_cave(tier=tier, seed=base + i) for i in range(n)]


def make_cave_generator(tier="in_dist", seed_low=TRAIN_SEED_START, seed_high=TRAIN_SEED_END):
    """ Build a callable(seed) that samples training caves strictly inside [seed_low, seed_high). """
    span = max(1, int(seed_high) - int(seed_low))

    def _generate(seed=None):
        if seed is None:
            chosen = int(np.random.default_rng().integers(seed_low, seed_high))
        else:
            chosen = int(seed_low) + (int(seed) % span)
        return sample_procedural_cave(tier=tier, seed=chosen)

    return _generate
