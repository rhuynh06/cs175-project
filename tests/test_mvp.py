import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from src.mvp_environment import BaseEnv
from src.evaluate_2d import evaluate
from src.models.q_learning_2d.train import train
from src.models.q_learning_2d.agent import QLearningAgent

def test_gymnasium_contract():
    # confirm env follows the Gymnasium API
    check_env(BaseEnv(), skip_render_check=True)

@pytest.mark.parametrize("size", [3, 7, 10])
def test_random_maps_have_safe_paths_and_repeatable_seeds(size):
    env = BaseEnv(size=size)
    layouts = set()

    for seed in range(200):
        # same seeds produce the same layouts
        obs, _ = env.reset(seed=seed)
        np.testing.assert_array_equal(obs, env.reset(seed=seed)[0])
        assert env.observation_space.contains(obs)
        assert len(env.lava) == 2
        assert (1, 1) not in env.lava
        assert env.diamond != (1, 1) and env.diamond not in env.lava
        layouts.add(tuple(obs))

        # same path exists from spawn to diamond, avoiding lava (DFS)
        reached = {(1, 1)}
        pending = [(1, 1)]
        while pending:
            row, col = pending.pop()
            for dr, dc in [(-1, 0), (0, 1), (1, 0), (0, -1)]:
                cell = (row + dr, col + dc)
                if (0 <= cell[0] < env.size and 0 <= cell[1] < env.size
                        and cell not in env.lava and cell not in reached):
                    reached.add(cell)
                    pending.append(cell)
        assert env.diamond in reached

    # different seeds produce different layouts
    env.reset(seed=42)
    first = env._observation()
    assert not np.array_equal(first, env.reset()[0])

def test_edge_diamond_lava_and_timeout():
    env = BaseEnv()
    env.reset(seed=42)
    env.diamond, env.lava = (1, 2), {(2, 1), (3, 3)}

    # top edge blocks north movement (no change in position)
    env.row = 0
    before = env._observation()
    np.testing.assert_array_equal(env.step(0)[0], before)

    # all diamonds collected ends episode with success
    env.row = 1
    _, reward, terminated, truncated, info = env.step(1)
    assert (reward, terminated, truncated, info['success']) == (10, True, False, True)

    # lava contact ends episode with death
    env.reset(seed=42)
    env.lava = {(2, 1), (3, 3)}
    env.diamond = (5, 5)
    _, reward, terminated, truncated, info = env.step(2)
    assert (reward, terminated, truncated, info['died']) == (-10, True, False, True)

    # time limit ends episode with truncated
    env = BaseEnv(max_steps=1)
    env.reset(seed=42)
    env.row = 0
    _, _, terminated, truncated, _ = env.step(0)
    assert truncated and not terminated

def test_q_update_handles_terminal_and_time_limit():
    agent = QLearningAgent(4, alpha=1, gamma=0.5)
    state, next_state = (0, 10, 20, 30), (1, 10, 20, 30)
    agent.values(next_state)[:] = 4

    # terminal (success/died): reward, no next value
    agent.update(state, 0, 1, next_state, terminated=True, truncated=False)
    assert agent.q[state][0] == 1

    # terminated (time limit): reward, next value (can still earn)
    agent.update(state, 0, 1, next_state, terminated=False, truncated=True)
    assert agent.q[state][0] == 3