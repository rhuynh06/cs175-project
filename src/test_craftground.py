# Quick smoke test script to verify MCEnv works in both fast_sim (numpy) and live 3d craftground modes
# Run from repo root:
#   python -m src.test_craftground --mode fast_sim
#   python -m src.test_craftground --mode craftground

import argparse
import sys

from gymnasium.utils.env_checker import check_env

from src.environment import ACTION_NAMES, MCEnv, ensure_java_21


def run_smoke_test(mode="fast_sim", steps=15, port=8023):
    """ Verify MCEnv reset/step/render on easy_cave using a hardcoded path around lava to the diamond. """
    print(f"python: {sys.version.split()[0]} | java 21 home: {ensure_java_21()}")

    # small 128x128 frame size here just so craftground boots and steps quickly during testing
    env = MCEnv(map_name="easy_cave", mode=mode, max_steps=50, port=port, image_width=128, image_height=128)
    try:
        if mode == "fast_sim":
            # built-in gymnasium API check to make sure observation_space and reset/step types match
            check_env(env, skip_render_check=True)
            print("gymnasium check_env passed")

        obs, info = env.reset(seed=50)
        print(f"reset obs shape={obs.shape}, start info={info}")

        # scripted action sequence on easy_cave (spawn at 1,1,1):
        # move east 4 times (action 2) to x=5, south 3 times (action 1) to z=4 to dodge the center lava pool,
        # then mine (action 5) facing south into the diamond ore at (5, 1, 5)
        demo_actions = [2, 2, 2, 2, 1, 1, 1, 5]
        total_reward = 0.0

        for t in range(steps):
            action = demo_actions[t % len(demo_actions)]
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            print(
                f"step {t + 1}: {ACTION_NAMES[action]} | pos={info['pos']} | "
                f"reward={reward:.1f} | diamonds={info['diamonds_collected']}"
            )
            if terminated or truncated:
                print(f"episode finished at step {t + 1}, total reward={total_reward:.1f}")
                break

        frame = env.render()
        if frame is not None:
            print(f"rendered frame shape={frame.shape}, dtype={frame.dtype}")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smoke test for MCEnv")
    parser.add_argument("--mode", choices=["fast_sim", "craftground"], default="fast_sim")
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--port", type=int, default=8023)
    args = parser.parse_args()
    run_smoke_test(mode=args.mode, steps=args.steps, port=args.port)
