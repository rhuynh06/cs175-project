from src.environment import MCEnv
from src.models.ppo import config
from src.models.ppo.agent import PPOAgent

import torch

def main():
    """ Starter entry point for training PPO (`python -m src.models.ppo.train`). """
    env = MCEnv(map_name=config.MAP_NAME, mode=config.MODE, max_steps=config.MAX_STEPS)
    try:
        agent = PPOAgent(
            s_size=config.STATE_DIM,
            a_size=config.ACTION_DIM,
            h_size=config.HIDDEN_SIZE,
            lr=config.LR,
            gamma=config.GAMMA,
            seed=config.SEED,
            clip_eps=config.CLIP_EPS,
        )
        # load weights
        # agent.load(config.MODEL_PATH) # comment out if training from scratch

        # train
        agent.train(env, n_episodes=config.TRAIN_EPISODES, log_path=config.LOG_PATH)

        # save weights
        agent.save(config.MODEL_PATH)
        print(f"Saved PPO weights to {config.MODEL_PATH}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
