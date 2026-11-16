from src.environment import MCEnv
from src.models.dqn import config
from src.models.dqn.agent import DQN


def main():
    """ Train DQN on MCEnv and save weights (`python -m src.models.dqn.train`). """
    env = MCEnv(map_name=config.MAP_NAME, mode=config.MODE, max_steps=config.MAX_STEPS)
    try:
        agent = DQN(
            s_size=config.STATE_DIM,
            a_size=config.ACTION_DIM,
            h_size=config.HIDDEN_SIZE,
            lr=config.LR,
            gamma=config.GAMMA,
            batch_size=config.BATCH_SIZE,
            buffer_capacity=config.BUFFER_CAPACITY,
            target_update_freq=config.TARGET_UPDATE_FREQ,
        )
        agent.train(env, n_episodes=config.TRAIN_EPISODES)
        agent.save(config.MODEL_PATH)
        print(f"Saved DQN weights to {config.MODEL_PATH}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
