from src.environment import MCEnv
from src.models.policy_gradient import config
from src.models.policy_gradient.agent import PG


def main():
    """ Train REINFORCE on MCEnv and save weights (`python -m src.models.policy_gradient.train`). """
    env = MCEnv(map_name=config.MAP_NAME, mode=config.MODE, max_steps=config.MAX_STEPS)
    try:
        pg = PG(
            env=env,
            s_size=config.STATE_DIM,
            a_size=config.ACTION_DIM,
            h_size=config.HIDDEN_SIZE,
            lr=config.LR,
            gamma=config.GAMMA,
        )

        # load weights
        # pg.load(config.MODEL_PATH) # comment out if training from scratch

        # train
        scores = pg.train(n_episodes=5000, log_path=config.LOG_PATH)
                                    # config.TRAIN_EPISODES

        # save weights
        pg.save(config.MODEL_PATH)
        # print(f"Saved REINFORCE weights to {config.MODEL_PATH}")

    finally:
        env.close()


if __name__ == "__main__":
    main()
