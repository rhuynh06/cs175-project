from pathlib import Path

from src.environment import STATE_DIM                       # 34
from src.environment import ACTION_SPACE_SIZE as ACTION_DIM  # 6

MAP_NAME = "easy_cave"
MODE = "fast_sim"

DISPLAY = False # true means print debug info (when agent succeeds / fails)

HIDDEN_SIZE = 128
ACTOR_LR = 0.001
CRITIC_LR = 0.001
GAMMA = 0.9 # discount factor
ENTROPY_COEF = 0.9 # high value to encourage exploration

GRID_SIZE = 5
MAX_STEPS = 100
TRAIN_EPISODES = 1000
EVAL_EPISODES = 100
SEED = 50  # Initialization, sampled actions, and environment random stream.

ACTOR_WEIGHT_PATH = Path(__file__).resolve().parents[2] / "outputs" / "actor.npz"
CRITIC_WEIGHT_PATH = Path(__file__).resolve().parents[2] / "outputs" / "critic.npz"

LOG_EVERY = 100
LOG_PATH = ACTOR_WEIGHT_PATH.with_name("a2c_training.csv")
