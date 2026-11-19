from pathlib import Path

from src.environment import STATE_DIM                       # 34
from src.environment import ACTION_SPACE_SIZE as ACTION_DIM  # 6

GRID_SIZE = 5
MAX_STEPS = 100
TRAIN_EPISODES = 1000
EVAL_EPISODES = 100
TRAIN_MAP_SEEDS = [50, 51, 52, 53, 54] # training layouts
EVAL_SEED = 54 # eval layout

ACTOR_WEIGHT_PATH = Path(__file__).resolve().parents[3] / "weights" / "actor.npz"
CRITIC_WEIGHT_PATH = Path(__file__).resolve().parents[3] / "weights" / "critic.npz"

# LOG_EVERY = 100
# LOG_PATH = ACTOR_WEIGHT_PATH.with_name("a2c_training.csv")
