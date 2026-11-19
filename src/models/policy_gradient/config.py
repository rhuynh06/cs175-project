from pathlib import Path

from src.environment import STATE_DIM # 6
from src.environment import ACTION_SPACE_SIZE as ACTION_DIM # 34

MAP_NAME = "easy_cave"
MODE = "fast_sim"
HIDDEN_SIZE = 64

MAX_STEPS = 100
TRAIN_EPISODES = 2000
EVAL_EPISODES = 50
SEED = 50

LR = 1e-3
GAMMA = 0.99

MODEL_PATH = Path(__file__).resolve().parents[3] / "weights" / "reinforce.npz"

LOG_EVERY = 100
LOG_PATH = MODEL_PATH.with_name("reinforce_training.csv")
