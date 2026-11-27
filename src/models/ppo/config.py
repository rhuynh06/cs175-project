from pathlib import Path

from src.environment import STATE_DIM                       # 34
from src.environment import ACTION_SPACE_SIZE as ACTION_DIM  # 6

MAP_NAME = "easy_cave"
MODE = "fast_sim"
HIDDEN_SIZE = 64

MAX_STEPS = 100
TRAIN_EPISODES = 2000
EVAL_EPISODES = 50
SEED = 50

LR = 3e-4
GAMMA = 0.99
ENTROPY_COEF = 0.1
CLIP_EPS = 0.2
BATCH_SIZE = 256
ROLLOUT_SIZE = 128

MODEL_PATH = Path(__file__).resolve().parents[2] / "outputs" / "ppo.pt"
LOG_EVERY = 100
LOG_PATH = MODEL_PATH.with_name("ppo_training.csv")
