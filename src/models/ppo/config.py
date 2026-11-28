from pathlib import Path

from src.environment import STATE_DIM                       # 34
from src.environment import ACTION_SPACE_SIZE as ACTION_DIM  # 6

MAP_NAME = "easy_cave"
MODE = "fast_sim"
HIDDEN_SIZE = 128

MAX_STEPS = 100
TRAIN_EPISODES = 5000
EVAL_EPISODES = 50
SEED = 50

LR = 0.0005
GAMMA = 0.9
ENTROPY_COEF = 0.9
CLIP_EPS = 0.2
BATCH_SIZE = 64
ROLLOUT_SIZE = 512
EPOCHS = 4

MODEL_PATH = Path(__file__).resolve().parents[2] / "outputs" / "ppo.npz"
LOG_EVERY = 100
LOG_PATH = MODEL_PATH.with_name("ppo_training.csv")
