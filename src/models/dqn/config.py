from pathlib import Path

from src.environment import STATE_DIM # 6
from src.environment import ACTION_SPACE_SIZE as ACTION_DIM # 34

MAP_NAME = "easy_cave"
MODE = "fast_sim"
HIDDEN_SIZE = 64

MAX_STEPS = 100
TRAIN_EPISODES = 1000
EVAL_EPISODES = 50
SEED = 50

LR = 1e-3
GAMMA = 0.99
BATCH_SIZE = 64
BUFFER_CAPACITY = 50000
TARGET_UPDATE_FREQ = 200

MAX_EPSILON = 1.0
MIN_EPSILON = 0.05
DECAY_RATE = 0.005

MODEL_PATH = Path(__file__).resolve().parents[2] / "outputs" / "dqn.pt"
LOG_EVERY = 100
LOG_PATH = MODEL_PATH.with_name("dqn_training.csv")
