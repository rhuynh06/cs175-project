from pathlib import Path

# env parameters
MAP_NAME = "easy_cave"
MODE = "fast_sim"
STATE_DIM = 34
ACTION_DIM = 6
HIDDEN_SIZE = 64
MAX_STEPS = 100

# training and evaluation parameters
TRAIN_EPISODES = 1000
EVAL_EPISODES = 50
SEED = 50

# DQN hyperparameters
LR = 1e-3
GAMMA = 0.99
BATCH_SIZE = 64
BUFFER_CAPACITY = 50000
LEARNING_STARTS = 500
TARGET_UPDATE_FREQ = 200
MAX_EPSILON = 1.0
MIN_EPSILON = 0.05
DECAY_RATE = 0.005

# model saving
MODEL_PATH = Path(__file__).resolve().parents[2] / "outputs" / f"dqn_{MAP_NAME}.pt"

# logging
LOG_EVERY = 100
LOG_PATH = MODEL_PATH.with_suffix(".csv")
