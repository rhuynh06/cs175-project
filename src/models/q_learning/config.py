from pathlib import Path

# env parameters
MAP_NAME = "easy_cave"  # "easy_cave", "medium_cave", "hard_cave"
MODE = "fast_sim"       # "fast_sim", "craftground"
MAX_STEPS = 100

# training and evaluation parameters
TRAIN_EPISODES = 2000
EVAL_EPISODES = 50
SEED = 50

# Q-learning hyperparameters
ALPHA = 0.2
GAMMA = 0.99
MAX_EPSILON = 1.0
MIN_EPSILON = 0.05
DECAY_RATE = 0.005

# model saving
MODEL_PATH = Path(__file__).resolve().parents[2] / "outputs" / f"q_learning_{MAP_NAME}.npz"

# logging
LOG_EVERY = 100
LOG_PATH = MODEL_PATH.with_suffix(".csv")
