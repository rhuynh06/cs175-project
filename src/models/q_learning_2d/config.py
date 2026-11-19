from pathlib import Path

# env parameters
GRID_SIZE = 5
MAX_STEPS = 100

# training and evaluation parameters
TRAIN_EPISODES = 2000
EVAL_EPISODES = 100
SEED = 42 # agent rng seed
TRAIN_MAP_SEEDS = [50, 51, 52, 53, 54] # training layouts
EVAL_SEED = 54 # eval layout

# Q-learning hyperparameters
MAX_EPSILON = 1.0
MIN_EPSILON = 0.05
DECAY_RATE = 0.005

# model saving
MODEL_PATH = Path(__file__).resolve().parents[2] / "outputs" / "q_table.npz"

# logging
LOG_EVERY = 100
LOG_PATH = MODEL_PATH.with_name("q_learning_training.csv")