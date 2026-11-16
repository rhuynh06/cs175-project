from pathlib import Path

MAP_NAME = "easy_cave"
MODE = "fast_sim"
STATE_DIM = 34
ACTION_DIM = 6
HIDDEN_SIZE = 64

MAX_STEPS = 100
TRAIN_EPISODES = 2000
EVAL_EPISODES = 50
SEED = 50

LR = 3e-4
GAMMA = 0.99
CLIP_EPS = 0.2

MODEL_PATH = Path(__file__).resolve().parents[2] / "outputs" / "ppo.pt"
LOG_EVERY = 100
LOG_PATH = MODEL_PATH.with_name("ppo_training.csv")
