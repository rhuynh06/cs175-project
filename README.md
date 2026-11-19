# CS 175: Minecraft Agent to Find Diamonds

Team:
- Sarah Matsuura (`matsuus1@uci.edu`)
- Ryan Huynh (`huynhrd1@uci.edu`)
- Nickolas Yang (`yangnx@uci.edu`)

## Setup

Run commands from the project root using **Python 3.11** and **Java 21** (OpenJDK 21 is needed for CraftGround's Minecraft 1.21 build; make sure your repo folder path has no spaces):

```sh
export JAVA_HOME=$(/usr/libexec/java_home -v 21)   # macOS
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Environments

### 1. 2D Grid MVP (`src/mvp_environment.py`)
- NxN Gymnasium grid (`BaseEnv`) with a guaranteed safe path from `(1, 1)` to a randomly placed diamond and two lava tiles.
- Observation: `(agent cell, diamond cell, lava1 cell, lava2 cell)`.
- Evaluation compares random and saved Q-learning agents on `EVAL_SEED` and displays a Pygame window.

### 2. 3D Cave Environment (`src/environment.py` and `src/cave_maps.py`)
- Bounded 3D cave layouts (`easy_cave`, `medium_cave`, `hard_cave`) with a 34-feature state vector (normalized `(x, y, z)`, `sin/cos(yaw)`, local `3x3x3` block cube, and diamond counts) and 6 discrete actions (`Move N/S/E/W`, `Jump`, `Mine` with iron pickaxe).
- `MCEnv(mode="fast_sim")`: runs the 3D cave grid in NumPy for fast training and algorithm testing.
- `MCEnv(mode="craftground")`: compiles the cave map into Minecraft 1.21 `/fill` and `/setblock` commands and runs inside live 3D Minecraft offline.

## Running Training, Evaluation, and Tests

- Each model has its own folder under `src/models/` (`agent.py`, `config.py`, `train.py`) and saves outputs to `src/outputs/`.

```sh
# 2D MVP Q-learning + Pygame evaluation
python -m src.models.q_learning_2d.train
python -m src.evaluate_2d

# 3D cave smoke test (fast numpy mode or live 3D Minecraft)
python -m src.test_craftground --mode fast_sim
python -m src.test_craftground --mode craftground

# Interactive OpenCV window for live 3D CraftGround
python craftground_test.py

# Unit tests
pytest -v
```

## 3D Q-learning and DQN (Ryan)

```sh
python -m src.models.q_learning.train
python -m src.models.dqn.train
python -m src.evaluate
```
- **Q-learning:** Sparse Q-table over 34-feature observations, six action values per state, one table per cave. Bootstraps through timeouts (truncated) but not success/death (terminated).
- **DQN:** 34→64→64→6 MLP; training starts after 500 transitions, with 64-sample batches and target sync every 200 updates. Same timeout/terminal bootstrapping as Q-learning. Based on the [PyTorch DQN tutorial](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning).

Checkpoints and logs are under `src/outputs/`, for example:

```text
q_learning_easy_cave.npz
q_learning_easy_cave.csv
dqn_easy_cave.pt
dqn_easy_cave.csv
```
