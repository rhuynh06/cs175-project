# cs175-project

Run commands from the project root with __Python 3.11__:

```sh
pip install -r requirements.txt
python -m src.models.[model].train
python -m src.evaluate
```

### MVP

- NxN Gymnasium grid with a safe path to a randomly placed diamond and two lava tiles.
- Observation: (agent cell, diamond cell, lava1 cell, lava2 cell).
- Agent starts at (1, 1).
- Evaluation compares random and saved Q-learning agents on the map selected by `EVAL_SEED`, then shows a Pygame episode for each.


### Training and evaluation
- Each model has its own folder (agent, config, train), all share same evaluate.
- `outputs` directory holds the trained model and logs