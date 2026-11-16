# Policy gradient model: REINFORCE
# Uses a 3-layer PyTorch MLP to predict action probabilities pi(a | s) over our 6 cave actions

import torch
import torch.nn as nn
import torch.optim as optim


class PolicyNetwork(nn.Module):
    """ 3-layer MLP mapping the 34-float cave state vector to softmax probabilities over 6 actions. """
    def __init__(self, s_size=34, a_size=6, h_size=64, device="cpu"):
        super().__init__()
        self.s_size = s_size
        self.a_size = a_size
        self.h_size = h_size
        self.device = torch.device(device)

        # 34 state inputs to 64 hidden to 64 hidden to 6 action logits
        self.fc1 = nn.Linear(s_size, h_size)
        self.fc2 = nn.Linear(h_size, h_size)
        self.fc3 = nn.Linear(h_size, a_size)

    def forward(self, x):
        # TODO: pass x through fc1 + relu, fc2 + relu, fc3, then F.softmax(x, dim=1)
        raise NotImplementedError

    def sample_action(self, state, deterministic=False):
        # TODO: convert numpy state to (1, s_size) tensor, sample from Categorical(probs),
        # and return (action.item(), m.log_prob(action))
        raise NotImplementedError


class PG:
    """ REINFORCE trainer wrapper updating PolicyNetwork at the end of each episode. """
    def __init__(self, s_size=34, a_size=6, h_size=64, lr=1e-3, gamma=0.99, device="cpu"):
        self.gamma = gamma
        self.device = torch.device(device)
        self.policy = PolicyNetwork(s_size=s_size, a_size=a_size, h_size=h_size, device=device).to(
            self.device
        )
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)

    def act(self, observation, *, explore=False):
        # matches evaluate.py agent.act(obs) signature
        action, _ = self.policy.sample_action(observation, deterministic=not explore)
        return int(action)

    def train(self, env, n_training_episodes=1000, max_t=200, print_every=100):
        # TODO: implement REINFORCE discounted reward-to-go training loop
        raise NotImplementedError

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.policy.state_dict(), path)

    def load(self, path):
        self.policy.load_state_dict(torch.load(path, map_location=self.device))
