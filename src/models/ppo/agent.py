# Proximal Policy Optimization (PPO-Clip) starter template
# Uses a shared MLP trunk with an actor head pi(a | s) and critic head V(s), plus an SB3 baseline helper

import torch
import torch.nn as nn
import torch.optim as optim


class ActorCriticNetwork(nn.Module):
    """ Shared-trunk MLP outputting action probabilities pi(a | s) and state value V(s). """
    def __init__(self, s_size=34, a_size=6, h_size=64):
        super().__init__()
        # input x has shape (batch, 34): 3 norm (x,y,z) + 2 sin/cos yaw + 27 nearby 3x3x3 blocks + 2 diamond ratios.
        # expand 34 inputs into 64 hidden units to learn local cave patterns, then pass through a second 64-unit layer
        self.shared_fc1 = nn.Linear(s_size, h_size) # (batch, 34) to (batch, 64)
        self.shared_fc2 = nn.Linear(h_size, h_size) # (batch, 64) to (batch, 64)

        # split the 64-dim features into two heads (no ReLU here since logits and V(s) can be negative, e.g. -100 near lava):
        # actor_head: (batch, 6) raw logits (softmaxed in forward() into probabilities over the 6 actions)
        # critic_head: (batch, 1) scalar state value V(s) estimating expected future return from this state
        self.actor_head = nn.Linear(h_size, a_size)
        self.critic_head = nn.Linear(h_size, 1)

        # activation functions
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        # shared_fc1 + relu, shared_fc2 + relu, then return (F.softmax(actor_head(x), dim=-1), critic_head(x))
        out = self.shared_fc1(x)
        out = self.relu(out)

        out = self.shared_fc2(out)
        out = self.relu(out)

        return self.softmax(self.actor_head(out)), self.critic_head(out)


class PPOAgent:
    """ PPO agent with clipped surrogate objective (plus Stable-Baselines3 helper). """
    def __init__(
        self,
        s_size=34,
        a_size=6,
        h_size=64,
        lr=3e-4,
        gamma=0.99,
        clip_eps=0.2,
        device="cpu",
    ):
        # unlike REINFORCE (1 update per episode, can jump too far on noisy returns), PPO saves old_log_prob
        # during rollout and clips the policy ratio pi_new / pi_old to [1 - clip_eps, 1 + clip_eps]
        # so we can do multiple gradient epochs per batch without destabilizing the policy
        self.gamma = gamma
        self.clip_eps = clip_eps
        self.device = torch.device(device)
        self.net = ActorCriticNetwork(s_size=s_size, a_size=a_size, h_size=h_size).to(self.device)
        self.optimizer = optim.Adam(self.net.parameters(), lr=lr)

    def act(self, observation, *, explore=False):
        # TODO: convert (34,) observation to a (1, 34) float tensor, run self.net,
        # sample from Categorical(probs) if explore=True, or take argmax(probs) if explore=False
        raise NotImplementedError

    def train(self, env, n_episodes=1000):
        # TODO: collect rollouts, compute returns R_t and advantages A_t = R_t - V(s_t),
        # then optimize the clipped actor objective + critic MSE loss - entropy bonus
        raise NotImplementedError

    @torch.no_grad()
    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), path)

    @torch.no_grad()
    def load(self, path):
        self.net.load_state_dict(torch.load(path, map_location=self.device))

    @staticmethod
    def build_sb3_baseline(env, **kwargs):
        # Import only when used: SB3 loads OpenCV, which conflicts with Pygame's SDL.
        from stable_baselines3 import PPO as SB3_PPO

        # helper to train/compare Stable-Baselines3 MlpPolicy PPO directly on MCEnv
        return SB3_PPO("MlpPolicy", env, verbose=1, **kwargs)
