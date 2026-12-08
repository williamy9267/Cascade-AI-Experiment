"""Regime-specific policy/value networks and replay used by PPO, SAC and DDPG."""
from __future__ import annotations
import math
import torch
from torch import nn
from . import environment as core

LOG2PI = math.log(2 * math.pi)

class RegimeNet(nn.Module):
    """Two independent networks, one per observed regime, in every RL method."""
    def __init__(self, ins, outs, hidden=128, output_gain=.01):
        super().__init__()
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(ins, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, outs)) for _ in range(2)])
        for head in self.heads:
            for layer in head:
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, math.sqrt(2))
                    nn.init.zeros_(layer.bias)
            nn.init.orthogonal_(head[-1].weight, output_gain)
    def forward(self, obs, action=None):
        inp = obs if action is None else torch.cat((obs, action), -1)
        low, high = self.heads[0](inp), self.heads[1](inp)
        return torch.where((obs[:, 2:3] > .5), high, low)

class GaussianActor(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = RegimeNet(46, 6, hidden)
        for head in self.net.heads:
            with torch.no_grad():
                head[-1].bias[3:] = -.7
                head[-1].bias[2] = -.55
    def params(self, obs):
        p = self.net(obs)
        return p[:, :3], p[:, 3:].clamp(-5., 1.)
    def log_prob(self, obs, z):
        mean, logstd = self.params(obs)
        a = z.tanh()
        lp = (-.5 * ((z - mean) * (-logstd).exp()).square() - logstd - .5 * LOG2PI).sum(-1)
        lp = lp - torch.log(1 - a.square() + 1e-6).sum(-1)
        entropy = (logstd + .5 * (1 + LOG2PI)).sum(-1)
        return lp, entropy
    def sample(self, obs):
        mean, logstd = self.params(obs)
        z = mean + logstd.exp() * torch.randn_like(mean)
        a = z.tanh()
        lp = (-.5 * ((z - mean) * (-logstd).exp()).square() - logstd - .5 * LOG2PI).sum(-1)
        lp = lp - torch.log(1 - a.square() + 1e-6).sum(-1)
        return a, lp, z
    def forward(self, obs):
        return self.params(obs)[0].tanh()

def physical(action):
    return (action + 1.) * action.new_tensor([.5, .5, 2.])

def feature(raw, filters):
    return core.features(raw, filters=filters, oracle=False)

class Policy:
    def __init__(self, actor, cfg):
        self.actor, self.cfg = actor, cfg
    @torch.no_grad()
    def act(self, raw):
        out = physical(self.actor(feature(raw, self.cfg.filters)))
        if self.cfg.mode == 'human': out[:, 2] = 0.
        return out

class DeterministicActor(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = RegimeNet(46, 3, hidden)
        for head in self.net.heads:
            with torch.no_grad(): head[-1].bias[2] = -.55
    def forward(self, obs): return self.net(obs).tanh()

class Replay:
    def __init__(self, size, device):
        self.size, self.ptr, self.count = size, 0, 0
        self.obs = torch.empty(size, 46, device=device)
        self.nxt = torch.empty_like(self.obs)
        self.act = torch.empty(size, 3, device=device)
        self.rew = torch.empty(size, device=device)
        self.done = torch.empty(size, device=device)
    def add(self, obs, act, rew, nxt, done):
        n = len(obs); idx = (torch.arange(n, device=obs.device) + self.ptr) % self.size
        self.obs[idx] = obs; self.nxt[idx] = nxt; self.act[idx] = act
        self.rew[idx] = rew; self.done[idx] = done
        self.ptr = (self.ptr + n) % self.size; self.count = min(self.size, self.count + n)
    def sample(self, n):
        j = torch.randint(self.count, (n,), device=self.obs.device)
        return self.obs[j], self.act[j], self.rew[j], self.nxt[j], self.done[j]
