from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch


@dataclass
class TransitionBatch:
    obs: torch.Tensor        # (B, C, H, W) float32
    actions: torch.Tensor    # (B,) int64
    rewards: torch.Tensor    # (B,) float32
    next_obs: torch.Tensor   # (B, C, H, W) float32
    dones: torch.Tensor      # (B,) float32


class ReplayBuffer:
    def __init__(self, capacity: int, obs_shape: tuple[int, int, int], device: str):
        """
        obs_shape: (C,H,W) for stacked grayscale frames
        Stores uint8 frames for memory efficiency.
        """
        self.capacity = int(capacity)
        self.device = device

        c, h, w = obs_shape
        self.obs = np.zeros((self.capacity, c, h, w), dtype=np.uint8)
        self.next_obs = np.zeros((self.capacity, c, h, w), dtype=np.uint8)
        self.actions = np.zeros((self.capacity,), dtype=np.int64)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.dones = np.zeros((self.capacity,), dtype=np.float32)

        self.idx = 0
        self.size = 0

    def add(self, obs, action: int, reward: float, next_obs, done: bool):
        self.obs[self.idx] = obs
        self.next_obs[self.idx] = next_obs
        self.actions[self.idx] = action
        self.rewards[self.idx] = reward
        self.dones[self.idx] = 1.0 if done else 0.0

        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> TransitionBatch:
        assert self.size > 0
        batch_size = int(batch_size)
        idxs = np.random.randint(0, self.size, size=batch_size)

        # Convert uint8 [0,255] -> float32 [0,1]
        obs = torch.from_numpy(self.obs[idxs]).to(self.device).float() / 255.0
        next_obs = torch.from_numpy(self.next_obs[idxs]).to(self.device).float() / 255.0
        actions = torch.from_numpy(self.actions[idxs]).to(self.device).long()
        rewards = torch.from_numpy(self.rewards[idxs]).to(self.device).float()
        dones = torch.from_numpy(self.dones[idxs]).to(self.device).float()

        return TransitionBatch(obs=obs, actions=actions, rewards=rewards, next_obs=next_obs, dones=dones)

    def __len__(self) -> int:
        return self.size
