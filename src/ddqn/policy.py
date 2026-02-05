from __future__ import annotations

import numpy as np
import torch


class EpsilonGreedyPolicy:
    def __init__(self, eps_start: float, eps_end: float, eps_decay_frames: int):
        self.eps_start = float(eps_start)
        self.eps_end = float(eps_end)
        self.eps_decay_frames = int(eps_decay_frames)

    def epsilon(self, frame_idx: int) -> float:
        # Linear decay
        t = min(max(frame_idx, 0), self.eps_decay_frames)
        frac = t / max(1, self.eps_decay_frames)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def act(self, q_values: torch.Tensor, frame_idx: int, num_actions: int) -> int:
        eps = self.epsilon(frame_idx)
        if np.random.rand() < eps:
            return int(np.random.randint(0, num_actions))
        return int(torch.argmax(q_values, dim=-1).item())
