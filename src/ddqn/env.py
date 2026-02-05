from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import torch


@dataclass
class Config:
    # Environment
    env_id: str = "ALE/DonkeyKong-v5"
    frame_stack: int = 4
    obs_size: tuple[int, int] = (84, 84)
    seed: int = 0

    # Training
    max_frames: int = 500_000
    gamma: float = 0.99
    lr: float = 1e-4
    batch_size: int = 32

    buffer_size: int = 100_000
    learning_starts: int = 10_000
    train_freq: int = 4
    target_update_freq: int = 10_000

    # Exploration
    eps_start: float = 1.0
    eps_end: float = 0.1
    eps_decay_frames: int = 300_000

    # Saving/logging
    save_every: int = 20_000
    checkpoint_dir: str = "artifacts/checkpoints"
    gif_dir: str = "artifacts/gifs"

    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def ckpt_dir(self) -> Path:
        return Path(self.checkpoint_dir)

    def gifs_dir(self) -> Path:
        return Path(self.gif_dir)
