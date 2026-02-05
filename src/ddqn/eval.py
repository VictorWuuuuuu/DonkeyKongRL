from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import imageio.v2 as imageio

from .config import Config
from .env import make_wrapped_env
from .models import DDQN
from .checkpoint import load_checkpoint


@torch.no_grad()
def run_episode(env, net: DDQN, device: torch.device, max_steps: int = 50_000) -> dict:
    obs, _ = env.reset()
    total_reward = 0.0
    steps = 0

    while steps < max_steps:
        obs_t = torch.from_numpy(obs).unsqueeze(0).to(device).float() / 255.0
        q = net(obs_t).squeeze(0)
        action = int(torch.argmax(q).item())

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        steps += 1
        if terminated or truncated:
            break

    return {"reward": total_reward, "steps": steps}


@torch.no_grad()
def record_gif(cfg: Config, checkpoint_path: str, out_path: str, max_steps: int = 20_000, fps: int = 30) -> None:
    device = torch.device(cfg.device)

    # Render-mode env for frames
    env = make_wrapped_env(cfg, render_mode="rgb_array")
    num_actions = env.action_space.n

    net = DDQN(in_channels=cfg.frame_stack, num_actions=num_actions).to(device)
    target = DDQN(in_channels=cfg.frame_stack, num_actions=num_actions).to(device)
    dummy_optim = torch.optim.Adam(net.parameters(), lr=cfg.lr)

    load_checkpoint(checkpoint_path, net, target, dummy_optim)
    net.eval()

    frames = []
    obs, _ = env.reset()
    total_reward = 0.0

    for _ in range(max_steps):
        # frame from env render
        frame = env.render()
        if frame is not None:
            frames.append(frame)

        obs_t = torch.from_numpy(obs).unsqueeze(0).to(device).float() / 255.0
        q = net(obs_t).squeeze(0)
        action = int(torch.argmax(q).item())

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        if terminated or truncated:
            break

    env.close()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out.as_posix(), frames, fps=fps)
    print(f"Saved GIF to {out} | reward={total_reward:.1f} | frames={len(frames)}")
