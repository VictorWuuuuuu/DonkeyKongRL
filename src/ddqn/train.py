from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import optim

from .config import Config
from .env import make_wrapped_env
from .models import DDQN
from .policy import EpsilonGreedyPolicy
from .replay_buffer import ReplayBuffer
from .checkpoint import save_checkpoint, load_checkpoint, latest_checkpoint


@torch.no_grad()
def ddqn_targets(online_net: DDQN, target_net: DDQN, next_obs: torch.Tensor, rewards: torch.Tensor, dones: torch.Tensor, gamma: float) -> torch.Tensor:
    """
    Double DQN target:
      a* = argmax_a Q_online(s', a)
      target = r + gamma * (1-done) * Q_target(s', a*)
    """
    next_q_online = online_net(next_obs)                 # (B, A)
    next_actions = torch.argmax(next_q_online, dim=1)    # (B,)
    next_q_target = target_net(next_obs)                 # (B, A)
    next_q = next_q_target.gather(1, next_actions.unsqueeze(1)).squeeze(1)  # (B,)
    return rewards + gamma * (1.0 - dones) * next_q


def train_step(online_net: DDQN, target_net: DDQN, optimizer, batch, gamma: float) -> float:
    online_net.train()
    q = online_net(batch.obs)  # (B, A)
    q_sa = q.gather(1, batch.actions.unsqueeze(1)).squeeze(1)  # (B,)

    with torch.no_grad():
        y = ddqn_targets(online_net, target_net, batch.next_obs, batch.rewards, batch.dones, gamma)

    loss = F.smooth_l1_loss(q_sa, y)  # Huber loss
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(online_net.parameters(), 10.0)
    optimizer.step()
    return float(loss.item())


def run(cfg: Config, resume: bool = True) -> None:
    device = torch.device(cfg.device)

    env = make_wrapped_env(cfg, render_mode=None)
    num_actions = env.action_space.n

    online = DDQN(in_channels=cfg.frame_stack, num_actions=num_actions).to(device)
    target = DDQN(in_channels=cfg.frame_stack, num_actions=num_actions).to(device)
    target.load_state_dict(online.state_dict())
    target.eval()

    optimizer = optim.Adam(online.parameters(), lr=cfg.lr)

    # replay buffer
    c, h, w = env.observation_space.shape
    rb = ReplayBuffer(cfg.buffer_size, (c, h, w), device=str(device))

    policy = EpsilonGreedyPolicy(cfg.eps_start, cfg.eps_end, cfg.eps_decay_frames)

    frame_idx = 0
    episode_idx = 0
    episode_reward = 0.0

    # Optionally resume
    cfg.ckpt_dir().mkdir(parents=True, exist_ok=True)
    if resume:
        ckpt_path = latest_checkpoint(cfg.checkpoint_dir)
        if ckpt_path is not None:
            payload = load_checkpoint(ckpt_path, online, target, optimizer)
            frame_idx = int(payload.get("frame_idx", 0))
            episode_idx = int(payload.get("episode_idx", 0))
            print(f"[resume] loaded {ckpt_path.name} (frame_idx={frame_idx}, episode_idx={episode_idx})")

    obs, _ = env.reset(seed=cfg.seed)
    losses = []

    while frame_idx < cfg.max_frames:
        # Choose action
        obs_t = torch.from_numpy(obs).unsqueeze(0).to(device).float() / 255.0  # (1,C,H,W)
        with torch.no_grad():
            q_values = online(obs_t).squeeze(0)  # (A,)
        action = policy.act(q_values, frame_idx, num_actions)

        # Env step
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated)

        rb.add(obs, action, float(reward), next_obs, done)

        obs = next_obs
        episode_reward += float(reward)
        frame_idx += 1

        # Reset episode
        if done:
            episode_idx += 1
            eps = policy.epsilon(frame_idx)
            avg_loss = float(np.mean(losses)) if losses else 0.0
            print(f"episode={episode_idx:5d} frame={frame_idx:8d} reward={episode_reward:8.1f} eps={eps:.3f} loss={avg_loss:.4f}")
            losses.clear()
            episode_reward = 0.0
            obs, _ = env.reset()

        # Train
        if frame_idx > cfg.learning_starts and frame_idx % cfg.train_freq == 0 and len(rb) >= cfg.batch_size:
            batch = rb.sample(cfg.batch_size)
            loss = train_step(online, target, optimizer, batch, cfg.gamma)
            losses.append(loss)

        # Target update
        if frame_idx > cfg.learning_starts and frame_idx % cfg.target_update_freq == 0:
            target.load_state_dict(online.state_dict())

        # Save checkpoint
        if frame_idx % cfg.save_every == 0:
            save_path = Path(cfg.checkpoint_dir) / f"ddqn_frame_{frame_idx}.pth"
            save_checkpoint(
                save_path,
                online,
                target,
                optimizer,
                frame_idx=frame_idx,
                episode_idx=episode_idx,
            )
            # Also write a stable "latest.pth"
            save_checkpoint(
                Path(cfg.checkpoint_dir) / "latest.pth",
                online,
                target,
                optimizer,
                frame_idx=frame_idx,
                episode_idx=episode_idx,
            )

    env.close()
    print("Training finished.")
