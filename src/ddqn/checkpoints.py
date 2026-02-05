from __future__ import annotations

from pathlib import Path
import torch


def latest_checkpoint(checkpoint_dir: str | Path) -> Path | None:
    ckpt_dir = Path(checkpoint_dir)
    if not ckpt_dir.exists():
        return None
    ckpts = sorted(ckpt_dir.glob("*.pth"), key=lambda p: p.stat().st_mtime)
    return ckpts[-1] if ckpts else None


def save_checkpoint(
    path: str | Path,
    online_net,
    target_net,
    optimizer,
    frame_idx: int,
    episode_idx: int,
    extra: dict | None = None,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "online_state_dict": online_net.state_dict(),
        "target_state_dict": target_net.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "frame_idx": int(frame_idx),
        "episode_idx": int(episode_idx),
        "extra": extra or {},
    }
    torch.save(payload, path)


def load_checkpoint(path: str | Path, online_net, target_net, optimizer) -> dict:
    payload = torch.load(path, map_location="cpu")
    online_net.load_state_dict(payload["online_state_dict"])
    target_net.load_state_dict(payload["target_state_dict"])
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    return payload
