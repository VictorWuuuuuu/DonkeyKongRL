from __future__ import annotations

import argparse
from ddqn.config import Config
from ddqn.train import run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="ALE/DonkeyKong-v5")
    p.add_argument("--max-frames", type=int, default=500_000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    cfg = Config(
        env_id=args.env,
        max_frames=args.max_frames,
        batch_size=args.batch_size,
        lr=args.lr,
        gamma=args.gamma,
    )
    run(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
