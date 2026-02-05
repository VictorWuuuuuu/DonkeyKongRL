from __future__ import annotations

import argparse
from ddqn.config import Config
from ddqn.eval import record_gif


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="artifacts/checkpoints/latest.pth")
    p.add_argument("--out", default="artifacts/gifs/eval.gif")
    p.add_argument("--env", default="ALE/DonkeyKong-v5")
    args = p.parse_args()

    cfg = Config(env_id=args.env)
    record_gif(cfg, checkpoint_path=args.checkpoint, out_path=args.out)


if __name__ == "__main__":
    main()
