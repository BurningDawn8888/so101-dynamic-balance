#!/usr/bin/env python3
"""Warm-start a new curriculum stage while restoring useful PPO exploration."""
import argparse
from pathlib import Path

import torch

parser = argparse.ArgumentParser()
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--std", type=float, default=0.4)
args = parser.parse_args()

data = torch.load(args.source, map_location="cpu", weights_only=False)
key = "distribution.std_param"
if key not in data["actor_state_dict"]:
    raise KeyError(f"missing actor parameter: {key}")
data["actor_state_dict"][key].fill_(args.std)
# Stage 6 is a new objective.  Keep learned actor/critic features but number its
# checkpoints from zero; the optimizer will adapt the reused features.
data["iter"] = 0
if data.get("infos") is None:
    data["infos"] = {}
data["infos"]["curriculum_warm_start"] = {
    "source": str(args.source), "reset_std": args.std,
}
args.output.parent.mkdir(parents=True, exist_ok=True)
torch.save(data, args.output)
print(f"wrote {args.output}")
print(f"reset {key} to {args.std}; iteration to 0")
