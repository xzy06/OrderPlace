"""Supervised warm start and online PPO for block-level order decisions."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from fit_replay_order_supervised import train_model
from replay_teacher_ppo_policy import TeacherPolicy, log_prob, update
from weight_cnn_ppo_policy import states_tensor


class Clone(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.core = nn.Sequential(nn.Linear(inputs, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.action = nn.Linear(64, 8)
        self.keep = nn.Linear(64, 1)

    def forward(self, data):
        hidden = self.core(data)
        return torch.cat((self.keep(hidden), self.action(hidden)), dim=1)


def fit(directory):
    with np.load(directory / "dataset.npz") as d:
        states, labels, split = [d[k] for k in ("states", "labels", "split")]
    mean = states[split == 0].mean(0)
    std = states[split == 0].std(0).clip(.01)
    features = torch.tensor(((states - mean) / std).clip(-8, 8), dtype=torch.float32)
    targets = torch.tensor(labels, dtype=torch.float32)
    model = Clone(states.shape[1])

    def loss(prediction, target):
        keep_loss = nn.functional.binary_cross_entropy_with_logits(prediction[:, 0], target[:, 0])
        delta_loss = nn.functional.smooth_l1_loss(prediction[:, 1:], target[:, 1:], reduction="none").mean(1)
        return keep_loss + ((1 - target[:, 0]) * delta_loss).mean()

    result = train_model(model, (features[split == 0], targets[split == 0]),
                         (features[split == 1], targets[split == 1]), loss, 2026)
    with torch.no_grad():
        choices = model(features[split == 1])[:, 0] >= 0
        result["validation_gate_accuracy"] = float(
            (choices == targets[split == 1, 0].bool()).float().mean())
    weights = dict(model.core.state_dict())
    weights.update({f"4.{k}": v for k, v in model.action.state_dict().items()})
    torch.save(dict(bc=weights, keep=model.keep.state_dict(), mean=mean.tolist(), scale=std.tolist()),
               directory / "model.pt")
    print("CLONED", json.dumps(result), flush=True)


def serve(args):
    frozen = args.mode != "online"
    archive = torch.load(args.directory / "model.pt", map_location="cpu", weights_only=True)
    model = TeacherPolicy(archive)
    model.keep.load_state_dict(archive["keep"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    if args.checkpoint and args.checkpoint.exists():
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
    print(json.dumps({"mode": args.mode, "features": len(archive["mean"])}), flush=True)
    for line in sys.stdin:
        message = json.loads(line)
        if message["operation"] == "sample":
            with torch.no_grad():
                data, _ = states_tensor(message["states"], "cpu", False)
                keep, weights, value = model.distributions(data)
                if args.mode == "frozen_single":
                    flag = (keep.probs >= .5).float()
                    action = weights.mean
                else:
                    generator = torch.Generator().manual_seed(args.seed * 1000000 + message["sample_index"])
                    flag = (torch.rand(keep.probs.shape, generator=generator) < keep.probs).float()
                    action = weights.mean + weights.stddev * torch.randn(weights.mean.shape, generator=generator)
                joint = torch.column_stack((flag, action))
                result = dict(actions=joint.tolist(), logp=log_prob(keep, weights, joint).tolist(),
                              values=value.tolist())
        elif message["operation"] == "update" and not frozen:
            result = update(model, optimizer, message["rollout"], False)
            checkpoint = Path(message["checkpoint"])
            temp = checkpoint.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict()), temp)
            temp.replace(checkpoint)
        else:
            raise ValueError(message["operation"])
        print(json.dumps(result, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--mode", choices=("fit", "frozen_single", "frozen_paired", "online"), required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    if args.mode == "fit":
        fit(args.directory)
    else:
        serve(args)


if __name__ == "__main__":
    main()

