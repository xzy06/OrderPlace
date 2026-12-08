"""Continuous sorting-weight actor-critic, optionally conditioned on rasterized layouts."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.distributions import Independent, Normal


@lru_cache(maxsize=128)
def read_image(path):
    with np.load(path) as saved:
        return saved["image"].astype(np.float32)


class Policy(nn.Module):
    def __init__(self, image, weight_count=4, scalar_count=None, image_channels=3, hidden=64):
        super().__init__()
        self.encoder = None
        if image:
            self.encoder = nn.Sequential(
                nn.Conv2d(image_channels, 16, 5, stride=2, padding=2), nn.ReLU(),
                nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(512, 32), nn.Tanh(),
            )
        inputs = weight_count + 5 if scalar_count is None else scalar_count
        self.core = nn.Sequential(nn.Linear(inputs + (32 if image else 0), hidden), nn.Tanh(),
                                  nn.Linear(hidden, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, weight_count)
        self.critic = nn.Linear(hidden, 1)
        self.log_std = nn.Parameter(torch.full((weight_count,), -0.15))
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)

    def forward(self, scalars, images):
        if self.encoder is not None:
            scalars = torch.cat((scalars, self.encoder(images)), dim=-1)
        embedding = self.core(scalars)
        dist = Independent(Normal(self.actor(embedding), self.log_std.clamp(-1.8, .5).exp()), 1)
        return dist, self.critic(embedding).squeeze(-1)


def states_tensor(states, device, image):
    scalars = torch.tensor([row["scalars"] for row in states], dtype=torch.float32, device=device)
    images = None
    if image:
        images = torch.as_tensor(np.stack([read_image(row["image"]) for row in states]), device=device)
    return scalars, images


def train(model, optimizer, rollout, device, image, bootstrap=None, *, discrete=False, entropy_weight=.01):
    steps, lanes = len(rollout), len(rollout[0]["states"])
    states = [state for step in rollout for state in step["states"]]
    data = states_tensor(states, device, image)
    def tensor(key):
        return torch.tensor([step[key] for step in rollout], dtype=torch.float32, device=device)

    values, rewards, mask = (tensor(key) for key in ("values", "rewards", "active"))
    old = tensor("logp").flatten()
    if discrete:
        actions = tensor("actions").long().flatten()
    else:
        actions = tensor("actions").reshape(steps*lanes, model.actor.out_features)
    advantages = torch.zeros_like(values)
    carry = torch.zeros_like(values[0])
    next_values = (torch.zeros_like(values[0]) if bootstrap is None
                   else torch.tensor(bootstrap, dtype=values.dtype, device=device))
    continuation = (tensor("continuation") if "continuation" in rollout[-1] else torch.ones_like(mask))
    for i in reversed(range(steps)):
        delta = rewards[i] + .99 * next_values * continuation[i] - values[i]
        carry = (delta + .99*.95*carry * continuation[i])*mask[i]
        advantages[i] = carry
        next_values = values[i]*mask[i]
    keep = mask.flatten().bool()
    target = (advantages+values).flatten()[keep]
    adv = advantages.flatten()[keep]
    adv = (adv-adv.mean())/adv.std(unbiased=False).clamp_min(1e-4)
    for _ in range(4):
        dist, predicted = model(*data)
        ratio = (dist.log_prob(actions)-old).exp()[keep]
        surrogate = torch.minimum(ratio*adv, ratio.clamp(.8, 1.2)*adv).mean()
        critic = (predicted[keep]-target).square().mean()
        loss = -surrogate + .5*critic - entropy_weight*dist.entropy()[keep].mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), .5)
        optimizer.step()
    return {"loss": float(loss.detach()), "critic": float(critic.detach()),
            "clip_fraction": float(((ratio<.8)|(ratio>1.2)).float().mean())}


def main():
    app = argparse.ArgumentParser(description=__doc__)
    app.add_argument("--seed", type=int, required=True)
    app.add_argument("--checkpoint", type=Path, required=True)
    app.add_argument("--image", action="store_true")
    app.add_argument("--weight-count", type=int, choices=(4, 8), default=4)
    app.add_argument("--scalar-count", type=int)
    app.add_argument("--image-channels", type=int, default=3)
    app.add_argument("--hidden", type=int, default=64)
    app.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = app.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    model = Policy(args.image, args.weight_count, args.scalar_count, args.image_channels, args.hidden).to(device)
    get_rng, set_rng = ((torch.cuda.get_rng_state, torch.cuda.set_rng_state) if device.type == "cuda"
                        else (torch.get_rng_state, torch.set_rng_state))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    if args.checkpoint.exists():
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        set_rng(saved["rng"])
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    print(json.dumps({"device": device_name, "image": args.image}), flush=True)
    for line in sys.stdin:
        cmd = json.loads(line)
        if cmd["operation"] in {"sample", "value"}:
            with torch.no_grad():
                dist, value = model(*states_tensor(cmd["states"], device, args.image))
                result = dict(values=value.tolist())
                if cmd["operation"] == "sample":
                    action = dist.sample()
                    result.update(actions=action.tolist(), logp=dist.log_prob(action).tolist())
        elif cmd["operation"]=="update":
            result = train(model, optimizer, cmd["rollout"], device, args.image, cmd.get("bootstrap"))
            path = Path(cmd["checkpoint"])
            temp = path.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                            rng=get_rng()),temp)
            temp.replace(path)
        else:
            raise ValueError(cmd["operation"])
        print(json.dumps(result,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
