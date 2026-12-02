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
    def __init__(self, image, weight_count=4):
        super().__init__()
        self.encoder = None
        if image:
            self.encoder = nn.Sequential(
                nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.ReLU(),
                nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(512, 32), nn.Tanh(),
            )
        self.core = nn.Sequential(nn.Linear(weight_count + 5 + (32 if image else 0), 64), nn.Tanh(),
                                  nn.Linear(64, 64), nn.Tanh())
        self.actor = nn.Linear(64, weight_count)
        self.critic = nn.Linear(64, 1)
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


def train(model, optimizer, rollout, device, image):
    steps, lanes = len(rollout), len(rollout[0]["states"])
    states = [state for step in rollout for state in step["states"]]
    data = states_tensor(states, device, image)
    def tensor(key):
        return torch.tensor([step[key] for step in rollout], dtype=torch.float32, device=device)

    values, rewards, mask = (tensor(key) for key in ("values", "rewards", "active"))
    old = tensor("logp").flatten()
    actions = tensor("actions").reshape(steps*lanes, model.actor.out_features)
    advantages = torch.zeros_like(values)
    carry = torch.zeros_like(values[0])
    next_values = torch.zeros_like(values[0])
    for i in reversed(range(steps)):
        delta = rewards[i] + .99 * next_values - values[i]
        carry = (delta + .99*.95*carry)*mask[i]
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
        loss = -surrogate + .5*critic - .01*dist.entropy()[keep].mean()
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
    args = app.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    model = Policy(args.image, args.weight_count).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    if args.checkpoint.exists():
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.cuda.set_rng_state(saved["rng"])
    print(json.dumps({"device": torch.cuda.get_device_name(device), "image":args.image}), flush=True)
    for line in sys.stdin:
        cmd = json.loads(line)
        if cmd["operation"]=="sample":
            with torch.no_grad():
                dist,value = model(*states_tensor(cmd["states"], device, args.image))
                action = dist.sample()
                result = dict(actions=action.tolist(),logp=dist.log_prob(action).tolist(),values=value.tolist())
        elif cmd["operation"]=="update":
            result = train(model,optimizer,cmd["rollout"],device,args.image)
            path = Path(cmd["checkpoint"])
            temp = path.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                            rng=torch.cuda.get_rng_state()),temp)
            temp.replace(path)
        else:
            raise ValueError(cmd["operation"])
        print(json.dumps(result,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
