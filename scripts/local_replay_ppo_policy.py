"""Categorical PPO policy over macro centers for four-orientation replay."""
import argparse
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.distributions import Categorical

from weight_cnn_ppo_policy import states_tensor, train


class CenterPolicy(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(inputs, 48), nn.Tanh(), nn.Linear(48, 48), nn.Tanh())
        self.actor = nn.Sequential(nn.Linear(96, 32), nn.Tanh(), nn.Linear(32, 1))
        self.critic = nn.Sequential(nn.Linear(48, 32), nn.Tanh(), nn.Linear(32, 1))
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)

    def forward(self, macros, _images):
        encoded = self.encoder(macros)
        pooled = encoded.mean(1)
        global_state = pooled[:, None, :].expand_as(encoded)
        logits = self.actor(torch.cat((encoded, global_state), dim=-1)).squeeze(-1)
        return Categorical(logits=logits), self.critic(pooled).squeeze(-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--inputs", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model = CenterPolicy(args.inputs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    if args.checkpoint.exists():
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["rng"])
    print(json.dumps({"device": "cpu", "policy": "categorical macro center"}), flush=True)
    for line in sys.stdin:
        message = json.loads(line)
        op = message["operation"]
        if op in ("sample", "value"):
            with torch.no_grad():
                distribution, values = model(*states_tensor(message["states"], "cpu", False))
                result = {"values": values.tolist()}
                if op == "sample":
                    actions = distribution.sample()
                    result.update(actions=actions.tolist(), logp=distribution.log_prob(actions).tolist())
        elif op == "update":
            result = train(model, optimizer, message["rollout"], "cpu", False, message["bootstrap"],
                           discrete=True, entropy_weight=.003)
            path = Path(message["checkpoint"])
            temporary = path.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                            rng=torch.get_rng_state()), temporary)
            temporary.replace(path)
        else:
            raise ValueError(op)
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

