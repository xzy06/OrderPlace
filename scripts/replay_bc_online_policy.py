"""Run or fine-tune the cloned continuous policy on new replay trajectories."""
import argparse
import json
from pathlib import Path
import sys

import torch

from weight_cnn_ppo_policy import Policy, states_tensor, train


class ClonedPolicy(Policy):
    def __init__(self, archive):
        super().__init__(False, weight_count=8, scalar_count=len(archive["mean"]))
        weights = archive["bc"]
        self.core.load_state_dict({name: value for name, value in weights.items() if not name.startswith("4.")})
        self.actor.load_state_dict({name[2:]: value for name, value in weights.items() if name.startswith("4.")})
        self.register_buffer("input_mean", torch.as_tensor(archive["mean"], dtype=torch.float32))
        self.register_buffer("input_scale", torch.as_tensor(archive["scale"], dtype=torch.float32))
        self.log_std.data.fill_(-1.6)

    def forward(self, scalars, images):
        return super().forward(((scalars - self.input_mean) / self.input_scale).clamp(-8, 8), images)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mode", choices=("frozen", "frozen_sample", "online"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    archive = torch.load(args.archive, map_location="cpu", weights_only=True)
    model = ClonedPolicy(archive)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    if args.mode == "online" and args.checkpoint.exists():
        snapshot = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(snapshot["model"])
        optimizer.load_state_dict(snapshot["optimizer"])
        torch.set_rng_state(snapshot["rng"])
    print(json.dumps({"policy": args.mode, "input_count": len(archive["mean"])}), flush=True)
    for line in sys.stdin:
        msg = json.loads(line)
        op = msg["operation"]
        if op in ("sample", "value"):
            with torch.no_grad():
                dist, value = model(*states_tensor(msg["states"], "cpu", False))
                output = {"values": value.tolist()}
                if op == "sample":
                    if args.mode == "frozen":
                        action = dist.mean.clamp(-1.6, 1.6)
                    else:
                        generator = torch.Generator().manual_seed(args.seed * 1000000 + msg["sample_index"])
                        shape = dist.mean.shape
                        if "draws" in msg:
                            shape = (msg["draws"], *shape)
                        action = dist.mean + dist.stddev * torch.randn(shape, generator=generator)
                    output.update(actions=action.tolist(), logp=dist.log_prob(action).tolist())
        elif op == "update" and args.mode == "online":
            output = train(model, optimizer, msg["rollout"], "cpu", False, msg["bootstrap"], entropy_weight=.003)
            path = Path(msg["checkpoint"])
            temporary = path.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), rng=torch.get_rng_state()),
                       temporary)
            temporary.replace(path)
        else:
            raise ValueError(op)
        print(json.dumps(output, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

