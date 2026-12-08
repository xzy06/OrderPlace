"""Cloned PPO with a keep-order action and optional online expert imitation."""
import argparse
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.distributions import Bernoulli, Independent, Normal

from replay_bc_online_policy import ClonedPolicy
from weight_cnn_ppo_policy import states_tensor


class TeacherPolicy(ClonedPolicy):
    def __init__(self, archive):
        super().__init__(archive)
        self.keep = nn.Linear(self.actor.in_features, 1)
        nn.init.zeros_(self.keep.weight)
        nn.init.constant_(self.keep.bias, -1.5)

    def distributions(self, inputs):
        embedding = self.core(((inputs - self.input_mean) / self.input_scale).clamp(-8, 8))
        keep = Bernoulli(logits=self.keep(embedding).squeeze(-1))
        weights = Independent(Normal(self.actor(embedding), self.log_std.clamp(-1.8, .5).exp()), 1)
        return keep, weights, self.critic(embedding).squeeze(-1)


def log_prob(keep, weights, action):
    flag = action[:, 0]
    return keep.log_prob(flag) + (1 - flag) * weights.log_prob(action[:, 1:])


def update(model, optimizer, rollout, imitate):
    states = [state for step in rollout for state in step["states"]]
    data, _ = states_tensor(states, "cpu", False)

    def tensor(key):
        return torch.as_tensor([item[key] for item in rollout], dtype=torch.float32).flatten(0, 1)

    rewards, previous_values = tensor("rewards"), tensor("values")
    actions, previous_prob = tensor("actions"), tensor("logp")
    advantage = rewards - previous_values
    advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-4)
    expert = tensor("expert_actions")
    expert_weight = tensor("expert_weight")
    for _ in range(4):
        keep, weights, value = model.distributions(data)
        ratio = (log_prob(keep, weights, actions) - previous_prob).exp()
        objective = torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage).mean()
        entropy = (keep.entropy() + (1 - keep.probs) * weights.entropy()).mean()
        loss = -objective + .5 * (value - rewards).square().mean() - .003 * entropy
        clone = torch.zeros(())
        if imitate and torch.any(expert_weight > 0):
            action_loss = nn.functional.smooth_l1_loss(weights.mean, expert[:, 1:], reduction="none").mean(1)
            item_loss = -keep.log_prob(expert[:, 0]) + (1 - expert[:, 0]) * action_loss
            clone = (item_loss * expert_weight).mean()
            loss = loss + .25 * clone
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), .5)
        optimizer.step()
    return dict(loss=float(loss.detach()), imitation_loss=float(clone.detach()),
                keep_probability=float(keep.probs.detach().mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--imitate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model = TeacherPolicy(torch.load(args.archive, map_location="cpu", weights_only=True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    if args.checkpoint.exists():
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
    print(json.dumps({"policy": "PPO with expert baseline", "imitation": args.imitate}), flush=True)
    for line in sys.stdin:
        msg = json.loads(line)
        operation = msg["operation"]
        if operation == "sample":
            with torch.no_grad():
                data, _ = states_tensor(msg["states"], "cpu", False)
                keep, weights, value = model.distributions(data)
                random = torch.Generator().manual_seed(args.seed * 1000000 + msg["sample_index"])
                flag = (torch.rand(keep.probs.shape, generator=random) < keep.probs).float()
                sample = weights.mean + weights.stddev * torch.randn(weights.mean.shape, generator=random)
                actions = torch.column_stack((flag, sample))
                result = dict(actions=actions.tolist(), values=value.tolist(),
                              logp=log_prob(keep, weights, actions).tolist())
        elif operation == "update":
            result = update(model, optimizer, msg["rollout"], args.imitate)
            target = Path(msg["checkpoint"])
            temp = target.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict()), temp)
            temp.replace(target)
        else:
            raise ValueError(operation)
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

