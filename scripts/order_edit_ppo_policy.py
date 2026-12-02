"""PPO policy over a changing menu of complete-order edits."""
import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Categorical


def mlp(size, width, output):
    return nn.Sequential(nn.Linear(size,width), nn.Tanh(), nn.Linear(width,width),
                         nn.Tanh(), nn.Linear(width,output))


class Policy(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.actor = mlp(state_dim+action_dim,64,1)
        self.critic = mlp(state_dim,64,1)
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)

    def forward(self, state, actions):
        expanded = state.unsqueeze(-2).expand(*actions.shape[:-1],state.shape[-1])
        logits = self.actor(torch.cat((expanded,actions),dim=-1)).squeeze(-1)
        probabilities = .75*logits.softmax(dim=-1)+.25/logits.shape[-1]
        return Categorical(probs=probabilities), self.critic(state).squeeze(-1)


def save(path, model, optimizer):
    temp = path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                    rng=torch.random.get_rng_state()), temp)
    temp.replace(path)


def rollout_tensors(rollout):
    names=("state","menus","logp","value","reward","action")
    return [torch.tensor([step[name] for step in rollout],
                         dtype=torch.long if name=="action" else torch.float32) for name in names]


def advantages(values, rewards, gamma=.99, decay=.95):
    estimates = torch.zeros_like(rewards)
    value_next = torch.zeros_like(values[0])
    accumulator = torch.zeros_like(value_next)
    for t in reversed(range(len(rewards))):
        delta = rewards[t]+gamma*value_next-values[t]
        accumulator = delta+gamma*decay*accumulator
        estimates[t]=accumulator
        value_next=values[t]
    return estimates


def train(model, optimizer, rollout):
    state, menus, old, values, rewards, actions = rollout_tensors(rollout)
    raw_advantage = advantages(values,rewards)
    targets = raw_advantage+values
    adv = (raw_advantage-raw_advantage.mean())/raw_advantage.std(unbiased=False).clamp_min(1e-4)
    for _ in range(4):
        distribution, value = model(state,menus)
        current=distribution.log_prob(actions)
        ratio=(current-old).exp()
        objective=torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
        value_loss=(value-targets).square().mean()
        loss=-objective+0.5*value_loss-.01*distribution.entropy().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),.5)
        optimizer.step()
    return dict(loss=float(loss.detach()), value_loss=float(value_loss.detach()),
                clip_fraction=float(((ratio<.8)|(ratio>1.2)).float().mean()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--state-dim",type=int,required=True)
    parser.add_argument("--action-dim",type=int,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model=Policy(args.state_dim,args.action_dim)
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4)
    if args.checkpoint.exists():
        state=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.random.set_rng_state(state["rng"])
    print(json.dumps({"ready":True,"device":"cpu"}),flush=True)
    for line in sys.stdin:
        command=json.loads(line)
        if command["operation"]=="sample":
            with torch.no_grad():
                dist,value=model(torch.tensor(command["state"],dtype=torch.float32),
                                 torch.tensor(command["menus"],dtype=torch.float32))
                action=dist.sample()
                result=dict(action=action.tolist(),logp=dist.log_prob(action).tolist(),value=value.tolist())
        elif command["operation"]=="update":
            result=train(model,optimizer,command["rollout"])
            save(Path(command["checkpoint"]),model,optimizer)
        else:
            raise ValueError(command["operation"])
        print(json.dumps(result,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
