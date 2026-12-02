"""CUDA policy for drawing macro permutations and learning from complete-order rewards."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn


class OrderPolicy(nn.Module):
    def __init__(self, static, adjacency):
        super().__init__()
        width = 64
        self.register_buffer("adjacency", adjacency, persistent=False)
        neighborhood = adjacency @ static / adjacency.sum(dim=1,keepdim=True).clamp(min=1e-6)
        self.register_buffer("features", torch.cat((static, neighborhood), dim=1), persistent=False)
        self.embed = nn.Linear(self.features.size(1), width)
        layer = nn.TransformerEncoderLayer(width, 4, 128, dropout=0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.key = nn.Linear(width, width, bias=False)
        self.query = nn.Linear(3*width+1, width)
        self.context_strength = nn.Parameter(torch.zeros(()))

    def encode(self):
        nodes = self.encoder(self.embed(self.features).unsqueeze(0))[0]
        return nodes, self.key(nodes), nodes.mean(dim=0)

    def logits(self, key, global_context, last, average, fraction, strength, used, temperature):
        shape = last.shape[:-1]
        context = global_context.expand(*shape, -1)
        query = self.query(torch.cat((context,last,average,fraction),dim=-1))
        output = 8 * torch.tanh((query @ key.T) / key.size(-1)**0.5 + self.context_strength * strength)
        return (output / temperature).masked_fill(used, -1e9)

    @torch.no_grad()
    def sample(self, count, temperature):
        nodes, key, context = self.encode()
        n, width = nodes.shape
        selected = torch.empty((count,n),dtype=torch.long,device=nodes.device)
        used = torch.zeros((count,n),dtype=torch.bool,device=nodes.device)
        total = torch.zeros((count,width),device=nodes.device)
        strength = torch.zeros((count,n),device=nodes.device)
        last = torch.zeros_like(total)
        for step in range(n):
            fraction = nodes.new_full((count,1),step/n)
            logits = self.logits(key,context,last,total/max(1,step),fraction,strength,used,temperature)
            # Independent Gumbel noise produces a categorical draw for every row.
            chosen = (logits - torch.empty_like(logits).exponential_().log()).argmax(dim=1)
            selected[:,step] = chosen
            used.scatter_(1,chosen[:,None],True)
            last = nodes[chosen]
            total += last
            strength += self.adjacency[chosen]
        return selected

    def log_probability(self, orders, temperature):
        nodes, key, context = self.encode()
        count, n = orders.shape
        embedded = nodes[orders]
        last = torch.cat((torch.zeros_like(embedded[:,:1]), embedded[:,:-1]), dim=1)
        steps = torch.arange(n,device=orders.device)
        average = last.cumsum(dim=1) / steps.clamp_min(1)[None,:,None]
        strength = self.adjacency[orders[:,:-1]].cumsum(dim=1)
        strength = torch.cat((self.adjacency.new_zeros((count,1,n)),strength),dim=1)
        rank = torch.empty_like(orders)
        rank.scatter_(1,orders,steps.expand(count,n))
        used = rank[:,None,:] < steps[None,:,None]
        fraction = (steps/n)[None,:,None].expand(count,n,1)
        logits = self.logits(key,context,last,average,fraction,strength,used,temperature)
        return logits.log_softmax(dim=-1).gather(2,orders[:,:,None])[:,:,0].mean(dim=1)


def save(path, model, optimizer):
    temporary = path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    rng=torch.cuda.get_rng_state()), temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    data = np.load(args.features)
    tensors = [torch.as_tensor(data[key], dtype=torch.float32, device=device)
               for key in ("static","adjacency")]
    policy = OrderPolicy(*tensors).to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=2e-4)
    if args.checkpoint.exists():
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        policy.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.cuda.set_rng_state(saved["rng"])
    else:
        warm = torch.as_tensor(data["warm"], dtype=torch.long, device=device)
        for _ in range(40):
            optimizer.zero_grad(set_to_none=True)
            loss = -policy.log_probability(warm, 1.0).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
        save(args.checkpoint,policy,optimizer)
        print("Warm-start cross entropy",round(float(loss.detach()),4),file=sys.stderr,flush=True)
    print(json.dumps(dict(device=torch.cuda.get_device_name(device))),flush=True)
    for line in sys.stdin:
        command = json.loads(line)
        operation = command["operation"]
        if operation == "sample":
            orders = policy.sample(command["count"],command["temperature"])
            result = dict(orders=orders.cpu().tolist())
        elif operation == "commit":
            if command["train"]:
                orders = torch.tensor(command["orders"],device=device)
                rewards = torch.tensor(command["rewards"],dtype=torch.float32,device=device)
                assert len(rewards) > 1
                baseline = (rewards.sum()-rewards)/(len(rewards)-1)
                advantage = rewards-baseline
                optimizer.zero_grad(set_to_none=True)
                loss = -(advantage * policy.log_probability(orders, command["temperature"])).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()
                result = dict(loss=float(loss.detach()))
            else:
                result = {}
            save(Path(command["checkpoint"]),policy,optimizer)
        else:
            raise ValueError(operation)
        print(json.dumps(result,allow_nan=False),flush=True)


if __name__ == "__main__":
    main()
