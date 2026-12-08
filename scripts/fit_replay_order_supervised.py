"""Fit behavior cloning and a supervised ranking model on shared replay labels."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

SPLITS = (0, 1, 2)


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 64), nn.Tanh(), nn.Linear(64, 64),
                         nn.Tanh(), nn.Linear(64, outputs))


def train_model(model, train, valid, scalar_loss, seed):
    generator = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=.001)
    best = float("inf")
    best_state = None
    stale = 0
    for epoch in range(80):
        model.train()
        for index in torch.randperm(len(train[0]), generator=generator).split(32):
            opt.zero_grad(set_to_none=True)
            loss = scalar_loss(model(train[0][index]), train[1][index])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            loss = float(scalar_loss(model(valid[0]), valid[1]))
        if loss < best - 1e-6:
            best, stale = loss, 0
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 12:
                break
    model.load_state_dict(best_state)
    return {"epochs": epoch + 1, "validation_loss": best}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    with np.load(args.directory / "dataset.npz") as data:
        x, actions, target, valid, split = (data[k] for k in ("state", "actions", "utility", "valid", "split"))
    assert all(np.any(split == k) for k in SPLITS)
    train_rows = split == 0
    mean = x[train_rows].mean(axis=0)
    scale = np.maximum(x[train_rows].std(axis=0), .01)
    x = ((x - mean) / scale).clip(-8, 8).astype(np.float32)
    winner = np.argmax(np.where(valid, target, -np.inf), axis=1)
    bc_label = actions[np.arange(len(x)), winner].astype(np.float32)
    xt = torch.from_numpy(x)
    at = torch.from_numpy(actions.astype(np.float32))
    # Inactive slots are padded to a common width, excluded from all ranking decisions.
    pair_inputs = torch.cat((xt[:, None, :].expand(-1, at.shape[1], -1), at), dim=2)
    inferred = np.full(len(x), -1, dtype=int)
    bc = mlp(x.shape[1], actions.shape[-1])
    bc_info = train_model(bc, (xt[split == 0], torch.from_numpy(bc_label[split == 0])),
                          (xt[split == 1], torch.from_numpy(bc_label[split == 1])),
                          nn.functional.smooth_l1_loss, 2026)

    # Soft labels preserve the graded quality and multiple useful actions per state.
    labels = np.where(valid, target * 4, -1e6)
    y = torch.softmax(torch.from_numpy(labels.astype(np.float32)), dim=1)
    rank_input = torch.cat((pair_inputs, torch.from_numpy(valid[..., None].astype(np.float32))), dim=-1)
    ranker = mlp(rank_input.shape[-1], 1)

    def ranking_loss(predictions, probabilities):
        logits = predictions.squeeze(-1).masked_fill(probabilities == 0, -1e6)
        return -(probabilities * torch.log_softmax(logits, dim=-1)).sum(-1).mean()

    rank_info = train_model(ranker, (rank_input[split == 0], y[split == 0]),
                            (rank_input[split == 1], y[split == 1]), ranking_loss, 2027)
    with torch.no_grad():
        actions_bc = bc(xt).clamp(-1.6, 1.6).numpy()
        ranked = ranker(rank_input).squeeze(-1).numpy()
        inferred[split == 2] = np.where(valid[split == 2], ranked[split == 2], -np.inf).argmax(axis=1)
    torch.save(dict(bc=bc.state_dict(), ranker=ranker.state_dict(), mean=mean.tolist(), scale=scale.tolist()),
               args.directory / "models.pt")
    np.savez(args.directory / "predictions.npz", bc=actions_bc, rank=inferred)
    print("TRAINED", bc_info, rank_info, flush=True)


if __name__ == "__main__":
    main()

