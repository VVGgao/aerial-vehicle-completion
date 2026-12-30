"""Optional six-dimensional track code model for learning a shared coarse prior."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn

from .surface import lattice_axes


class SharedPrior(nn.Module):
    def __init__(self, extent):
        super().__init__()
        self.extent = tuple(extent)
        layers = []
        width = 15
        for _ in range(5):
            layers.extend([nn.Linear(width, 128), nn.Softplus(beta=5.0)])
            width = 128
        self.net = nn.Sequential(*layers, nn.Linear(128, 1))

    def forward(self, points, code=None):
        box = points.new_tensor(self.extent)
        q = (points - box * points.new_tensor([0, 0.5, 0])) / (0.5 * box)
        q = torch.cat([q[:, :1].abs(), q[:, 1:]], dim=1)
        phase = q * (np.pi * 0.85)
        if code is None:
            code = points.new_zeros((len(q), 6))
        features = torch.cat([q, torch.sin(phase), torch.cos(phase), code], dim=1)
        return self.net(features)[:, 0] * 0.22

    @torch.no_grad()
    def predict(self, axes):
        coords = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        device = next(self.parameters()).device
        preds = []
        for start in range(0, len(coords), 98304):
            xyz = torch.as_tensor(
                coords[start : start + 98304], dtype=torch.float32, device=device
            )
            preds.append(self(xyz).cpu().numpy())
        return np.concatenate(preds).reshape(tuple(map(len, axes)))


def fit_prior(
    fields, axes, extent, train_ids, validation_ids, *, steps=3000, seed=12013, device=None
):
    """Learn track offsets and return the best validation checkpoint at code zero.

    Train and validation IDs are integer row indices. Split by capture project
    first, then provide the row lists here. Never include test observations.
    """
    fields = np.asarray(fields, dtype="f")
    if fields.ndim != 4 or not np.isfinite(fields).all() or steps < 1 or min(extent) <= 0:
        raise ValueError("Expected a finite track stack, positive extents and training steps.")
    axes = lattice_axes(axes, fields.shape[1:])
    ids, val = list(train_ids), list(validation_ids)
    if (
        not ids
        or not val
        or set(ids) & set(val)
        or min(ids + val) < 0
        or max(ids + val) >= len(fields)
        or len(set(ids + val)) != len(ids + val)
    ):
        raise ValueError("Use nonempty, unique, disjoint train and validation indices.")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    vol = fields.reshape(len(fields), -1)
    target = tensor(vol[ids].clip(-0.32, 0.32))
    median = tensor(np.median(vol[ids], axis=0).clip(-0.32, 0.32))
    xyz = tensor(np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3))
    pool = torch.where(median.abs() < 0.175)[0]
    if not len(pool):
        raise ValueError("No near-surface training points.")
    model = SharedPrior(extent).to(device)
    mu = nn.Parameter(0.1 * torch.randn(len(ids), 6, device=device))
    logs = nn.Parameter(torch.full_like(mu, -1.7))
    opt = torch.optim.AdamW(
        [{"params": model.parameters(), "lr": 0.002}, {"params": [mu, logs], "lr": 0.018}],
        weight_decay=0.0003,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00008)
    seen = torch.as_tensor(rng.integers(0, len(xyz), size=64000), device=device)
    val_y = tensor(vol[val].clip(-0.32, 0.32))[:, seen]
    near = val_y.abs() < 0.075
    if not near.any():
        raise ValueError("Validation needs resolved samples near the surface.")
    best = float("inf")
    selected = None
    metrics = []
    batch = 6144
    for step in range(1, steps + 1):
        index = torch.cat(
            [
                pool[torch.randint(len(pool), (batch * 3 // 4,), device=device)],
                torch.randint(len(xyz), (batch // 4,), device=device),
            ]
        )
        track = torch.randint(len(ids), (batch,), device=device)
        code = (mu + torch.randn_like(mu) * logs.exp())[track]
        center = torch.rand(batch, device=device) < 0.32
        y = torch.where(center, median[index], target[track, index])
        pred = model(xyz[index], torch.where(center[:, None], 0.0, code))
        residual = (pred - y) / 0.055
        fit = (torch.sqrt(1 + residual.square()) - 1).mean()
        kl = 0.5 * (mu.square() + logs.exp().square() - 1 - 2 * logs).mean()
        loss = fit + 0.003 * kl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if step % 150 == 0 or step == steps:
            with torch.no_grad():
                error = float((val_y - model(xyz[seen])).abs()[near].mean())
                metrics.append({"step": step, "validation_near_m": error})
                if error < best:
                    best = error
                    selected = step
                    state = deepcopy(model.state_dict())
    if selected is None:
        raise ValueError("No finite validation score.")
    model.load_state_dict(state)
    return model.eval(), {"selected": selected, "history": metrics}
