"""Final neural body fit. Requires PyTorch. No weights or measured fields included.

Use fit(field, axes, seed) with your own signed target and axis arrays. Running
the file by itself only exercises the code on an analytic ellipsoid.
"""

import numpy as np
import torch
from torch import nn


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        width = 15
        for _ in range(5):
            layers.extend([nn.Linear(width, 128), nn.Softplus(beta=5.0)])
            width = 128
        self.net = nn.Sequential(*layers, nn.Linear(128, 1))

    def forward(self, x):
        f = (2 ** torch.arange(2, dtype=x.dtype, device=x.device)) * np.pi * 0.85
        phase = (x[:, :, None] * f).flatten(1)
        return self.net(torch.cat([x, torch.sin(phase), torch.cos(phase)], 1))[:, 0]


def fit(field, axes, seed, steps=3800, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    assert tuple(map(len, axes)) == field.shape and field.ndim == 3
    bounds = np.array([[a.min(), a.max()] for a in axes])
    center = bounds.mean(1)
    scale = np.ptp(bounds, axis=1) / 2.0
    coords = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    X = (coords - center) / scale
    X[..., 0] = np.abs(X[..., 0])
    unit = float(np.mean([np.diff(b)[0] for b in axes])) * 5.0
    if unit <= 0 or not np.isfinite(X).all():
        raise ValueError("Invalid lattice")
    x = torch.as_tensor(X.reshape(-1, 3), dtype=torch.float32, device=device)
    y = torch.as_tensor(
        np.clip(field.astype("f").ravel() / unit, -2.3, 2.3), dtype=torch.float32, device=device
    )
    near = torch.where(y.abs() < 0.58)[0]
    interior = torch.where(y < 0)[0]
    if not len(near) or not len(interior):
        raise ValueError("Need a resolved interior and surface")
    m = Body().to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=0.0023, weight_decay=1.0e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00004)
    # Draw the original checkpoints' diagnostic sample before training.
    monitor = torch.randint(len(y), (55000,), device=device)

    def sample(pool, n):
        return pool[torch.randint(len(pool), (n,), device=device)]

    for _ in range(steps):
        idx = torch.cat(
            [
                sample(near, 1536),
                sample(interior, 768),
                torch.randint(len(y), (1536,), device=device),
            ]
        )
        err = m(x[idx]) - y[idx]
        loss = (torch.sqrt(0.0025 + err.square()) - 0.05).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        scheduler.step()
    with torch.no_grad():
        diag = float((m(x[monitor]) - y[monitor]).abs().mean())
    return m, {"center": center, "scale": scale, "unit": unit, "monitor_mae": diag}


@torch.no_grad()
def evaluate(model, meta, points):
    q = (np.asarray(points) - meta["center"]) / meta["scale"]
    q[:, 0] = np.abs(q[:, 0])
    device = next(model.parameters()).device
    result = [
        model(torch.as_tensor(x, dtype=torch.float32, device=device)).cpu().numpy()
        for x in np.array_split(q, max(1, int(np.ceil(len(q) / 98304))))
    ]
    return np.concatenate(result) * meta["unit"]


if __name__ == "__main__":
    torch.set_num_threads(3)
    a = [np.linspace(-1, 1, 25, dtype="f")] * 3
    x, y, z = np.meshgrid(*a, indexing="ij")
    f = np.sqrt((x / 0.6) ** 2 + (y / 0.4) ** 2 + (z / 0.8) ** 2) - 1
    m, meta = fit(f, a, 313, steps=20, device="cpu")
    demo = evaluate(m, meta, np.array([[-0.6, 0, 0], [0.6, 0, 0]]))
    assert np.isfinite(demo).all() and np.allclose(demo[0], demo[1])
    print("Synthetic body fit and reflection check passed.")
