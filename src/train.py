"""Train the diffusion and Gaussian mixture models on the same masked windows."""

import argparse
import json
from pathlib import Path

import mixture
import numpy as np
import torch
from diffusion import HISTORY, ChannelDenoiser, _cosine_schedule, to_latent
from telemetry import calibrate, observe


def windows(z, mask):
    """Features use only the preceding 24 hours, with ages reset at each window."""
    n, k = len(z) - HISTORY, z.shape[1]
    features = np.empty((n, 3, HISTORY, k), dtype=np.float32)
    age = np.full((n, k), HISTORY, dtype=np.int16)
    anchor = np.zeros((n, k), dtype=np.float32)
    for lag in range(HISTORY):
        seen = mask[lag : lag + n]
        values = z[lag : lag + n]
        age = np.where(seen, 0, np.minimum(age + 1, HISTORY))
        features[:, 0, lag] = np.where(seen, values, 0)
        features[:, 1, lag] = seen
        features[:, 2, lag] = age / HISTORY
        anchor[seen] = values[seen]
    return features.reshape(n, -1), z[HISTORY:].astype(np.float32) - anchor


def training_data(x, train_end, val_end):
    y = to_latent(x)
    mean = y[:train_end].mean(axis=0)
    scale = np.maximum(y[:train_end].std(axis=0), 1e-6)
    z = (y - mean) / scale
    views = []
    for seed in [17, *range(1000, 1008)]:
        mask = observe(x, calibrate(x, train_end, seed), seed)
        views.append(windows(z[:train_end], mask[:train_end]))
        if seed == 17:
            vf, vy = windows(z[train_end:val_end], mask[train_end:val_end])
    f, targets = (np.concatenate(parts) for parts in zip(*views))
    residual_scale = np.maximum(targets.std(axis=0), 0.1)
    scales = {
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "residual_scale": residual_scale.tolist(),
    }
    arrays = f, targets / residual_scale, vf, vy / residual_scale
    return tuple(map(torch.from_numpy, arrays)), scales


def train_diffusion(f, y, vf, vy, scales, directory, seed, epochs):
    torch.manual_seed(seed)
    settings = {"feature_dim": f.shape[1], "channels": y.shape[1], "width": 96}
    model = ChannelDenoiser(**settings)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = 50
    _, _, alpha_bar = _cosine_schedule(steps, "cpu")

    def corrupt(target, generator=None):
        t = torch.randint(steps, (len(target),), generator=generator)
        noise = torch.randn(target.shape, generator=generator)
        a = alpha_bar[t, None]
        return a.sqrt() * target + (1 - a).sqrt() * noise, t, noise

    # Reuse the validation noise so all epochs face the same prediction task.
    val_x, val_t, val_noise = corrupt(vy, torch.Generator().manual_seed(seed + 1000))
    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        for ix in torch.randperm(len(y)).split(64):
            noisy, t, noise = corrupt(y[ix])
            loss = (model(noisy, t, f[ix]) - noise).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            val = (model(val_x, val_t, vf) - val_noise).square().mean().item()
        if val < best:
            best = val
            torch.save(
                dict(
                    model_state=model.state_dict(),
                    steps=steps,
                    epoch=epoch,
                    seed=seed,
                    **settings,
                    **scales,
                ),
                directory / "diffusion.pt",
            )
        print(f"Diffusion epoch {epoch}  validation noise MSE {val:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", choices=["urban", "semi-urban"], default="urban")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(2)
    data = Path("data") / args.grid
    meta = json.loads((data / "metadata.json").read_text())
    directory = Path("models") / args.grid / str(args.seed)
    directory.mkdir(parents=True, exist_ok=True)
    with np.load(data / "dataset.npz") as d:
        arrays, scales = training_data(d["x"], meta["train_end"], meta["validation_end"])
    for train in (train_diffusion, mixture.train):
        train(*arrays, scales, directory, args.seed, args.epochs)


if __name__ == "__main__":
    main()
