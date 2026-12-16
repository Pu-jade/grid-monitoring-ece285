"""Twelve Gaussian components with a common component index across channels."""

import math

import numpy as np
import torch
from diffusion import from_latent, history_features, to_latent
from sklearn.cluster import MiniBatchKMeans
from torch import nn
from torch.nn import functional as F


class JointMixture(nn.Module):
    def __init__(self, k=20, width=96, nc=12):
        super().__init__()
        self.k = k
        self.nc = nc
        self.embedding = nn.Embedding(k, 16)
        self.encode = nn.Sequential(
            nn.Linear(72 + 16, width), nn.SiLU(), nn.LayerNorm(width), nn.Linear(width, width)
        )
        self.pool = nn.Linear(width, width)
        self.block = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.local = nn.Linear(width, 2 * nc)
        self.weights = nn.Linear(width, nc)
        self.offset = nn.Parameter(torch.zeros(nc, k))
        self.spread = nn.Parameter(torch.zeros(nc, k))
        nn.init.normal_(self.local.weight, std=0.006)
        nn.init.zeros_(self.local.bias)

    def forward(self, f):
        n = f.shape[0]
        parts = f.reshape(n, 3, 24, self.k).permute(0, 3, 1, 2).reshape(n, self.k, 72)
        ids = self.embedding.weight.unsqueeze(0).expand(n, -1, -1)
        e = self.encode(torch.cat([parts, ids], -1))
        h = e + self.pool(e.mean(dim=1, keepdim=True))
        h = h + self.block(h)
        m, v = self.local(h).chunk(2, dim=-1)
        mu = m.transpose(1, 2) + self.offset
        sd = 0.025 + F.softplus(v.transpose(1, 2) + self.spread)
        return F.log_softmax(self.weights(h.mean(1)), dim=-1), mu, sd

    def nll(self, features, target):
        logp, mu, sd = self(features)
        component = (
            -0.5 * ((target[:, None, :] - mu) / sd).square()
            - sd.log()
            - 0.5 * math.log(2 * math.pi)
        ).sum(-1)
        return -torch.logsumexp(logp + component, dim=1).mean() / self.k


class GaussianMixtureBelief:
    def __init__(self, directory):
        s = torch.load(directory / "conditional_gmm.pt", map_location="cpu", weights_only=True)
        self.net = JointMixture(k=len(s["mean"]))
        self.net.load_state_dict(s["state"])
        self.net.eval()
        self.mean = np.array(s["mean"])
        self.scale = np.array(s["scale"])
        self.rs = np.array(s["residual_scale"])

    @torch.inference_mode()
    def sample(self, hx, hm, n, rng):
        f, a = history_features(to_latent(np.where(hm, hx, 0)), hm, self.mean, self.scale)
        logp, mu, sd = self.net(torch.from_numpy(f[None]))
        pr = logp[0].double().exp().numpy()
        component = rng.choice(len(pr), size=n, p=pr / pr.sum())
        r = mu[0].numpy()[component] + sd[0].numpy()[component] * rng.normal(size=(n, len(a)))
        return from_latent((a + r * self.rs) * self.scale + self.mean)


def train(
    train_features, train_targets, val_features, val_targets, scales, directory, seed, epochs=40
):
    from threadpoolctl import threadpool_limits

    torch.manual_seed(seed)
    f, y = train_features, train_targets
    vf, vy = val_features, val_targets
    model = JointMixture(k=y.shape[1])
    with threadpool_limits(limits=1):
        km = MiniBatchKMeans(n_clusters=model.nc, batch_size=2048, n_init=3, random_state=seed).fit(
            y.numpy()
        )
        idx = km.predict(y.numpy())
    sd = np.stack(
        [
            y.numpy()[idx == i].std(0) if np.sum(idx == i) > 2 else np.ones(model.k)
            for i in range(model.nc)
        ]
    )
    with torch.no_grad():
        model.offset.copy_(torch.from_numpy(km.cluster_centers_))
        model.spread.copy_(torch.from_numpy(np.log(np.expm1(np.clip(sd - 0.025, 0.04, 12.0)))))
        model.weights.bias.copy_(
            torch.from_numpy(
                np.log((np.bincount(idx, minlength=model.nc) + 1) / (len(idx) + model.nc))
            )
        )
    opt = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0001)

    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        for ix in torch.randperm(len(y)).split(256):
            loss = model.nll(f[ix], y[ix])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training NLL")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.inference_mode():
            val = sum(
                model.nll(vf[i : i + 256], vy[i : i + 256]).item() * len(vy[i : i + 256])
                for i in range(0, len(vy), 256)
            ) / len(vy)
        if val < best:
            best = val
            torch.save(
                dict(state=model.state_dict(), **scales, epoch=epoch, val_nll=val, seed=seed),
                directory / "conditional_gmm.pt",
            )
        print(f"GMM epoch {epoch}  validation NLL {val:.4f}")
