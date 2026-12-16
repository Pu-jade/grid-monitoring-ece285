"""Channel-shared diffusion of changes in log power."""

import math

import numpy as np
import torch
from torch import nn

HISTORY = 24
EPS_MW = 0.01


def to_latent(x):
    return np.log(np.maximum(np.asarray(x, dtype=np.float64), 0.0) + EPS_MW)


def from_latent(y):
    # A later projection bounds each channel by its training envelope.
    return np.exp(np.minimum(y, 700.0)) - EPS_MW


def history_features(x_history, mask_history, mean, scale):
    """Encode only supplied history, with missing values zeroed before use.

    Ages are computed from this window and capped at 24 h.  No current
    observation, current missingness flag, stress, or calendar label is used.
    Returns features plus the last available standardized value per channel.
    A channel with no available history has the training mean as its anchor.
    """
    x_history = np.asarray(x_history, dtype=np.float64)
    mask_history = np.asarray(mask_history, dtype=bool)
    expected = (HISTORY, len(mean))
    if x_history.shape != expected or mask_history.shape != expected:
        raise ValueError(f"History and mask must both have shape {expected}")
    if not np.isfinite(x_history[mask_history]).all():
        raise ValueError("Observed history contains nonfinite values")
    # np.where prevents an unavailable NaN or changed hidden truth leaking in.
    observed = np.where(mask_history, (x_history - mean) / scale, 0.0)
    ages = np.empty_like(observed)
    age = np.full(len(mean), HISTORY, dtype=np.float64)
    anchor = np.zeros(len(mean), dtype=np.float64)
    for t in range(HISTORY):
        age = np.where(mask_history[t], 0.0, np.minimum(age + 1.0, HISTORY))
        ages[t] = age / HISTORY
        anchor = np.where(mask_history[t], observed[t], anchor)
    features = np.concatenate((observed.ravel(), mask_history.ravel(), ages.ravel()))
    return features.astype(np.float32), anchor.astype(np.float32)


class ChannelDenoiser(nn.Module):
    """Combine channel-local histories with shared mean-pooled features."""

    def __init__(self, feature_dim, channels, width=96, embed=16):
        super().__init__()
        self.channels = channels
        if feature_dim != 3 * HISTORY * channels:
            raise ValueError("feature layout must be values, masks, ages for every channel")
        self.channel_embed = nn.Embedding(channels, embed)
        self.encode = nn.Sequential(
            nn.Linear(3 * HISTORY + embed, width),
            nn.SiLU(),
            nn.LayerNorm(width),
            nn.Linear(width, width),
        )
        self.pool_in = nn.Linear(width, width)
        self.input = nn.Linear(1 + 32, width)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
                )
                for _ in range(3)
            ]
        )
        self.mix = nn.ModuleList([nn.Linear(width, width) for _ in range(3)])
        self.output = nn.Sequential(nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, 1))
        self.register_buffer("frequencies", torch.exp(-math.log(10000) * torch.arange(16) / 15))

    def context(self, features):
        b = features.shape[0]
        k = self.channels
        parts = features.reshape(b, 3, HISTORY, k).permute(0, 3, 1, 2).reshape(b, k, 3 * HISTORY)
        ids = torch.arange(k, device=features.device)
        emb = self.channel_embed(ids)[None].expand(b, k, -1)
        h = self.encode(torch.cat((parts, emb), dim=-1))
        return h + self.pool_in(h.mean(dim=1, keepdim=True))

    def forward(self, noisy, timestep, context):
        return self.forward_cached(noisy, timestep, self.context(context))

    def forward_cached(self, noisy, timestep, context_hidden):
        phase = timestep[:, None].float() * self.frequencies[None]
        embedded = torch.cat((phase.sin(), phase.cos()), dim=-1)
        b, k = noisy.shape
        inp = torch.cat((noisy[..., None], embedded[:, None, :].expand(b, k, -1)), dim=-1)
        hidden = self.input(inp) + context_hidden
        for block, mix in zip(self.blocks, self.mix):
            hidden = hidden + block(hidden)
            hidden = hidden + mix(hidden.mean(dim=1, keepdim=True))
        return self.output(hidden)[..., 0]


def _cosine_schedule(steps, device):
    t = torch.linspace(0, steps, steps + 1, device=device)
    cumulative = torch.cos(((t / steps + 0.008) / 1.008) * math.pi / 2).square()
    cumulative = cumulative / cumulative[0]
    beta = (1 - cumulative[1:] / cumulative[:-1]).clamp(1e-5, 0.999)
    alpha = 1 - beta
    return beta, alpha, torch.cumprod(alpha, dim=0)


class DiffusionBelief:
    """Conditional DDPM of deviations from the latest available reading."""

    def __init__(self, mean, scale, residual_scale, model, steps=50, device="cpu"):
        self.mean = np.asarray(mean)
        self.scale = np.asarray(scale)
        self.residual_scale = np.asarray(residual_scale)
        self.model = model.eval()
        self.steps = steps
        self.device = device
        self.beta, self.alpha, self.alpha_bar = _cosine_schedule(steps, device)
        self.x0_clip = None

    @torch.no_grad()
    def sample(self, x_history, mask_history, n, rng):
        if n < 1:
            raise ValueError("n must be positive")
        y_history = to_latent(np.where(mask_history, x_history, 0.0))
        features, anchor = history_features(y_history, mask_history, self.mean, self.scale)
        # The context embedding depends only on the history: compute it once.
        context = self.model.context(torch.as_tensor(features, device=self.device)[None])
        # The caller controls sampling seeds, so model banks can be paired.
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(rng.integers(0, 2**31 - 1)))
        current = torch.randn((n, len(self.mean)), device=self.device, generator=generator)
        clip = self.x0_clip
        for step in reversed(range(self.steps)):
            ts = torch.full((n,), step, dtype=torch.long, device=self.device)
            noise_estimate = self.model.forward_cached(current, ts, context)
            abar = self.alpha_bar[step]
            previous_abar = self.alpha_bar[step - 1] if step else torch.ones_like(abar)
            x0 = (current - (1 - abar).sqrt() * noise_estimate) / abar.sqrt()
            if clip is not None:
                x0 = x0.clamp(-clip, clip)
            posterior_mean = (
                previous_abar.sqrt() * self.beta[step] / (1 - abar) * x0
                + self.alpha[step].sqrt() * (1 - previous_abar) / (1 - abar) * current
            )
            if step:
                variance = self.beta[step] * (1 - previous_abar) / (1 - abar)
                current = posterior_mean + variance.sqrt() * torch.randn(
                    current.shape, device=self.device, generator=generator
                )
            else:
                current = posterior_mean
        residual = current.cpu().numpy() * self.residual_scale
        return from_latent((anchor + residual) * self.scale + self.mean)


def load_diffusion(path, clip=None):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = ChannelDenoiser(ck["feature_dim"], ck["channels"], ck["width"])
    net.load_state_dict(ck["model_state"])
    diffusion = DiffusionBelief(ck["mean"], ck["scale"], ck["residual_scale"], net, ck["steps"])
    diffusion.x0_clip = clip
    return diffusion
