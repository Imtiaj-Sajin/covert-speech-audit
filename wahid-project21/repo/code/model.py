"""Confound-invariant decoder (v6, Section III-D).

TCN encoder f_theta: spatial projection to virtual channels, residual dilated temporal
convolutions (dilations 1-8), attention pooling -> embedding z (about 1e5 parameters).
Heads: object (cross-entropy); run and within-run position through gradient reversal (GRL).
Carryover penalty: HSIC between z and the class-residual embeddings of the same trial's picture
and action-imagery windows from frozen encoders.
"""
import torch
from torch import nn
import torch.nn.functional as F


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


def grad_reverse(x, lam):
    return GradReverse.apply(x, lam)


class TemporalBlock(nn.Module):
    def __init__(self, ch, kernel, dilation, dropout):
        super().__init__()
        pad = (kernel - 1) * dilation // 2
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, kernel, padding=pad, dilation=dilation), nn.BatchNorm1d(ch), nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(ch, ch, kernel, padding=pad, dilation=dilation), nn.BatchNorm1d(ch), nn.GELU(),
            nn.Dropout(dropout))

    def forward(self, x):
        return x + self.net(x)


class Encoder(nn.Module):
    def __init__(self, n_channels, n_virtual=16, width=48, kernel=5, dilations=(1, 2, 4, 8),
                 dropout=0.3, n_participants=0, pool="bins", n_bins=10):
        super().__init__()
        # pool="attention": time-invariant attention pooling (v6 draft). It failed the picture
        # positive control (evoked responses are time-locked), so the default keeps a coarse time
        # axis: average into n_bins bins, flatten, project back to `width` dimensions.
        self.pool = pool
        # Participant-specific linear layer for cross-participant training (Defossez et al., 2023)
        self.subject = (nn.Parameter(torch.eye(n_channels).repeat(n_participants, 1, 1))
                        if n_participants else None)
        self.spatial = nn.Conv1d(n_channels, n_virtual, 1)
        self.lift = nn.Sequential(nn.Conv1d(n_virtual, width, 1), nn.BatchNorm1d(width), nn.GELU())
        self.blocks = nn.Sequential(*[TemporalBlock(width, kernel, d, dropout) for d in dilations])
        self.attn = nn.Conv1d(width, 1, 1)
        self.bins = nn.AdaptiveAvgPool1d(n_bins)
        self.proj = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(width * n_bins, width))
        self.out_dim = width

    def forward(self, x, subject=None):
        if self.subject is not None:
            x = torch.einsum("bcd,bdt->bct", self.subject[subject], x)
        h = self.blocks(self.lift(self.spatial(x)))
        if self.pool == "attention":
            w = torch.softmax(self.attn(h), dim=-1)
            return (h * w).sum(-1)
        return self.proj(self.bins(h))


def mlp(d_in, d_out, hidden=32):
    return nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, d_out))


class EEGNetEncoder(nn.Module):
    """EEGNet (Lawhern et al., 2018) via braindecode, used as an encoder producing z."""

    def __init__(self, n_channels, n_times=400, out_dim=48, dropout=0.25, **_):
        super().__init__()
        from braindecode.models import EEGNet
        self.net = EEGNet(n_chans=n_channels, n_outputs=out_dim, n_times=n_times, sfreq=200,
                          drop_prob=dropout)
        self.out_dim = out_dim

    def forward(self, x, subject=None):
        return self.net(x)


class BraindecodeEncoder(nn.Module):
    """Any braindecode model used as an encoder producing a `out_dim` embedding."""
    NAMES = {"shallow": "ShallowFBCSPNet", "conformer": "EEGConformer", "atcnet": "ATCNet",
             "deep4": "Deep4Net"}

    def __init__(self, arch, n_channels, n_times=400, out_dim=48, **_):
        super().__init__()
        import braindecode.models as bm
        cls = getattr(bm, self.NAMES[arch])
        self.net = cls(n_chans=n_channels, n_outputs=out_dim, n_times=n_times, sfreq=200,
                       input_window_seconds=n_times / 200)
        self.out_dim = out_dim

    def forward(self, x, subject=None):
        return self.net(x)


class _FeedForward(nn.Module):
    def __init__(self, d, ffn, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ffn), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(ffn, d), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class _ConvModule(nn.Module):
    """Conformer convolution module: pointwise + GLU, depthwise temporal conv, BN, SiLU, pointwise."""

    def __init__(self, d, kernel, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.net = nn.Sequential(nn.Conv1d(d, 2 * d, 1), nn.GLU(dim=1),
                                 nn.Conv1d(d, d, kernel, padding=kernel // 2, groups=d),
                                 nn.BatchNorm1d(d), nn.SiLU(), nn.Conv1d(d, d, 1), nn.Dropout(dropout))

    def forward(self, x):  # x: (batch, time, d)
        return self.net(self.norm(x).transpose(1, 2)).transpose(1, 2)


class ConformerBlock(nn.Module):
    """Macaron Conformer block (Gulati et al., 2020): 1/2 FFN, self-attention, conv, 1/2 FFN."""

    def __init__(self, d, heads, ffn, kernel, dropout):
        super().__init__()
        self.ff1, self.ff2 = _FeedForward(d, ffn, dropout), _FeedForward(d, ffn, dropout)
        self.attn_norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)
        self.conv = _ConvModule(d, kernel, dropout)
        self.out_norm = nn.LayerNorm(d)

    def forward(self, x):
        x = x + 0.5 * self.ff1(x)
        h = self.attn_norm(x)
        x = x + self.attn_drop(self.attn(h, h, h, need_weights=False)[0])
        x = x + self.conv(x)
        x = x + 0.5 * self.ff2(x)
        return self.out_norm(x)


class MEGConformerEncoder(nn.Module):
    """MEG-native Conformer encoder after MEGConformer (de Zuazo et al., 2025; LibriBrain 2025
    phoneme-track winner, arXiv:2512.01443): per-trial, per-channel instance normalisation without
    affine parameters, a 1-D convolutional projection of the sensors to the model width, and macaron
    Conformer blocks. Sized for about 270 training trials per fold (the published phoneme model has
    7 layers, 12 heads and FFN 2048, trained on far more data). The published model classifies from
    every time step; here the output is pooled into `n_bins` time bins and projected to the
    embedding, which keeps the latency of time-locked responses (mean pooling over time failed the
    picture positive control with the earlier TCN encoder)."""

    def __init__(self, n_channels, n_times=400, out_dim=48, d_model=144, layers=4, heads=4,
                 ffn=576, kernel=31, proj_kernel=3, stride=2, dropout=0.25, n_bins=10, **_):
        super().__init__()
        self.norm = nn.InstanceNorm1d(n_channels, affine=False, track_running_stats=False)
        self.proj = nn.Sequential(nn.Conv1d(n_channels, d_model, proj_kernel, stride=stride,
                                            padding=proj_kernel // 2), nn.Dropout(0.1))
        n_tok = (n_times + 2 * (proj_kernel // 2) - proj_kernel) // stride + 1
        self.pos = nn.Parameter(torch.zeros(1, n_tok, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.Sequential(*[ConformerBlock(d_model, heads, ffn, kernel, dropout)
                                      for _ in range(layers)])
        self.bins = nn.AdaptiveAvgPool1d(n_bins)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(d_model * n_bins, out_dim))
        self.out_dim = out_dim

    def forward(self, x, subject=None):
        h = self.proj(self.norm(x)).transpose(1, 2)  # (batch, tokens, d_model)
        h = self.blocks(h + self.pos[:, :h.shape[1]])
        return self.head(self.bins(h.transpose(1, 2)))


class ConfoundInvariantDecoder(nn.Module):
    def __init__(self, n_channels, n_classes, n_runs, n_tau, n_participants=0, arch="tcn",
                 **enc_kw):
        super().__init__()
        if arch == "eegnet":
            self.encoder = EEGNetEncoder(n_channels, **enc_kw)
        elif arch == "megconformer":
            self.encoder = MEGConformerEncoder(n_channels, **enc_kw)
        elif arch in BraindecodeEncoder.NAMES:
            self.encoder = BraindecodeEncoder(arch, n_channels, n_times=enc_kw.get("n_times", 400))
        else:
            self.encoder = Encoder(n_channels, n_participants=n_participants, **enc_kw)
        d = self.encoder.out_dim
        self.obj_head = nn.Linear(d, n_classes)
        self.run_head = mlp(d, n_runs)
        self.tau_head = mlp(d, n_tau)

    def forward(self, x, lam_run=0.0, lam_tau=0.0, subject=None):
        z = self.encoder(x, subject)
        return (z, self.obj_head(z), self.run_head(grad_reverse(z, lam_run)),
                self.tau_head(grad_reverse(z, lam_tau)))


def _gaussian_gram(a):
    d2 = torch.cdist(a, a).pow(2)
    sigma2 = d2.detach()[d2 > 0].median() if (d2 > 0).any() else torch.tensor(1.0, device=a.device)
    return torch.exp(-d2 / (2 * sigma2))


def hsic(a, b):
    """Biased HSIC estimate (Gretton et al., 2005) with median-heuristic Gaussian kernels."""
    n = a.shape[0]
    H = torch.eye(n, device=a.device) - 1.0 / n
    K, L = _gaussian_gram(a), _gaussian_gram(b)
    return torch.trace(K @ H @ L @ H) / (n - 1) ** 2


def class_residual(u, y):
    """Subtract the per-class batch mean, leaving the trial-specific part."""
    r = u.clone()
    for c in y.unique():
        m = y == c
        r[m] = u[m] - u[m].mean(0, keepdim=True)
    return r


def n_params(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
