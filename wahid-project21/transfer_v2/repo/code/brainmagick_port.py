# Port of the brainmagick model of Defossez et al. (2023), "Decoding speech perception from
# non-invasive brain recordings", Nature Machine Intelligence 5, 1097-1107.
# Source: https://github.com/facebookresearch/brainmagick (commit 1aa77d2), bm/models/common.py
# Copyright (c) Meta Platforms, Inc. and affiliates. Licensed under CC BY-NC 4.0
# (https://creativecommons.org/licenses/by-nc/4.0/). This file is a derivative and keeps that licence.
# Changes: SubjectLayers, LayerScale, ConvSequence and FourierEmb are copied unchanged.
# ChannelMerger takes sensor positions and subject indices as arguments instead of a data batch.
from functools import partial
import math
import typing as tp

import torch
from torch import nn

class SubjectLayers(nn.Module):
    """Per subject linear layer."""
    def __init__(self, in_channels: int, out_channels: int, n_subjects: int, init_id: bool = False):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(n_subjects, in_channels, out_channels))
        if init_id:
            assert in_channels == out_channels
            self.weights.data[:] = torch.eye(in_channels)[None]
        self.weights.data *= 1 / in_channels**0.5

    def forward(self, x, subjects):
        _, C, D = self.weights.shape
        weights = self.weights.gather(0, subjects.view(-1, 1, 1).expand(-1, C, D))
        return torch.einsum("bct,bcd->bdt", x, weights)

    def __repr__(self):
        S, C, D = self.weights.shape
        return f"SubjectLayers({C}, {D}, {S})"


class LayerScale(nn.Module):
    """Layer scale from [Touvron et al 2021] (https://arxiv.org/pdf/2103.17239.pdf).
    This rescales diagonaly residual outputs close to 0 initially, then learnt.
    """
    def __init__(self, channels: int, init: float = 0.1, boost: float = 5.):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(channels, requires_grad=True))
        self.scale.data[:] = init / boost
        self.boost = boost

    def forward(self, x):
        return (self.boost * self.scale[:, None]) * x


class ConvSequence(nn.Module):

    def __init__(self, channels: tp.Sequence[int], kernel: int = 4, dilation_growth: int = 1,
                 dilation_period: tp.Optional[int] = None, stride: int = 2,
                 dropout: float = 0.0, leakiness: float = 0.0, groups: int = 1,
                 decode: bool = False, batch_norm: bool = False, dropout_input: float = 0,
                 skip: bool = False, scale: tp.Optional[float] = None, rewrite: bool = False,
                 activation_on_last: bool = True, post_skip: bool = False, glu: int = 0,
                 glu_context: int = 0, glu_glu: bool = True, activation: tp.Any = None) -> None:
        super().__init__()
        dilation = 1
        channels = tuple(channels)
        self.skip = skip
        self.sequence = nn.ModuleList()
        self.glus = nn.ModuleList()
        if activation is None:
            activation = partial(nn.LeakyReLU, leakiness)
        Conv = nn.Conv1d if not decode else nn.ConvTranspose1d
        # build layers
        for k, (chin, chout) in enumerate(zip(channels[:-1], channels[1:])):
            layers: tp.List[nn.Module] = []
            is_last = k == len(channels) - 2

            # Set dropout for the input of the conv sequence if defined
            if k == 0 and dropout_input:
                assert 0 < dropout_input < 1
                layers.append(nn.Dropout(dropout_input))

            # conv layer
            if dilation_growth > 1:
                assert kernel % 2 != 0, "Supports only odd kernel with dilation for now"
            if dilation_period and (k % dilation_period) == 0:
                dilation = 1
            pad = kernel // 2 * dilation
            layers.append(Conv(chin, chout, kernel, stride, pad,
                               dilation=dilation, groups=groups if k > 0 else 1))
            dilation *= dilation_growth
            # non-linearity
            if activation_on_last or not is_last:
                if batch_norm:
                    layers.append(nn.BatchNorm1d(num_features=chout))
                layers.append(activation())
                if dropout:
                    layers.append(nn.Dropout(dropout))
                if rewrite:
                    layers += [nn.Conv1d(chout, chout, 1), nn.LeakyReLU(leakiness)]
                    # layers += [nn.Conv1d(chout, 2 * chout, 1), nn.GLU(dim=1)]
            if chin == chout and skip:
                if scale is not None:
                    layers.append(LayerScale(chout, scale))
                if post_skip:
                    layers.append(Conv(chout, chout, 1, groups=chout, bias=False))

            self.sequence.append(nn.Sequential(*layers))
            if glu and (k + 1) % glu == 0:
                ch = 2 * chout if glu_glu else chout
                act = nn.GLU(dim=1) if glu_glu else activation()
                self.glus.append(
                    nn.Sequential(
                        nn.Conv1d(chout, ch, 1 + 2 * glu_context, padding=glu_context), act))
            else:
                self.glus.append(None)

    def forward(self, x: tp.Any) -> tp.Any:
        for module_idx, module in enumerate(self.sequence):
            old_x = x
            x = module(x)
            if self.skip and x.shape == old_x.shape:
                x = x + old_x
            glu = self.glus[module_idx]
            if glu is not None:
                x = glu(x)
        return x


class FourierEmb(nn.Module):
    """
    Fourier positional embedding.
    Unlike trad. embedding this is not using exponential periods
    for cosines and sinuses, but typical `2 pi k` which can represent
    any function over [0, 1]. As this function would be necessarily periodic,
    we take a bit of margin and do over [-0.2, 1.2].
    """
    def __init__(self, dimension: int = 256, margin: float = 0.2):
        super().__init__()
        n_freqs = (dimension // 2)**0.5
        assert int(n_freqs ** 2 * 2) == dimension
        self.dimension = dimension
        self.margin = margin

    def forward(self, positions):
        *O, D = positions.shape
        assert D == 2
        *O, D = positions.shape
        n_freqs = (self.dimension // 2)**0.5
        freqs_y = torch.arange(n_freqs).to(positions)
        freqs_x = freqs_y[:, None]
        width = 1 + 2 * self.margin
        positions = positions + self.margin
        p_x = 2 * math.pi * freqs_x / width
        p_y = 2 * math.pi * freqs_y / width
        positions = positions[..., None, None, :]
        loc = (positions[..., 0] * p_x + positions[..., 1] * p_y).view(*O, -1)
        emb = torch.cat([
            torch.cos(loc),
            torch.sin(loc),
        ], dim=-1)
        return emb


INVALID = -0.1


class ChannelMerger(nn.Module):
    """Spatial attention over sensor positions (as in brainmagick, positions passed explicitly)."""

    def __init__(self, chout: int, pos_dim: int = 256, dropout: float = 0):
        super().__init__()
        assert pos_dim % 4 == 0
        self.heads = nn.Parameter(torch.randn(chout, pos_dim, requires_grad=True))
        self.heads.data /= pos_dim ** 0.5
        self.dropout = dropout
        self.embedding = FourierEmb(pos_dim)

    def forward(self, meg, positions):
        B, C, T = meg.shape
        embedding = self.embedding(positions)
        score_offset = torch.zeros(B, C, device=meg.device)
        score_offset[(positions == INVALID).all(dim=-1)] = float('-inf')
        if self.training and self.dropout:
            center_to_ban = torch.rand(2, device=meg.device)
            banned = (positions - center_to_ban).norm(dim=-1) <= self.dropout
            score_offset[banned] = float('-inf')
        heads = self.heads[None].expand(B, -1, -1)
        scores = torch.einsum("bcd,bod->boc", embedding, heads)
        scores += score_offset[:, None]
        weights = torch.softmax(scores, dim=2)
        return torch.einsum("bct,boc->bot", meg, weights)


class SimpleConvEncoder(nn.Module):
    """SimpleConv with the clip_conv.yaml settings of the paper (merger, initial linear 270,
    subject layers, 10 residual dilated conv layers of 320 channels with GLU), followed by
    pooling into coarse time bins and a linear classifier for closed-set word decoding."""

    def __init__(self, n_subjects: int, n_classes: int, merger_channels: int = 270,
                 pos_dim: int = 2048, hidden: int = 320, depth: int = 10, out_channels: int = 128,
                 conv_dropout: float = 0.0, merger_dropout: float = 0.2, n_bins: int = 10):
        super().__init__()
        self.merger = ChannelMerger(merger_channels, pos_dim=pos_dim, dropout=merger_dropout)
        self.initial_linear = nn.Conv1d(merger_channels, 270, 1)
        self.subject_layers = SubjectLayers(270, 270, n_subjects)
        self.encoder = ConvSequence([270] + [hidden] * depth, kernel=3, stride=1,
                                    dilation_growth=2, dilation_period=5, skip=True,
                                    batch_norm=True, glu=2, glu_context=1, dropout=conv_dropout,
                                    activation=nn.GELU)
        self.final = nn.Sequential(nn.Conv1d(hidden, 2 * hidden, 1), nn.GELU(),
                                   nn.ConvTranspose1d(2 * hidden, out_channels, 1))
        # Modification: brainmagick averages over time, which discards response latency and
        # failed on our picture step (validation ~19%). Keep a coarse time axis instead.
        self.pool = nn.AdaptiveAvgPool1d(n_bins)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.5),
                                        nn.Linear(out_channels * n_bins, n_classes))

    def forward(self, meg, positions, subjects):
        x = self.merger(meg, positions)
        x = self.initial_linear(x)
        x = self.subject_layers(x, subjects)
        x = self.final(self.encoder(x))
        return self.classifier(self.pool(x))
