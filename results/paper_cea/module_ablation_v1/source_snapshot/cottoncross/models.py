"""Restored 18-channel BCFX-Net, ResUNet and CFX-Net segmentation models.

Shared outputs: mask (0), centerline (1), crossing (2), orientation moments
(3:7), overlap classes (7:10) and normalized instance embeddings (10:18).
BCFX-Net adds contextual fusion and supervised background rejection.
CFX-Net combines dilated context with orientation-gated crossing attention.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

OUT_CHANNELS = 18
CH_MASK = slice(0, 1)
CH_CENTER = slice(1, 2)
CH_JOINT = slice(2, 3)
CH_MOMENTS = slice(3, 7)
CH_OVERLAP = slice(7, 10)
CH_EMBED = slice(10, 18)
EMBED_DIM = 8


def gn(ch):
    groups = next(g for g in (8, 4, 2, 1) if ch % g == 0)
    return nn.GroupNorm(groups, ch)


class Conv(nn.Sequential):
    def __init__(self, cin, cout, dilation=1):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=dilation, dilation=dilation, bias=False),
            gn(cout), nn.SiLU(inplace=True))


class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(Conv(cin, cout), Conv(cout, cout))


class ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(Conv(cin, cout), nn.Conv2d(cout, cout, 3, padding=1, bias=False), gn(cout))
        self.skip = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1, bias=False)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


def up(x, ref):
    return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)


# ------------------------------------------------------------------ plain U-Net family
class UNet(nn.Module):
    block = DoubleConv

    def __init__(self, base=32, depth=4, in_ch=3):
        super().__init__()
        chs = [base * 2 ** i for i in range(depth)]
        self.enc = nn.ModuleList()
        prev = in_ch
        for c in chs:
            self.enc.append(self.block(prev, c))
            prev = c
        self.bottom = self.block(prev, prev * 2)
        self.dec = nn.ModuleList()
        prev = prev * 2
        for c in reversed(chs):
            self.dec.append(self.block(prev + c, c))
            prev = c
        self.out_channels = base

    def forward(self, x):
        skips = []
        for e in self.enc:
            x = e(x)
            skips.append(x)
            x = F.avg_pool2d(x, 2)
        x = self.bottom(x)
        for d, s in zip(self.dec, reversed(skips)):
            x = d(torch.cat([up(x, s), s], 1))
        return x


class ResUNet(UNet):
    block = ResBlock












# ------------------------------------------------------------------------- ours
class DilatedContext(nn.Module):
    """Parallel dilated branches at the bottleneck; long-range continuity evidence."""

    def __init__(self, ch, rates=(1, 2, 4, 8)):
        super().__init__()
        unit = max(ch // len(rates), 8)
        self.branches = nn.ModuleList([Conv(ch, unit, dilation=r) for r in rates])
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch, unit, 1), nn.SiLU(inplace=True))
        self.fuse = Conv(unit * (len(rates) + 1), ch)

    def forward(self, x):
        parts = [b(x) for b in self.branches]
        g = self.pool(x).expand(-1, -1, x.shape[-2], x.shape[-1])
        return self.fuse(torch.cat(parts + [g], 1)) + x


class OrientedBank(nn.Module):
    """Depthwise strip convolutions along 4 orientations (0, 45, 90, 135 degrees)."""

    def __init__(self, ch, length=11):
        super().__init__()
        self.h = nn.Conv2d(ch, ch, (1, length), padding=(0, length // 2), groups=ch, bias=False)
        self.v = nn.Conv2d(ch, ch, (length, 1), padding=(length // 2, 0), groups=ch, bias=False)
        self.d1 = nn.Conv2d(ch, ch, length, padding=length // 2, groups=ch, bias=False)
        self.d2 = nn.Conv2d(ch, ch, length, padding=length // 2, groups=ch, bias=False)
        eye = torch.eye(length)
        self.register_buffer("m1", eye.view(1, 1, length, length))
        self.register_buffer("m2", torch.flip(eye, [1]).view(1, 1, length, length))

    def forward(self, x):
        pad = self.d1.padding[0]
        d1 = F.conv2d(x, self.d1.weight * self.m1, padding=pad, groups=x.shape[1])
        d2 = F.conv2d(x, self.d2.weight * self.m2, padding=pad, groups=x.shape[1])
        return [self.h(x), d1, self.v(x), d2]


class CrossingAttention(nn.Module):
    """Orientation-gated crossing attention (OCA).

    `top2` - the second largest directional energy - is the crossing descriptor: a
    single fiber excites one orientation, a crossing excites two.

    Two details matter in practice.  The per-orientation energy is the channel MAXIMUM,
    not the mean, so a few direction-selective channels are not diluted by the rest.  And
    the four energies are standardised per image before sorting: the raw activations have
    an arbitrary scale and a large positive mean, which leaves any downstream gain badly
    conditioned - in an earlier version the gain simply collapsed to zero and the
    descriptor was never used.
    """

    def __init__(self, ch, length=11, version="v2"):
        super().__init__()
        if version not in ("v1", "v2"):
            raise ValueError(f"unknown OCA version {version!r}")
        self.version = version
        self.bank = OrientedBank(ch, length)
        self.descr = nn.Sequential(nn.Conv2d(4, ch // 2, 1), gn(ch // 2), nn.SiLU(inplace=True))
        self.gate = nn.Sequential(nn.Conv2d(ch + ch // 2, ch, 1), nn.Sigmoid())
        self.mix = nn.Conv2d(ch + ch // 2, ch, 1)

    def forward(self, x):
        pool = (lambda r: F.relu(r).mean(1)) if self.version == "v1" \
            else (lambda r: F.relu(r).amax(1))
        energies = torch.stack([pool(r) for r in self.bank(x)], 1)          # (B,4,H,W)
        if self.version == "v2":
            mean = energies.mean(dim=(1, 2, 3), keepdim=True)
            std = energies.std(dim=(1, 2, 3), keepdim=True) + 1e-5
            energies = (energies - mean) / std
        ordered, _ = torch.sort(energies, dim=1, descending=True)
        top1, top2 = ordered[:, 0:1], ordered[:, 1:2]
        descriptor = torch.cat([top1, top2, top1 - top2, energies.mean(1, keepdim=True)], 1)
        d = self.descr(descriptor)
        z = torch.cat([x, d], 1)
        if self.version == "v1":
            return self.mix(z) + x * self.gate(z), top2
        # v2 is a gated residual update rather than a replacement: the identity path
        # survives, so attention can only add orientation evidence, never erase weak
        # fiber evidence the decoder already found.
        return x + self.mix(z) * self.gate(z), descriptor


class CFXNet(nn.Module):
    """Ours: residual U-Net + dilated context + orientation-gated crossing attention."""

    def __init__(self, base=32, depth=4, in_ch=3, strip=11, use_oca=True, use_dcm=True,
                 deep_supervision=True, oca_version="v2"):
        super().__init__()
        self.use_oca = use_oca
        self.oca_version = oca_version
        self.deep_supervision = deep_supervision
        chs = [base * 2 ** i for i in range(depth)]
        self.enc = nn.ModuleList()
        prev = in_ch
        for c in chs:
            self.enc.append(nn.Sequential(ResBlock(prev, c), ResBlock(c, c)))
            prev = c
        self.bottom = (nn.Sequential(ResBlock(prev, prev * 2), DilatedContext(prev * 2))
                       if use_dcm else ResBlock(prev, prev * 2))
        self.dec = nn.ModuleList()
        prev = prev * 2
        for c in reversed(chs):
            self.dec.append(ResBlock(prev + c, c))
            prev = c
        self.oca = CrossingAttention(base, strip, oca_version) if use_oca else None
        self.out_channels = base
        self.deep = nn.ModuleList([nn.Conv2d(c, 3, 1) for c in reversed(chs[1:])])

    def forward(self, x, want_aux=False):
        skips = []
        for e in self.enc:
            x = e(x)
            skips.append(x)
            x = F.avg_pool2d(x, 2)
        x = self.bottom(x)
        outs = []
        for d, s in zip(self.dec, reversed(skips)):
            x = d(torch.cat([up(x, s), s], 1))
            outs.append(x)
        if self.oca is not None:
            x, crossing_prior = self.oca(x)
        else:
            channels = 1 if self.oca_version == "v1" else 4
            crossing_prior = x.new_zeros((x.shape[0], channels, x.shape[2], x.shape[3]))
        if want_aux:
            deep = ([h(o) for h, o in zip(self.deep, outs[:-1])]
                    if self.deep_supervision else [])
            return x, dict(crossing_prior=crossing_prior, deep=deep)
        return x


# --------------------------------------------------------------------------- wrapper
class BackgroundAwareNet(nn.Module):
    """Two-field context with explicitly supervised nuisance competition.

    A quarter-resolution stream provides context within the same input tile.
    The rejection head competes with foreground logits, rather than assuming that
    every locally elongated bright structure is a target fiber.
    """
    def __init__(self, base=24, depth=4, in_ch=3, use_context=True, use_rejection=True):
        super().__init__()
        self.local = ResUNet(base, depth, in_ch)
        self.context = ResUNet(max(8, base // 2), 3, in_ch) if use_context else None
        context_ch = self.context.out_channels if self.context is not None else 0
        self.fuse = ResBlock(base + context_ch, base)
        self.reject = nn.Conv2d(base, 1, 1) if use_rejection else None
        self.context_head = nn.Conv2d(context_ch, 1, 1) if use_context else None
        self.out_channels = base

    def forward(self, x, want_aux=False):
        fine = self.local(x)
        aux = {}
        if self.context is not None:
            coarse = self.context(F.avg_pool2d(x, 4))
            features = self.fuse(torch.cat([fine, up(coarse, fine)], 1))
            aux["context"] = self.context_head(coarse)
        else:
            features = self.fuse(fine)
        if self.reject is not None:
            aux["reject"] = self.reject(features)
        return (features, aux) if want_aux else features


BACKBONES = dict(resunet=ResUNet, cfxnet=CFXNet, bcfxnet=BackgroundAwareNet)


class FiberModel(nn.Module):
    """Backbone + shared multi-task head."""

    def __init__(self, arch="bcfxnet", base=24, depth=4, in_ch=3, strip=11, **extra):
        super().__init__()
        if arch not in BACKBONES:
            raise ValueError(f"unknown architecture {arch!r}; choose from {sorted(BACKBONES)}")
        self.arch = arch
        kwargs = dict(base=base, depth=depth, in_ch=in_ch)
        if arch == "bcfxnet":
            kwargs.update({k:v for k,v in extra.items() if k in ("use_context","use_rejection")})
        if arch == "cfxnet":
            kwargs["strip"] = strip
            kwargs.update({k: v for k, v in extra.items()
                           if k in ("use_oca", "use_dcm", "deep_supervision",
                                    "oca_version")})
        self.backbone = BACKBONES[arch](**kwargs)
        ch = self.backbone.out_channels
        self.head = nn.Conv2d(ch, OUT_CHANNELS, 1)
        if arch == "cfxnet":
            # The OCA descriptor is injected into the crossing logit as an explicit prior.
            # v2 uses a 1x1 convolution rather than v1's single scalar: the four
            # descriptor channels carry different evidence and need their own signs and
            # scales.  Zero initialisation means training starts exactly where it would
            # without the prior.  v1 is kept so its archived checkpoints still load.
            if self.backbone.oca_version == "v1":
                self.prior_gain = nn.Parameter(torch.zeros(1))
            else:
                self.prior = nn.Conv2d(4, 1, 1)
                nn.init.zeros_(self.prior.weight)
                nn.init.zeros_(self.prior.bias)

    def forward(self, x, want_aux=False):
        if self.arch == "bcfxnet":
            feat, aux = self.backbone(x, want_aux=True)
            raw = self.head(feat)
            # Nonnegative learned nuisance penalty; all three detection heads must
            # overcome background evidence. The dedicated loss prevents a free gate.
            z = (torch.cat([raw[:, :3] - F.softplus(aux["reject"]), raw[:, 3:]], 1)
                 if "reject" in aux else raw)
            return (z, aux) if want_aux else z
        if self.arch == "cfxnet":
            feat, aux = self.backbone(x, want_aux=True)
            z = self.head(feat)
            if self.backbone.oca is None:
                prior = torch.zeros_like(z[:, 2:3])
            elif self.backbone.oca_version == "v1":
                prior = self.prior_gain * aux["crossing_prior"]
            else:
                prior = self.prior(aux["crossing_prior"])
            z = torch.cat([z[:, :2], z[:, 2:3] + prior, z[:, 3:]], 1)
            return (z, aux) if want_aux else z
        z = self.head(self.backbone(x))
        return (z, {}) if want_aux else z


def activate(logits):
    """Map raw logits to the interpretable prediction bundle."""
    return dict(
        mask=torch.sigmoid(logits[:, CH_MASK]),
        center=torch.sigmoid(logits[:, CH_CENTER]),
        joint=torch.sigmoid(logits[:, CH_JOINT]),
        moments=torch.tanh(logits[:, CH_MOMENTS]),
        overlap=torch.softmax(logits[:, CH_OVERLAP], 1),
        embed=F.normalize(logits[:, CH_EMBED], dim=1),
    )


def count_parameters(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
