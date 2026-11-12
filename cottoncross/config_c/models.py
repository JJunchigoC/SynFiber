"""Configuration C: original 19-channel front ends for FiberCount.

Shared backbone primitives match the archived implementation byte-for-byte in AST.
Configuration S and its 18-channel weights remain separate.
"""
import torch
import torch.nn.functional as F
from torch import nn
from ..models import (gn, Conv, ResBlock, up, ResUNet, DilatedContext,
                      OrientedBank, BackgroundAwareNet, count_parameters)

OUT_CHANNELS = 19
CH_MASK, CH_CENTER, CH_JOINT = slice(0,1), slice(1,2), slice(2,3)
CH_MOMENTS, CH_MULT = slice(3,7), slice(7,10)
CH_END, CH_EMBED = slice(10,11), slice(11,19)
REJECT_CHANNELS = (0, 1, 10)

class CrossingAttention(nn.Module):
    """Orientation-gated crossing attention (OCA), used by the CFX-Net baseline.

    The second largest directional energy is large only where two differently oriented
    structures coexist.  Per-orientation energy is the channel maximum, standardised per
    image before sorting; the update is a gated residual, so it can add orientation
    evidence but never erase what the decoder found.
    """

    def __init__(self, ch, length=11):
        super().__init__()
        self.bank = OrientedBank(ch, length)
        self.descr = nn.Sequential(nn.Conv2d(4, ch // 2, 1), gn(ch // 2), nn.SiLU(inplace=True))
        self.gate = nn.Sequential(nn.Conv2d(ch + ch // 2, ch, 1), nn.Sigmoid())
        self.mix = nn.Conv2d(ch + ch // 2, ch, 1)

    def forward(self, x):
        energies = torch.stack([F.relu(r).amax(1) for r in self.bank(x)], 1)   # (B,4,H,W)
        mean = energies.mean(dim=(1, 2, 3), keepdim=True)
        std = energies.std(dim=(1, 2, 3), keepdim=True) + 1e-5
        energies = (energies - mean) / std
        ordered, _ = torch.sort(energies, dim=1, descending=True)
        top1, top2 = ordered[:, 0:1], ordered[:, 1:2]
        descriptor = torch.cat([top1, top2, top1 - top2, energies.mean(1, keepdim=True)], 1)
        z = torch.cat([x, self.descr(descriptor)], 1)
        return x + self.mix(z) * self.gate(z), descriptor


class CFXNet(nn.Module):
    """Baseline: residual U-Net + dilated context + orientation-gated crossing attention."""

    def __init__(self, base=32, depth=4, in_ch=3, strip=11, use_oca=True, use_dcm=True,
                 deep_supervision=True):
        super().__init__()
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
        self.oca = CrossingAttention(base, strip) if use_oca else None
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
            crossing_prior = x.new_zeros((x.shape[0], 4, x.shape[2], x.shape[3]))
        if want_aux:
            deep = ([h(o) for h, o in zip(self.deep, outs[:-1])]
                    if self.deep_supervision else [])
            return x, dict(crossing_prior=crossing_prior, deep=deep)
        return x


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
            kwargs.update({k: v for k, v in extra.items()
                           if k in ("use_context", "use_rejection")})
        if arch == "cfxnet":
            kwargs["strip"] = strip
            kwargs.update({k: v for k, v in extra.items()
                           if k in ("use_oca", "use_dcm", "deep_supervision")})
        self.backbone = BACKBONES[arch](**kwargs)
        self.head = nn.Conv2d(self.backbone.out_channels, OUT_CHANNELS, 1)
        keep = torch.ones(OUT_CHANNELS)
        keep[list(REJECT_CHANNELS)] = 0
        self.register_buffer("keep", keep.view(1, -1, 1, 1), persistent=False)
        if arch == "cfxnet":
            # The OCA descriptor enters the crossing logit through a zero-initialised 1x1
            # convolution, so training starts exactly where it would without the prior.
            self.prior = nn.Conv2d(4, 1, 1)
            nn.init.zeros_(self.prior.weight)
            nn.init.zeros_(self.prior.bias)

    def forward(self, x, want_aux=False):
        if self.arch == "bcfxnet":
            feat, aux = self.backbone(x, want_aux=True)
            z = self.head(feat)
            if "reject" in aux:
                # Non-negative learned nuisance penalty; dedicated losses prevent a free gate.
                z = z - (1 - self.keep) * F.softplus(aux["reject"])
            return (z, aux) if want_aux else z
        if self.arch == "cfxnet":
            feat, aux = self.backbone(x, want_aux=True)
            z = self.head(feat)
            prior = (self.prior(aux["crossing_prior"]) if self.backbone.oca is not None
                     else torch.zeros_like(z[:, 2:3]))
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
        multiplicity=torch.softmax(logits[:, CH_MULT], 1),
        endpoint=torch.sigmoid(logits[:, CH_END]),
        embed=F.normalize(logits[:, CH_EMBED], dim=1),
    )
