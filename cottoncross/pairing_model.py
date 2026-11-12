"""Learned junction pairing: a small CNN that predicts whether two ports continue one fiber.

The segmentation network stays frozen; this network is trained on its outputs, so it sees
the junctions it will meet at inference.  At a junction it scores every ordered port pair,
the two orders are averaged, and exact matching (topology.match_ports) uses -log p as the
pair cost with a fixed cost for leaving a port unmatched.  See pairing_features for inputs.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .pairing_features import CONTEXT, SCALARS, canvas_stack, junction_inputs

IN_CHANNELS = CONTEXT + 4


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(8, cout), nn.SiLU(),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(8, cout), nn.SiLU())


class PairNet(nn.Module):
    def __init__(self, width=32, in_channels=IN_CHANNELS, scalars=SCALARS):
        super().__init__()
        w = width
        self.features = nn.Sequential(_block(in_channels, w), nn.MaxPool2d(2), _block(w, 2 * w), nn.MaxPool2d(2),
                                      _block(2 * w, 4 * w), nn.MaxPool2d(2), _block(4 * w, 4 * w))
        self.head = nn.Sequential(nn.Linear(8 * w + scalars, 128), nn.SiLU(), nn.Dropout(0.1), nn.Linear(128, 1))

    def forward(self, x, s):
        f = self.features(x)
        return self.head(torch.cat([f.mean((2, 3)), f.amax((2, 3)), s], 1)).squeeze(1)


def assemble(crops, arms, counts, regions, j, a, b, offsets):
    """Batch of 21-channel inputs on the device from cached junction tensors."""
    arm_a = arms[offsets[j] + a].float()
    arm_b = arms[offsets[j] + b].float()
    others = ((counts[j].float() - arm_a - arm_b) > 0.5).float()
    masks = torch.stack([arm_a, arm_b, others, regions[j].float()], 1)
    return torch.cat([crops[j].float(), masks], 1)


def load_pairnet(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = PairNet(**ck['config']['model']).to(device)
    model.load_state_dict(ck['model'])
    model.eval()
    return model, ck['config']


class PairScorer:
    """junction_graph.analyze hook: returns the symmetric same-fiber probability matrix."""

    def __init__(self, model, device, bundle, gray, binary, unmatched):
        self.model, self.device, self.unmatched = model, device, float(unmatched)
        self.stack = canvas_stack(bundle, gray)
        self.binary = binary

    @torch.no_grad()
    def __call__(self, plist, centre, region, segments):
        n = len(plist)
        if n < 2 or n > 12:
            return None
        ex = junction_inputs(self.stack, self.binary, plist, centre, region, segments)
        pairs = [(a, b) for a in range(n) for b in range(n) if a != b]
        x = torch.from_numpy(np.stack([np.concatenate([ex['crop'], np.stack([
            ex['arms'][a], ex['arms'][b], np.any([ex['arms'][k] for k in range(n) if k not in (a, b)] or
                                                  [np.zeros_like(ex['region'])], axis=0), ex['region']]).astype(np.float16)])
            for a, b in pairs])).to(self.device).float()
        s = torch.from_numpy(np.stack([ex['scalars'][a, b] for a, b in pairs])).to(self.device)
        p = torch.sigmoid(self.model(x, s)).cpu().numpy()
        prob = np.zeros((n, n))
        for (a, b), v in zip(pairs, p):
            prob[a, b] += v / 2
            prob[b, a] += v / 2
        for a in range(n):
            for b in range(n):
                if plist[a]['segment'] == plist[b]['segment']:
                    prob[a, b] = 0.0
        return prob
