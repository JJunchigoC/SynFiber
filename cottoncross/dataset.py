"""Datasets and augmentation.

Synthetic pairs carry exact labels. Training-source carrier tiles supply backgrounds,
without real pixel supervision. Inputs go through `background.normalise`, matching
the input convention used at inference.

Geometric augmentation is label-consistent: a rotation or flip also transforms the
orientation moments, because those channels describe a direction, not an intensity.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .background import normalise
from .common import load_json, read_image
from .losses import TARGET_CHANNELS


def photometric(x, rng, strong=False):
    """Intensity-only jitter, applied before background normalisation."""
    x = x.astype(np.float32) / 255.0
    x = np.clip(x * rng.uniform(0.82, 1.20) + rng.uniform(-0.05, 0.05), 0, 1)
    if strong:
        x = x ** rng.uniform(0.7, 1.45)
        x = x + rng.normal(0, rng.uniform(0, 0.022), x.shape)
        if rng.random() < 0.35:
            x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 0.9))
        if rng.random() < 0.25:
            # A slow shading ramp, the residual the flat-field step never removes exactly.
            yy, xx = np.mgrid[:x.shape[0], :x.shape[1]].astype(np.float32)
            x = x + rng.uniform(-0.08, 0.08) * xx / x.shape[1] + rng.uniform(-0.08, 0.08) * yy / x.shape[0]
    return np.clip(x, 0, 1).astype(np.float32) * 255.0


def geometric(image, target, rng):
    """Random dihedral transform applied jointly to image and every label channel."""
    k = int(rng.integers(4))
    image = np.rot90(image, k)
    target = np.rot90(target, k, axes=(-2, -1)).copy()
    # theta -> theta - k*pi/2:  cos2/sin2 flip sign each quarter turn, 4th order is fixed.
    target[3:5] *= (-1.0) ** k
    if rng.random() < 0.5:
        image = np.fliplr(image)
        target = np.flip(target, axis=-1).copy()
        target[[4, 6]] *= -1.0          # theta -> pi - theta
    return np.ascontiguousarray(image), np.ascontiguousarray(target)


def pack_target(npz, size):
    """Stack the stored labels into the (10, H, W) float tensor the losses expect."""
    out = np.zeros((TARGET_CHANNELS, size, size), np.float32)
    out[0] = npz["mask"].astype(np.float32)
    out[1] = npz["center"].astype(np.float32) / 255.0
    out[2] = npz["joint"].astype(np.float32) / 255.0
    out[3:7] = npz["moments"].astype(np.float32) / 127.0
    out[7] = npz["orientation_valid"].astype(np.float32)
    out[8] = np.clip(npz["overlap"], 0, 2).astype(np.float32)
    out[9] = npz["instance_id"].astype(np.float32)
    return out


class SynthDataset(Dataset):
    """Synthetic canvases, optionally cropped around a verified complete crossing.

    `crop_mode="crossing"` keeps the guarantee that holds at canvas level - every
    training image contains a whole crossing - after cropping: the window is centred on
    a crossing tagged complete, jittered only as far as the arm length allows, so all
    four arms stay inside.  Canvases with no complete crossing (the deliberate `empty`
    and `near_miss` negatives) fall back to a uniform random crop.
    """

    def __init__(self, root, split="train", augment=True, seed=42, crop=None, mode="bgn",
                 crop_mode="crossing", arm_margin=1.15):
        self.root = Path(root)
        self.rows = [r for r in load_json(self.root / "manifest.json") if r["split"] == split]
        if not self.rows:
            raise ValueError(f"synthetic split {split!r} is empty at {root}")
        self.augment = augment
        self.crop = crop
        self.seed = seed
        self.mode = mode
        self.crop_mode = crop_mode
        self.arm_margin = arm_margin

    def __len__(self):
        return len(self.rows)

    def _crop_origin(self, row, rng, points):
        size, crop = row["size"], self.crop
        if self.crop_mode != "crossing" or not len(points):
            v = rng.integers(0, size - crop + 1, 2)
            return int(v[0]), int(v[1])
        cx, cy = points[int(rng.integers(len(points)))]
        # Keep the crossing at least `arm` pixels from every crop border.
        arm = min(crop // 2 - 4, int(56 * self.arm_margin))
        lo_x = int(np.clip(cx - crop + arm, 0, size - crop))
        hi_x = int(np.clip(cx - arm, 0, size - crop))
        lo_y = int(np.clip(cy - crop + arm, 0, size - crop))
        hi_y = int(np.clip(cy - arm, 0, size - crop))
        x = int(rng.integers(min(lo_x, hi_x), max(lo_x, hi_x) + 1))
        y = int(rng.integers(min(lo_y, hi_y), max(lo_y, hi_y) + 1))
        return y, x

    def __getitem__(self, i):
        r = self.rows[i]
        # Training must not repeat exactly the same crop and jitter every epoch.
        # DataLoader workers are seeded by torch; validation remains deterministic.
        sample_seed = (int(np.random.randint(0, 2 ** 31 - 1)) if self.augment
                       else (self.seed * 1_000_003 + r["seed"] * 7 + i) % (2 ** 63))
        rng = np.random.default_rng(sample_seed)
        image = read_image(self.root / r["image"], True)
        with np.load(self.root / r["target"]) as z:
            target = pack_target(z, r["size"])
            points = z["points"].reshape(-1, 2)
            complete = z["points_complete"].reshape(-1).astype(bool)
        if self.crop and r["size"] > self.crop:
            y, x = self._crop_origin(r, rng, points[complete])
            image = image[y:y + self.crop, x:x + self.crop]
            target = target[:, y:y + self.crop, x:x + self.crop]
        if self.augment:
            image, target = geometric(image, target, rng)
            image = photometric(image, rng, strong=True)
        return torch.from_numpy(normalise(image, self.mode)), torch.from_numpy(target)




