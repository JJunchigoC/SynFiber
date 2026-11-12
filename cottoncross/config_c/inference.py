"""Inference: checkpoint loading and Hann-blended tiled prediction at full resolution."""
from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from ..common import starts
from ..counting.background import normalise
from .models import FiberModel, activate

KEYS = ("mask", "center", "joint", "moments", "multiplicity", "endpoint", "embed")
# Tiles are normalised independently (as in training); OpenCV releases the GIL, so threads
# normalise a batch of tiles in parallel.
_POOL = ThreadPoolExecutor(8)


def load_model(checkpoint, device="auto"):
    """Load the EMA teacher weights, which are what every evaluation and the app use."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ck["config"]
    if ck.get('teacher',{}).get('head.weight') is None or ck['teacher']['head.weight'].shape[0] != 19:
        raise ValueError('Expected configuration C (19 channels); configuration-S weights cannot count with this calibration')
    model = FiberModel(cfg["arch"], cfg["base"], cfg["depth"], strip=cfg.get("strip", 11),
                       **dict(cfg.get("model") or {})).to(device)
    model.load_state_dict(ck["teacher"])
    model.eval()
    model.config = cfg
    return model, device


def weights_digest(checkpoint):
    """SHA-256 of the teacher weights: the model's identity, independent of file layout."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["teacher"]
    h = hashlib.sha256()
    for key in sorted(state):
        t = state[key].detach().cpu().float().contiguous()
        h.update(key.encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def predict(gray, model, device, tile=384, stride=288, amp=True, batch_size=8, keys=KEYS):
    """Hann-blended tiled prediction; returns the activated bundle at full resolution."""
    if gray.ndim != 2 or min(gray.shape) == 0:
        raise ValueError('Expected a nonempty grayscale image')
    if tile < 32 or not 0 < stride <= tile or batch_size < 1:
        raise ValueError('Require tile >= 32, 0 < stride <= tile and batch_size >= 1')
    if not keys or any(key not in KEYS for key in keys):
        raise ValueError('Unknown or empty prediction channel selection')
    mode = getattr(model, "config", {}).get("input_mode", "bgn")
    h, w = gray.shape
    padded = cv2.copyMakeBorder(gray, 0, max(0, tile - h), 0, max(0, tile - w),
                                cv2.BORDER_REFLECT_101)
    hh, ww = padded.shape
    taper = np.maximum(np.outer(np.hanning(tile), np.hanning(tile)), 0.03).astype(np.float32)
    positions = [(y, x) for y in starts(hh, tile, stride) for x in starts(ww, tile, stride)]
    acc, weight = None, np.zeros((hh, ww), np.float32)
    for k in range(0, len(positions), batch_size):
        coords = positions[k:k + batch_size]
        batch = torch.from_numpy(np.stack(list(_POOL.map(
            lambda yx: normalise(padded[yx[0]:yx[0] + tile, yx[1]:yx[1] + tile], mode),
            coords)))).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and str(device) != "cpu"):
            logits = model(batch)
        bundle = activate(logits.float())
        arrays = torch.cat([bundle[key] for key in keys], 1).cpu().numpy()
        if acc is None:
            acc = np.zeros((arrays.shape[1], hh, ww), np.float32)
        for (y, x), arr in zip(coords, arrays):
            acc[:, y:y + tile, x:x + tile] += arr * taper
            weight[y:y + tile, x:x + tile] += taper
    acc = (acc / weight[None])[:, :h, :w]
    out, c = {}, 0
    for key in keys:
        n = {"moments": 4, "multiplicity": 3, "embed": 8}.get(key, 1)
        out[key] = acc[c] if n == 1 else acc[c:c + n]
        c += n
    if "embed" in out:
        out["embed"] = out["embed"] / np.maximum(np.linalg.norm(out["embed"], axis=0, keepdims=True), 1e-6)
    return out
