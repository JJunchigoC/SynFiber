"""Configuration-C trainer for the three archived counting front ends.

Per-run settings live in configs/config_c. Supervision comes from generated labels;
unlabelled training-source carrier tiles supply backgrounds. Validation and inference
use the EMA teacher. Human counts only calibrate cottoncross.counting.geocount.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import platform
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..artifacts import fresh_directory
from ..common import load_json, save_json, seed_all
from .dataset import SynthDataset
from .losses import DEFAULT_WEIGHTS, supervised_loss
from .models import FiberModel, count_parameters

DEFAULT_CONFIG = dict(
    arch="bcfxnet", base=24, depth=4, strip=11, model={},
    input_mode="bgn", debris_augment=0.0, steps=2400, batch_size=8,
    learning_rate=1.2e-3, weight_decay=1e-4, ema=0.995, seed=42,
    amp=True, validate_every=400, num_workers=4,
    weights=dict(DEFAULT_WEIGHTS),
)


def merge(base, override):
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = v
    return out


@torch.no_grad()
def validate(model, loader, device, amp):
    """Model-selection score: mean of occupancy Dice and centerline Dice on synthetic val."""
    model.eval()
    stats = np.zeros(6)  # inter, pred, true for mask then center
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            z = model(x)
        p = torch.sigmoid(z[:, 0:2].float()).cpu()
        for j in (0, 1):
            pred = p[:, j] > 0.5
            truth = y[:, j] > 0.5
            stats[3 * j + 0] += float((pred & truth).sum())
            stats[3 * j + 1] += float(pred.sum())
            stats[3 * j + 2] += float(truth.sum())
    model.train()
    dice = [(2 * stats[3 * j] + 1) / (stats[3 * j + 1] + stats[3 * j + 2] + 1) for j in (0, 1)]
    return float(np.mean(dice)), float(dice[0]), float(dice[1])


def run(config_path=None, overrides=None, synth="data/config_c", out="runs/config_c_retrained"):
    cfg = merge(DEFAULT_CONFIG, load_json(config_path) if config_path else {})
    cfg = merge(cfg, overrides or {})
    cfg["synth"] = str(synth)
    out = fresh_directory(out)
    seed_all(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(cfg["amp"]) and device.type == "cuda"
    torch.backends.cudnn.benchmark = True

    mode = cfg["input_mode"]
    train_set = SynthDataset(synth, "train", augment=True, seed=cfg["seed"], mode=mode,
                             debris=cfg["debris_augment"])
    val_set = SynthDataset(synth, "val", augment=False, mode=mode)
    if cfg['batch_size'] < 1 or len(train_set) < cfg['batch_size'] or len(val_set) == 0:
        raise ValueError('Need at least one full training batch and a nonempty validation split')
    if cfg['steps'] < 1 or cfg['validate_every'] < 1:
        raise ValueError('steps and validate_every must be positive')
    workers = int(cfg["num_workers"])
    loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True, drop_last=True,
                        num_workers=workers, persistent_workers=workers > 0,
                        pin_memory=True, prefetch_factor=4 if workers else None)
    val_loader = DataLoader(val_set, batch_size=cfg["batch_size"], num_workers=0)

    model = FiberModel(cfg["arch"], cfg["base"], cfg["depth"], strip=cfg["strip"],
                       **(cfg["model"] or {})).to(device)
    teacher = copy.deepcopy(model).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                            weight_decay=cfg["weight_decay"])
    best = -1.0

    save_json(out / "config.json", cfg)
    environment = dict(python=sys.version, torch=torch.__version__, numpy=np.__version__,
                       gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                       amp="bfloat16" if amp else "float32", platform=platform.platform(),
                       input_mode=mode, synthetic=str(synth))

    def save_best(step):
        # Only the EMA teacher is ever loaded (evaluation, app); no resume is supported.
        torch.save(dict(teacher=teacher.state_dict(), config=cfg, step=step, best_val=best),
                   out / "best.pt")

    rows = []
    iterator = iter(loader)
    began = time.time()
    model.train()
    print(f"[{cfg['arch']}] {count_parameters(model) / 1e6:.2f}M params, "
          f"{len(train_set)} synthetic canvases, device={device}", flush=True)

    for step in range(1, cfg["steps"] + 1):
        try:
            x, y = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            x, y = next(iterator)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            z, aux = model(x, want_aux=True)
        loss, parts = supervised_loss(z.float(), y, cfg["weights"],
                                      {k: [a.float() for a in v] if isinstance(v, list) else v.float()
                                       for k, v in aux.items()})
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()

        with torch.no_grad():
            decay = min(float(cfg["ema"]), 1 - 1 / (step + 1))
            for t, s in zip(teacher.parameters(), model.parameters()):
                t.mul_(decay).add_(s, alpha=1 - decay)
            for t, s in zip(teacher.buffers(), model.buffers()):
                t.copy_(s)
        lr = cfg["learning_rate"] * (0.08 + 0.92 * 0.5 * (1 + np.cos(np.pi * step / cfg["steps"])))
        for group in opt.param_groups:
            group["lr"] = lr

        row = dict(step=step, loss=float(loss.detach()), learning_rate=float(lr),
                   elapsed_seconds=time.time() - began, **parts)
        if step % cfg["validate_every"] == 0 or step == cfg["steps"]:
            score, mask_dice, center_dice = validate(teacher, val_loader, device, amp)
            row.update(val_score=score, val_mask_dice=mask_dice, val_center_dice=center_dice)
            if score > best:
                best = score
                save_best(step)
            print(f"  step {step}/{cfg['steps']} val={score:.4f} "
                  f"(mask {mask_dice:.4f}, center {center_dice:.4f}) "
                  f"loss={row['loss']:.4f} {row['elapsed_seconds']:.0f}s", flush=True)
        rows.append(row)

    fields = sorted({k for r in rows for k in r})
    with (out / "training_log.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    save_json(out / "summary.json", dict(
        architecture=cfg["arch"], seed=cfg["seed"], steps=cfg["steps"],
        parameters=count_parameters(model), best_val_score=best,
        elapsed_seconds=round(time.time() - began, 1), environment=environment,
        selection="teacher, mean of occupancy and centerline Dice on the synthetic val split"))
    print(f"[{cfg['arch']}] done in {(time.time() - began) / 60:.1f} min, best val {best:.4f}",
          flush=True)
    return dict(out=str(out), best_val_score=best, seconds=time.time() - began)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/config_c/bcfxnet_s42.json")
    p.add_argument("--set", default="{}", help="JSON dict of config overrides")
    p.add_argument("--synth", default="data/config_c")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    run(a.config, json.loads(a.set), a.synth, a.out)
