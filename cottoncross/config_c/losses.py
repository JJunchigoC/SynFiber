"""Training objectives.

Every supervised term reads a label the label-first generator produced for free.
`T_*` names the target packing built by `config_c.dataset.pack_target`.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .models import CH_CENTER, CH_EMBED, CH_END, CH_JOINT, CH_MASK, CH_MOMENTS, CH_MULT

T_MASK = slice(0, 1)
T_CENTER = slice(1, 2)
T_JOINT = slice(2, 3)
T_MOMENTS = slice(3, 7)
T_ORIVALID = slice(7, 8)
T_MULT = slice(8, 9)            # 0 away from a strand, else fibers sharing it (1, 2, 3)
T_INSTANCE = slice(9, 10)
T_END = slice(10, 11)
T_INTERFERENCE = slice(11, 12)  # appended by the dataset: pasted debris locations
TARGET_CHANNELS = 11

DEFAULT_WEIGHTS = dict(mask=1.0, center=1.0, joint=0.5, topology=0.30, orientation=0.15,
                       multiplicity=0.4, endpoint=1.0, embedding=0.20, deep=0.20,
                       interference=0.0, tangent=0.1)


# ------------------------------------------------------------------ topology (clDice)
def soft_erode(x):
    return torch.minimum(-F.max_pool2d(-x, (3, 1), 1, (1, 0)), -F.max_pool2d(-x, (1, 3), 1, (0, 1)))


def soft_skeleton(x, iterations=6):
    def opening(v):
        return F.max_pool2d(soft_erode(v), 3, 1, 1)

    sk = F.relu(x - opening(x))
    for _ in range(iterations):
        x = soft_erode(x)
        delta = F.relu(x - opening(x))
        sk = sk + F.relu(delta - sk * delta)
    return sk


def dice_loss(p, y, eps=1.0):
    dims = (1, 2, 3)
    return (1 - (2 * (p * y).sum(dims) + eps) / (p.sum(dims) + y.sum(dims) + eps)).mean()


def cldice_loss(p, y, iterations=6):
    """Topology-preserving tubular loss (Shit et al., CVPR 2021)."""
    sp, sy = soft_skeleton(p, iterations), soft_skeleton(y, iterations)
    dims = (1, 2, 3)
    precision = ((sp * y).sum(dims) + 1) / (sp.sum(dims) + 1)
    recall = ((sy * p).sum(dims) + 1) / (sy.sum(dims) + 1)
    return (1 - 2 * precision * recall / (precision + recall + 1e-6)).mean()


def heatmap_loss(logit, target, positive=50.0):
    """Soft-target BCE up-weighted on the Gaussian peaks (crossings, fiber ends)."""
    raw = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    return (raw * (1.0 + positive * target)).mean()


# ------------------------------------------------------------------ instance embedding
def embedding_loss(embed, instance_id, centerline, delta_var=0.3, delta_dist=1.2,
                   max_pixels=768):
    """Discriminative embedding loss over the free synthetic instance labels."""
    device = embed.device
    total = embed.new_zeros(())
    used = 0
    for b in range(embed.shape[0]):
        ids = instance_id[b, 0]
        on = (centerline[b, 0] > 0.5) & (ids > 0)
        labels = torch.unique(ids[on])
        means, terms = [], []
        for k in labels:
            idx = (on & (ids == k)).nonzero(as_tuple=False)
            if idx.shape[0] < 4:
                continue
            if idx.shape[0] > max_pixels:
                idx = idx[torch.randperm(idx.shape[0], device=device)[:max_pixels]]
            vecs = embed[b, :, idx[:, 0], idx[:, 1]].t()
            mu = F.normalize(vecs.mean(0, keepdim=True), dim=1)
            means.append(mu)
            terms.append(F.relu((vecs - mu).norm(dim=1) - delta_var).square().mean())
        if not terms:
            continue
        loss = torch.stack(terms).mean()
        if len(means) > 1:
            mu = torch.cat(means, 0)
            distance = torch.cdist(mu, mu)
            off = ~torch.eye(len(means), dtype=torch.bool, device=device)
            loss = loss + F.relu(delta_dist - distance[off]).square().mean()
        total = total + loss
        used += 1
    return total / max(used, 1)


# ------------------------------------------------------------------ supervised bundle
def supervised_loss(logits, target, weights=None, aux=None):
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        w.update(weights)
    aux = aux or {}
    mask_t = target[:, T_MASK]
    center_t = target[:, T_CENTER]
    joint_t = target[:, T_JOINT]

    mask_p = torch.sigmoid(logits[:, CH_MASK])
    center_p = torch.sigmoid(logits[:, CH_CENTER])
    l_mask = F.binary_cross_entropy_with_logits(
        logits[:, CH_MASK], mask_t, pos_weight=logits.new_tensor(8.0)) + dice_loss(mask_p, mask_t)
    l_center = F.binary_cross_entropy_with_logits(
        logits[:, CH_CENTER], center_t, pos_weight=logits.new_tensor(12.0))
    l_center = l_center + 0.5 * dice_loss(center_p, (center_t > 0.5).float())
    l_joint = heatmap_loss(logits[:, CH_JOINT], joint_t)
    total = w["mask"] * l_mask + w["center"] * l_center + w["joint"] * l_joint
    parts = dict(mask=float(l_mask.detach()), center=float(l_center.detach()),
                 joint=float(l_joint.detach()))

    def add(name, value):
        nonlocal total
        total = total + w[name] * value
        parts[name] = float(value.detach())

    if w["topology"] > 0:
        add("topology", cldice_loss(mask_p, mask_t))
    valid = target[:, T_ORIVALID]
    if w["orientation"] > 0:
        diff = (torch.tanh(logits[:, CH_MOMENTS]) - target[:, T_MOMENTS]).square()
        add("orientation", (diff * valid).sum() / (4 * valid.sum() + 1))
    if w["multiplicity"] > 0:
        # Fibers sharing the strand, learned on the strand only (classes 1, 2, >=3).
        mult = target[:, T_MULT].squeeze(1).long()
        on = mult > 0
        if on.any():
            ce = F.cross_entropy(logits[:, CH_MULT], (mult - 1).clamp(0, 2),
                                 weight=logits.new_tensor([1.0, 4.0, 8.0]), reduction="none")
            add("multiplicity", ce[on].mean())
    if w["endpoint"] > 0:
        add("endpoint", heatmap_loss(logits[:, CH_END], target[:, T_END]))
    if w["embedding"] > 0:
        embed = F.normalize(logits[:, CH_EMBED], dim=1)
        add("embedding", embedding_loss(embed, target[:, T_INSTANCE], (center_t > 0.5).float()))
    if w["tangent"] > 0 and aux.get("tangent"):
        # Orientation read by every tangent-guided continuity module (TGC-Net only).
        l_tan = sum(((o - target[:, 3:5]).square() * valid).sum() / (2 * valid.sum() + 1)
                    for o in aux["tangent"]) / len(aux["tangent"])
        add("tangent", l_tan)
    if w["deep"] > 0 and aux.get("deep"):
        l_deep = logits.new_zeros(())
        for z in aux["deep"]:
            size = z.shape[-2:]
            y = torch.cat([F.adaptive_max_pool2d(t, size) for t in (mask_t, center_t, joint_t)], 1)
            l_deep = l_deep + F.binary_cross_entropy_with_logits(
                z, y, pos_weight=logits.new_tensor([8.0, 12.0, 30.0]).view(1, 3, 1, 1))
        add("deep", l_deep / len(aux["deep"]))

    if "reject" in aux:
        fg = mask_t > 0.5
        rejection = F.binary_cross_entropy_with_logits(aux["reject"], 1 - mask_t, reduction="none")
        zero = rejection.sum() * 0
        # Equal foreground/background contribution avoids the all-background optimum.
        l_reject = 0.5 * (rejection[fg].mean() if fg.any() else zero)
        l_reject = l_reject + 0.5 * (rejection[~fg].mean() if (~fg).any() else zero)
        raw_bg = F.softplus(logits[:, :2]).masked_fill(fg.expand(-1, 2, -1, -1), 0)
        k = max(1, raw_bg[0].numel() // 50)
        l_hard = raw_bg.flatten(1).topk(k, dim=1).values.mean()
        total = total + 0.3 * l_reject + 0.15 * l_hard
        parts.update(rejection=float(l_reject.detach()), hard_negative=float(l_hard.detach()))
    if w["interference"] > 0 and target.shape[1] > T_INTERFERENCE.start:
        # Interference-supervised rejection (ISR): pasted fragments are KNOWN non-fiber
        # pixels; the rejection branch must fire there and fiber logits must stay low.
        debris = target[:, T_INTERFERENCE] > 0.5
        if debris.any():
            l_isr = F.softplus(logits[:, 0:2]).masked_select(debris.expand(-1, 2, -1, -1)).mean()
            if "reject" in aux:
                l_isr = l_isr + F.binary_cross_entropy_with_logits(
                    aux["reject"][debris], torch.ones_like(aux["reject"][debris]))
            add("interference", l_isr)
    if "context" in aux:
        coarse = F.adaptive_max_pool2d(mask_t, aux["context"].shape[-2:])
        l_context = F.binary_cross_entropy_with_logits(aux["context"], coarse)
        total = total + 0.2 * l_context
        parts["context"] = float(l_context.detach())
    parts["supervised"] = float(total.detach())
    return total, parts
