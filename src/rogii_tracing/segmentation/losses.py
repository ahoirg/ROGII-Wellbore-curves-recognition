"""Masked segmentation, orientation, offset and discriminative identity losses."""

import torch
from torch.nn import functional as F

PULL, PUSH = 0.5, 1.5  # Original settings for the unnormalised head.


def mask_losses(logit, y, valid, pos_weight, neg_weight=None):
    """BCE (pos_weight) + soft Dice, both restricted to valid pixels. logit, y, valid: (B,1,H,W). `neg_weight` (B,) scales
    the BCE of the background pixels of each sample (hard-crop weighting); None = 1 everywhere."""
    logit = logit.float()
    bce = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_weight, reduction="none")
    w = valid
    if neg_weight is not None:
        w = valid * (1.0 + (neg_weight.view(-1, 1, 1, 1).float() - 1.0) * (1.0 - y))
    bce = (bce * w).sum() / w.sum().clamp_min(1.0)
    p = torch.sigmoid(logit) * valid
    yv = y * valid
    inter = (p * yv).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + yv.sum((1, 2, 3)) + 1)
    return bce, dice.mean()


def count_loss(logits, cnt, valid, pos_weight=3.0):
    """Ordinal BCE: channel k-1 predicts count >= k. Channel 0 over the zone; channels k >= 2 on the curve band (count >= 1)
    of the zone, positives weighted by pos_weight. Returns the mean over the channels."""
    logits = logits.float()
    K = logits.shape[1]
    cnt = cnt.long().unsqueeze(1)
    ks = torch.arange(1, K + 1, device=logits.device).view(1, K, 1, 1)
    t = (cnt >= ks).float()
    band = (cnt >= 1).float() * valid
    w = (
        torch.cat([valid.expand(-1, 1, -1, -1), band.expand(-1, K - 1, -1, -1)], 1)
        if K > 1
        else valid
    )
    w = w * torch.where(
        (t > 0) & (ks >= 2),
        torch.tensor(float(pos_weight), device=logits.device),
        torch.tensor(1.0, device=logits.device),
    )
    l = F.binary_cross_entropy_with_logits(logits, t, reduction="none") * w
    per = l.sum((0, 2, 3)) / w.sum((0, 2, 3)).clamp_min(1.0)
    return per.mean()


def tangent_loss(pred, target, on):
    """MSE of the 2-channel field on curve pixels. pred (B,2,H,W), target (B,2,H,W), on (B,1,H,W)."""
    d = ((pred.float() - target.float()) ** 2).sum(1, keepdim=True)
    return (d * on).sum() / on.sum().clamp_min(1.0)


def offset_loss(pred, target, w):
    """Smooth-L1 of the offset field (dy, dx) weighted by w (B,1,H,W): 0 outside the radius, 1.5 near two curves."""
    d = F.smooth_l1_loss(pred.float(), target.float(), reduction="none").sum(1, keepdim=True)
    return (d * w).sum() / w.sum().clamp_min(1.0)


class EmbCfg:
    """Embedding loss settings (defaults reproduce the earlier recipe)."""

    def __init__(
        self,
        pull=PULL,
        push=PUSH,
        push_mult=2.0,
        near_weight=1.0,
        px_push=0.0,
        ignore_overlap=False,
    ):
        self.pull, self.push, self.push_mult = float(pull), float(push), float(push_mult)
        self.near_weight, self.px_push, self.ignore_overlap = (
            float(near_weight),
            float(px_push),
            bool(ignore_overlap),
        )

    @property
    def margin(self):
        return self.push_mult * self.push


def _instance_means(emb_b, inst_b, valid_b, ids, overlap_b, pull_radius=PULL):
    """Per instance: mean embedding and pull term. Returns (means (K,E), pull sum over instances)."""
    means, pull = [], emb_b.new_zeros(())
    for k in ids:
        sel = (inst_b == k) & valid_b
        if overlap_b is not None:
            sel2 = sel & ~overlap_b
            if sel2.any():
                sel = sel2
        e = emb_b[:, sel]  # (E, n)
        mu = e.mean(1, keepdim=True)
        means.append(mu[:, 0])
        pull = pull + (torch.relu((e - mu).norm(dim=0) - pull_radius) ** 2).mean()
    return torch.stack(means), pull


def embedding_loss(emb, inst, valid, cfg=None, aux=None):
    """Discriminative loss per sample. emb (B,E,H,W), inst (B,H,W) long, valid (B,H,W) bool; `aux` (optional) holds the
    loader's adj_ids (B,KMAX), adj (B,KMAX,KMAX), near (B,H,W) and overlap (B,H,W) planes
    for proximity weighting and overlap masking.
    Returns (loss, parts) with parts = dict(pull, push, px) as floats of the batch mean."""
    cfg = cfg or EmbCfg()
    emb = emb.float()
    total, count = emb.new_zeros(()), 0
    parts = {"pull": 0.0, "push": 0.0, "px": 0.0}
    for b in range(emb.shape[0]):
        ids = torch.unique(inst[b][valid[b]])
        ids = ids[ids > 0]
        if len(ids) == 0:
            continue
        overlap_b = (aux["overlap"][b] > 0) if (aux is not None and cfg.ignore_overlap) else None
        M, pull = _instance_means(emb[b], inst[b], valid[b], ids, overlap_b, cfg.pull)
        pull = pull / len(ids)
        push = emb.new_zeros(())
        if len(ids) > 1:
            dist = torch.cdist(M, M)
            off = ~torch.eye(len(ids), dtype=torch.bool, device=emb.device)
            hinge = torch.relu(cfg.margin - dist) ** 2
            if aux is not None and cfg.near_weight != 1.0:
                lut = torch.full((256,), -1, dtype=torch.long, device=emb.device)
                aid = aux["adj_ids"][b].long()
                lut[aid[aid > 0]] = torch.nonzero(aid > 0, as_tuple=True)[0]
                rows = lut[ids]
                ok = rows >= 0
                A = torch.zeros(len(ids), len(ids), device=emb.device)
                if ok.any():
                    sub = aux["adj"][b].float()[rows[ok]][:, rows[ok]]
                    idx = torch.nonzero(ok, as_tuple=True)[0]
                    A[idx[:, None], idx[None, :]] = sub
                W = 1.0 + (cfg.near_weight - 1.0) * A
                push = (W * hinge)[off].sum() / W[off].sum().clamp_min(1.0)
            else:
                push = hinge[off].mean()
        px = emb.new_zeros(())
        if aux is not None and cfg.px_push > 0:
            near_b = aux["near"][b].long()
            sel = (near_b > 0) & valid[b] & (inst[b] > 0)
            if sel.any():
                lut = torch.full((256,), -1, dtype=torch.long, device=emb.device)
                lut[ids] = torch.arange(len(ids), device=emb.device)
                row = lut[near_b[sel]]
                ok = row >= 0
                if ok.any():
                    e = emb[b][:, sel][:, ok]  # (E, n)
                    mu_other = M[row[ok]].T  # (E, n)
                    px = (torch.relu(cfg.margin - (e - mu_other).norm(dim=0)) ** 2).mean()
        total = total + pull + push + cfg.px_push * px
        parts["pull"] += float(pull.detach())
        parts["push"] += float(push.detach())
        parts["px"] += float(px.detach())
        count += 1
    n = max(1, count)
    return total / n, {k: v / n for k, v in parts.items()}
