# Adapted from the public ROGII detector package of Matvey Varfolomeev (Kaggle, Apache License 2.0), file 05_detectors/trajectory.py and research/embedding_inference.py.
# Changes: files merged, package imports removed. Reformatted for this release. No external weights included.
# Notices of the package: Simon Makumi, ROGII U-Net + Pixel Embeddings (encoder layout); Aeterna Data AI ML Research / Moran Zavdi
# (frozen network loader, Apache 2.0).
"""Window-level trajectory detection using the public pixel encoder and a set of interacting row queries."""

import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

CAPACITY = 24


class EmbeddingDecoderBlock(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()

        def convolution(channels):
            return nn.Sequential(
                nn.Conv2d(channels, outputs, 3, padding=1, bias=False),
                nn.BatchNorm2d(outputs),
                nn.ReLU(inplace=True),
            )

        self.conv1 = convolution(inputs)
        self.conv2 = convolution(outputs)

    def forward(self, value, skip):
        value = F.interpolate(value, scale_factor=2, mode="nearest")
        if skip is not None:
            value = torch.cat((value, skip), dim=1)
        return self.conv2(self.conv1(value))


class WellEmbeddingNet(nn.Module):
    """ResNet-34 U-Net with the parameter names and forward pass of the published checkpoint."""

    def __init__(self):
        super().__init__()
        from torchvision.models import resnet34

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1))
        self.m = nn.Module()
        self.m.encoder = resnet34(weights=None)
        del self.m.encoder.fc
        self.m.decoder = nn.Module()
        widths = [(768, 256), (384, 128), (192, 64), (128, 32), (32, 16)]
        self.m.decoder.blocks = nn.ModuleList(EmbeddingDecoderBlock(a, b) for a, b in widths)
        self.m.segmentation_head = nn.Sequential(nn.Conv2d(16, 7, 3, padding=1))

    def forward(self, image):
        encoder = self.m.encoder
        normalized = (image.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std
        first = encoder.relu(encoder.bn1(encoder.conv1(normalized)))
        second = encoder.layer1(encoder.maxpool(first))
        third = encoder.layer2(second)
        fourth = encoder.layer3(third)
        value = encoder.layer4(fourth)
        for block, skip in zip(self.m.decoder.blocks, (fourth, third, second, first, None)):
            value = block(value, skip)
        return self.m.segmentation_head(value)


class RowAttention(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Conv2d(width, width, 1, bias=False)
        self.v = nn.Conv2d(width, width, 1, bias=False)
        self.sequence = nn.Sequential(
            nn.Conv1d(2 * width + 3, width, 1),
            nn.GroupNorm(8, width),
            nn.SiLU(),
            nn.Conv1d(width, width, 5, padding=2),
            nn.GroupNorm(8, width),
            nn.SiLU(),
            nn.Conv1d(width, width, 5, padding=6, dilation=3),
        )
        self.norm = nn.LayerNorm(width)
        self.exchange = nn.MultiheadAttention(width, 4, batch_first=True)
        self.exchange_norm = nn.LayerNorm(width)
        self.delta = nn.Linear(width, 1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, features, queries, position, spread):
        b, n, h, c = queries.shape
        x = torch.linspace(0, 1, features.shape[-1], device=features.device)
        similarity = torch.einsum("bnrc,bcrx->bnrx", self.q(queries), self.k(features)) / c**0.5
        logits = similarity.float() - 0.5 * ((x - position[..., None]) / spread).square()
        weights = logits.softmax(-1)
        center = (weights * x).sum(-1)
        observed = torch.einsum("bnrx,bcrx->bnrc", weights, self.v(features))
        evidence = torch.stack((center, center - position, weights.amax(-1)), dim=-1)
        rows = torch.cat((queries, observed, evidence.to(queries.dtype)), dim=-1)
        mixed = self.sequence(rows.flatten(0, 1).transpose(1, 2))
        state = self.norm(queries + mixed.transpose(1, 2).reshape(b, n, h, c))
        global_query = state.mean(2)
        other, _ = self.exchange(global_query, global_query, global_query, need_weights=False)
        state = self.exchange_norm(state + other[:, :, None])
        center = center + 0.12 * self.delta(state).squeeze(-1).float().tanh()
        return state, center, logits


class WholeTracer(nn.Module):
    def __init__(self, pretrained=None):
        super().__init__()
        self.base = WellEmbeddingNet()
        if pretrained is not None:
            self.base.load_state_dict(pretrained)
        self.sharp = nn.Conv2d(3, 3, 1, bias=False)
        nn.init.zeros_(self.sharp.weight)
        self.coarse = nn.Sequential(nn.Conv2d(256 + 2, 64, 1), nn.BatchNorm2d(64), nn.SiLU())
        self.medium = nn.Sequential(nn.Conv2d(128 + 2, 64, 1), nn.BatchNorm2d(64), nn.SiLU())
        self.anchor = nn.Parameter(torch.randn(CAPACITY, 64) * 0.1)
        self.register_buffer("anchor_x", torch.linspace(0.025, 0.975, CAPACITY))
        self.global_query = nn.MultiheadAttention(64, 4, batch_first=True)
        self.norm = nn.LayerNorm(64)
        self.offset = nn.Linear(64, 1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        self.first = RowAttention()
        self.second = RowAttention()
        self.keys = nn.Sequential(
            nn.Conv2d(32 + 7 + 6, 32, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1),
        )
        self.queries = nn.Linear(64, 32)
        self.event = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1))
        self.visibility = nn.Linear(64, 1)
        self.count = nn.Sequential(nn.Linear(128, 80), nn.SiLU(), nn.Linear(80, CAPACITY + 1))
        self.density = nn.Conv2d(32, 1, 1)
        self.prior = nn.Parameter(torch.tensor(0.48))

    def encode_position(self, value):
        b, _, h, w = value.shape
        row = torch.linspace(0, 1, h, device=value.device)
        col = torch.linspace(0, 1, w, device=value.device)
        yy, xx = torch.meshgrid(row, col, indexing="ij")
        return torch.cat(
            (value, torch.stack((xx, yy))[None].expand(b, -1, -1, -1).to(value.dtype)), dim=1
        )

    def forward(self, images):
        normal = images[:, :3].float() / 255
        sharp = images[:, 3:].float() / 255
        # Preserve dark ink while retaining the original encoder's color calibration.
        blend = normal + 0.36 * (sharp - normal) + self.sharp(sharp - normal)
        x = ((blend - self.base.mean) / self.base.std).contiguous(memory_format=torch.channels_last)
        enc = self.base.m.encoder
        low = enc.relu(enc.bn1(enc.conv1(x)))
        level2 = enc.layer1(enc.maxpool(low))
        level3 = enc.layer2(level2)
        level4 = enc.layer3(level3)
        deep = enc.layer4(level4)
        decoder = self.base.m.decoder.blocks
        a = decoder[0](deep, level4)
        b = decoder[1](a, level3)
        c = decoder[2](b, level2)
        d = decoder[3](c, low)
        # The original foreground and identity head has a different scale from the new instance logits.
        seg = self.base.m.segmentation_head(decoder[4](d, None))
        return self.heads(images, normal, sharp, a, b, d, seg)

    def heads(self, images, normal, sharp, a, b, d, seg):
        pooled = F.avg_pool2d(seg, 2)
        appearance = F.avg_pool2d(torch.cat((normal, sharp), dim=1), 2)
        keys = self.keys(torch.cat((d, pooled, appearance.to(d.dtype)), dim=1))
        coarse = self.coarse(self.encode_position(a))
        medium = self.medium(self.encode_position(b))
        tokens = coarse.flatten(2).transpose(1, 2)
        q = self.anchor[None].expand(len(images), -1, -1)
        attended, _ = self.global_query(q, tokens, tokens, need_weights=False)
        q = self.norm(q + attended)
        pos = self.anchor_x + 0.22 * self.offset(q).squeeze(-1).float().tanh()
        c_h = coarse.shape[2]
        m_h = medium.shape[2]
        q, pos, coarse_logits = self.first(
            coarse, q[:, :, None].expand(-1, -1, c_h, -1), pos[:, :, None].expand(-1, -1, c_h), 0.15
        )
        q = F.interpolate(
            q.flatten(0, 1).transpose(1, 2), size=m_h, mode="linear", align_corners=False
        ).transpose(1, 2)
        q = q.reshape(len(images), CAPACITY, m_h, -1)
        pos = F.interpolate(pos, size=m_h, mode="linear", align_corners=False)
        q, pos, medium_logits = self.second(medium, q, pos, 0.085)
        obj = self.event(torch.cat((q.mean(2), q.amax(2)), dim=-1)).squeeze(-1)
        count = self.count(torch.cat((tokens.mean(1), tokens.amax(1)), dim=1))
        rows = keys.shape[2]
        vis = F.interpolate(
            self.visibility(q).squeeze(-1), size=rows, mode="linear", align_corners=False
        )
        k = F.interpolate(
            self.queries(q).flatten(0, 1).transpose(1, 2),
            size=rows,
            mode="linear",
            align_corners=False,
        )
        k = k.transpose(1, 2).reshape(len(images), CAPACITY, rows, -1)
        dot = torch.einsum("bnyc,bcyx->bnyx", k, keys) / keys.shape[1] ** 0.5
        center = F.interpolate(pos, size=rows, mode="linear", align_corners=False)
        grid = torch.linspace(0, 1, keys.shape[-1], device=keys.device)
        density = self.density(keys)
        common = self.prior * F.max_pool2d(seg[:, :1], 2).clamp(-8, 8) + density
        heat = dot + common - 0.5 * ((grid - center[..., None]) / 0.066).square()
        return heat, vis, obj, count, coarse_logits, medium_logits, density[:, 0], seg[:, 0]


WINDOW_LOSS = False  # Scale each match by the reciprocal of the number of curves in its window.


def _mean(values, weight):
    return (
        values.mean() if weight is None else (values * weight).sum() / weight.sum().clamp_min(1e-6)
    )


def _position_loss(logp, xy, mask, weight=None):
    bins = xy.clamp(0, logp.shape[-1] - 1)
    lo = bins.long()
    hi = (lo + 1).clamp_max(logp.shape[-1] - 1)
    frac = bins - lo
    left = -logp.gather(2, lo[..., None])[..., 0]
    right = -logp.gather(2, hi[..., None])[..., 0]
    return _mean(
        ((left * (1 - frac) + right * frac) * mask).sum(-1) / mask.sum(-1).clamp_min(1), weight
    )


def smooth_target(target, h, w, full_width):
    valid = target >= 0
    slices = target.reshape(len(target), h, -1)
    mask = valid.reshape(len(target), h, -1)
    mean = (slices * mask).sum(2) / mask.sum(2).clamp_min(1)
    return ((mean + 0.5) * w / full_width - 0.5).clamp(0, w - 1), mask.any(2)


def objective(outputs, targets, zones):
    heat, vis, obj, count, coarse, medium, density, semantic = outputs
    b, n, h, w = heat.shape
    full_width = semantic.shape[2]
    raw = targets.float()
    valid = raw >= 0
    flat = raw.flatten(0, 1)
    loc, mask = smooth_target(flat, h, w, full_width)
    xy = loc.view(b, n, h)
    present = mask.view(b, n, h)
    k = present.any(2).sum(1)
    logp = heat.float().log_softmax(-1)
    with torch.no_grad():
        ix = xy.round().long().transpose(1, 2)[:, None].expand(-1, n, -1, -1)
        nll = -logp.gather(3, ix).permute(0, 1, 3, 2)
        likelihood = (nll * present[:, None]).sum(-1) / present.sum(-1)[:, None].clamp_min(1)
        average = (logp.exp() * torch.arange(w, device=heat.device)).sum(-1)
        dx = (average[:, :, None] - xy[:, None]).abs() / w
        distance = (dx * present[:, None]).sum(-1) / present.sum(-1)[:, None].clamp_min(1)
        cost = likelihood + 3.5 * distance - 0.60 * obj.float().sigmoid()[:, :, None]
        sb = []
        sq = []
        st = []
        for i, (matrix, num) in enumerate(zip(cost.cpu().numpy(), k.cpu().tolist())):
            if not num:
                continue
            pred, gt = linear_sum_assignment(matrix[:, :num])
            sb.extend([i] * len(pred))
            sq.extend(pred.tolist())
            st.extend(gt.tolist())
        sb, sq, st = (
            torch.as_tensor(a, device=heat.device, dtype=torch.long) for a in (sb, sq, st)
        )
        active = F.max_pool2d(zones[:, None].float(), 2)[:, 0]
        exposure = (
            active[:, None]
            .expand(-1, n, -1, -1)
            .gather(3, logp.argmax(-1, keepdim=True))[:, :, :, 0]
        ).mean(-1)
    matched = torch.zeros_like(obj, dtype=torch.float32)
    matched[sb, sq] = 1
    weights = torch.where(matched > 0.5, 3.0, 0.20 + 0.80 * exposure)
    objectness = (
        F.binary_cross_entropy_with_logits(obj.float(), matched, reduction="none") * weights
    ).sum() / weights.sum()
    count_loss = F.cross_entropy(count.float(), k)
    supervised = present[sb, st]
    supervised_rows = active.amax(-1)[sb]
    visibility_loss = F.binary_cross_entropy_with_logits(
        vis[sb, sq].float(), supervised.float(), reduction="none"
    )
    wm = (1 / k[sb].float().clamp_min(1)) if WINDOW_LOSS else None
    if wm is None:
        visibility_loss = (
            supervised_rows * visibility_loss
        ).sum() / supervised_rows.sum().clamp_min(1)
    else:
        visibility_loss = _mean(
            (supervised_rows * visibility_loss).sum(-1) / supervised_rows.sum(-1).clamp_min(1),
            wm * (supervised_rows.sum(-1) > 0),
        )
    fine = logp[sb, sq]
    position = _position_loss(fine, xy[sb, st], supervised, wm)
    tolerance = (
        xy[sb, st].round().long()[:, :, None] + torch.arange(-1, 2, device=heat.device)
    ).clamp(0, w - 1)
    band = -torch.logsumexp(fine.gather(2, tolerance), dim=-1)
    if wm is None:
        band = (band * supervised).sum() / supervised.sum().clamp_min(1)
    else:
        band = _mean((band * supervised).sum(-1) / supervised.sum(-1).clamp_min(1), wm)
    auxiliary = heat.new_zeros((), dtype=torch.float32)
    for level in (coarse, medium):
        lt, lm = smooth_target(raw[sb, st], level.shape[2], level.shape[3], full_width)
        auxiliary = auxiliary + _position_loss(level[sb, sq].float().log_softmax(-1), lt, lm, wm)
    point = torch.zeros_like(semantic, dtype=torch.float32)
    indexes = raw.clamp(0, full_width - 1).round().long().transpose(1, 2)
    point.scatter_add_(2, indexes, valid.transpose(1, 2).float())
    target = F.max_pool2d(point[:, None].clamp_max(1), (1, 3), 1, (0, 1))[:, 0]
    mask_2 = F.max_pool2d(target[:, None], 2)[:, 0]

    def ink_loss(values, truth, region):
        scores = values.float()
        bce = F.binary_cross_entropy_with_logits(
            scores, truth, reduction="none", pos_weight=scores.new_tensor(15)
        )
        prob = scores.sigmoid() * region
        dice = (2 * (prob * truth).sum((1, 2)) + 1) / ((prob + region * truth).sum((1, 2)) + 1)
        return (bce * region).sum() / region.sum().clamp_min(1) + 1 - dice.mean()

    ink = ink_loss(density, mask_2, active) + ink_loss(semantic, target, zones)
    return (
        position
        + 0.30 * band
        + 0.6 * visibility_loss
        + objectness
        + 0.32 * count_loss
        + 0.15 * auxiliary
        + 0.25 * ink
    )


@torch.no_grad()
def decode(outputs):
    heat, visibility, obj, count = outputs[:4]
    probs = heat.float().softmax(-1)
    peak, k = probs.max(-1)
    grid = torch.arange(probs.shape[-1], device=probs.device)
    band = probs * ((k[..., None] - grid).abs() <= 2)
    mass = band.sum(-1)
    pos = ((band * grid).sum(-1) / mass.clamp_min(1e-8) + 0.5) / probs.shape[-1]
    return tuple(
        a.detach().float().cpu().numpy()
        for a in (
            pos,
            visibility.float().sigmoid(),
            obj.float().sigmoid(),
            count.float().softmax(-1),
            mass,
            peak,
        )
    )
