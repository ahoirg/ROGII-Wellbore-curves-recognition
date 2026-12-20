"""Full-resolution U-Net with tangent, identity, offset and optional count heads.

U-Net decoder on a timm encoder (features_only, strides 2..32) plus a stride-1 stem on the raw input, so the output
is at full resolution. Heads on the last decoder features:
  logit  (1 ch)  curve / not curve
  tang   (2 ch)  local curve direction as a doubled angle (cos 2t, sin 2t); unit vectors are learnt from the loss
  emb    (E ch)  pixel embedding; pixels of one annotated curve are pulled together, different curves pushed apart.
                 With `emb_norm=True` the output is L2-normalised per pixel (unit sphere, distances in [0, 2]).
  off    (2 ch)  optional DeepFlux offset head: vector (dy, dx) from the pixel to the nearest 1-px centreline pixel

Optional support for four-stage encoders and vertical sequence modelling:
  * encoders with four feature stages (timm ConvNeXt: strides 4..32) get an extra stride-2 stage (`enc2`, a conv block on the
    max-pooled stem features), so the decoder sees the same five skips (strides 1..16) as with a ResNet;
  * `mixer=True` adds a vertical bidirectional GRU on the stride-32 features (`mixer.*`): every column is a sequence over depth,
    the GRU output is projected back and added (residual). It runs in float32 outside autocast.

Use encoder="none" for a small CPU run. The competition encoder was ConvNeXt-Small.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

try:
    import timm
except ImportError:  # the synthetic unit test can run without timm (encoder = "none")
    timm = None


def conv_block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
    )


class TinyEncoder(nn.Module):
    """A small from-scratch encoder with the same interface as timm features_only (strides 2, 4, 8, 16, 32)."""

    def __init__(self, ch=(16, 32, 64, 128, 192)):
        super().__init__()
        self.blocks = nn.ModuleList(
            [conv_block(3 if k == 0 else ch[k - 1], ch[k]) for k in range(len(ch))]
        )
        self.feature_info_channels = list(ch)

    def forward(self, x):
        out = []
        for b in self.blocks:
            x = b(F.max_pool2d(x, 2))
            out.append(x)
        return out


class VerticalMixer(nn.Module):
    """Bidirectional GRU along the rows of a (B, C, H, W) feature map, column by column; residual projection back to C."""

    def __init__(self, ch, hidden):
        super().__init__()
        self.gru = nn.GRU(ch, hidden, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(2 * hidden, ch)
        nn.init.zeros_(self.proj.weight)  # starts as the identity
        nn.init.zeros_(self.proj.bias)

    def forward(self, y):
        B, C, H, W = y.shape
        with torch.autocast(device_type=y.device.type, enabled=False):
            s = (
                y.float().permute(0, 3, 2, 1).reshape(B * W, H, C)
            )  # one sequence over depth per column
            s, _ = self.gru(s)
            s = self.proj(s).reshape(B, W, H, C).permute(0, 3, 2, 1)
        return y + s.to(y.dtype)


def four_stage(encoder: str) -> bool:
    """timm encoders whose features_only model has four stages (strides 4, 8, 16, 32)."""
    return encoder.startswith(("convnext", "convnextv2"))


class SegNet(nn.Module):
    def __init__(
        self,
        encoder="resnet34",
        pretrained=False,
        emb_dim=4,
        dec_ch=(256, 128, 64, 32, 16),
        stem_ch=16,
        emb_norm=False,
        offset=False,
        mixer=False,
        mixer_hidden=256,
        enc2_ch=32,
        count_k=0,
    ):
        super().__init__()
        self.encoder_name = encoder
        self.stem = conv_block(3, stem_ch)  # stride 1 features of the raw input
        if encoder == "none":
            self.encoder = TinyEncoder()
            enc_ch = self.encoder.feature_info_channels
        elif four_stage(encoder):
            assert timm is not None, f"timm is required for encoder {encoder!r}"
            self.encoder = timm.create_model(encoder, pretrained=pretrained, features_only=True)
            red = self.encoder.feature_info.reduction()
            assert list(red) == [4, 8, 16, 32], (encoder, red)
            self.enc2 = conv_block(stem_ch, enc2_ch)  # stride 2 stage the encoder lacks
            enc_ch = [enc2_ch] + list(self.encoder.feature_info.channels())
        else:
            assert timm is not None, f"timm is required for encoder {encoder!r}"
            self.encoder = timm.create_model(
                encoder, pretrained=pretrained, features_only=True, out_indices=(0, 1, 2, 3, 4)
            )
            enc_ch = self.encoder.feature_info.channels()
        assert len(enc_ch) == 5, enc_ch
        self.deep_ch = enc_ch[-1]
        if mixer:
            self.mixer = VerticalMixer(enc_ch[-1], mixer_hidden)
        skip = [stem_ch] + list(enc_ch[:-1])  # strides 1, 2, 4, 8, 16
        self.dec = nn.ModuleList()
        prev = enc_ch[-1]
        for k in range(4, -1, -1):  # 32 -> 16 -> 8 -> 4 -> 2 -> 1
            self.dec.append(conv_block(prev + skip[k], dec_ch[4 - k]))
            prev = dec_ch[4 - k]
        self.head_ch = prev
        self.head_logit = nn.Conv2d(prev, 1, 1)
        self.head_tang = nn.Conv2d(prev, 2, 1)
        self.head_emb = nn.Conv2d(prev, emb_dim, 1)
        self.emb_norm = bool(emb_norm)
        if self.emb_norm:
            self.register_buffer(
                "emb_norm_flag", torch.ones(())
            )  # saved with the weights: readers switch it on
        if offset:
            self.head_off = nn.Conv2d(prev, 2, 1)
        if count_k:
            self.head_count = nn.Conv2d(
                prev, int(count_k), 1
            )  # Count head with ordinal logits of P(count >= k), k = 1..K
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    # ---- configuration -------------------------------------------------------------------------------------------
    @property
    def emb_dim(self) -> int:
        return int(self.head_emb.out_channels)

    @property
    def has_offset(self) -> bool:
        return hasattr(self, "head_off")

    @property
    def has_mixer(self) -> bool:
        return hasattr(self, "mixer")

    @property
    def count_k(self) -> int:
        return int(self.head_count.out_channels) if hasattr(self, "head_count") else 0

    def config(self) -> dict:
        c = {
            "encoder": self.encoder_name,
            "emb_dim": self.emb_dim,
            "emb_norm": self.emb_norm,
            "offset": self.has_offset,
        }
        if self.has_mixer:
            c["mixer_hidden"] = int(self.mixer.gru.hidden_size)
        if self.count_k:
            c["count_k"] = self.count_k
        return c

    def adapt_to_state_dict(self, sd) -> dict:
        """Rebuild the heads so that `sd` loads strictly: embedding width, offset head, normalisation flag. Returns what changed."""
        changed = {}
        dev = self.head_logit.weight.device
        w = sd.get("head_emb.weight")
        if w is not None and int(w.shape[0]) != self.emb_dim:
            changed["emb_dim"] = (self.emb_dim, int(w.shape[0]))
            self.head_emb = nn.Conv2d(self.head_ch, int(w.shape[0]), 1).to(dev)
        if "head_off.weight" in sd and not self.has_offset:
            changed["offset"] = (False, True)
            self.head_off = nn.Conv2d(self.head_ch, 2, 1).to(dev)
        w = sd.get("head_count.weight")
        if w is not None and int(w.shape[0]) != self.count_k:
            changed["count_k"] = (self.count_k, int(w.shape[0]))
            self.head_count = nn.Conv2d(self.head_ch, int(w.shape[0]), 1).to(dev)
        if "mixer.gru.weight_hh_l0" in sd and not self.has_mixer:
            hidden = int(sd["mixer.gru.weight_hh_l0"].shape[1])
            changed["mixer"] = (False, hidden)
            self.mixer = VerticalMixer(self.deep_ch, hidden).to(dev)
        if "emb_norm_flag" in sd and not self.emb_norm:
            changed["emb_norm"] = (False, True)
            self.emb_norm = True
            self.register_buffer("emb_norm_flag", torch.ones((), device=dev))
        return changed

    def load_state_dict(self, state_dict, strict=True, assign=False):
        self.adapt_to_state_dict(state_dict)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    # ---- forward ---------------------------------------------------------------------------------------------------
    def forward(self, x):
        """x: (B, 3, H, W) in 0..1. Returns a dict with logit (B,1,H,W), tang (B,2,H,W), emb (B,E,H,W) and, when the
        offset head exists, off (B,2,H,W)."""
        xn = (x - self.mean) / self.std
        s1 = self.stem(xn)
        feats = self.encoder(xn)  # strides 2..32 (4..32 for four-stage encoders)
        if hasattr(self, "enc2"):
            feats = [self.enc2(F.max_pool2d(s1, 2, ceil_mode=True))] + list(feats)
        skips = [s1] + list(feats[:-1])
        y = feats[-1]
        if self.has_mixer:
            y = self.mixer(y)
        for k, dec in zip(range(4, -1, -1), self.dec):
            y = F.interpolate(y, size=skips[k].shape[-2:], mode="bilinear", align_corners=False)
            y = dec(torch.cat([y, skips[k]], 1))
        emb = self.head_emb(y)
        if self.emb_norm:
            emb = F.normalize(emb.float(), dim=1, eps=1e-6)
        out = {"logit": self.head_logit(y), "tang": self.head_tang(y), "emb": emb}
        if self.has_offset:
            out["off"] = self.head_off(y)
        if self.count_k:
            out["count"] = self.head_count(y)
        return out


def load_encoder_weights(net: SegNet, path: str) -> tuple[int, int]:
    """Load a timm state dict (full classifier model) into the features_only encoder. Returns (matched, total)."""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    own = net.encoder.state_dict()
    matched = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    own.update(matched)
    net.encoder.load_state_dict(own)
    return len(matched), len(own)


def init_from_checkpoint(net: SegNet, path: str) -> dict:
    """Copy compatible tensors from a SegNet checkpoint. Heads that differ
    (`head_emb.*` when the width changed, a `head_off.*` that the checkpoint lacks) keep their fresh initialisation. Model
    weights only: the optimiser and the schedule start afresh. Returns the counts and the names that were skipped."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    own = net.state_dict()
    loaded, shape_skipped, unexpected = {}, [], []
    for k, v in sd.items():
        if k not in own:
            unexpected.append(k)
        elif own[k].shape != v.shape:
            shape_skipped.append(k)
        else:
            loaded[k] = v
    fresh = sorted(set(own) - set(loaded))
    own.update(loaded)
    net.load_state_dict(own, strict=True)
    return {
        "path": path,
        "epoch": ck.get("epoch") if isinstance(ck, dict) else None,
        "loaded": len(loaded),
        "total": len(own),
        "shape_skipped": shape_skipped,
        "unexpected": unexpected,
        "fresh": fresh,
    }


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
