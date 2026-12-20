# The input blend and the key projection are adapted from the public ROGII detector package of Matvey Varfolomeev (Kaggle, Apache License 2.0), file 05_detectors/trajectory.py.
# Changes: the encoder and decoder are replaced by SegNet.
# See NOTICE and THIRD_PARTY.md.
"""WholeTracer (whole.py) on the ConvNeXt-small U-Net with vertical GRU of my segmentation network (segmentation/model.py).

Same inputs, outputs, loss and decoding as WholeTracer; only the body changes. The U-Net decoder of SegNet has the widths the queries expect
(256, 128, 64, 32, 16 at strides 16, 8, 4, 2, 1). `init` copies the weights of a trained SegNet checkpoint (trained on batches 1 to 11)."""

import torch
from torch import nn
from torch.nn import functional as F

from rogii_tracing.detection import whole
from rogii_tracing.segmentation.model import SegNet


class WholeTracerCNX(whole.WholeTracer):
    ENCODER = "convnext_small.fb_in22k_ft_in1k_384"

    def __init__(self):
        super().__init__()
        del self.base
        self.base = SegNet(self.ENCODER, pretrained=False, emb_dim=16, emb_norm=True, mixer=True)
        self.keys = nn.Sequential(
            nn.Conv2d(32 + 19 + 6, 32, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1),
        )

    def init(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        sd = ck["model"]
        own = self.base.state_dict()
        use = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        miss = sorted(set(own) - set(use))
        assert not miss, f"{len(miss)} weights are not in the checkpoint: {miss[:5]}"
        self.base.load_state_dict({**own, **use})
        return {
            "epoch": ck.get("epoch"),
            "encoder": ck.get("encoder"),
            "tensors": len(use),
            "unused": sorted(set(sd) - set(use)),
        }

    def forward(self, images):
        normal, sharp = images[:, :3].float() / 255, images[:, 3:].float() / 255
        blend = normal + 0.36 * (sharp - normal) + self.sharp(sharp - normal)
        m = self.base
        x = ((blend - m.mean) / m.std).contiguous(memory_format=torch.channels_last)
        s1 = m.stem(x)
        f = [m.enc2(F.max_pool2d(s1, 2)), *m.encoder(x)]
        y = m.mixer(f[-1])
        out = []
        for dec, skip in zip(m.dec, (*f[-2::-1], s1)):
            y = dec(
                torch.cat(
                    (
                        F.interpolate(
                            y, size=skip.shape[-2:], mode="bilinear", align_corners=False
                        ),
                        skip,
                    ),
                    1,
                )
            )
            out.append(y)
        a, b, _, d, full = out
        seg = torch.cat(
            (
                m.head_logit(full),
                m.head_tang(full),
                F.normalize(m.head_emb(full).float(), dim=1, eps=1e-6).to(full.dtype),
            ),
            1,
        )
        return self.heads(images, normal, sharp, a, b, d, seg)
