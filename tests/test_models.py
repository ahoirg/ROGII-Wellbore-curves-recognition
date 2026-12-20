"""CPU checks for dense supervision, query heads and scan preparation."""

import numpy as np
import torch
from PIL import Image

from rogii_tracing.detection import whole, windows
from rogii_tracing.detection.convnext import WholeTracerCNX
from rogii_tracing.segmentation import losses, targets
from rogii_tracing.segmentation.model import SegNet


def test_tiny_model_backpropagates_through_all_heads():
    torch.manual_seed(7)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[:, 20:24] = 1
    mask[:, 27:31] = 2
    aux = {k: torch.from_numpy(v)[None] for k, v in targets.instance_targets(mask).items()}
    assert aux["adj"][0, 0, 1] == 1
    tangent = torch.from_numpy(targets.orientation_targets(mask))[None]
    inst = torch.from_numpy(mask)[None].long()
    fg = (inst[:, None] > 0).float()
    valid = torch.ones_like(fg)
    model = SegNet(
        "none", emb_dim=16, emb_norm=True, offset=True, mixer=True, mixer_hidden=16, count_k=3
    )
    y = model((1 - fg).repeat(1, 3, 1, 1))
    bce, dice = losses.mask_losses(y["logit"], fg, valid, torch.tensor(3.0))
    cfg = losses.EmbCfg(0.15, 0.85, near_weight=3, px_push=1, ignore_overlap=True)
    emb, _ = losses.embedding_loss(y["emb"], inst, valid[:, 0].bool(), cfg, aux)
    tang = losses.tangent_loss(y["tang"], tangent, fg)
    off = losses.offset_loss(y["off"], aux["off"], aux["off_w"][:, None])
    count = losses.count_loss(y["count"], (inst > 0).long(), valid)
    total = bce + dice + tang + emb + off + count
    total.backward()
    for head in (
        model.head_emb,
        model.head_tang,
        model.head_logit,
        model.head_count,
        model.head_off,
    ):
        assert torch.isfinite(head.weight.grad).all()
    assert torch.isfinite(model.mixer.proj.weight.grad).all()


def test_window_padding_and_targets():
    features = windows.image_features(Image.new("RGB", (300, 40), "black"), 0)
    assert features.shape == (800, 1024, 6)
    assert features[0].max() == 0 and features[-1].min() == 255
    line = windows.paths([[[20, 0], [20, 1200], None, [21, 1400], [22, 1599]]])
    x, regions = windows.targets(line, [(0, 0, 299, 1599)], 0, 300, 1600)
    assert x.shape == (1, 800) and x[0, 650] == -1
    assert regions.shape == (1, 4)


@torch.no_grad()
def test_detector_shapes():
    for model_cls in (whole.WholeTracer, WholeTracerCNX):
        model = model_cls().eval()
        outputs = model(torch.zeros((1, 6, 64, 96), dtype=torch.uint8))
        x, visible, obj, count, mass, peak = whole.decode(outputs)
        assert x.shape == visible.shape == mass.shape == peak.shape == (1, 24, 32)
        assert obj.shape == (1, 24) and count.shape == (1, 25)
        assert np.isfinite(x).all() and np.allclose(count.sum(1), 1)
        del model
