import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CFG


#scratch-unet
class ConvBlock(nn.Module):
    """Two-convolution residual block with GroupNorm."""

    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()
        groups = 8 if out_channels % 8 == 0 else 4
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.act = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(dropout) if dropout else nn.Identity()

    def forward(self, x):
        residual = self.skip(x)
        x = self.act(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return self.dropout(self.act(x + residual))


class UNetScratch(nn.Module):
    """Residual U-Net trained from scratch (the 'built from scratch' model of the course)."""

    def __init__(self, in_channels=3, num_classes=4, base=32):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.enc1 = ConvBlock(in_channels, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4, .05)
        self.enc4 = ConvBlock(base * 4, base * 8, .10)
        self.bottleneck = ConvBlock(base * 8, base * 16, .15)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, 2)
        self.dec4 = ConvBlock(base * 16, base * 8, .05)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, 2)
        self.dec3 = ConvBlock(base * 8, base * 4, .05)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.dec1 = ConvBlock(base * 2, base)
        self.final = nn.Conv2d(base, num_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], 1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.final(d1)


#pretrained CNN
def build_smp(arch, encoders, pretrained=True, **kwargs):
    """Try the encoder names one after the other (weights come from the internet)."""
    import segmentation_models_pytorch as smp
    last_error = None
    for encoder in encoders:
        try:
            model = getattr(smp, arch)(
                encoder_name=encoder, encoder_weights="imagenet" if pretrained else None,
                in_channels=3, classes=4, activation=None,
                aux_params=dict(classes=4, pooling="avg", dropout=0.2), **kwargs)
            print(f"[models] built {arch} + {encoder} (pretrained={pretrained})")
            model._sg_encoder = encoder
            return model
        except Exception as error:
            last_error = error
            print(f"[models] {arch} + {encoder} failed: {str(error)[:120]}")
    raise RuntimeError(f"Could not build {arch}; is Internet ON for the pretrained weights? Last error: {last_error}")


# SegFormer
class SegFormerB2(nn.Module):
    """SegFormer-B2 pretrained on ADE20K; the 4-class head is new."""

    def __init__(self, num_classes=4, pretrained=True):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        if pretrained:
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                "nvidia/segformer-b2-finetuned-ade-512-512", num_labels=num_classes, ignore_mismatched_sizes=True)
        else:
            self.model = SegformerForSemanticSegmentation(SegformerConfig(
                num_labels=num_classes, depths=[3, 4, 6, 3], hidden_sizes=[64, 128, 320, 512],
                decoder_hidden_size=768))

    def forward(self, x):
        logits = self.model(pixel_values=x).logits
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)




#wrapper
class SurfaceNet(nn.Module):
    """backbone + resolution scaling + (segmentation, classification) outputs."""

    def __init__(self, core, scale=1.0, has_cls_head=False, name=""):
        super().__init__()
        self.core, self.scale, self.has_cls_head, self.name = core, float(scale), has_cls_head, name

    def forward(self, x):
        height, width = x.shape[-2:]
        if self.scale != 1.0:
            x = F.interpolate(x, scale_factor=self.scale, mode="bilinear", align_corners=False)
        out = self.core(x)
        if isinstance(out, (tuple, list)):
            seg, cls = out
        else:
            seg = out
            cls = seg.amax(dim=(2, 3))        # no aux head: strongest pixel logit of each class
        if seg.shape[-2:] != (height, width):
            seg = F.interpolate(seg, size=(height, width), mode="bilinear", align_corners=False)
        return seg, cls


def _init_head_bias(core, value=-3.0):
    """Start with 'defects are rare' (~5%) so the first epochs are not wasted learning the base rate."""
    last = None
    for name, module in core.named_modules():
        if isinstance(module, nn.Conv2d) and module.out_channels == 4 and module.bias is not None:
            if any(key in name for key in ("segmentation_head", "final", "classifier", "head")):
                last = module
    if last is not None:
        nn.init.constant_(last.bias, value)


def build_model(name, device=None, pretrained=True, scale=None, encoder=None):
    """Create a SurfaceNet by name.  `pretrained=False` is used for offline smoke tests."""
    spec = CFG.spec(name)
    scale = spec["scale"] if scale is None else scale
    has_cls = False
    pick = lambda chain: [encoder] if encoder else chain     # rebuild the exact encoder a checkpoint used
    if name == "unet_scratch":
        core = UNetScratch()
    elif name == "unet_resnet34":
        core, has_cls = build_smp("Unet", pick(["resnet34"]), pretrained, decoder_attention_type="scse"), True

    elif name == "segformer_b2":
        core = SegFormerB2(pretrained=pretrained)
    else:
        raise ValueError(f"Unknown model name: {name}")
    _init_head_bias(core)
    if has_cls and hasattr(core, "classification_head"):
        for module in core.classification_head.modules():
            if isinstance(module, nn.Linear):
                nn.init.constant_(module.bias, -2.0)
    model = SurfaceNet(core, scale=scale, has_cls_head=has_cls, name=name)
    return model.to(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def parameter_groups(model, name):
    """(encoder_params, other_params) so the pretrained encoder can use a smaller learning rate."""
    core = model.core
    if hasattr(core, "encoder"):
        encoder = list(core.encoder.parameters())
    elif name == "segformer_b2":
        encoder = list(core.model.segformer.parameters())
    else:
        return None, list(model.parameters())
    ids = {id(p) for p in encoder}
    other = [p for p in model.parameters() if id(p) not in ids]
    return encoder, other
