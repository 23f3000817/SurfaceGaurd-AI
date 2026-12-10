import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CFG


class SegLoss(nn.Module):
    def __init__(self, bce_w=None, dice_w=None, pos_dice_w=None, cls_w=None, smooth=1.0):
        super().__init__()
        self.bce_w = CFG.bce_weight if bce_w is None else bce_w
        self.dice_w = CFG.dice_weight if dice_w is None else dice_w
        self.pos_dice_w = CFG.pos_dice_weight if pos_dice_w is None else pos_dice_w
        self.cls_w = CFG.cls_weight if cls_w is None else cls_w
        self.smooth = smooth

    def forward(self, seg_logits, cls_logits, masks):
        seg_logits, cls_logits, masks = seg_logits.float(), cls_logits.float(), masks.float()
        probs = torch.sigmoid(seg_logits)
        s = self.smooth

        bce = F.binary_cross_entropy_with_logits(seg_logits, masks)

        inter_c = (probs * masks).sum((0, 2, 3))
        den_c = probs.sum((0, 2, 3)) + masks.sum((0, 2, 3))
        batch_dice = 1 - ((2 * inter_c + s) / (den_c + s)).mean()

        inter = (probs * masks).sum((2, 3))                       # (B,4)
        den = probs.sum((2, 3)) + masks.sum((2, 3))
        present = masks.sum((2, 3)) > 0
        if present.any():
            pos_dice = (1 - (2 * inter[present] + s) / (den[present] + s)).mean()
        else:
            pos_dice = seg_logits.sum() * 0.0

        cls = F.binary_cross_entropy_with_logits(cls_logits, present.float())

        return self.bce_w * bce + self.dice_w * batch_dice + self.pos_dice_w * pos_dice + self.cls_w * cls
