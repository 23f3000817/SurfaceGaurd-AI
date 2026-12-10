import numpy as np
import torch

from .config import CFG

PIXELS = CFG.image_height * CFG.image_width



def parts_from_counts(intersection, pred_pixels, true_pixels):
    has = true_pixels > 0
    empty = ~has
    if has.any():
        fg = (2 * intersection[has] / np.maximum(pred_pixels[has] + true_pixels[has], 1)).mean()
    else:
        fg = 0.0
    if empty.any():
        fp = 1.0 - (pred_pixels[empty] / PIXELS).mean()
        empty_acc = (pred_pixels[empty] == 0).mean()
    else:
        fp, empty_acc = 1.0, 1.0
    return float(fg), float(fp), float(empty_acc)


def combine_score(fg, fp, empty):
    return 0.70 * fg + 0.20 * fp + 0.10 * empty



@torch.no_grad()
def accumulate_counts(batches, device):
    """batches yields (probs (B,4,H,W), cls_probs (B,4), masks (B,4,H,W)).  Returns a dict of numpy arrays."""
    thr = torch.tensor(CFG.thresholds, device=device).view(1, 1, -1, 1, 1)
    inter, pred, true, cls = [], [], [], []
    for probs, cls_probs, masks in batches:
        truth = masks.to(device) > 0.5
        hit = probs.to(device).unsqueeze(2) > thr                         # (B,4,T,H,W)
        true.append(truth.sum((2, 3)).cpu())
        pred.append(hit.sum((3, 4)).cpu())
        inter.append((hit & truth.unsqueeze(2)).sum((3, 4)).cpu())
        cls.append(cls_probs.float().cpu())
    to_np = lambda items: torch.cat(items).numpy().astype(np.float64)
    return dict(inter=to_np(inter), pred=to_np(pred), true=to_np(true), cls=to_np(cls))



def _thr_index(value):
    return int(np.argmin([abs(t - value) for t in CFG.thresholds]))


def class_parts(counts, c, thr_index, min_area, gate, rows=None):
    inter, pred = counts["inter"][:, c, thr_index], counts["pred"][:, c, thr_index]
    true, cls = counts["true"][:, c], counts["cls"][:, c]
    if rows is not None:
        inter, pred, true, cls = inter[rows], pred[rows], true[rows], cls[rows]
    keep = (pred >= min_area) & (cls >= gate)
    pred_after = np.where(keep, pred, 0.0)
    inter_after = np.where(keep, inter, 0.0)
    fg, fp, empty = parts_from_counts(inter_after, pred_after, true)
    flag, truth_flag = pred_after > 0, true > 0
    tp = float((flag & truth_flag).sum())
    fpc = float((flag & ~truth_flag).sum())
    fn = float((~flag & truth_flag).sum())
    f1 = 1.0 if (2 * tp + fpc + fn) == 0 else 2 * tp / (2 * tp + fpc + fn)
    return dict(fg=fg, fp=fp, empty=empty, score=combine_score(fg, fp, empty), f1=f1,
                acc=float((flag == truth_flag).mean()))


def _summary(parts, params, counts, rows=None):
    true = counts["true"] if rows is None else counts["true"][rows]
    zeros = np.zeros(len(true))
    baseline = np.mean([combine_score(*parts_from_counts(zeros, zeros, true[:, c])) for c in range(4)])
    return dict(
        score=float(np.mean([p["score"] for p in parts])),
        per_class=[p["score"] for p in parts],
        pos_dice=float(np.mean([p["fg"] for p in parts])),
        fg_per_class=[p["fg"] for p in parts],
        fp_score=float(np.mean([p["fp"] for p in parts])),
        empty_acc=float(np.mean([p["empty"] for p in parts])),
        image_f1=float(np.mean([p["f1"] for p in parts])),
        image_acc=float(np.mean([p["acc"] for p in parts])),
        baseline_all_empty=float(baseline), params=params)



def tune_postprocess(counts, rows=None):
    """Pick (pixel threshold, minimum area, classification gate) per class that maximise the score."""
    params, parts = [], []
    for c in range(4):
        best = (-1.0, None)
        for t_index, thr in enumerate(CFG.thresholds):
            for gate in CFG.gate_thresholds:
                for min_area in CFG.min_areas:
                    score = class_parts(counts, c, t_index, min_area, gate, rows)["score"]
                    if score > best[0] + 1e-12:
                        best = (score, dict(thr=float(thr), min_area=int(min_area), gate=float(gate)))
        params.append(best[1])
        parts.append(class_parts(counts, c, _thr_index(best[1]["thr"]), best[1]["min_area"], best[1]["gate"], rows))
    return _summary(parts, params, counts, rows)


def evaluate_params(counts, params, rows=None):
    parts = [class_parts(counts, c, _thr_index(p["thr"]), p["min_area"], p["gate"], rows) for c, p in enumerate(params)]
    return _summary(parts, params, counts, rows)


def summarize_counts(counts, params=None):
    return tune_postprocess(counts) if params is None else evaluate_params(counts, params)


def honest_estimate(counts, seed=0, repeats=4):

    n = len(counts["true"])
    rng = np.random.RandomState(seed)
    scores = []
    for _ in range(repeats):
        order = rng.permutation(n)
        a, b = np.sort(order[: n // 2]), np.sort(order[n // 2:])
        for fit, test in ((a, b), (b, a)):
            tuned = tune_postprocess(counts, rows=fit)
            scores.append(evaluate_params(counts, tuned["params"], rows=test)["score"])
    return float(np.mean(scores)), float(np.std(scores))
