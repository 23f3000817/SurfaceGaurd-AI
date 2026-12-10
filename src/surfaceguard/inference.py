import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import CFG
from .data import make_mask_loader, rle_encode
from .engine import forward_probs, get_device, prepare_images
from .metrics import accumulate_counts, honest_estimate, summarize_counts, tune_postprocess

H, W = CFG.image_height, CFG.image_width


def _dir(cache_dir=None):
    d = Path(cache_dir or CFG.cache_dir)
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_file(split, tag, cache_dir=None):
    d = _dir(cache_dir)
    return d / f"{split}_{tag}_probs.npy", d / f"{split}_{tag}_cls.npy"



@torch.no_grad()
def cache_predictions(model, loader, n_items, split, tag, tta=None, cache_dir=None, overwrite=False, channels_last=False):
    """Run `model` over `loader` (val or test) and store probability maps + image-level class probabilities."""
    tta = CFG.use_tta if tta is None else tta
    probs_path, cls_path = cache_file(split, tag, cache_dir)
    if probs_path.exists() and cls_path.exists() and not overwrite:
        print(f"[cache] {split}/{tag} already cached")
        return probs_path, cls_path
    part = Path(str(probs_path) + ".part")
    store = np.lib.format.open_memmap(part, mode="w+", dtype=np.uint8, shape=(n_items, 4, H, W))
    cls_all = np.zeros((n_items, 4), dtype=np.float32)
    i = 0
    model.eval()
    for batch in loader:
        x = prepare_images(batch[0], channels_last)
        probs, cls = forward_probs(model, x, tta)
        b = probs.shape[0]
        store[i:i + b] = (probs * 255).round().clamp(0, 255).byte().cpu().numpy()
        cls_all[i:i + b] = cls.cpu().numpy()
        i += b
    assert i == n_items, f"cached {i} items, expected {n_items}"
    store.flush()
    del store
    os.replace(part, probs_path)
    np.save(cls_path, cls_all)
    print(f"[cache] {split}/{tag}: {n_items} images stored")
    return probs_path, cls_path


def cache_val_masks(data, cache_dir=None, overwrite=False):
    """Ground-truth validation masks as one uint8 memmap (so every ensemble evaluation is fast)."""
    path = _dir(cache_dir) / "val_masks.npy"
    if path.exists() and not overwrite:
        return path
    n = len(data["val_ids"])
    store = np.lib.format.open_memmap(str(path) + ".part", mode="w+", dtype=np.uint8, shape=(n, 4, H, W))
    i = 0
    for masks in make_mask_loader(data):
        store[i:i + len(masks)] = masks.numpy()
        i += len(masks)
    store.flush()
    del store
    os.replace(str(path) + ".part", path)
    return path


class ProbCache:
    """Read-only view on cached probabilities of several models for one split."""

    def __init__(self, split, tags, cache_dir=None):
        self.split, self.tags = split, list(tags)
        self.probs, self.cls = {}, {}
        for tag in self.tags:
            probs_path, cls_path = cache_file(split, tag, cache_dir)
            self.probs[tag] = np.load(probs_path, mmap_mode="r")
            self.cls[tag] = np.load(cls_path)
        self.n = len(self.cls[self.tags[0]])

    def batch(self, start, stop, weights, device):
        total = float(sum(weights.values()))
        probs, cls = 0, 0
        for tag, w in weights.items():
            probs = probs + (w / total) * torch.from_numpy(np.array(self.probs[tag][start:stop])).to(device).float() / 255.0
            cls = cls + (w / total) * torch.from_numpy(self.cls[tag][start:stop]).to(device)
        return probs, cls



def ensemble_counts(cache, weights, masks_path, device=None, batch_size=32):
    """Counts dict (see metrics.accumulate_counts) for a weighted average of cached models."""
    device = device or get_device()
    masks = np.load(masks_path, mmap_mode="r")

    def batches():
        for start in range(0, cache.n, batch_size):
            stop = min(start + batch_size, cache.n)
            probs, cls = cache.batch(start, stop, weights, device)
            yield probs, cls, torch.from_numpy(np.array(masks[start:stop]))

    return accumulate_counts(batches(), device)


def greedy_ensemble(cache, masks_path, device=None, max_members=None, verbose=True):

    max_members = max_members or CFG.ensemble_max_members
    singles = {}
    for tag in cache.tags:
        counts = ensemble_counts(cache, {tag: 1}, masks_path, device)
        singles[tag] = tune_postprocess(counts)["score"]
        if verbose:
            print(f"[ensemble] single {tag:<14s} tuned score {singles[tag]:.4f}")
    members = [max(singles, key=singles.get)]
    best_score = singles[members[0]]
    while len(members) < max_members:
        trial_scores = {}
        for tag in cache.tags:
            counts = ensemble_counts(cache, Counter(members + [tag]), masks_path, device)
            trial_scores[tag] = tune_postprocess(counts)["score"]
        tag = max(trial_scores, key=trial_scores.get)
        if trial_scores[tag] <= best_score + 1e-4:
            break
        members.append(tag)
        best_score = trial_scores[tag]
        if verbose:
            print(f"[ensemble] + {tag:<14s} -> {best_score:.4f}   members={members}")
    weights = dict(Counter(members))
    counts = ensemble_counts(cache, weights, masks_path, device)
    return weights, counts, singles



def error_table(counts, params):
    """Per class: how many real defects are found, how well they are segmented, how many clean images get a false alarm."""
    rows = []
    for c, name in enumerate(CFG.defect_types):
        t = int(np.argmin([abs(x - params[c]["thr"]) for x in CFG.thresholds]))
        inter, pred, true, cls = counts["inter"][:, c, t], counts["pred"][:, c, t], counts["true"][:, c], counts["cls"][:, c]
        keep = (pred >= params[c]["min_area"]) & (cls >= params[c]["gate"])
        pred, inter = np.where(keep, pred, 0.0), np.where(keep, inter, 0.0)
        pos, neg = true > 0, true == 0
        dice = 2 * inter / np.maximum(pred + true, 1)
        found = pos & (pred > 0)
        rows.append(dict(defect=name, images_with_defect=int(pos.sum()),
                         detected_pct=100 * found.sum() / max(pos.sum(), 1),
                         dice_when_detected=float(dice[found].mean()) if found.any() else 0.0,
                         fg_dice=float(dice[pos].mean()) if pos.any() else 0.0,
                         false_alarm_pct=100 * (neg & (pred > 0)).sum() / max(neg.sum(), 1)))
    return pd.DataFrame(rows).round(3)



def write_submission(cache, weights, params, test_ids, sample_sub, output_path, device=None, batch_size=32):
    """Average cached test probabilities, apply per-class threshold / gate / min-area, write the RLE csv."""
    device = device or get_device()
    rle_lookup = {}
    for start in range(0, cache.n, batch_size):
        stop = min(start + batch_size, cache.n)
        probs, cls = cache.batch(start, stop, weights, device)
        probs, cls = probs.cpu().numpy(), cls.cpu().numpy()
        for b in range(stop - start):
            image_id = test_ids[start + b]
            for c, defect in enumerate(CFG.defect_types):
                p = params[c]
                mask = probs[b, c] > p["thr"]
                if cls[b, c] < p["gate"] or mask.sum() < p["min_area"]:
                    mask = np.zeros_like(mask)
                rle_lookup[(image_id, defect)] = rle_encode(mask) if mask.any() else " "
    submission = sample_sub.copy()
    submission["mask_rle"] = [rle_lookup.get((i, d), " ") for i, d in zip(submission["image_id"], submission["defect_type"])]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    assert list(submission.columns) == list(sample_sub.columns)
    assert (submission["ID"].values == sample_sub["ID"].values).all()
    print(f"Submission saved: {output_path} | rows={len(submission)}")
    return submission
