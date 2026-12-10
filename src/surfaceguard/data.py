import os
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .config import CFG

cv2.setNumThreads(0)  # data-loader workers already run in parallel


def find_competition_root(root=Path("/kaggle/input")):
    """Return the folder that contains train.csv, sample_submission.csv and the train/ folder."""
    candidates = []
    env = os.environ.get("SG_DATA_ROOT")
    if env:
        candidates.append(Path(env))
    candidates += [
        root / "competitions/industrial-surface-defect-detection/public",
        root / "competitions/industrial-surface-defect-detection",
        root / "industrial-surface-defect-detection/public",
        root / "industrial-surface-defect-detection",
        root / "datasets/adityagoswamii/industry-segmentaion/public",
    ]
    if root.exists():
        candidates += [p.parent for p in root.rglob("train.csv")]
    for p in candidates:
        if (p / "train.csv").exists() and (p / "sample_submission.csv").exists() and (p / "train").exists():
            return p
    raise FileNotFoundError("Could not locate train.csv + sample_submission.csv + train/ under /kaggle/input "
                            "(or set the SG_DATA_ROOT environment variable).")



def rle_decode(rle, height=None, width=None):
    """Decode 1-based, column-major RLE into a (height, width) uint8 mask."""
    height = height or CFG.image_height
    width = width or CFG.image_width
    flat = np.zeros(height * width, dtype=np.uint8)
    if not isinstance(rle, str) or not rle.strip():
        return flat.reshape(width, height).T
    values = np.asarray(rle.split(), dtype=np.int64)
    starts, lengths = values[0::2] - 1, values[1::2]
    for start, length in zip(starts, lengths):
        if start < 0 or start + length > flat.size:
            raise ValueError(f"RLE run out of bounds: start={start}, length={length}")
        flat[start:start + length] = 1
    return flat.reshape(width, height).T


def rle_encode(mask):
    """Encode a binary mask using 1-based, column-major RLE."""
    pixels = np.asarray(mask, dtype=np.uint8).T.flatten()
    pixels = np.concatenate(([0], pixels, [0]))
    changes = np.where(pixels[1:] != pixels[:-1])[0] + 1
    changes[1::2] -= changes[::2]
    return " ".join(map(str, changes))



def load_tables(data_root, train_csv="train.csv", sample_csv="sample_submission.csv"):
    train_df = pd.read_csv(Path(data_root) / train_csv)
    sample_sub = pd.read_csv(Path(data_root) / sample_csv)
    required = {"image_id", "defect_type", "mask_rle"}
    if not required.issubset(train_df.columns):
        raise ValueError(f"Unexpected train.csv columns: {train_df.columns.tolist()}")
    clean = train_df.copy()
    clean["mask_rle"] = clean["mask_rle"].fillna("").astype(str).str.strip()
    table = clean.groupby(["image_id", "defect_type"])["mask_rle"].first().unstack()
    table = table.reindex(columns=list(CFG.defect_types), fill_value="").fillna("")
    ids = table.index.tolist()
    rles = {image_id: table.loc[image_id].tolist() for image_id in ids}
    has_defect = (table.values != "")
    return train_df, sample_sub, ids, rles, has_defect


def _stratify_label(row):
    # rare classes first (b, a, d, c) -> one label per image for the stratified split
    for k in (1, 0, 3, 2):
        if row[k]:
            return k
    return -1



def _rand():
    return random.random()


def augment(image, masks):
    """image: (H,W) uint8, masks: (4,H,W) uint8.  Geometry is applied to both, photometry to image only."""
    if _rand() < 0.5:                                   # horizontal flip
        image, masks = image[:, ::-1], masks[:, :, ::-1]
    if _rand() < 0.5:                                   # vertical flip
        image, masks = image[::-1], masks[:, ::-1]
    image = np.ascontiguousarray(image)
    masks = np.ascontiguousarray(masks)

    if _rand() < 0.40:                                  # small shift / scale / rotation
        h, w = image.shape
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-3, 3), random.uniform(0.92, 1.08))
        matrix[0, 2] += random.uniform(-0.06, 0.06) * w
        matrix[1, 2] += random.uniform(-0.06, 0.06) * h
        image = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        hwc = np.ascontiguousarray(masks.transpose(1, 2, 0))
        hwc = cv2.warpAffine(hwc, matrix, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
        masks = np.ascontiguousarray(hwc.transpose(2, 0, 1))

    if _rand() < 0.50:                                  # brightness / contrast
        alpha, beta = random.uniform(0.80, 1.20), random.uniform(-20, 20)
        image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if _rand() < 0.20:                                  # gamma
        gamma = random.uniform(0.75, 1.30)
        image = (255.0 * (image.astype(np.float32) / 255.0) ** gamma).astype(np.uint8)
    if _rand() < 0.15:                                  # gaussian noise
        rng = np.random.default_rng(random.getrandbits(32))
        image = np.clip(image.astype(np.float32) + rng.normal(0, random.uniform(2, 5), image.shape), 0, 255).astype(np.uint8)
    if _rand() < 0.10:                                  # light blur
        image = cv2.GaussianBlur(image, (3, 3), 0)
    return image, masks



def _read_gray(path):
    with Image.open(path) as im:
        image = np.array(im.convert("L"))
    if image.shape != (CFG.image_height, CFG.image_width):
        image = cv2.resize(image, (CFG.image_width, CFG.image_height), interpolation=cv2.INTER_LINEAR)
    return image


class DefectDataset(Dataset):
    """One grayscale image (1,H,W) and four binary defect masks (4,H,W).
    With rles=None (test mode) it returns (image, index)."""

    def __init__(self, image_dir, image_ids, rles=None, train=False):
        self.image_dir, self.image_ids, self.rles, self.train = Path(image_dir), list(image_ids), rles, train

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        image = _read_gray(self.image_dir / f"{image_id}.jpg")
        if self.rles is None:
            return torch.from_numpy(np.ascontiguousarray(image[None])), index
        masks = np.stack([rle_decode(r) for r in self.rles[image_id]], axis=0)
        if self.train:
            image, masks = augment(image, masks)
        return torch.from_numpy(np.ascontiguousarray(image[None])), torch.from_numpy(np.ascontiguousarray(masks))


class MaskDataset(Dataset):
    """Only the ground-truth masks (used when probabilities come from a cache)."""

    def __init__(self, image_ids, rles):
        self.image_ids, self.rles = list(image_ids), rles

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        masks = np.stack([rle_decode(r) for r in self.rles[self.image_ids[index]]], axis=0)
        return torch.from_numpy(masks)



def prepare_data(data_root=None, max_train=None, max_val=None):

    data_root = Path(data_root) if data_root else find_competition_root()
    train_df, sample_sub, ids, rles, has_defect = load_tables(data_root)
    labels = np.asarray([_stratify_label(row) for row in has_defect])
    train_ids, val_ids = train_test_split(ids, test_size=CFG.val_fraction, random_state=CFG.seed, stratify=labels)
    if max_train:
        train_ids = train_ids[:max_train]
    if max_val:
        val_ids = val_ids[:max_val]
    train_dir, test_dir = data_root / "train", data_root / "test"
    if (train_dir / "images").exists():
        train_dir = train_dir / "images"
    if (test_dir / "images").exists():
        test_dir = test_dir / "images"
    missing = [x for x in train_ids[:10] if not (train_dir / f"{x}.jpg").exists()]
    if missing:
        raise FileNotFoundError(f"Training images not found in {train_dir}; missing e.g. {missing[:3]}")
    id_to_row = {image_id: has_defect[i] for i, image_id in enumerate(ids)}
    return dict(data_root=data_root, train_df=train_df, sample_sub=sample_sub, ids=ids, rles=rles,
                has_defect=has_defect, id_to_row=id_to_row, train_ids=train_ids, val_ids=val_ids,
                train_dir=train_dir, test_dir=test_dir)


def sample_weights(train_ids, id_to_row):
    weights = []
    for image_id in train_ids:
        row = id_to_row[image_id]
        weights.append(max([CFG.class_weight[k] for k in range(4) if row[k]] or [1.0]))
    return weights


def _loader_kwargs(shuffle_free=True):
    workers = min(CFG.num_workers, os.cpu_count() or 1)
    kw = dict(num_workers=workers, pin_memory=torch.cuda.is_available())
    if workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=4)
    return kw


def make_train_loader(data, batch_size):
    ds = DefectDataset(data["train_dir"], data["train_ids"], data["rles"], train=True)
    sampler = WeightedRandomSampler(sample_weights(data["train_ids"], data["id_to_row"]),
                                    num_samples=len(ds), replacement=True)
    return DataLoader(ds, batch_size=batch_size, sampler=sampler, drop_last=True, **_loader_kwargs())


def make_val_loader(data, batch_size):
    ds = DefectDataset(data["train_dir"], data["val_ids"], data["rles"], train=False)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, **_loader_kwargs())


def make_mask_loader(data, batch_size=32):
    return DataLoader(MaskDataset(data["val_ids"], data["rles"]), batch_size=batch_size, shuffle=False,
                      num_workers=min(CFG.num_workers, 4))


def make_test_loader(data, batch_size=16):
    test_ids = data["sample_sub"]["image_id"].drop_duplicates().tolist()
    ds = DefectDataset(data["test_dir"], test_ids, rles=None)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, **_loader_kwargs()), test_ids
