"""
Dataset + image transforms.

IMPORTANT: no horizontal flip! Flipping turns "turn left" into "turn right"
and "no left turn" into "no right turn" - the label would become wrong.
"""
import csv
import os
import sys

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import IMAGE_SIZE, ROOT, SPLITS_CSV  # noqa: E402

MEAN = (0.48145466, 0.4578275, 0.40821073)   # CLIP's normalisation
STD = (0.26862954, 0.26130258, 0.27577711)


def train_transform():
    return T.Compose([
        T.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0), ratio=(0.85, 1.15)),
        T.RandomApply([T.RandomAffine(degrees=10, shear=8)], p=0.5),
        T.ColorJitter(0.3, 0.3, 0.3, 0.03),
        T.RandomGrayscale(p=0.05),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def eval_transform():
    return T.Compose([
        T.Resize(IMAGE_SIZE, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(IMAGE_SIZE),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def read_split(split, sources=None):
    """Rows of splits.csv for one split -> list of (abs_path, label_slug, source)."""
    out = []
    with open(SPLITS_CSV, newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] == split and (sources is None or r["source"] in sources):
                out.append((os.path.join(ROOT, r["path"]), r["label"], r["source"]))
    return out


class SignDataset(Dataset):
    def __init__(self, rows, slug_to_idx, transform):
        self.rows, self.map, self.tf = rows, slug_to_idx, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, slug, _ = self.rows[i]
        return self.tf(Image.open(path).convert("RGB")), self.map[slug]
