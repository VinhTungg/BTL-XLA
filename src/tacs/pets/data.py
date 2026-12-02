"""Real Oxford-IIIT Pets RGB data and a persistent, disjoint 20%-pool / 10%-val split."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from PIL import Image
from torch.utils.data import Dataset, Subset
from torchvision.datasets import OxfordIIITPet

from ..caltech.data import atomic_json, digest, transforms

PROTOCOL = "oxford_iiit_pets_20pool_10val_official_test_v1"
NUM_CLASSES = 37


def scan(data_root: str | Path, download: bool = False) -> dict:
    """Scan official Oxford-IIIT Pets trainval and test splits with SHA256 hashes."""
    tv = OxfordIIITPet(str(data_root), split="trainval", target_types="category", download=download)
    te = OxfordIIITPet(str(data_root), split="test", target_types="category", download=download)
    classes = list(tv.classes)
    if len(classes) != NUM_CLASSES or list(te.classes) != classes:
        raise ValueError(f"Expected {NUM_CLASSES} Oxford-IIIT Pets classes matching trainval/test")

    base = Path(data_root) / "oxford-iiit-pet"

    def _rows(ds: OxfordIIITPet) -> list[dict]:
        rows = []
        for path, label in zip(ds._images, ds._labels):
            p = Path(path)
            with Image.open(p) as im:
                w, h = im.size
            rows.append(
                dict(
                    file=p.relative_to(base).as_posix(),
                    target=int(label),
                    sha256=digest(p),
                    width=int(w),
                    height=int(h),
                )
            )
        return rows

    trainval_items = _rows(tv)
    test_items = _rows(te)
    fingerprint = hashlib.sha256(
        json.dumps(
            dict(classes=classes, trainval=trainval_items, test=test_items),
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    return dict(
        classes=classes,
        trainval_items=trainval_items,
        test_items=test_items,
        inventory_sha256=fingerprint,
    )


def make_split(inventory: dict, seed: int = 42) -> dict:
    """Stratified split of official trainval: 20% candidate_pool, 10% validation (10/cls), rest query_train."""
    rng = random.Random(seed)
    items = inventory["trainval_items"]
    split = dict(
        protocol=PROTOCOL,
        seed=seed,
        inventory_sha256=inventory["inventory_sha256"],
        classes=inventory["classes"],
        query_train=[],
        candidate_pool=[],
        validation=[],
    )
    for target in range(len(inventory["classes"])):
        indices = [i for i, row in enumerate(items) if row["target"] == target]
        rng.shuffle(indices)
        n_pool = max(1, round(0.20 * len(indices)))
        n_val = 10
        if len(indices) <= n_pool + n_val:
            raise ValueError(f"Class {target} too small for pool+val split")
        split["candidate_pool"].extend(indices[:n_pool])
        split["validation"].extend(indices[n_pool : n_pool + n_val])
        split["query_train"].extend(indices[n_pool + n_val :])
    validate_split(split, inventory)
    return split


def validate_split(split: dict, inventory: dict) -> None:
    if (
        split.get("protocol") != PROTOCOL
        or split.get("classes") != inventory["classes"]
        or split.get("inventory_sha256") != inventory["inventory_sha256"]
    ):
        raise ValueError("Pets inventory/classes/protocol mismatch")
    items = inventory["trainval_items"]
    seen: set[int] = set()
    for role in ("query_train", "candidate_pool", "validation"):
        indices = split[role]
        if not indices or any(type(i) is not int or not 0 <= i < len(items) for i in indices):
            raise ValueError(f"Invalid/empty {role} indices")
        if len(set(indices)) != len(indices) or seen.intersection(indices):
            raise ValueError("Duplicate/overlapping split roles")
        seen.update(indices)
    if seen != set(range(len(items))):
        raise ValueError("Split does not cover official trainval exactly once")
    val_counts = Counter(items[i]["target"] for i in split["validation"])
    if any(val_counts[t] != 10 for t in range(len(inventory["classes"]))):
        raise ValueError("Validation split must have exactly 10 images per class")


def prepare(data_root: str | Path, split_file: str | Path, download: bool = False) -> tuple[dict, dict]:
    inventory_path = Path(split_file).parent / "inventory.json"
    if inventory_path.is_file() and Path(split_file).is_file():
        inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
        split = json.loads(Path(split_file).read_text(encoding="utf-8"))
        validate_split(split, inventory)
        return inventory, split
    inventory = scan(data_root, download=download)
    atomic_json(inventory_path, inventory)
    path = Path(split_file)
    if path.is_file():
        split = json.loads(path.read_text(encoding="utf-8"))
        validate_split(split, inventory)
    else:
        split = make_split(inventory)
        atomic_json(path, split)
    return inventory, split


class PetsImages(Dataset):
    def __init__(self, data_root: str | Path, items: list[dict], classes: list[str], transform=None) -> None:
        self.base = Path(data_root) / "oxford-iiit-pet"
        self.items = items
        self.classes = classes
        self.targets = [row["target"] for row in items]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def raw_image(self, index: int) -> Image.Image:
        with Image.open(self.base / self.items[index]["file"]) as source:
            return source.convert("RGB")

    def __getitem__(self, index: int):
        image = self.raw_image(index)
        return (self.transform(image) if self.transform else image), self.targets[index]


def datasets(data_root: str | Path, inventory: dict, split: dict, *, vertical_flip: bool = False):
    tv_items = inventory["trainval_items"]
    classes = inventory["classes"]
    training = PetsImages(data_root, tv_items, classes, transforms(True, vertical_flip=vertical_flip))
    evaluation = PetsImages(data_root, tv_items, classes, transforms(False))
    test_ds = PetsImages(data_root, inventory["test_items"], classes, transforms(False))
    return (
        Subset(training, split["query_train"]),
        Subset(evaluation, split["candidate_pool"]),
        Subset(evaluation, split["validation"]),
        test_ds,
    )
