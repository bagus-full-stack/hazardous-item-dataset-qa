"""Audit a YOLO dataset described by a dataset.yaml file.

Errors make the dataset unusable (bad coordinates, corrupt image, missing label,
train/val leakage). Warnings are suspicious but not fatal (tiny or duplicate boxes).
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from PIL import Image, UnidentifiedImageError

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EPS = 1e-6
DUP_IOU = 0.95


class ConfigError(Exception):
    """dataset.yaml is missing, unreadable or incomplete."""


@dataclass(frozen=True)
class Issue:
    severity: str  # "error" | "warning"
    code: str
    path: str
    message: str


@dataclass
class SplitStats:
    images: int = 0
    positives: int = 0
    negatives: int = 0
    boxes: int = 0


@dataclass
class Report:
    issues: list[Issue] = field(default_factory=list)
    splits: dict[str, SplitStats] = field(default_factory=dict)
    classes: Counter = field(default_factory=Counter)

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def total_images(self) -> int:
        return sum(s.images for s in self.splits.values())

    @property
    def total_boxes(self) -> int:
        return sum(s.boxes for s in self.splits.values())

    @property
    def total_positives(self) -> int:
        return sum(s.positives for s in self.splits.values())

    @property
    def total_negatives(self) -> int:
        return sum(s.negatives for s in self.splits.values())

    def to_dict(self) -> dict:
        return {
            "total_images": self.total_images,
            "total_boxes": self.total_boxes,
            "positive_images": self.total_positives,
            "negative_images": self.total_negatives,
            "splits": {k: vars(v) for k, v in self.splits.items()},
            "boxes_per_class": dict(self.classes),
            "errors": [vars(i) for i in self.errors],
            "warnings": [vars(i) for i in self.warnings],
        }


def _load_config(yaml_path: Path) -> tuple[Path, dict[str, str], dict[int, str]]:
    try:
        cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read {yaml_path}: {exc}") from exc
    if not isinstance(cfg, dict):
        raise ConfigError(f"{yaml_path}: expected a mapping")
    for key in ("train", "val", "names"):
        if key not in cfg:
            raise ConfigError(f"{yaml_path}: missing '{key}'")
    names = cfg["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    if not isinstance(names, dict) or not names:
        raise ConfigError(f"{yaml_path}: 'names' must be a non-empty list or mapping")
    root = (yaml_path.parent / cfg.get("path", ".")).resolve()
    splits = {"train": str(cfg["train"]), "val": str(cfg["val"])}
    return root, splits, {int(k): str(v) for k, v in names.items()}


def _labels_dir(images_rel: str) -> str:
    """YOLO convention: swap the last 'images' path part for 'labels'."""
    parts = list(Path(images_rel).parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return str(Path(*parts))
    raise ConfigError(f"cannot derive labels dir: '{images_rel}' has no 'images' part")


def _iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _image_size(path: Path) -> tuple[int, int] | None:
    """Return (width, height), or None if the file is not a decodable image."""
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
            return im.size
    except (OSError, UnidentifiedImageError, SyntaxError, ValueError):
        return None


class _Checker:
    def __init__(self, root: Path, names: dict[int, str], min_box_px: float):
        self.root = root
        self.names = names
        self.min_box_px = min_box_px
        self.report = Report()
        self.hash_split: dict[str, tuple[str, str]] = {}  # sha256 -> (split, path)

    def issue(self, severity: str, code: str, path: Path, message: str) -> None:
        try:
            rel = path.relative_to(self.root).as_posix()
        except ValueError:
            rel = path.as_posix()
        self.report.issues.append(Issue(severity, code, rel, message))

    def check_label(self, label: Path, size: tuple[int, int] | None) -> int:
        """Validate one label file. Returns the number of valid boxes."""
        boxes: list[tuple[float, ...]] = []
        text = label.read_text(encoding="utf-8", errors="replace")
        for n, raw in enumerate(text.splitlines(), start=1):
            line = raw.strip()
            if not line:
                continue
            where = f"line {n}"
            tokens = line.split()
            if len(tokens) != 5:
                self.issue("error", "bad_format", label, f"{where}: expected 5 fields, got {len(tokens)}")
                continue
            try:
                values = [float(t) for t in tokens]
            except ValueError:
                self.issue("error", "bad_format", label, f"{where}: non-numeric value")
                continue
            cls_f, x, y, w, h = values
            if not cls_f.is_integer() or int(cls_f) not in self.names:
                self.issue("error", "unknown_class", label, f"{where}: class id {tokens[0]} not in names")
                continue
            if any(not (0.0 <= v <= 1.0) for v in (x, y, w, h)):
                self.issue("error", "out_of_range", label, f"{where}: coordinates must be in [0, 1]")
                continue
            if w <= 0 or h <= 0:
                self.issue("error", "non_positive_size", label, f"{where}: width and height must be > 0")
                continue
            if x - w / 2 < -EPS or x + w / 2 > 1 + EPS or y - h / 2 < -EPS or y + h / 2 > 1 + EPS:
                self.issue("error", "box_outside_image", label, f"{where}: box extends beyond the image")
                continue
            if size is not None and (w * size[0] < self.min_box_px or h * size[1] < self.min_box_px):
                self.issue(
                    "warning", "tiny_box", label,
                    f"{where}: box is {w * size[0]:.0f}x{h * size[1]:.0f}px (< {self.min_box_px:g}px)",
                )
            box = (x, y, w, h)
            if any(_iou(box, other) >= DUP_IOU for other in boxes):
                self.issue("warning", "duplicate_box", label, f"{where}: duplicates an earlier box")
            boxes.append(box)
            self.report.classes[self.names[int(cls_f)]] += 1
        return len(boxes)

    def check_split(self, split: str, images_rel: str) -> SplitStats:
        stats = SplitStats()
        img_dir = self.root / images_rel
        lbl_dir = self.root / _labels_dir(images_rel)
        for d in (img_dir, lbl_dir):
            if not d.is_dir():
                self.issue("error", "missing_dir", d, f"{split}: directory not found")
        if not img_dir.is_dir():
            return stats
        images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        seen_in_split: dict[str, Path] = {}
        for img in images:
            stats.images += 1
            size = _image_size(img)
            if size is None:
                self.issue("error", "corrupt_image", img, "image cannot be decoded")
            digest = hashlib.sha256(img.read_bytes()).hexdigest()
            if digest in seen_in_split:
                self.issue("warning", "duplicate_image", img, f"same content as {seen_in_split[digest].name}")
            seen_in_split.setdefault(digest, img)
            other = self.hash_split.get(digest)
            if other and other[0] != split:
                self.issue("error", "split_leakage", img, f"same image also in {other[0]} ({other[1]})")
            self.hash_split.setdefault(digest, (split, img.name))

            label = lbl_dir / f"{img.stem}.txt"
            if not label.is_file():
                self.issue("error", "missing_label", img, "no label file (negatives need an empty .txt)")
                continue
            n = self.check_label(label, size)
            stats.boxes += n
            if n:
                stats.positives += 1
            else:
                stats.negatives += 1
        if lbl_dir.is_dir():
            stems = {p.stem for p in images}
            for label in sorted(lbl_dir.glob("*.txt")):
                if label.stem not in stems:
                    self.issue("error", "orphan_label", label, "label has no matching image")
        return stats


def validate(dataset_yaml: str | Path, min_box_px: float = 8, min_negatives: int = 3) -> Report:
    """Audit the dataset and return a Report. Raises ConfigError on a bad dataset.yaml."""
    root, splits, names = _load_config(Path(dataset_yaml))
    checker = _Checker(root, names, min_box_px)
    for split, images_rel in splits.items():
        checker.report.splits[split] = checker.check_split(split, images_rel)
    report = checker.report
    for split, stats in report.splits.items():
        if stats.images == 0:
            checker.issue("error", "empty_split", root, f"{split} split has no images")
    if report.total_images and report.total_negatives < min_negatives:
        checker.issue(
            "warning", "few_negatives", root,
            f"{report.total_negatives} negative images (< {min_negatives})",
        )
    return report
