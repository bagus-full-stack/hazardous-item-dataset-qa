from pathlib import Path

import pytest
from PIL import Image

from dataset_qa import ConfigError, validate
from dataset_qa.cli import main


def make_dataset(root: Path, train: dict, val: dict) -> Path:
    """train/val: {stem: label_text or None (no label file)}; images are distinct 100x100 PNGs."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "dataset.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: gas_cylinder\n"
    )
    color = 0
    for split, items in (("train", train), ("val", val)):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for stem, label in items.items():
            color += 7
            Image.new("RGB", (100, 100), (color, color, color)).save(root / "images" / split / f"{stem}.png")
            if label is not None:
                (root / "labels" / split / f"{stem}.txt").write_text(label)
    return root / "dataset.yaml"


GOOD = "0 0.5 0.5 0.4 0.4\n"
NEG = ""


def codes(report, severity="error"):
    return {i.code for i in report.issues if i.severity == severity}


def test_clean_dataset(tmp_path):
    cfg = make_dataset(tmp_path, {"a": GOOD, "b": GOOD, "n1": NEG, "n2": NEG}, {"c": GOOD, "n3": NEG})
    r = validate(cfg)
    assert not r.issues
    assert (r.total_images, r.total_boxes, r.total_positives, r.total_negatives) == (6, 3, 3, 3)
    assert r.splits["train"].images == 4 and r.splits["val"].images == 2


@pytest.mark.parametrize(
    ("label", "code"),
    [
        ("0 1.2 0.5 0.4 0.4\n", "out_of_range"),
        ("0 0.5 0.5 0 0.4\n", "non_positive_size"),
        ("0 0.9 0.5 0.4 0.4\n", "box_outside_image"),
        ("3 0.5 0.5 0.4 0.4\n", "unknown_class"),
        ("0 0.5 0.5 0.4\n", "bad_format"),
        ("0 a 0.5 0.4 0.4\n", "bad_format"),
    ],
)
def test_bad_label_lines(tmp_path, label, code):
    cfg = make_dataset(tmp_path, {"a": label, "n": NEG}, {"b": GOOD})
    assert code in codes(validate(cfg))


def test_missing_and_orphan_label(tmp_path):
    cfg = make_dataset(tmp_path, {"a": None, "b": GOOD}, {"c": GOOD})
    (tmp_path / "labels" / "train" / "ghost.txt").write_text(GOOD)
    assert {"missing_label", "orphan_label"} <= codes(validate(cfg))


def test_corrupt_image(tmp_path):
    cfg = make_dataset(tmp_path, {"a": GOOD}, {"b": GOOD})
    (tmp_path / "images" / "train" / "a.png").write_bytes(b"not an image")
    assert "corrupt_image" in codes(validate(cfg))


def test_tiny_and_duplicate_boxes_are_warnings(tmp_path):
    label = "0 0.5 0.5 0.02 0.02\n0 0.3 0.3 0.4 0.4\n0 0.3 0.3 0.4 0.4\n"
    cfg = make_dataset(tmp_path, {"a": label}, {"b": GOOD})
    r = validate(cfg)
    assert not r.errors
    assert {"tiny_box", "duplicate_box"} <= codes(r, "warning")


def test_split_leakage_and_duplicate_image(tmp_path):
    cfg = make_dataset(tmp_path, {"a": GOOD, "a2": GOOD}, {"b": GOOD})
    src = tmp_path / "images" / "train" / "a.png"
    (tmp_path / "images" / "val" / "b.png").write_bytes(src.read_bytes())
    (tmp_path / "images" / "train" / "a2.png").write_bytes(src.read_bytes())
    r = validate(cfg)
    assert "split_leakage" in codes(r)
    assert "duplicate_image" in codes(r, "warning")


def test_few_negatives_warning(tmp_path):
    cfg = make_dataset(tmp_path, {"a": GOOD}, {"b": GOOD})
    assert "few_negatives" in codes(validate(cfg), "warning")


def test_empty_split(tmp_path):
    cfg = make_dataset(tmp_path, {"a": GOOD}, {})
    assert "empty_split" in codes(validate(cfg))


def test_config_errors(tmp_path):
    with pytest.raises(ConfigError):
        validate(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("train: images/train\n")
    with pytest.raises(ConfigError):
        validate(bad)


def test_cli_exit_codes(tmp_path, capsys):
    ok = make_dataset(tmp_path / "ok", {"a": GOOD, "n1": NEG, "n2": NEG, "n3": NEG}, {"b": GOOD})
    assert main([str(ok)]) == 0
    assert "negative images: 3" in capsys.readouterr().out
    bad = make_dataset(tmp_path / "bad", {"a": "0 2 2 2 2\n"}, {"b": GOOD})
    assert main([str(bad)]) == 1
    assert main([str(tmp_path / "nope.yaml")]) == 2
    warn_only = make_dataset(tmp_path / "warn", {"a": GOOD}, {"b": GOOD})
    assert main([str(warn_only)]) == 0
    assert main([str(warn_only), "--strict"]) == 1
