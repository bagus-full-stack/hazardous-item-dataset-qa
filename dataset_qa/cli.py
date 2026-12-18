"""Command line interface: prints a report, exits 1 on errors."""

from __future__ import annotations

import argparse
import json
import sys

from dataset_qa.validator import ConfigError, Report, validate


def format_report(report: Report) -> str:
    out = [
        "Dataset summary",
        f"  images: {report.total_images}",
        f"  bounding boxes: {report.total_boxes}",
        f"  positive images: {report.total_positives}",
        f"  negative images: {report.total_negatives}",
        "Split breakdown",
    ]
    for name, s in report.splits.items():
        out.append(
            f"  {name}: {s.images} images ({s.positives} positive, {s.negatives} negative), {s.boxes} boxes"
        )
    if report.classes:
        out.append("Boxes per class")
        out += [f"  {name}: {n}" for name, n in sorted(report.classes.items())]
    for label, items in (("Errors", report.errors), ("Warnings", report.warnings)):
        out.append(f"{label}: {len(items)}")
        out += [f"  [{i.code}] {i.path}: {i.message}" for i in items]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="dataset-qa", description="Validate a YOLO dataset.")
    p.add_argument("dataset_yaml", nargs="?", default="dataset/dataset.yaml")
    p.add_argument("--min-box-px", type=float, default=8, help="warn below this box side, in pixels")
    p.add_argument("--min-negatives", type=int, default=3, help="warn below this many negative images")
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    p.add_argument("--strict", action="store_true", help="treat warnings as errors")
    args = p.parse_args(argv)
    try:
        report = validate(args.dataset_yaml, args.min_box_px, args.min_negatives)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report.to_dict(), indent=2) if args.json else format_report(report))
    failed = report.errors or (args.strict and report.warnings)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
