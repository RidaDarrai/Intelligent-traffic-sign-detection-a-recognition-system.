"""Create a class gallery for the prepared GTSRB classification dataset.

Usage (from the repo root):
  python scripts/classifier/plot_dataset_overview.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "gtsrb_cls"
SOURCE = ROOT / "data" / "gtsrb" / "GTSRB"
OUT = ROOT / "runs" / "cls" / "plots" / "dataset_overview.png"
TAG_ORDER = ("prohibitory", "danger", "mandatory", "other")
TAG_COLORS = {
    "prohibitory": "#d94b4b",
    "danger": "#d99b24",
    "mandatory": "#4169a1",
    "other": "#64748b",
}
GRID_COLUMNS = 8
SPLITS = ("train", "val", "test")


def load_dataset() -> tuple[dict, dict, dict, bool, dict]:
    names_path = DATA / "class_names.json"
    manifest_path = DATA / "manifest.csv"
    if not names_path.is_file() or not manifest_path.is_file():
        raise SystemExit(
            f"missing classification metadata under {DATA}; "
            "prepare the dataset first with scripts/data_prep/prepare_gtsrb.py"
        )

    names = json.loads(names_path.read_text(encoding="utf-8"))
    counts: dict[int, Counter] = defaultdict(Counter)
    source_samples: dict[int, tuple[int, Path, tuple[int, int]]] = {}
    crop_samples: dict[int, Path] = {}
    with manifest_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            class_id = int(row["class_id"])
            split = row["split"]
            if split not in SPLITS:
                raise SystemExit(f"unexpected split {split!r} in {manifest_path}")
            counts[class_id][split] += 1
            if split == "train" and class_id not in crop_samples:
                crop_samples[class_id] = DATA / row["path"]

            source_dir = (
                SOURCE / "Final_Training" / "Images" / f"{class_id:05d}"
                if row["source"] == "gtsrb_train"
                else SOURCE / "Final_Test" / "Images"
            )
            source_path = source_dir / f"{Path(row['path']).stem}.ppm"
            if source_path.is_file():
                width, height = int(row["src_width"]), int(row["src_height"])
                area = width * height
                if class_id not in source_samples or area > source_samples[class_id][0]:
                    source_samples[class_id] = (area, source_path, (width, height))

    class_ids = {int(class_id) for class_id in names}
    if class_ids != set(range(43)):
        raise SystemExit(f"expected class IDs 0-42, found {sorted(class_ids)}")
    use_originals = class_ids.issubset(source_samples)
    samples = (
        {class_id: item[1] for class_id, item in source_samples.items()}
        if use_originals
        else crop_samples
    )
    sample_sizes = (
        {class_id: item[2] for class_id, item in source_samples.items()}
        if use_originals
        else {}
    )
    missing_samples = sorted(class_id for class_id in class_ids if class_id not in samples)
    if missing_samples:
        raise SystemExit(f"classes without an overview sample: {missing_samples}")
    return names, counts, samples, use_originals, sample_sizes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()

    names, counts, samples, use_originals, sample_sizes = load_dataset()
    groups: dict[str, list[int]] = {tag: [] for tag in TAG_ORDER}
    for class_id in sorted(names, key=int):
        groups[names[class_id]["tag"]].append(int(class_id))

    group_rows = {
        tag: math.ceil(len(class_ids) / GRID_COLUMNS)
        for tag, class_ids in groups.items()
        if class_ids
    }
    total_rows = sum(group_rows.values())
    fig_height = 2.2 + total_rows * 1.85 + len(group_rows) * 0.42
    fig = plt.figure(figsize=(19, fig_height), facecolor="#f7f8fa")
    grid_rows = 1 + sum(1 + rows for rows in group_rows.values())
    height_ratios = [0.9]
    for rows in group_rows.values():
        height_ratios.extend([0.3] + [1.85] * rows)
    grid = fig.add_gridspec(
        grid_rows,
        GRID_COLUMNS,
        height_ratios=height_ratios,
        left=0.035,
        right=0.965,
        top=0.98,
        bottom=0.025,
        hspace=0.08,
        wspace=0.035,
    )

    total_images = sum(counts[class_id][split] for class_id in counts for split in SPLITS)
    split_totals = {
        split: sum(counts[class_id][split] for class_id in counts)
        for split in SPLITS
    }
    header = fig.add_subplot(grid[0, :])
    header.axis("off")
    header.text(
        0.5,
        0.82,
        "GTSRB CLASSIFICATION DATASET",
        ha="center",
        va="center",
        fontsize=23,
        fontweight="bold",
        color="#172033",
        transform=header.transAxes,
    )
    header.text(
        0.5,
        0.46,
        f"{total_images:,} traffic-sign crops  ·  43 classes  ·  "
        f"CNN input 48 × 48  ·  "
        f"{'largest original per class' if use_originals else '48 × 48 training crops'}  ·  "
        f"Train {split_totals['train']:,}  |  Val {split_totals['val']:,}  |  "
        f"Test {split_totals['test']:,}",
        ha="center",
        va="center",
        fontsize=12,
        color="#586174",
        transform=header.transAxes,
    )

    grid_row = 1
    for tag, class_ids in groups.items():
        if not class_ids:
            continue
        section = fig.add_subplot(grid[grid_row, :])
        section.axis("off")
        section.text(
            0.005,
            0.5,
            f"{tag.upper()}  ·  {len(class_ids)} classes",
            ha="left",
            va="center",
            fontsize=11,
            fontweight="bold",
            color=TAG_COLORS[tag],
            transform=section.transAxes,
        )
        grid_row += 1

        for index, class_id in enumerate(class_ids):
            row, column = divmod(index, GRID_COLUMNS)
            card = fig.add_subplot(grid[grid_row + row, column])
            card.set_facecolor("white")
            for spine in card.spines.values():
                spine.set_color("#e3e7ed")
                spine.set_linewidth(0.8)
            card.set_xticks([])
            card.set_yticks([])
            card.set_xlim(0, 1)
            card.set_ylim(0, 1)

            sample_path = samples[class_id]
            if not sample_path.is_file():
                raise SystemExit(f"missing class sample: {sample_path}")
            with Image.open(sample_path) as image:
                sample = image.convert("RGB")
            sample.thumbnail((100, 100), Image.Resampling.LANCZOS)
            card.add_artist(
                AnnotationBbox(
                    OffsetImage(sample, zoom=0.5, interpolation="hanning"),
                    (0.5, 0.75),
                    frameon=False,
                    pad=0,
                )
            )
            class_name = names[str(class_id)]["name"]
            sample_width, sample_height = sample_sizes.get(class_id, sample.size)
            card.text(
                0.5,
                0.35,
                f"{class_id:02d}  {textwrap.fill(class_name, width=23)}\n"
                f"{sample_width} × {sample_height} px source",
                ha="center",
                va="center",
                fontsize=8,
                fontweight="normal",
                color="#202939",
                linespacing=1.1,
            )
            card.text(
                0.5,
                0.08,
                "T {:,}   V {:,}   Te {:,}".format(
                    counts[class_id]["train"],
                    counts[class_id]["val"],
                    counts[class_id]["test"],
                ),
                ha="center",
                va="center",
                fontsize=7,
                color="#697386",
            )
        grid_row += group_rows[tag]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"saved -> {args.output}")
    print("class counts shown as T=train, V=validation, Te=test")
    print("samples use original source images" if use_originals else
          "original images unavailable; samples use prepared 48x48 crops")


if __name__ == "__main__":
    main()
