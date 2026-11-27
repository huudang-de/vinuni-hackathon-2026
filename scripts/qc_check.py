#!/usr/bin/env python3
"""
Automated Quality Control (Auto-QC) & EDA Script for YOLO-seg Traffic Segmentation
Competition: AIInAction RoboTaxi Data-Centric (11 Classes, yolo26n-seg, imgsz=640)
Metric: 100 * mask mAP@[.5:.95] | TEAM_ID = 1

Usage:
    python scripts/qc_check.py --data-dir ./dataset
    python scripts/qc_check.py --data-dir ./dataset --fix-missing-txt --report-out qc_report.json
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

CLASS_NAMES: Dict[int, str] = {
    0: "Car (O to con)",
    1: "Bus (Xe buyt / xe khach >=16 cho)",
    2: "Truck (Xe tai / dau keo)",
    3: "Other vehicle (Ba gac, xich lo, ro-mooc...)",
    4: "Motorcycle (Xe may khong nguoi)",
    5: "Motorcyclist (Xe may co nguoi)",
    6: "Bicycle (Xe dap khong nguoi)",
    7: "Cyclist (Xe dap co nguoi)",
    8: "Pedestrian (Nguoi di bo / dat xe)",
    9: "Sign (Bien bao)",
    10: "Traffic light (Den giao thong)",
}

# Classes with complex contours that should NOT be annotated as a 4-point rectangle
COMPLEX_SHAPE_CLASSES = {0, 2, 3, 4, 5, 6, 7, 8}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def polygon_area_and_bbox(coords: List[float]) -> Tuple[float, Tuple[float, float, float, float]]:
    """Compute normalized polygon area (Shoelace formula) and bounding box (xmin, ymin, xmax, ymax)."""
    xs = coords[0::2]
    ys = coords[1::2]
    n = len(xs)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += xs[i] * ys[j] - xs[j] * ys[i]
    area = abs(area) * 0.5
    return area, (min(xs), min(ys), max(xs), max(ys))


def bbox_iou(box1: Tuple[float, float, float, float], box2: Tuple[float, float, float, float]) -> float:
    """Compute Bounding Box IoU as a fast proxy for instance overlap."""
    x_left = max(box1[0], box2[0])
    y_top = max(box1[1], box2[1])
    x_right = min(box1[2], box2[2])
    y_bottom = min(box1[3], box2[3])

    if x_right <= x_left or y_bottom <= y_top:
        return 0.0

    inter = (x_right - x_left) * (y_bottom - y_top)
    area1 = max(0.0, (box1[2] - box1[0]) * (box1[3] - box1[1]))
    area2 = max(0.0, (box2[2] - box2[0]) * (box2[3] - box2[1]))
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def run_qc(data_dir: Path, fix_missing_txt: bool = False) -> Dict:
    images_dir = data_dir / "images"
    labels_dir = data_dir / "labels"

    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(
            f"Expected 'images/' and 'labels/' inside {data_dir.resolve()}"
        )

    image_files = {
        p.stem: p
        for p in sorted(images_dir.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }
    label_files = {
        p.stem: p
        for p in sorted(labels_dir.iterdir())
        if p.is_file() and p.suffix.lower() == ".txt" and p.name != "classes.txt"
    }

    critical_errors: List[str] = []
    warnings: List[str] = []
    class_counts: Counter = Counter()
    vertex_counts_per_class: Dict[int, List[int]] = defaultdict(list)
    empty_label_files = 0

    # 1. Check pairing between images/ and labels/
    missing_labels = sorted(set(image_files.keys()) - set(label_files.keys()))
    orphan_labels = sorted(set(label_files.keys()) - set(image_files.keys()))

    for stem in missing_labels:
        if fix_missing_txt:
            new_txt = labels_dir / f"{stem}.txt"
            new_txt.write_text("", encoding="utf-8")
            label_files[stem] = new_txt
            warnings.append(f"[FIXED] Created empty label file for background image: {stem}.txt")
        else:
            critical_errors.append(
                f"[MISSING_TXT] Image '{image_files[stem].name}' has no matching '{stem}.txt' in labels/"
            )

    for stem in orphan_labels:
        warnings.append(f"[ORPHAN_TXT] Label '{stem}.txt' has no matching image in images/")

    # 2. Inspect each label file
    for stem, txt_path in sorted(label_files.items()):
        raw_text = txt_path.read_text(encoding="utf-8", errors="replace").strip()
        if not raw_text:
            empty_label_files += 1
            continue

        lines = raw_text.splitlines()
        instances = []

        for line_idx, line in enumerate(lines, start=1):
            parts = line.strip().split()
            if not parts:
                continue

            # Class ID check
            try:
                cls_id = int(parts[0])
            except ValueError:
                critical_errors.append(
                    f"[INVALID_CLASS] {txt_path.name}:{line_idx} -> Non-integer class ID '{parts[0]}'"
                )
                continue

            if cls_id not in CLASS_NAMES:
                critical_errors.append(
                    f"[OUT_OF_RANGE_CLASS] {txt_path.name}:{line_idx} -> Class ID {cls_id} not in 0..10"
                )
                continue

            # Coordinate count check
            coord_tokens = parts[1:]
            if len(coord_tokens) < 6 or len(coord_tokens) % 2 != 0:
                critical_errors.append(
                    f"[INVALID_POLYGON_LEN] {txt_path.name}:{line_idx} -> Expected even number of coords >= 6, got {len(coord_tokens)}"
                )
                continue

            try:
                coords = [float(v) for v in coord_tokens]
            except ValueError:
                critical_errors.append(
                    f"[NON_FLOAT_COORD] {txt_path.name}:{line_idx} -> Coordinate parse failure"
                )
                continue

            if any(math.isnan(v) or math.isinf(v) for v in coords):
                critical_errors.append(
                    f"[NAN_INF_COORD] {txt_path.name}:{line_idx} -> Contains NaN or Inf"
                )
                continue

            if any(v < 0.0 or v > 1.0 for v in coords):
                critical_errors.append(
                    f"[OUT_OF_BOUNDS_COORD] {txt_path.name}:{line_idx} -> Coordinates outside [0.0, 1.0]"
                )
                continue

            num_vertices = len(coords) // 2
            area, bbox = polygon_area_and_bbox(coords)

            if area < 1e-6:
                warnings.append(
                    f"[TINY_OR_DEGENERATE_MASK] {txt_path.name}:{line_idx} (class={cls_id}) -> Area={area:.2e} is nearly zero"
                )

            # Coarse 4-point box mask check (hurts mask mAP@[.5:.95])
            if cls_id in COMPLEX_SHAPE_CLASSES and num_vertices <= 4 and area > 0.002:
                warnings.append(
                    f"[COARSE_4PT_MASK] {txt_path.name}:{line_idx} (class={cls_id} {CLASS_NAMES[cls_id]}) -> Only {num_vertices} vertices on medium/large object; refine with SAM for high IoU!"
                )

            class_counts[cls_id] += 1
            vertex_counts_per_class[cls_id].append(num_vertices)
            instances.append((line_idx, cls_id, bbox, area))

        # 3. Intra-image semantic & duplicate checks
        n_inst = len(instances)
        for i in range(n_inst):
            idx_i, cls_i, box_i, _ = instances[i]
            for j in range(i + 1, n_inst):
                idx_j, cls_j, box_j, _ = instances[j]
                iou = bbox_iou(box_i, box_j)

                # Duplicate check
                if iou > 0.85:
                    warnings.append(
                        f"[DUPLICATE_INSTANCE] {txt_path.name} lines {idx_i} & {idx_j} (classes {cls_i}, {cls_j}) have Box IoU={iou:.2f}"
                    )

                # Rider + Vehicle semantic conflict check:
                # Pedestrian (8) overlapping Motorcycle (4) or Bicycle (6)
                pair = {cls_i, cls_j}
                if pair in ({8, 4}, {8, 6}) and iou > 0.35:
                    warnings.append(
                        f"[RIDER_VEHICLE_CONFLICT] {txt_path.name} lines {idx_i} & {idx_j} -> Pedestrian (8) overlaps parked Motorcycle/Bicycle ({pair - {8}}) with IoU={iou:.2f}. Verify if pushing bike (valid) or riding (must merge into class 5 or 7)!"
                    )

                # Pedestrian (8) overlapping Motorcyclist (5) or Cyclist (7)
                if pair in ({8, 5}, {8, 7}) and iou > 0.45:
                    warnings.append(
                        f"[PASSENGER_SPLIT_WARNING] {txt_path.name} lines {idx_i} & {idx_j} -> Pedestrian (8) overlaps Motorcyclist/Cyclist with IoU={iou:.2f}. Remember: all passengers on a bike belong to ONE single Motorcyclist/Cyclist mask!"
                    )

    total_instances = sum(class_counts.values())
    print("=" * 72)
    print("  AIInAction RoboTaxi — Traffic Segmentation Auto-QC & EDA Report")
    print("=" * 72)
    print(f"Dataset Directory   : {data_dir.resolve()}")
    print(f"Total Images        : {len(image_files)}")
    print(f"Total Label Files   : {len(label_files)} (Empty/Background: {empty_label_files})")
    print(f"Total Instances     : {total_instances}")
    print("-" * 72)
    print(f"{'ID':>2} | {'Class Name':<44} | {'Count':>7} | {'Share':>6} | {'Avg Verts':>9}")
    print("-" * 72)
    for cid in range(11):
        cnt = class_counts[cid]
        share = (100.0 * cnt / total_instances) if total_instances > 0 else 0.0
        verts = vertex_counts_per_class[cid]
        avg_v = (sum(verts) / len(verts)) if verts else 0.0
        flag = "  <-- RARE!" if cnt < max(10, total_instances * 0.02) else ""
        print(f"{cid:>2} | {CLASS_NAMES[cid]:<44} | {cnt:>7} | {share:>5.1f}% | {avg_v:>9.1f}{flag}")
    print("-" * 72)
    print(f"CRITICAL ERRORS     : {len(critical_errors)}")
    print(f"QC WARNINGS         : {len(warnings)}")
    print("=" * 72)

    if critical_errors:
        print("\n[!] TOP CRITICAL ERRORS (Must fix before training/zipping):")
        for err in critical_errors[:25]:
            print("  -", err)
        if len(critical_errors) > 25:
            print(f"  ... and {len(critical_errors) - 25} more errors.")

    if warnings:
        print("\n[*] TOP QC WARNINGS (Review to boost mask mAP@[.5:.95]):")
        for w in warnings[:25]:
            print("  -", w)
        if len(warnings) > 25:
            print(f"  ... and {len(warnings) - 25} more warnings.")

    return {
        "total_images": len(image_files),
        "total_labels": len(label_files),
        "empty_labels": empty_label_files,
        "total_instances": total_instances,
        "class_counts": {CLASS_NAMES[k]: class_counts[k] for k in range(11)},
        "critical_errors": critical_errors,
        "warnings": warnings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO-seg 11-Class Auto-QC & EDA Tool")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("./dataset"),
        help="Path to dataset directory containing images/ and labels/",
    )
    parser.add_argument(
        "--fix-missing-txt",
        action="store_true",
        help="Automatically create empty .txt files for images without labels",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="Optional path to save full JSON QC report",
    )
    args = parser.parse_args()

    report = run_qc(args.data_dir, fix_missing_txt=args.fix_missing_txt)
    if args.report_out:
        args.report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved full JSON report to: {args.report_out}")


if __name__ == "__main__":
    main()
