#!/usr/bin/env python3
"""
Clean duplicate/overlapping masks in a merged YOLO-seg dataset (in-place or to a new directory).
Specifically removes:
1. Class 3 (Other vehicle) predictions from YOLO-World that overlap (IoU > 0.50) with
   existing Car(0), Bus(1), Truck(2), Motorcycle(4), Motorcyclist(5), Bicycle(6), Cyclist(7),
   or duplicate Class 3(3) masks.
2. Any duplicate instances (Mask IoU > 0.70) across any classes (keeping non-3 classes and
   higher-priority classes first).
3. Pedestrian(8) masks that are >75% inside a Motorcyclist(5)/Cyclist(7) mask.
"""

import argparse
from pathlib import Path
import cv2
import numpy as np


def clean_labels(labels_dir: Path, size: int = 160) -> int:
    removed_total = 0
    txt_files = sorted(p for p in labels_dir.glob("*.txt") if p.name != "classes.txt")

    for txt in txt_files:
        lines = [l.strip() for l in txt.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
        if len(lines) < 2:
            continue

        parsed = []
        for l in lines:
            parts = l.split()
            if len(parts) < 7:
                continue
            cid = int(parts[0])
            coords = [float(x) for x in parts[1:]]
            pts = np.array(
                [[int(coords[i] * size), int(coords[i + 1] * size)] for i in range(0, len(coords), 2)],
                dtype=np.int32,
            )
            m = np.zeros((size, size), dtype=np.uint8)
            cv2.fillPoly(m, [pts], 1)
            mb = m > 0
            area = int(mb.sum())
            if area == 0:
                continue
            # Priority: keep ground-truth/specific classes (0,1,2,5,7,9,10) over YOLO-World Other vehicle (3)
            if cid == 3:
                prio = 0
            elif cid in (4, 6):
                prio = 1
            elif cid in (5, 7, 9):
                prio = 3
            else:
                prio = 2
            parsed.append((prio, area, cid, mb, l))

        parsed.sort(key=lambda x: (x[0], x[1]), reverse=True)
        kept = []
        for prio, area, cid, mb, raw_line in parsed:
            drop = False
            for _, k_area, k_cid, k_mb, _ in kept:
                inter = int(np.logical_and(mb, k_mb).sum())
                if inter == 0:
                    continue
                iou = inter / (area + k_area - inter)
                contain = inter / min(area, k_area)

                # Drop duplicate masks
                if iou > 0.70:
                    drop = True
                    break
                # Drop YOLO-World Other vehicle (3) if it overlaps any vehicle >= 0.50
                if cid == 3 and k_cid in (0, 1, 2, 3, 4, 5, 6, 7) and iou > 0.50:
                    drop = True
                    break
                # Drop Pedestrian (8) mostly inside Motorcyclist (5) / Cyclist (7)
                if cid == 8 and k_cid in (5, 7) and contain > 0.75:
                    drop = True
                    break
                # Drop same-class nested duplicates
                if cid == k_cid and contain > 0.85:
                    drop = True
                    break
            if drop:
                removed_total += 1
            else:
                kept.append((prio, area, cid, mb, raw_line))

        txt.write_text("\n".join(x[4] for x in kept), encoding="utf-8")

    return removed_total


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean overlapping/duplicate YOLO-seg labels")
    parser.add_argument("--labels-dir", type=Path, required=True)
    args = parser.parse_args()
    removed = clean_labels(args.labels_dir)
    print(f"Cleaned {args.labels_dir}: removed {removed} overlapping/duplicate masks.")


if __name__ == "__main__":
    main()
