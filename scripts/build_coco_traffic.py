#!/usr/bin/env python3
"""
Convert COCO 2017 (instances_val2017.json / instances_train2017.json) into
11-class YOLO-seg format for AIInAction RoboTaxi Traffic Segmentation.

Features:
- Filters ONLY street/traffic images (containing vehicles or traffic lights).
- Prioritizes rare classes (Bus, Truck, Bicycle, Cyclist, Motorcycle, Traffic light).
- Uses COCO's human-annotated polygon segmentations (high IoU for mAP@[.5:.95]).
- Automatically merges overlapping `person` + `motorcycle` -> `5: Motorcyclist`
  and `person` + `bicycle` -> `7: Cyclist`.
- Filters out tiny masks (< 64 px at 640 scale) to match BTC scoring rules.

Usage:
    python scripts/build_coco_traffic.py \
        --coco-json ./coco/annotations/instances_val2017.json \
        --images-dir ./coco/val2017 \
        --out-dir ./dataset_coco_traffic \
        --max-images 1000
"""

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

try:
    from scripts.geometry_rules import is_rider_on_vehicle, validate_polygon_area_640
except ImportError:
    from geometry_rules import is_rider_on_vehicle, validate_polygon_area_640

# COCO category_id -> Competition class_id
COCO_CAT_TO_COMP: Dict[int, int] = {
    1: 8,   # person -> Pedestrian (merged into 5/7 if riding)
    2: 6,   # bicycle -> Bicycle (or 7: Cyclist if rider)
    3: 0,   # car -> Car
    4: 4,   # motorcycle -> Motorcycle (or 5: Motorcyclist if rider)
    6: 1,   # bus -> Bus
    8: 2,   # truck -> Truck
    10: 10, # traffic light -> Traffic light
    13: 9,  # stop sign -> Sign
}

TRAFFIC_TRIGGER_CATS = {2, 3, 4, 6, 8, 10}


def coco_seg_to_mask(seg, h: int, w: int) -> np.ndarray | None:
    """Rasterize COCO polygon segmentation (list of polygons) to boolean mask."""
    if not isinstance(seg, list) or not seg:
        return None
    mask = np.zeros((h, w), dtype=np.uint8)
    for poly in seg:
        if not isinstance(poly, list) or len(poly) < 6:
            continue
        pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    mb = mask > 0
    return mb if mb.any() else None


def mask_to_yolo_poly(mask: np.ndarray, img_w: int, img_h: int, epsilon_factor: float = 0.002) -> List[float]:
    """Convert boolean mask to normalized YOLO-seg polygon, skipping tiny (<64 px @640) masks."""
    scale_area = float(mask.sum()) * (640.0 * 640.0) / float(img_w * img_h)
    if scale_area < 64.0:
        return []
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 16.0:
        return []
    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, epsilon_factor * peri, True)
    if len(approx) < 3:
        return []
    pts = approx.reshape(-1, 2)
    coords: List[float] = []
    for x, y in pts:
        coords.append(min(1.0, max(0.0, float(x) / img_w)))
        coords.append(min(1.0, max(0.0, float(y) / img_h)))
    return coords


def overlap_min_ratio(m1: np.ndarray, m2: np.ndarray) -> float:
    inter = int(np.logical_and(m1, m2).sum())
    if inter == 0:
        return 0.0
    return inter / float(min(int(m1.sum()), int(m2.sum())))


def build_coco_traffic(coco_json: Path, images_dir: Path, out_dir: Path, max_images: int) -> None:
    data = json.loads(coco_json.read_text(encoding="utf-8"))
    images_by_id = {im["id"]: im for im in data["images"]}
    anns_by_img: Dict[int, List[dict]] = defaultdict(list)
    for ann in data["annotations"]:
        if ann.get("iscrowd", 0) == 1:
            continue
        if ann["category_id"] in COCO_CAT_TO_COMP:
            anns_by_img[ann["image_id"]].append(ann)

    # Score images so rare classes (Bicycle=2, Bus=6, Motorcycle=4, Truck=8, TrafficLight=10) come first
    candidates: List[Tuple[int, int]] = []
    for img_id, anns in anns_by_img.items():
        cats = {a["category_id"] for a in anns}
        if not (cats & TRAFFIC_TRIGGER_CATS):
            continue
        # Require at least 2 traffic instances to avoid indoor toy/photo false positives
        if len(anns) < 2:
            continue
        rare_score = (
            (10 if 2 in cats else 0)
            + (8 if 6 in cats else 0)
            + (6 if 4 in cats else 0)
            + (5 if 8 in cats else 0)
            + (4 if 10 in cats else 0)
            + min(5, len(anns))
        )
        candidates.append((rare_score, img_id))

    candidates.sort(key=lambda x: x[0], reverse=True)
    selected = candidates[:max_images]

    out_images = out_dir / "images"
    out_labels = out_dir / "labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    written = 0
    for _, img_id in selected:
        info = images_by_id[img_id]
        fname = info["file_name"]
        src_img = images_dir / fname
        if not src_img.exists():
            continue
        w, h = int(info["width"]), int(info["height"])

        peds: List[np.ndarray] = []
        two_wheelers: List[Tuple[int, np.ndarray]] = []
        final_masks: List[Tuple[int, np.ndarray]] = []

        for ann in anns_by_img[img_id]:
            c_comp = COCO_CAT_TO_COMP[ann["category_id"]]
            mb = coco_seg_to_mask(ann.get("segmentation"), h, w)
            if mb is None:
                continue
            if c_comp == 8:
                peds.append(mb)
            elif c_comp in (4, 6):
                two_wheelers.append((c_comp, mb))
            else:
                final_masks.append((c_comp, mb))

        # Merge person + motorcycle -> 5: Motorcyclist, person + bicycle -> 7: Cyclist
        used_peds = set()
        for v_cls, v_mask in two_wheelers:
            merged = v_mask.copy()
            has_rider = False
            for p_idx, p_mask in enumerate(peds):
                if p_idx in used_peds:
                    continue
                if is_rider_on_vehicle(p_mask, v_mask):
                    merged = np.logical_or(merged, p_mask)
                    used_peds.add(p_idx)
                    has_rider = True
            final_masks.append(((5 if v_cls == 4 else 7) if has_rider else v_cls, merged))

        for p_idx, p_mask in enumerate(peds):
            if p_idx not in used_peds:
                final_masks.append((8, p_mask))

        lines = []
        for cid, mb in final_masks:
            poly = mask_to_yolo_poly(mb, w, h)
            if len(poly) >= 6:
                lines.append(f"{cid} " + " ".join(f"{v:.6f}" for v in poly))

        if not lines:
            continue

        out_name = f"coco_{fname}"
        shutil.copy2(src_img, out_images / out_name)
        (out_labels / f"coco_{Path(fname).stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        written += 1

    print(f"Converted {written} COCO traffic images -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 11-class YOLO-seg traffic subset from COCO 2017")
    parser.add_argument("--coco-json", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-images", type=int, default=1000)
    args = parser.parse_args()
    build_coco_traffic(args.coco_json, args.images_dir, args.out_dir, args.max_images)


if __name__ == "__main__":
    main()
