#!/usr/bin/env python3
"""
Auto Pre-label & Box-to-Polygon (SAM) Pipeline for Vietnamese Street Images.

Purpose:
1. Takes raw Vietnamese street images (and optional existing YOLO bbox labels, e.g. from
   Vietnamese Traffic Sign datasets where all classes map to `9: Sign`).
2. Runs a strong pretrained segmentation model (e.g. `yolo11x-seg.pt`) to generate
   high-precision polygon masks for: Car, Bus, Truck, Motorcycle, Bicycle, Pedestrian, Traffic light.
3. Automatically merges overlapping `person` + `motorcycle` -> `5: Motorcyclist`
   and `person` + `bicycle` -> `7: Cyclist` using mask IoU/containment.
4. Optionally runs SAM (`sam2_b.pt`) on existing bounding boxes (e.g. `9: Sign`) to
   convert 4-coord boxes into tight polygon masks for `mask mAP@[.5:.95]`.

Usage (on Google Colab with T4 GPU):
    python scripts/auto_prelabel_vn.py \
        --images-dir ./data_raw/vn_signs/images \
        --bbox-labels-dir ./data_raw/vn_signs/labels \
        --bbox-target-class 9 \
        --out-dir ./dataset_prelabeled \
        --max-images 1500
"""

import argparse
import shutil
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# COCO class ID -> Competition 11-class ID (preliminary mapping before rider merge)
COCO_TO_COMP = {
    0: 8,   # person -> Pedestrian (will merge with 4/6 if riding)
    1: 6,   # bicycle -> Bicycle (will become 7: Cyclist if rider present)
    2: 0,   # car -> Car
    3: 4,   # motorcycle -> Motorcycle (will become 5: Motorcyclist if rider present)
    5: 1,   # bus -> Bus
    7: 2,   # truck -> Truck
    9: 10,  # traffic light -> Traffic light
}


def mask_to_polygon(mask: np.ndarray, min_area_px: float = 64.0, epsilon_factor: float = 0.002) -> List[float]:
    """Convert binary mask (H, W) to normalized YOLO-seg polygon [x1, y1, x2, y2, ...]."""
    h, w = mask.shape[:2]
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < min_area_px:
        return []
    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, epsilon_factor * peri, True)
    if len(approx) < 3:
        return []
    pts = approx.reshape(-1, 2)
    coords: List[float] = []
    for x, y in pts:
        coords.append(min(1.0, max(0.0, float(x) / w)))
        coords.append(min(1.0, max(0.0, float(y) / h)))
    return coords


def mask_overlap_ratio(m1: np.ndarray, m2: np.ndarray) -> float:
    """Intersection over min(area1, area2) to detect rider sitting on a vehicle."""
    inter = np.logical_and(m1, m2).sum()
    if inter == 0:
        return 0.0
    min_area = min(m1.sum(), m2.sum())
    return float(inter) / float(min_area) if min_area > 0 else 0.0


def load_yolo_boxes(txt_path: Path, img_w: int, img_h: int) -> List[List[float]]:
    """Load YOLO bbox format (cls cx cy w h) -> pixel [x1, y1, x2, y2]."""
    if not txt_path.exists():
        return []
    boxes = []
    for line in txt_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cx, cy, bw, bh = map(float, parts[1:5])
        x1 = max(0.0, (cx - bw / 2.0) * img_w)
        y1 = max(0.0, (cy - bh / 2.0) * img_h)
        x2 = min(float(img_w), (cx + bw / 2.0) * img_w)
        y2 = min(float(img_h), (cy + bh / 2.0) * img_h)
        if x2 - x1 >= 6 and y2 - y1 >= 6:
            boxes.append([x1, y1, x2, y2])
    return boxes


def deduplicate_masks(
    items: List[Tuple[int, np.ndarray, float]],
    iou_thr: float = 0.70,
    contain_thr: float = 0.85,
) -> List[Tuple[int, np.ndarray]]:
    """Class-agnostic Mask NMS + nested duplicate suppression (e.g. Motorcycle inside Motorcyclist)."""
    sorted_items = sorted(items, key=lambda x: x[2], reverse=True)
    kept: List[Tuple[int, np.ndarray, int]] = []  # (cls_id, mask, area)

    for cls_id, mask, _ in sorted_items:
        area = int(mask.sum())
        if area == 0:
            continue
        drop = False
        for k_cls, k_mask, k_area in kept:
            inter = int(np.logical_and(mask, k_mask).sum())
            if inter == 0:
                continue
            union = area + k_area - inter
            iou = inter / union if union > 0 else 0.0
            contain = inter / min(area, k_area)

            if iou > iou_thr:
                drop = True
                break
            if cls_id == k_cls and contain > contain_thr:
                drop = True
                break
            if {cls_id, k_cls} in ({4, 5}, {6, 7}) and contain > 0.80:
                drop = True
                break
        if not drop:
            kept.append((cls_id, mask, area))

    return [(c, m) for c, m, _ in kept]


def process_dataset(
    images_dir: Path,
    out_dir: Path,
    bbox_labels_dir: Path | None,
    bbox_target_class: int,
    seg_model_name: str,
    sam_model_name: str | None,
    max_images: int,
    conf: float,
) -> None:
    from ultralytics import SAM, YOLO

    out_images = out_dir / "images"
    out_labels = out_dir / "labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    seg_model = YOLO(seg_model_name)
    sam_model = SAM(sam_model_name) if sam_model_name else None

    image_paths = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )[:max_images]

    print(f"Processing {len(image_paths)} images -> {out_dir}")
    for idx, img_path in enumerate(image_paths, start=1):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        # 1. Run pretrained YOLO-seg at lower conf (0.15) to catch occluded 2-wheelers under raincoats
        low_conf = min(conf, 0.15)
        res = seg_model.predict(img, conf=low_conf, verbose=False)[0]
        pedestrians: List[Tuple[int, np.ndarray, float]] = []
        vehicles_2w: List[Tuple[int, np.ndarray, float]] = []  # cls 4 (moto) or 6 (bike)
        raw_items: List[Tuple[int, np.ndarray, float]] = []

        if res.masks is not None and res.boxes is not None:
            masks_data = res.masks.data.cpu().numpy()
            cls_ids = res.boxes.cls.cpu().numpy().astype(int)
            confs = res.boxes.conf.cpu().numpy()
            for m_raw, c_coco, c_score in zip(masks_data, cls_ids, confs):
                if c_coco not in COCO_TO_COMP:
                    continue
                c_comp = COCO_TO_COMP[c_coco]
                score = float(c_score)
                # Keep 2-wheelers & traffic lights at lower threshold; others at `conf`
                min_req = 0.15 if c_comp in (4, 6, 10) else conf
                if score < min_req:
                    continue
                m_bin = cv2.resize(m_raw, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
                if c_comp == 8:
                    pedestrians.append((c_comp, m_bin, score))
                elif c_comp in (4, 6):
                    vehicles_2w.append((c_comp, m_bin, score))
                else:
                    raw_items.append((c_comp, m_bin, score))

        # Merge overlapping Pedestrian (8) + Motorcycle (4) -> Motorcyclist (5)
        # or Pedestrian (8) + Bicycle (6) -> Cyclist (7)
        used_peds = set()
        kernel = np.ones((35, 15), np.uint8)
        for v_cls, v_mask, v_score in vehicles_2w:
            merged_mask = v_mask.copy()
            has_rider = False
            best_score = v_score
            v_dilated = cv2.dilate(v_mask.astype(np.uint8), kernel, iterations=1) > 0
            for p_idx, (_, p_mask, p_score) in enumerate(pedestrians):
                if p_idx in used_peds:
                    continue
                if mask_overlap_ratio(v_dilated, p_mask) > 0.10:
                    merged_mask = np.logical_or(merged_mask, p_mask)
                    used_peds.add(p_idx)
                    has_rider = True
                    best_score = max(best_score, p_score) + 0.1  # prioritize merged riders
            target_cls = (5 if v_cls == 4 else 7) if has_rider else v_cls
            raw_items.append((target_cls, merged_mask, best_score))

        for p_idx, (p_cls, p_mask, p_score) in enumerate(pedestrians):
            if p_idx not in used_peds:
                raw_items.append((p_cls, p_mask, p_score))

        # 2. Convert existing bbox labels (e.g., Sign = 9) via SAM if provided
        if bbox_labels_dir is not None:
            txt_in = bbox_labels_dir / f"{img_path.stem}.txt"
            boxes = load_yolo_boxes(txt_in, w, h)
            if boxes:
                if sam_model is not None:
                    sam_res = sam_model.predict(img, bboxes=boxes, verbose=False)[0]
                    if sam_res.masks is not None:
                        for sm in sam_res.masks.data.cpu().numpy():
                            raw_items.append((bbox_target_class, sm > 0.5, 1.0))
                else:
                    for x1, y1, x2, y2 in boxes:
                        box_mask = np.zeros((h, w), dtype=bool)
                        box_mask[int(y1):int(y2), int(x1):int(x2)] = True
                        raw_items.append((bbox_target_class, box_mask, 1.0))

        # 3. Mask-level NMS & nested duplicate suppression, then write YOLO-seg .txt
        final_items = deduplicate_masks(raw_items)
        lines = []
        for cls_id, m_bin in final_items:
            poly = mask_to_polygon(m_bin)
            if len(poly) >= 6:
                coord_str = " ".join(f"{v:.6f}" for v in poly)
                lines.append(f"{cls_id} {coord_str}")

        shutil.copy2(img_path, out_images / img_path.name)
        (out_labels / f"{img_path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")

        if idx % 100 == 0 or idx == len(image_paths):
            print(f"  [{idx}/{len(image_paths)}] Processed {img_path.name} ({len(lines)} instances)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto pre-label VN traffic images to 11-class YOLO-seg")
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--bbox-labels-dir", type=Path, default=None)
    parser.add_argument("--bbox-target-class", type=int, default=9, help="Target class ID for bbox_labels_dir (default: 9=Sign)")
    parser.add_argument("--seg-model", type=str, default="yolo11x-seg.pt")
    parser.add_argument("--sam-model", type=str, default="sam2_b.pt", help="Set 'none' to skip SAM")
    parser.add_argument("--max-images", type=int, default=1500)
    parser.add_argument("--conf", type=float, default=0.35)
    args = parser.parse_args()

    sam_name = None if not args.sam_model or args.sam_model.lower() == "none" else args.sam_model
    process_dataset(
        images_dir=args.images_dir,
        out_dir=args.out_dir,
        bbox_labels_dir=args.bbox_labels_dir,
        bbox_target_class=args.bbox_target_class,
        seg_model_name=args.seg_model,
        sam_model_name=sam_name,
        max_images=args.max_images,
        conf=args.conf,
    )


if __name__ == "__main__":
    main()
