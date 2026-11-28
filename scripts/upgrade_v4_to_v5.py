#!/usr/bin/env python3
"""
Upgrade du_lieu_v4 -> du_lieu_v5:
1. Strip sub-64px (@640) tiny polygons that BTC scoring ignores.
2. Back-fill missing 9: Sign (road/direction/construction signs) and 10: Traffic light
   on COCO & VN images using a trained model (e.g. ket_qua_v4/best.pt) and/or YOLO-World + SAM2
   so COCO images do not poison Sign as background.
3. Disambiguate pickup trucks & 9-15 seat vans (2: Truck -> 0: Car) and add
   semi-trailers / rickshaws / construction vehicles (3: Other vehicle).
4. Clip sign poles on class 9 masks.
"""

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

try:
    from scripts.geometry_rules import clip_sign_pole, validate_polygon_area_640
except ImportError:
    from geometry_rules import clip_sign_pole, validate_polygon_area_640

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

PROMPT_TO_CLASS_ID: Dict[str, int] = {
    # 0: Car (includes pickup trucks, 9-15 seat vans, minivans, ambulance vans)
    "pickup truck": 0,
    "minivan": 0,
    "passenger van": 0,
    "ambulance van": 0,
    # 3: Other vehicle (ba gác, xích lô, xe lam, xe công trình, rơ-moóc, sơ-mi rơ-moóc)
    "auto rickshaw": 3,
    "tricycle": 3,
    "cyclo pedicab": 3,
    "semi-trailer": 3,
    "cargo trailer": 3,
    "excavator": 3,
    "bulldozer": 3,
    "road roller": 3,
    "tractor": 3,
    "forklift": 3,
    # 9: Sign (biển báo, biển chỉ dẫn, biển công trường)
    "traffic sign": 9,
    "road direction sign board": 9,
    "street sign": 9,
    "construction warning sign": 9,
    # 10: Traffic light (cả hộp đèn tín hiệu)
    "traffic light box": 10,
}


def _mask_to_yolo_poly(mask: np.ndarray, w: int, h: int, epsilon_factor: float = 0.002) -> List[float]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 12.0:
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


def _rasterize_line(line: str, w: int, h: int) -> Tuple[int, np.ndarray, List[float]] | None:
    parts = line.strip().split()
    if len(parts) < 7:
        return None
    cid = int(parts[0])
    coords = [float(v) for v in parts[1:]]
    if not validate_polygon_area_640(coords):
        return None
    pts = np.array(
        [[int(coords[i] * w), int(coords[i + 1] * h)] for i in range(0, len(coords), 2)],
        dtype=np.int32,
    )
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(m, [pts], 1)
    mb = m > 0
    if not mb.any():
        return None
    return cid, mb, coords


def merge_backfill_instances(
    existing_lines: List[str],
    backfill_items: List[Tuple[int, np.ndarray, float]],
    img_w: int,
    img_h: int,
) -> List[str]:
    """
    Merge new backfill masks into `existing_lines`:
    - Relabels existing class 2 (Truck) -> 0 (Car) when a high-confidence pickup/van (class 0)
      overlaps with IoU >= 0.70.
    - Appends new Sign(9), Traffic light(10), or Other vehicle(3) masks only if they do not
      collide with existing masks (IoU < 0.30 and containment < 0.50).
    """
    parsed: List[Tuple[int, np.ndarray, str]] = []
    for line in existing_lines:
        item = _rasterize_line(line, img_w, img_h)
        if item is None:
            continue
        cid, mb, coords = item
        if cid == 9:
            mb = clip_sign_pole(mb)
            new_poly = _mask_to_yolo_poly(mb, img_w, img_h)
            if not validate_polygon_area_640(new_poly):
                continue
            line = f"{cid} " + " ".join(f"{v:.6f}" for v in new_poly)
        parsed.append((cid, mb, line))

    for b_cls, b_mask, b_score in backfill_items:
        if b_mask.shape != (img_h, img_w):
            b_mask = cv2.resize(b_mask.astype(np.uint8), (img_w, img_h), interpolation=cv2.INTER_NEAREST) > 0
        if b_cls == 9:
            b_mask = clip_sign_pole(b_mask)
        b_area = int(b_mask.sum())
        if b_area == 0:
            continue

        # Case 1: Relabel COCO pickup/van wrongly marked as 2: Truck -> 0: Car
        if b_cls == 0 and b_score >= 0.45:
            for idx, (e_cls, e_mask, e_line) in enumerate(parsed):
                if e_cls != 2:
                    continue
                inter = int(np.logical_and(b_mask, e_mask).sum())
                if inter == 0:
                    continue
                union = b_area + int(e_mask.sum()) - inter
                if union > 0 and (inter / union) >= 0.70:
                    parts = e_line.split()
                    parts[0] = "0"
                    parsed[idx] = (0, e_mask, " ".join(parts))
            continue

        # Case 2: Add non-overlapping missing objects (e.g. Sign=9, Traffic light=10, Other vehicle=3)
        max_iou = 0.0
        max_contain = 0.0
        for _, e_mask, _ in parsed:
            inter = int(np.logical_and(b_mask, e_mask).sum())
            if inter == 0:
                continue
            e_area = int(e_mask.sum())
            union = b_area + e_area - inter
            if union > 0:
                max_iou = max(max_iou, inter / union)
            max_contain = max(max_contain, inter / min(b_area, e_area))

        if max_iou < 0.30 and max_contain < 0.50:
            poly = _mask_to_yolo_poly(b_mask, img_w, img_h)
            if validate_polygon_area_640(poly):
                new_line = f"{b_cls} " + " ".join(f"{v:.6f}" for v in poly)
                parsed.append((b_cls, b_mask, new_line))

    return [x[2] for x in parsed]


def run_upgrade(
    data_dir: Path,
    sign_model_path: Path | None = None,
    run_world_backfill: bool = False,
    conf: float = 0.35,
) -> None:
    from ultralytics import SAM, YOLO, YOLOWorld

    images_dir = data_dir / "images"
    labels_dir = data_dir / "labels"
    sign_model = YOLO(str(sign_model_path)) if sign_model_path and sign_model_path.exists() else None
    yw_model = None
    sam_model = None

    if run_world_backfill:
        yw_model = YOLOWorld("yolov8x-worldv2.pt")
        prompt_list = list(PROMPT_TO_CLASS_ID.keys())
        yw_model.set_classes(prompt_list)
        sam_model = SAM("sam2_b.pt")

    image_paths = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    print(f"Upgrading {len(image_paths)} images in {data_dir} -> v5...")

    for idx, img_path in enumerate(image_paths, start=1):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        txt_path = labels_dir / f"{img_path.stem}.txt"
        existing = txt_path.read_text(encoding="utf-8", errors="replace").splitlines() if txt_path.exists() else []

        backfill_items: List[Tuple[int, np.ndarray, float]] = []

        # 1. Use v4 best.pt to fill missing Sign(9) and Traffic light(10) on COCO images
        if sign_model is not None and img_path.name.startswith("coco_"):
            res = sign_model.predict(img, conf=conf, verbose=False)[0]
            if res.masks is not None and res.boxes is not None:
                for m_raw, c_id, c_score in zip(
                    res.masks.data.cpu().numpy(),
                    res.boxes.cls.cpu().numpy().astype(int),
                    res.boxes.conf.cpu().numpy(),
                ):
                    if c_id in (9, 10):
                        mb = cv2.resize(m_raw, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
                        backfill_items.append((int(c_id), mb, float(c_score)))

        # 2. Use YOLO-World + SAM2 for pickup/van disambiguation, Other vehicle(3), and extra Sign(9)
        if yw_model is not None and sam_model is not None:
            yw_res = yw_model.predict(img, conf=0.30, verbose=False)[0]
            if yw_res.boxes is not None and len(yw_res.boxes) > 0:
                boxes = yw_res.boxes.xyxy.cpu().numpy().tolist()
                cls_indices = yw_res.boxes.cls.cpu().numpy().astype(int)
                scores = yw_res.boxes.conf.cpu().numpy()
                prompt_list = list(PROMPT_TO_CLASS_ID.keys())

                sam_res = sam_model.predict(img, bboxes=boxes, verbose=False)[0]
                if sam_res.masks is not None:
                    for sm, p_idx, sc in zip(sam_res.masks.data.cpu().numpy(), cls_indices, scores):
                        target_cls = PROMPT_TO_CLASS_ID[prompt_list[p_idx]]
                        backfill_items.append((target_cls, sm > 0.5, float(sc)))

        merged = merge_backfill_instances(existing, backfill_items, w, h)
        txt_path.write_text("\n".join(merged), encoding="utf-8")

        if idx % 250 == 0 or idx == len(image_paths):
            print(f"  [{idx}/{len(image_paths)}] Upgraded {img_path.name} ({len(merged)} instances)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Upgrade du_lieu_v4 -> du_lieu_v5")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--sign-model", type=Path, default=None, help="Path to v4 best.pt to backfill Sign/Traffic light")
    parser.add_argument("--run-world-backfill", action="store_true", help="Run YOLOWorld + SAM2 backfill")
    parser.add_argument("--conf", type=float, default=0.35)
    args = parser.parse_args()
    run_upgrade(args.data_dir, sign_model_path=args.sign_model, run_world_backfill=args.run_world_backfill, conf=args.conf)


if __name__ == "__main__":
    main()
