"""Geometry and BTC 11-class semantic rules for Traffic Instance Segmentation."""

from typing import List, Tuple
import cv2
import numpy as np


def _mask_bbox(mask: np.ndarray) -> Tuple[int, int, int, int] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def is_rider_on_vehicle(ped_mask: np.ndarray, veh_mask: np.ndarray) -> bool:
    """
    Return True only if `ped_mask` is sitting ON `veh_mask` (Motorcyclist/Cyclist),
    and False if the pedestrian is standing/walking beside or pushing the bike.
    """
    p_box = _mask_bbox(ped_mask)
    v_box = _mask_bbox(veh_mask)
    if p_box is None or v_box is None:
        return False

    px1, py1, px2, py2 = p_box
    vx1, vy1, vx2, vy2 = v_box
    vw = max(1, vx2 - vx1)
    vh = max(1, vy2 - vy1)

    pcx = 0.5 * (px1 + px2)
    vcx = 0.5 * (vx1 + vx2)

    # 1. Horizontal center alignment (pushing pedestrian stands to the side)
    if abs(pcx - vcx) > 0.45 * vw:
        return False

    # 2. Vertical riding posture: rider head/torso is above vehicle bottom and feet don't extend far below tires
    if py1 >= vy2 or py2 > vy2 + 0.08 * vh:
        return False

    # 3. Dilate vehicle upward slightly to catch seated torso above the seat
    up_pad = max(15, int(0.35 * vh))
    kernel = np.ones((up_pad, 5), np.uint8)
    v_dilated = cv2.dilate(veh_mask.astype(np.uint8), kernel, iterations=1) > 0

    inter = int(np.logical_and(v_dilated, ped_mask).sum())
    min_area = min(int(ped_mask.sum()), int(veh_mask.sum()))
    if min_area == 0:
        return False
    return (inter / float(min_area)) >= 0.18


def clip_sign_pole(sign_mask: np.ndarray) -> np.ndarray:
    """
    Remove thin vertical pole tails at the bottom of a Sign(9) mask so only the sign face remains.
    BTC rule: 'Chỉ phủ mặt biển, không phủ cột.'
    """
    if not sign_mask.any():
        return sign_mask
    row_widths = sign_mask.sum(axis=1)
    max_w = int(row_widths.max())
    if max_w < 8:
        return sign_mask

    face_rows = np.where(row_widths >= 0.25 * max_w)[0]
    if len(face_rows) == 0:
        return sign_mask

    face_bottom = int(face_rows[-1])
    out = sign_mask.copy()
    for y in range(face_bottom + 1, sign_mask.shape[0]):
        if row_widths[y] < 0.20 * max_w:
            out[y, :] = False
    return out


def validate_polygon_area_640(coords: List[float]) -> bool:
    """Return True if normalized polygon area scaled to 640x640 is >= 64.0 px^2."""
    if len(coords) < 6 or len(coords) % 2 != 0:
        return False
    xs = coords[0::2]
    ys = coords[1::2]
    n = len(xs)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += xs[i] * ys[j] - xs[j] * ys[i]
    area_640 = abs(area) * 0.5 * 640.0 * 640.0
    return area_640 >= 64.0
