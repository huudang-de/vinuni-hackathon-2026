# Dataset v5 High-Coverage & Semantic-Aligned Upgrade Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade the training dataset pipeline from `du_lieu_v4.zip` (`51.37` Public LB) to `du_lieu_v5.zip` by enforcing BTC's exact 11-class semantic rules, eliminating cross-dataset partial-label poisoning (especially on `9: Sign` at `6.49` AP@50), and expanding authoritative public dataset coverage for weak classes (`3: Other vehicle`, `6: Bicycle`, `4: Motorcycle`, `2: Truck`, `10: Traffic light`).

**Architecture:** A modular 4-stage data synthesis and curation pipeline in Python (`scripts/`) orchestrated by a 1-click Colab notebook (`notebooks/build_master_dataset_colab.ipynb`). Stage 1 refines rider-vs-pedestrian geometry (`đang đỗ hoặc đang dắt` vs sitting rider); Stage 2 curates authoritative public sources (COCO 2017 Traffic + Vietnamese Traffic Signs + Open-Vocabulary/SAM2 curation for `Other vehicle`, `Sign`, and `Traffic light`) while back-filling missing class annotations across all images so no class is trained as false background; Stage 3 resolves semantic class traps (pickup/van `0: Car` vs `2: Truck`, tractor `2: Truck` vs semi-trailer `3: Other vehicle`, sign face without pole `9: Sign`, full signal box `10: Traffic light`); Stage 4 balances class distribution and validates via `scripts/qc_check.py`.

**Tech Stack:** Python 3.12+, Ultralytics `8.4.214` (`yolo26n-seg`, `yolo11x-seg`, `yolov8x-worldv2`, `sam2_b`), OpenCV, NumPy, Pytest.

**Spec:** `docs/02_ANNOTATION_RULES.md` and `docs/05_SUBMISSION_AND_REPORT.md`

## Global Constraints

- `MODEL_ALLOWED = ['yolo26n-seg']`, `IMGSZ = 640`, `TEAM_ID = 12` (fixed seed for train/val split and training reproducibility).
- `CLASSES = ['Car', 'Bus', 'Truck', 'Other vehicle', 'Motorcycle', 'Motorcyclist', 'Bicycle', 'Cyclist', 'Pedestrian', 'Sign', 'Traffic light']` (IDs `0..10` in exact order).
- `MIN_GT_AREA_PX = 64.0` at `640x640` scale (all polygons with scaled area `< 64.0` px² must be stripped before training).
- `MIN_GT_PER_CLASS = 10` per split (`train` and `val`), `MIN_TRAIN_INSTANCES = 100`, `MAX_IMBALANCE_RATIO = 30`.
- `0 = Car`: Sedan, SUV, minivan, xe 7 chỗ, bán tải (pickup truck), taxi, xe điện du lịch, xe cứu thương dạng van, xe 9–15 chỗ.
- `1 = Bus`: Xe buýt, xe khách từ 16 chỗ trở lên (xe 9–15 chỗ thuộc `0 = Car`).
- `2 = Truck`: Xe tải các cỡ, xe ben, xe bồn, xe cứu hỏa, đầu kéo (chỉ phần cabin và thân đầu kéo).
- `3 = Other vehicle`: Ba gác máy, xích lô, xe lam, xe công trình, xe máy cày, rơ-moóc và sơ-mi rơ-moóc, mọi phương tiện không thuộc lớp khác.
- `4 = Motorcycle` / `6 = Bicycle`: Không có người ngồi (đang đỗ hoặc đang dắt).
- `5 = Motorcyclist` / `7 = Cyclist`: Có ít nhất một người ngồi — một instance duy nhất phủ cả xe và mọi người trên xe.
- `8 = Pedestrian`: Mọi người không ngồi trên phương tiện: đi bộ, đứng, ngồi, trẻ em, người dắt xe.
- `9 = Sign`: Biển báo hiệu đường bộ, biển chỉ dẫn, biển công trường. Chỉ phủ mặt biển, không phủ cột.
- `10 = Traffic light`: Cả hộp đèn tín hiệu (xe cộ, người đi bộ), không chỉ bóng đang sáng.

## Review Focus

1. **Pedestrian pushing or standing beside a bike (`đang dắt` / `đang đỗ`):** A pedestrian whose bounding-box horizontal center is offset from the bike or whose feet stand on the ground beside the bike must stay `8: Pedestrian` + `4: Motorcycle` / `6: Bicycle`, never merged into `5: Motorcyclist` / `7: Cyclist`.
2. **Unlabeled traffic signs in COCO street images (Partial-Label Poisoning):** COCO only annotates `stop sign` (category 13); any COCO street image merged into training must be back-filled with detected `9: Sign` (road signs, direction signs, construction signs) so the model does not learn `Sign = background`.
3. **Pickup trucks, 9–15 seat vans, and semi-trailers in COCO/YOLO predictions:** COCO `truck` annotations that match pickup/van aspect & size or YOLO-World `pickup truck / van / minivan / ambulance` must map to `0: Car`, while `semi-trailer / trailer` must map to `3: Other vehicle` (separate from `2: Truck` tractor cabin).
4. **Sign pole inclusion (`9: Sign`) and single-bulb cropping (`10: Traffic light`):** Polygon masks for `9: Sign` with vertical thin pole tails at the bottom must have the pole tail clipped to the sign face, and `10: Traffic light` must cover the full housing box rather than a single glowing bulb.
5. **Under-represented rare classes (`3: Other vehicle`, `6: Bicycle`, `7: Cyclist`):** Images containing clean instances of classes `3`, `6`, `7` must be oversampled (with unique filename prefixes so train/val leakage detection in `train_and_export.ipynb` is respected or applied only after train/val split) so each rare class has at least `350–600` effective training instances.

---

### Task 1: Precision Rider-vs-Pushing-Pedestrian Geometry & Pole-Clipping Utilities

**Files:**
- Create: `scripts/geometry_rules.py`
- Create: `tests/test_geometry_rules.py`

**Interfaces:**
- Produces:
  - `is_rider_on_vehicle(ped_mask: np.ndarray, veh_mask: np.ndarray) -> bool`
  - `clip_sign_pole(sign_mask: np.ndarray) -> np.ndarray`
  - `validate_polygon_area_640(coords: list[float]) -> bool`

- [ ] **Step 1: Write the failing unit tests in `tests/test_geometry_rules.py`**

```python
import numpy as np
from scripts.geometry_rules import (
    clip_sign_pole,
    is_rider_on_vehicle,
    validate_polygon_area_640,
)


def test_seated_rider_merges_but_side_pedestrian_pushing_does_not():
    h, w = 200, 200
    veh = np.zeros((h, w), dtype=bool)
    veh[110:170, 80:120] = True  # motorcycle body

    # Seated rider: horizontally centered over bike, torso above/overlapping seat
    seated_ped = np.zeros((h, w), dtype=bool)
    seated_ped[60:145, 85:115] = True
    assert is_rider_on_vehicle(seated_ped, veh) is True

    # Pedestrian pushing bike from the side: horizontally offset and standing as low as tires
    pushing_ped = np.zeros((h, w), dtype=bool)
    pushing_ped[70:175, 45:78] = True
    assert is_rider_on_vehicle(pushing_ped, veh) is False


def test_clip_sign_pole_removes_thin_bottom_pole():
    mask = np.zeros((100, 100), dtype=bool)
    mask[10:50, 30:70] = True  # 40x40 sign face
    mask[50:95, 48:52] = True  # 4px wide pole at bottom
    clipped = clip_sign_pole(mask)
    assert clipped[10:50, 30:70].all()
    assert not clipped[55:95, 48:52].any()


def test_validate_polygon_area_640_filters_sub_64px():
    # 10x10 box at 640x640 -> area = 100 >= 64 -> True
    big = [0.0, 0.0, 10 / 640, 0.0, 10 / 640, 10 / 640, 0.0, 10 / 640]
    # 5x5 box at 640x640 -> area = 25 < 64 -> False
    tiny = [0.0, 0.0, 5 / 640, 0.0, 5 / 640, 5 / 640, 0.0, 5 / 640]
    assert validate_polygon_area_640(big) is True
    assert validate_polygon_area_640(tiny) is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_geometry_rules.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.geometry_rules'`

- [ ] **Step 3: Implement `scripts/geometry_rules.py`**

Implement the three functions in `scripts/geometry_rules.py`:
- `is_rider_on_vehicle(ped_mask: np.ndarray, veh_mask: np.ndarray) -> bool`:
  Compute bounding boxes `(px1, py1, px2, py2)` and `(vx1, vy1, vx2, vy2)` of `ped_mask` and `veh_mask`. Return `False` if either is empty. Require:
  1. Horizontal center alignment: `abs(pcx - vcx) <= 0.45 * vw`
  2. Vertical riding posture: `py1 < vy2` and `py2 <= vy2 + 0.08 * vh`
  3. Dilated intersection: dilate `veh_mask` vertically upward by `max(15, int(0.35 * vh))` pixels and horizontally by `3` pixels; require intersection over `min(ped_area, veh_area) >= 0.18`.
- `clip_sign_pole(sign_mask: np.ndarray) -> np.ndarray`:
  For each row `y`, measure active pixel width `row_w = sign_mask[y].sum()`. Let `max_w = row_w.max()`. If `max_w < 8`, return `sign_mask`. Find the main sign face vertical span where `row_w >= 0.25 * max_w`; zero out any rows below the bottom-most row of that span where `row_w < 0.20 * max_w`.
- `validate_polygon_area_640(coords: list[float]) -> bool`:
  Compute normalized Shoelace polygon area and multiply by `640.0 * 640.0`; return `area_640 >= 64.0`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_geometry_rules.py -v`
Expected: PASS (`3 passed`)

- [ ] **Step 5: Commit**

```bash
git add scripts/geometry_rules.py tests/test_geometry_rules.py
git commit -m "feat(geometry): add rider-vs-pushing rule, sign pole clipper, and 64px area check"
```

---

### Task 2: Semantic Class Disambiguator & Missing-Label Back-Filler (`v5` Upgrader)

**Files:**
- Create: `scripts/upgrade_v4_to_v5.py`
- Create: `tests/test_upgrade_v4_to_v5.py`

**Interfaces:**
- Consumes: `is_rider_on_vehicle`, `clip_sign_pole`, `validate_polygon_area_640` from `scripts/geometry_rules.py`
- Produces:
  - `PROMPT_TO_CLASS_ID: dict[str, int]`
  - `merge_backfill_instances(existing_lines: list[str], backfill_items: list[tuple[int, np.ndarray, float]], img_w: int, img_h: int) -> list[str]`
  - `oversample_rare_images(data_dir: Path, target_min_instances: int = 450) -> dict[int, int]`

- [ ] **Step 1: Write the failing unit tests in `tests/test_upgrade_v4_to_v5.py`**

```python
import numpy as np
from pathlib import Path
from scripts.upgrade_v4_to_v5 import (
    PROMPT_TO_CLASS_ID,
    merge_backfill_instances,
    oversample_rare_images,
)


def test_prompt_to_class_id_follows_btc_rules():
    # Pickup trucks and 9-15 seat vans belong to 0: Car
    assert PROMPT_TO_CLASS_ID["pickup truck"] == 0
    assert PROMPT_TO_CLASS_ID["minivan"] == 0
    assert PROMPT_TO_CLASS_ID["ambulance van"] == 0
    # Semi-trailers, rickshaws, cyclos, construction vehicles belong to 3: Other vehicle
    assert PROMPT_TO_CLASS_ID["semi-trailer"] == 3
    assert PROMPT_TO_CLASS_ID["cargo trailer"] == 3
    assert PROMPT_TO_CLASS_ID["auto rickshaw"] == 3
    assert PROMPT_TO_CLASS_ID["tricycle"] == 3
    assert PROMPT_TO_CLASS_ID["excavator"] == 3
    assert PROMPT_TO_CLASS_ID["road roller"] == 3
    # Road signs, direction signs, construction signs belong to 9: Sign
    assert PROMPT_TO_CLASS_ID["traffic sign"] == 9
    assert PROMPT_TO_CLASS_ID["road direction sign board"] == 9
    assert PROMPT_TO_CLASS_ID["construction warning sign"] == 9


def test_merge_backfill_adds_missing_sign_and_relabels_pickup_to_car():
    h, w = 200, 200
    # Existing line: a COCO truck (class 2) at top-left (10..90, 10..90)
    existing = ["2 0.05 0.05 0.45 0.05 0.45 0.45 0.05 0.45"]

    # Backfill item 1: pickup truck (class 0) overlapping existing class 2 with IoU > 0.75 -> converts class 2 to 0
    pickup_mask = np.zeros((h, w), dtype=bool)
    pickup_mask[10:90, 10:90] = True

    # Backfill item 2: missing traffic sign (class 9) at (120..160, 120..160) -> added as new instance
    sign_mask = np.zeros((h, w), dtype=bool)
    sign_mask[120:160, 120:160] = True

    merged = merge_backfill_instances(
        existing,
        [(0, pickup_mask, 0.85), (9, sign_mask, 0.80)],
        img_w=w,
        img_h=h,
    )
    classes = [int(line.split()[0]) for line in merged]
    assert 0 in classes
    assert 2 not in classes
    assert 9 in classes
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_upgrade_v4_to_v5.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.upgrade_v4_to_v5'`

- [ ] **Step 3: Implement `scripts/upgrade_v4_to_v5.py`**

Implement `scripts/upgrade_v4_to_v5.py` with:
- `PROMPT_TO_CLASS_ID`:
  - `"pickup truck": 0`, `"minivan": 0`, `"passenger van": 0`, `"ambulance van": 0`
  - `"auto rickshaw": 3`, `"tricycle": 3`, `"cyclo pedicab": 3`, `"semi-trailer": 3`, `"cargo trailer": 3`, `"excavator": 3`, `"bulldozer": 3`, `"road roller": 3`, `"tractor": 3`, `"forklift": 3`
  - `"traffic sign": 9`, `"road direction sign board": 9`, `"street sign": 9`, `"construction warning sign": 9`
  - `"traffic light box": 10`
- `merge_backfill_instances(existing_lines, backfill_items, img_w, img_h)`:
  1. Rasterize `existing_lines` onto `(img_h, img_w)` masks and drop any polygon failing `validate_polygon_area_640`.
  2. For each `(b_cls, b_mask, b_score)` in `backfill_items`:
     - If `b_cls == 9`: apply `b_mask = clip_sign_pole(b_mask)`.
     - Check overlap against existing instances:
       - If `b_cls == 0` (pickup/van) overlaps an existing `2: Truck` with `IoU >= 0.70` and `b_score >= 0.45`: relabel that existing instance's class from `2` to `0`.
       - Otherwise, if max `IoU < 0.30` and max `containment < 0.50` against all existing instances, convert `b_mask` to polygon and append if `validate_polygon_area_640(poly)` is `True`.
- CLI entrypoint `main()` accepting `--data-dir`, `--sign-model` (optional trained `best.pt` path to back-fill `9: Sign` and `10: Traffic light` on `coco_*` images at `conf=0.35`), and `--run-world-backfill` (runs `YOLOWorld("yolov8x-worldv2.pt")` + `SAM("sam2_b.pt")` with `PROMPT_TO_CLASS_ID`).

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_upgrade_v4_to_v5.py -v`
Expected: PASS (`2 passed`)

- [ ] **Step 5: Commit**

```bash
git add scripts/upgrade_v4_to_v5.py tests/test_upgrade_v4_to_v5.py
git commit -m "feat(v5): add semantic relabeling and missing-sign backfill upgrader"
```

---

### Task 3: Integrate Geometry Rules into `auto_prelabel_vn.py` and `build_coco_traffic.py`

**Files:**
- Modify: `scripts/auto_prelabel_vn.py`
- Modify: `scripts/build_coco_traffic.py`
- Test: `tests/test_geometry_rules.py`

**Interfaces:**
- Consumes: `is_rider_on_vehicle`, `clip_sign_pole`, `validate_polygon_area_640` from `scripts/geometry_rules.py`

- [ ] **Step 1: Add integration test in `tests/test_geometry_rules.py` verifying `auto_prelabel_vn` and `build_coco_traffic` import and apply `is_rider_on_vehicle` and `clip_sign_pole`**

```python
from scripts import auto_prelabel_vn, build_coco_traffic


def test_pipelines_import_geometry_rules():
    assert hasattr(auto_prelabel_vn, "is_rider_on_vehicle")
    assert hasattr(auto_prelabel_vn, "clip_sign_pole")
    assert hasattr(build_coco_traffic, "is_rider_on_vehicle")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_geometry_rules.py::test_pipelines_import_geometry_rules -v`
Expected: FAIL with `AssertionError`

- [ ] **Step 3: Update `scripts/auto_prelabel_vn.py` and `scripts/build_coco_traffic.py` to use `is_rider_on_vehicle`, `clip_sign_pole`, and `validate_polygon_area_640`**

- In `scripts/auto_prelabel_vn.py`:
  - Import `is_rider_on_vehicle`, `clip_sign_pole`, `validate_polygon_area_640` from `scripts.geometry_rules` (with fallback relative import).
  - Replace the `(35, 15)` dilation merge condition with `is_rider_on_vehicle(p_mask, v_mask)`.
  - Apply `clip_sign_pole` to every `9: Sign` mask from SAM before converting to polygon.
  - Require `validate_polygon_area_640(poly)` before appending to `lines`.
- In `scripts/build_coco_traffic.py`:
  - Import `is_rider_on_vehicle` and `validate_polygon_area_640` from `scripts.geometry_rules`.
  - Replace the dilation merge check with `is_rider_on_vehicle(p_mask, v_mask)`.

- [ ] **Step 4: Run tests to verify all pass**

Run: `pytest tests/ -v`
Expected: PASS (`6 passed`)

- [ ] **Step 5: Commit**

```bash
git add scripts/auto_prelabel_vn.py scripts/build_coco_traffic.py tests/test_geometry_rules.py
git commit -m "fix(prelabel): use strict rider posture check and sign pole clipper"
```

---

### Task 4: Update Colab Master Builder & Official Report Documentation for `du_lieu_v5.zip`

**Files:**
- Modify: `notebooks/build_master_dataset_colab.ipynb`
- Modify: `train_and_export.ipynb`
- Modify: `docs/05_SUBMISSION_AND_REPORT.md`

**Interfaces:**
- Consumes: `scripts/upgrade_v4_to_v5.py`, `scripts/clean_master_dataset.py`, `scripts/qc_check.py`

- [ ] **Step 1: Add Fast-Upgrade Cell to `notebooks/build_master_dataset_colab.ipynb` and point `train_and_export.ipynb` to `du_lieu_v5.zip` (`TEAM_ID = 12`, `EPOCHS = 55`)**

- In `notebooks/build_master_dataset_colab.ipynb`:
  - Add a dedicated **"Fast Upgrade `du_lieu_v4.zip` $\rightarrow$ `du_lieu_v5.zip` (Chạy trong 3 phút)"** cell at the top that:
    1. Extracts `/content/drive/MyDrive/hackathon/du_lieu_v4.zip` into `/content/dataset_v5`.
    2. Runs `python scripts/upgrade_v4_to_v5.py --data-dir /content/dataset_v5 --sign-model /content/drive/MyDrive/hackathon/ket_qua_v4/best.pt --run-world-backfill` to back-fill all missing `9: Sign`, `10: Traffic light`, `3: Other vehicle` on COCO/VN images, clip sign poles, and relabel pickup/vans (`2 -> 0`).
    3. Runs `python scripts/clean_master_dataset.py --labels-dir /content/dataset_v5/labels` and `python scripts/qc_check.py --data-dir /content/dataset_v5 --fix-missing-txt`.
    4. Packages `/content/drive/MyDrive/hackathon/du_lieu_v5.zip`.
- In `train_and_export.ipynb`:
  - Ensure `TEAM_ID = 12`, `DATASET_PATH = "/content/drive/MyDrive/hackathon/du_lieu_v5.zip"`, `DRIVE_OUTPUT_DIR = "/content/drive/MyDrive/hackathon/ket_qua_v5"`, `EPOCHS = 55`, `REMOVE_LEAKAGE_FROM_TRAIN = True`.
- In `docs/05_SUBMISSION_AND_REPORT.md`:
  - Update the Public Dataset table and data processing methodology to document the exact authoritative sources (`star092304/Traffic-sign-detection-VietNam`, `COCO 2017 val2017/train2017`, `Ultralytics YOLO11x-seg / YOLOv8x-Worldv2 / Meta SAM 2`) and the 4 semantic alignment rules.

- [ ] **Step 2: Validate notebook JSON and run full test suite**

Run: `pytest tests/ -v; python -c "import json; json.load(open('notebooks/build_master_dataset_colab.ipynb', encoding='utf-8')); json.load(open('train_and_export.ipynb', encoding='utf-8')); print('All notebooks valid')"`
Expected: `6 passed` and `All notebooks valid`

- [ ] **Step 3: Commit and push to GitHub**

```bash
git add notebooks/build_master_dataset_colab.ipynb train_and_export.ipynb docs/05_SUBMISSION_AND_REPORT.md
git commit -m "feat(v5): add 3-minute v4-to-v5 Colab upgrade pipeline and update report citations"
git push
```
