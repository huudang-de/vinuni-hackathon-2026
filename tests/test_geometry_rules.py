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


def test_pipelines_import_geometry_rules():
    from scripts import auto_prelabel_vn, build_coco_traffic

    assert hasattr(auto_prelabel_vn, "is_rider_on_vehicle")
    assert hasattr(auto_prelabel_vn, "clip_sign_pole")
    assert hasattr(build_coco_traffic, "is_rider_on_vehicle")
