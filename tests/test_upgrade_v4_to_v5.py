import numpy as np
from scripts.upgrade_v4_to_v5 import (
    PROMPT_TO_CLASS_ID,
    merge_backfill_instances,
)


def test_prompt_to_class_id_follows_btc_rules():
    assert PROMPT_TO_CLASS_ID["pickup truck"] == 0
    assert PROMPT_TO_CLASS_ID["minivan"] == 0
    assert PROMPT_TO_CLASS_ID["ambulance van"] == 0
    assert PROMPT_TO_CLASS_ID["semi-trailer"] == 3
    assert PROMPT_TO_CLASS_ID["cargo trailer"] == 3
    assert PROMPT_TO_CLASS_ID["auto rickshaw"] == 3
    assert PROMPT_TO_CLASS_ID["tricycle"] == 3
    assert PROMPT_TO_CLASS_ID["excavator"] == 3
    assert PROMPT_TO_CLASS_ID["road roller"] == 3
    assert PROMPT_TO_CLASS_ID["traffic sign"] == 9
    assert PROMPT_TO_CLASS_ID["road direction sign board"] == 9
    assert PROMPT_TO_CLASS_ID["construction warning sign"] == 9


def test_merge_backfill_adds_missing_sign_and_relabels_pickup_to_car():
    h, w = 200, 200
    existing = ["2 0.05 0.05 0.45 0.05 0.45 0.45 0.05 0.45"]

    pickup_mask = np.zeros((h, w), dtype=bool)
    pickup_mask[10:90, 10:90] = True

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
