"""Synthetic tests for the print-prep core. Run with:  python -m pytest tests"""
import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'PrintPrep'))
from PrintPrepLib import Params, prepare, format_report  # noqa: E402

H = 0.25  # mm per voxel
SP = (H, H, H)


def grid(shape=(80, 120, 160)):
    k, j, i = np.indices(shape)
    return k * H, j * H, i * H  # z, y, x in mm


def slab(z, y, x):
    return (z > 4) & (z < 9) & (y > 4) & (y < 26) & (x > 4) & (x < 26)


def test_knob_on_thin_neck_is_removed():
    z, y, x = grid()
    base = slab(z, y, x)
    neck = ((x - 15) ** 2 + (y - 15) ** 2 < 0.35 ** 2) & (z >= 9) & (z < 12)      # 0.7 mm neck
    knob = (x - 15) ** 2 + (y - 15) ** 2 + (z - 14) ** 2 < 2.2 ** 2               # 4.4 mm ball
    res = prepare(base | neck | knob, SP, params=Params(thicken_mm=0.0, smooth_sigma_mm=0))
    assert len(res.report['appendages_removed']) >= 1
    assert not res.mask[int(14 / H), int(15 / H), int(15 / H)], 'knob centre should be gone'
    assert res.mask[int(6.5 / H), int(15 / H), int(15 / H)], 'slab must stay'


def test_thin_wall_is_thickened_not_removed():
    z, y, x = grid()
    base = slab(z, y, x)
    wall = (x > 4) & (x < 26) & (y > 14.6) & (y < 15.4) & (z >= 9) & (z < 16)    # 0.8 mm wall, broad base
    res = prepare(base | wall, SP, params=Params(thicken_mm=0.45))
    assert res.mask[int(13 / H), int(15 / H), int(15 / H)], 'wall should remain'
    assert res.report['added_mm3'] > 0
    assert len(res.report['appendages_removed']) == 0


def test_floating_speck_dropped():
    z, y, x = grid()
    speck = (x - 35) ** 2 + (y - 25) ** 2 + (z - 14) ** 2 < 1.0
    res = prepare(slab(z, y, x) | speck, SP)
    assert not res.mask[int(14 / H), int(25 / H), int(35 / H)]


def test_protected_zone_unchanged():
    z, y, x = grid()
    base = slab(z, y, x)
    tooth = (x - 15) ** 2 + (y - 15) ** 2 < 2 ** 2
    tooth &= (z > 6) & (z < 14)
    bone = base & ~tooth
    res = prepare(bone, SP, protect=tooth, params=Params(thicken_mm=0.45))
    assert res.report['protected_zone_changed_voxels'] == 0
    assert not (res.mask & tooth).any(), 'bone must not grow into the protected segment'


def test_crop_box_trims_exactly():
    z, y, x = grid()
    base = slab(z, y, x)
    box = ((0, 80), (0, int(20 / H)), (0, 160))
    res = prepare(base, SP, crop_box=box, params=Params(thicken_mm=0.3))
    assert not res.mask[:, int(20 / H):, :].any()
    assert res.mask[int(6.5 / H), int(19.5 / H), int(15 / H)]


def test_report_formats():
    z, y, x = grid()
    res = prepare(slab(z, y, x), SP)
    txt = format_report(res.report)
    assert 'Output volume' in txt
