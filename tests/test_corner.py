"""
test_corner.py
==============
Unit tests for the pure function pick_corner() in app.py.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app import pick_corner


def test_pick_corner():
    print("=" * 60)
    print("  Testing pick_corner Function")
    print("=" * 60)

    sw, sh = 1920, 1080
    bw, bh = 260, 70
    margin = 20
    frame_h = 40
    eff_h = bh + frame_h

    # 1. Region in Top-Left -> Farthest free corner MUST be Bottom-Right
    region_tl = (0, 0, 800, 500)
    corner = pick_corner(region_tl, sw, sh, bar_w=bw, bar_h=bh, margin=margin, frame_extra_h=frame_h)
    expected_br = (sw - bw - margin, sh - eff_h - margin)
    assert corner == expected_br, f"Expected {expected_br}, got {corner}"
    print(f"  ✓ Region in Top-Left picked Bottom-Right: {corner}")

    # 2. Region in Bottom-Right -> Farthest free corner MUST be Top-Left
    region_br = (1100, 600, 1920, 1080)
    corner = pick_corner(region_br, sw, sh, bar_w=bw, bar_h=bh, margin=margin, frame_extra_h=frame_h)
    expected_tl = (margin, margin)
    assert corner == expected_tl, f"Expected {expected_tl}, got {corner}"
    print(f"  ✓ Region in Bottom-Right picked Top-Left: {corner}")

    # 3. Work Area support (e.g. 1920x1020 excluding taskbar from 1020..1080)
    work_area = (0, 0, 1920, 1020)
    corner_wa = pick_corner(region_tl, work_area, bar_w=bw, bar_h=bh, margin=margin, frame_extra_h=frame_h)
    expected_wa_br = (1920 - bw - margin, 1020 - eff_h - margin)
    assert corner_wa == expected_wa_br, f"Expected {expected_wa_br}, got {corner_wa}"
    assert corner_wa[1] + eff_h <= 1020, "Must sit above taskbar!"
    print(f"  ✓ Work area (taskbar excluded) picked Bottom-Right above taskbar: {corner_wa}")

    # 4. Region covers the ENTIRE screen -> No free corner, MUST return None
    region_fullscreen = (0, 0, 1920, 1080)
    corner = pick_corner(region_fullscreen, sw, sh, bar_w=bw, bar_h=bh, margin=margin, frame_extra_h=frame_h)
    assert corner is None, f"Expected None for fullscreen, got {corner}"
    print(f"  ✓ Fullscreen coverage correctly returned None")

    print("\n  ALL pick_corner TESTS PASSED ✓")
    return True


if __name__ == "__main__":
    ok = test_pick_corner()
    sys.exit(0 if ok else 1)
