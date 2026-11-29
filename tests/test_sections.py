"""
test_sections.py
================
Verifies Milestone 4d: Multi-screen / multi-file sectioning.
Tests:
  1. Synthetic alternating video (variant_sections.mp4):
     - File A typed, switch to File B, switch back to File A and edit a line.
     - Expect exactly 2 sections.
     - Section 1 must match ground_truth_sections_a.txt exactly.
     - Section 2 must match ground_truth_sections_b.txt exactly.
  2. Single-file video (variant_a.mp4):
     - Must return exactly 1 section without any headers.
  3. Output formatting rules:
     - Separator '===== Section 2 =====' between main sections.
     - Sections with < 3 lines placed under '===== Other screens (probably not code) ====='.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pytesseract
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

from videocode_core import (
    extract_code,
    extract_code_from_frames,
    format_sections_output,
    SECTION_FUZZY_RATIO,
    SECTION_OVERLAP_THRESHOLD,
)

FIXTURES = os.path.join(ROOT, "tests", "fixtures")


def non_blank(text):
    return [l.rstrip() for l in text.splitlines() if l.strip()]


def test_alternating_video():
    print("=" * 65)
    print("  Testing Milestone 4d: Alternating Code Files Video")
    print("=" * 65)

    video_path = os.path.join(FIXTURES, "variant_sections.mp4")
    gt_a_path = os.path.join(FIXTURES, "ground_truth_sections_a.txt")
    gt_b_path = os.path.join(FIXTURES, "ground_truth_sections_b.txt")

    assert os.path.exists(video_path), f"Missing fixture: {video_path}"
    assert os.path.exists(gt_a_path), f"Missing ground truth: {gt_a_path}"
    assert os.path.exists(gt_b_path), f"Missing ground truth: {gt_b_path}"

    with open(gt_a_path, encoding="utf-8") as f:
        expected_a = f.read()
    with open(gt_b_path, encoding="utf-8") as f:
        expected_b = f.read()

    print(f"\nRunning extract_code on variant_sections.mp4 ...")
    code, review, stats = extract_code(
        video_path,
        start=0,
        end=99999,
        region=None,
        samples_per_sec=2.0,
        min_stable=2,
        progress=lambda msg: print(f"  {msg}"),
    )

    sections = stats.get("sections", [])
    print(f"\nStats: stable_moments={stats.get('stable_moments')}, section_count={len(sections)}")

    # 1. Expect exactly 2 sections
    assert len(sections) == 2, f"Expected exactly 2 sections, got {len(sections)}!"
    print("  ✓ Exactly 2 sections detected.")

    # 2. Section 1 must match ground truth A exactly
    lines_got_a = non_blank(sections[0])
    lines_exp_a = non_blank(expected_a)
    assert lines_got_a == lines_exp_a, (
        f"Section 1 does not match ground_truth_sections_a.txt!\n"
        f"GOT:\n{sections[0]}\n"
        f"EXPECTED:\n{expected_a}"
    )
    print("  ✓ Section 1 matches ground_truth_sections_a.txt EXACTLY (all lines match, updated line included).")

    # 3. Section 2 must match ground truth B exactly
    lines_got_b = non_blank(sections[1])
    lines_exp_b = non_blank(expected_b)
    assert lines_got_b == lines_exp_b, (
        f"Section 2 does not match ground_truth_sections_b.txt!\n"
        f"GOT:\n{sections[1]}\n"
        f"EXPECTED:\n{expected_b}"
    )
    print("  ✓ Section 2 matches ground_truth_sections_b.txt EXACTLY.")

    # 4. Check combined code formatting
    assert "===== Section 2 =====" in code, "Combined code must contain '===== Section 2 =====' separator"
    print("  ✓ Combined code text separates sections with '===== Section 2 ====='.")

    return True


def test_popup_tooltip_video():
    print("\n" + "=" * 65)
    print("  Testing Milestone 4e: Code with Popup/Tooltip Video")
    print("=" * 65)

    video_path = os.path.join(FIXTURES, "variant_popup.mp4")
    gt_path = os.path.join(FIXTURES, "ground_truth_a.txt")

    assert os.path.exists(video_path), f"Missing fixture: {video_path}"
    assert os.path.exists(gt_path), f"Missing ground truth: {gt_path}"

    with open(gt_path, encoding="utf-8") as f:
        expected = f.read()

    print(f"\nRunning extract_code on variant_popup.mp4 ...")
    code, review, stats = extract_code(
        video_path,
        start=0,
        end=99999,
        region=None,
        samples_per_sec=2.0,
        min_stable=2,
        progress=lambda msg: print(f"  {msg}"),
    )

    sections = stats.get("sections", [])
    print(f"\nStats: stable_moments={stats.get('stable_moments')}, section_count={len(sections)}")

    # 1. Expect exactly 1 section (not split by popup/tooltip)
    assert len(sections) == 1, f"Expected exactly 1 section, got {len(sections)}!"
    print("  ✓ Exactly 1 section detected (tooltip popup did not over-split file).")

    # 2. Section 1 must match ground truth A exactly
    lines_got = non_blank(sections[0])
    lines_exp = non_blank(expected)
    assert lines_got == lines_exp, (
        f"Section does not match ground_truth_a.txt!\n"
        f"GOT:\n{sections[0]}\n"
        f"EXPECTED:\n{expected}"
    )
    print("  ✓ Section matches ground_truth_a.txt EXACTLY.")

    # 3. Output has no header
    assert "===== Section" not in code, "Single section output must not contain section headers"
    print("  ✓ Single section code has no header.")

    return True


def test_format_sections_output_rules():
    print("\n" + "=" * 65)
    print("  Testing Section Formatting Rules (Unit Tests)")
    print("=" * 65)

    # Rule 1: Single section -> No header
    single = [{"code": "print('hello')\nprint('world')", "review": [], "lines": ["print('hello')", "print('world')"]}]
    out_single, _ = format_sections_output(single)
    assert out_single == "print('hello')\nprint('world')", "Single section should have no header"
    print("  ✓ Single section output has no header.")

    # Rule 2: Multiple main sections -> Separated with '===== Section N ====='
    multi = [
        {"code": "lineA1\nlineA2\nlineA3", "review": [], "lines": ["lineA1", "lineA2", "lineA3"]},
        {"code": "lineB1\nlineB2\nlineB3", "review": [], "lines": ["lineB1", "lineB2", "lineB3"]},
    ]
    out_multi, _ = format_sections_output(multi)
    assert "===== Section 2 =====" in out_multi
    assert "===== Section 1 =====" not in out_multi
    assert out_multi.startswith("lineA1")
    print("  ✓ Multiple main sections separated with '===== Section 2 ====='.")

    # Rule 3: Short sections (< 3 lines) go under '===== Other screens (probably not code) ====='
    mixed = [
        {"code": "lineA1\nlineA2\nlineA3", "review": [], "lines": ["lineA1", "lineA2", "lineA3"]},
        {"code": "short1\nshort2", "review": [], "lines": ["short1", "short2"]},
    ]
    out_mixed, _ = format_sections_output(mixed)
    assert "===== Other screens (probably not code) =====" in out_mixed
    assert out_mixed.index("===== Other screens") > out_mixed.index("lineA3")
    print("  ✓ Short sections go under '===== Other screens (probably not code) ====='.")

    return True


if __name__ == "__main__":
    t1 = test_alternating_video()
    t2 = test_popup_tooltip_video()
    t3 = test_format_sections_output_rules()
    if t1 and t2 and t3:
        print("\nALL SECTION TESTS PASSED ✓")
        sys.exit(0)
    sys.exit(1)
