"""
report_closer_lines.py  (Milestone 4f Step 3c)
==============================================
Show how many closer lines (starting with } ) ]) were moved by
fix_closer_indentation on real sessions, and give 5 before/after examples.

Usage:
    .venv\Scripts\python tests\report_closer_lines.py
"""
import os
import sys
import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import videocode_core as vc
from videocode_core import fix_closer_indentation

SESSIONS_DIR = os.path.join(ROOT, "sessions")
REAL_DIR = os.path.join(ROOT, "tests", "real")


def get_session_pngs(session_dir):
    pngs = sorted(glob.glob(os.path.join(session_dir, "*.png")))
    return pngs


def ocr_frames_raw(pngs):
    """Run OCR on a list of PNG paths and return (time, frame) pairs."""
    import cv2
    frames = []
    for i, p in enumerate(pngs):
        frame = cv2.imread(p)
        if frame is not None:
            frames.append((float(i), frame))
    return frames


def lines_without_fix(text):
    """Return text lines as they would appear WITHOUT fix_closer_indentation."""
    # We can't easily un-apply the fix after the fact.
    # Instead, strip leading whitespace from lines starting with } ) ]
    # to simulate what OCR returns before the fix.
    result = []
    for ln in text.splitlines():
        stripped = ln.lstrip()
        if stripped.startswith(("}", ")", "]")):
            result.append(stripped)
        else:
            result.append(ln)
    return result


def report_session(label, pngs):
    if not pngs:
        print(f"  {label}: no PNGs found, skipping")
        return

    print(f"\n{'='*60}")
    print(f"  {label}  ({len(pngs)} frames)")
    print(f"{'='*60}")

    frames = ocr_frames_raw(pngs)
    if not frames:
        print("  No readable frames.")
        return

    code_text, _, stats = vc.extract_code_from_frames(
        frames, progress=lambda msg: None
    )

    result_lines = code_text.splitlines()

    # Simulate what lines looked like before fix_closer_indentation
    before_lines = lines_without_fix(code_text)

    moved = []
    for i, (before, after) in enumerate(zip(before_lines, result_lines)):
        if before != after:
            stripped = before.lstrip()
            if stripped.startswith(("}", ")", "]")):
                moved.append((i + 1, before, after))

    print(f"  Total output lines : {len(result_lines)}")
    print(f"  Closer lines moved : {len(moved)}")

    if moved:
        examples = moved[:5]
        print(f"\n  First {len(examples)} example(s):")
        for lineno, before, after in examples:
            print(f"    Line {lineno:3d}  BEFORE: {repr(before)}")
            print(f"           AFTER:  {repr(after)}")
    else:
        # Show all closer lines present for info
        closer_lines = [(i+1, ln) for i, ln in enumerate(result_lines)
                        if ln.lstrip().startswith(("}", ")", "]"))]
        if closer_lines:
            print(f"\n  All closer lines (indent already 0, so no move):")
            for lineno, ln in closer_lines[:5]:
                print(f"    Line {lineno:3d}: {repr(ln)}")
        else:
            print("  No closer lines recognised by OCR.")


def main():
    print("Milestone 4f — Closer Indentation Report on Real Sessions")
    print("=" * 60)

    # sessions/ folder
    if os.path.isdir(SESSIONS_DIR):
        session_dirs = sorted([
            d for d in glob.glob(os.path.join(SESSIONS_DIR, "*"))
            if os.path.isdir(d)
        ])
        for sd in session_dirs:
            pngs = get_session_pngs(sd)
            report_session(os.path.basename(sd), pngs)
    else:
        print("  No sessions/ directory found.")

    # tests/real/ folder
    if os.path.isdir(REAL_DIR):
        real_dirs = sorted([
            d for d in glob.glob(os.path.join(REAL_DIR, "*"))
            if os.path.isdir(d)
        ])
        for rd in real_dirs:
            pngs = get_session_pngs(rd)
            report_session(f"tests/real/{os.path.basename(rd)}", pngs)
    else:
        print("  No tests/real/ directory found.")

    print("\nDone.")


if __name__ == "__main__":
    main()
