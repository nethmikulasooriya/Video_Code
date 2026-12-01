"""
report_real_sections.py
=======================
Evaluates sectioning on real sessions 1..3 (and any other session directories in tests/real/).
Prints the number of sections detected and the first line of each section.
Report only — do not tune.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pytesseract
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

import videocode_core
from test_real import load_session_frames

def analyze_session_sections(session_name):
    session_dir = os.path.join(ROOT, "tests", "real", session_name)
    if not os.path.isdir(session_dir):
        return None

    frames = load_session_frames(session_dir)
    if not frames:
        return None

    print(f"\nProcessing {session_name} ({len(frames)} frames) ...")
    code, review, stats = videocode_core.extract_code_from_frames(
        frames, progress=lambda msg: None
    )

    sections = stats.get("sections", [])
    print(f"\n{'='*70}")
    print(f"  REAL SESSION SECTIONS REPORT: {session_name}")
    print(f"  Total Sections Detected: {len(sections)}")
    print(f"{'='*70}")

    for idx, sec in enumerate(sections, 1):
        lines = [l.strip() for l in sec.splitlines() if l.strip()]
        line_count = len(lines)
        first_line = lines[0] if lines else "<EMPTY SECTION>"
        sec_type = "Main Section" if line_count >= 3 else "Other/Short Screen"
        print(f"  Section {idx:2d} ({sec_type}, {line_count:2d} lines):")
        print(f"     First Line: {repr(first_line)}")
        if line_count > 1:
            print(f"     Last Line:  {repr(lines[-1])}")

    return {
        "session": session_name,
        "count": len(sections),
        "sections": sections,
    }

def main():
    real_dir = os.path.join(ROOT, "tests", "real")
    entries = sorted(os.listdir(real_dir))
    session_dirs = [e for e in entries if os.path.isdir(os.path.join(real_dir, e))]

    results = []
    for s in session_dirs:
        res = analyze_session_sections(s)
        if res:
            results.append(res)

    print("\n" + "=" * 70)
    print("  SUMMARY: SECTIONS IN REAL SESSIONS")
    print("=" * 70)
    for r in results:
        print(f"  {r['session']}: {r['count']} section(s)")
        for idx, sec in enumerate(r['sections'], 1):
            lines = [l.strip() for l in sec.splitlines() if l.strip()]
            first_line = lines[0] if lines else "<EMPTY>"
            print(f"    - Section {idx} ({len(lines)} lines): {repr(first_line[:60])}")
    print("=" * 70)

if __name__ == "__main__":
    main()
