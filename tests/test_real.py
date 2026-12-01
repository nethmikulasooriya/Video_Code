"""
test_real.py
============
Evaluates extract_code_from_frames on real tutorial sessions in tests/real/
Aligns lines using difflib.SequenceMatcher (ignoring blank lines on both sides).
Prints:
  - Exact matching lines among aligned pairs
  - Missing lines & Extra lines
  - Character Error Rate (CER)
  - Detailed line-by-line aligned diff
  - Confidence of each line mapped to whether it is exactly correct
"""

import os
import sys
import re
import difflib
import cv2
from rapidfuzz.distance import Levenshtein

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pytesseract
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

import videocode_core
from videocode_core import extract_code_from_frames


def load_session_frames(session_dir):
    png_files = sorted([f for f in os.listdir(session_dir) if f.lower().endswith(".png")])
    frames = []
    for f in png_files:
        m = re.search(r"(\d+(?:\.\d+)?)s\.png$", f, re.IGNORECASE)
        t = float(m.group(1)) if m else float(len(frames))
        img = cv2.imread(os.path.join(session_dir, f))
        if img is not None:
            frames.append((t, img))
    return frames


def evaluate_session(session_name="session1", scale=2.0, psm=6):
    session_dir = os.path.join(ROOT, "tests", "real", session_name)
    if not os.path.isdir(session_dir):
        alt_dir = os.path.join(ROOT, session_name)
        if os.path.isdir(alt_dir):
            session_dir = alt_dir
    expected_file = os.path.join(session_dir, "expected.txt")

    if not os.path.isdir(session_dir):
        print(f"Directory not found: {session_dir}")
        return

    frames = load_session_frames(session_dir)
    print(f"\nLoaded {len(frames)} frames from {session_dir}")

    # Run extraction with specified scale and psm
    orig_ocr = videocode_core._ocr_tesseract
    def custom_ocr(frame, _scale=None):
        actual_scale = scale
        img = videocode_core._prep_for_tesseract(frame, actual_scale)
        d = pytesseract.image_to_data(
            img, config=f"--oem 1 --psm {psm} -c preserve_interword_spaces=1",
            output_type=pytesseract.Output.DICT)
        items = []
        for i, text in enumerate(d["text"]):
            if not text.strip() or float(d["conf"][i]) < 0:
                continue
            x, y, w, h = d["left"][i] - 20, d["top"][i] - 20, d["width"][i], d["height"][i]
            items.append({
                "x1": x / actual_scale, "x2": (x + w) / actual_scale,
                "yc": (y + h / 2) / actual_scale, "h": h / actual_scale,
                "text": text, "conf": float(d["conf"][i]) / 100,
                "row": (d["block_num"][i], d["par_num"][i], d["line_num"][i]),
            })
        return items

    videocode_core._ocr_tesseract = custom_ocr
    try:
        code, review, stats = extract_code_from_frames(frames, progress=lambda msg: None)
    finally:
        videocode_core._ocr_tesseract = orig_ocr

    expected = ""
    if os.path.exists(expected_file):
        with open(expected_file, "r", encoding="utf-8") as f:
            expected = f.read()

    # Step 3 (Milestone 4h): Score the MAIN section only and list other sections separately
    all_sections = stats.get("sections", []) if isinstance(stats, dict) else []
    main_sections = [s for s in all_sections if len([l for l in s.splitlines() if l.strip()]) >= 3]
    other_sections = [s for s in all_sections if s not in main_sections]
    if main_sections:
        main_code = main_sections[0]
        extra_main_sections = main_sections[1:]
    else:
        main_code = all_sections[0] if all_sections else code
        extra_main_sections = []

    # Compare non-blank lines of the MAIN section with leading whitespace/indentation preserved
    got_lines = [l.rstrip() for l in main_code.splitlines() if l.strip()]
    exp_lines = [l.rstrip() for l in expected.splitlines() if l.strip()] if expected else []

    print("\n" + "=" * 70)
    print(f"  REAL EVALUATION REPORT: {session_name} (scale={scale}, psm={psm}) [MAIN SECTION]")
    print("=" * 70)

    if exp_lines:
        matcher = difflib.SequenceMatcher(None, exp_lines, got_lines, autojunk=False)
        opcodes = matcher.get_opcodes()

        exact_count = 0
        aligned_pairs = []
        missing_lines = []
        extra_lines = []
        got_correct_map = {}  # got_index -> bool

        for tag, i1, i2, j1, j2 in opcodes:
            if tag == "equal":
                for di, sj in zip(range(i1, i2), range(j1, j2)):
                    exact_count += 1
                    aligned_pairs.append(("EXACT", exp_lines[di], got_lines[sj]))
                    got_correct_map[sj] = True
            elif tag == "replace":
                max_len = max(i2 - i1, j2 - j1)
                for k in range(max_len):
                    e = exp_lines[i1 + k] if (i1 + k) < i2 else None
                    g = got_lines[j1 + k] if (j1 + k) < j2 else None
                    if e is not None and g is not None:
                        is_eq = (e == g)
                        if is_eq:
                            exact_count += 1
                        status = "EXACT" if is_eq else "DIFF"
                        aligned_pairs.append((status, e, g))
                        got_correct_map[j1 + k] = is_eq
                    elif e is not None:
                        missing_lines.append(e)
                    elif g is not None:
                        extra_lines.append(g)
                        got_correct_map[j1 + k] = False
            elif tag == "delete":
                for di in range(i1, i2):
                    missing_lines.append(exp_lines[di])
            elif tag == "insert":
                for sj in range(j1, j2):
                    extra_lines.append(got_lines[sj])
                    got_correct_map[sj] = False

        total_exp = len(exp_lines)
        total_got = len(got_lines)
        print(f"Expected Lines:  {total_exp}")
        print(f"Recognized Lines:{total_got}")
        print(f"Exact Matches:   {exact_count}/{total_exp} ({exact_count*100/total_exp:.1f}%)")
        print(f"Missing Lines:   {len(missing_lines)}")
        print(f"Extra Lines:     {len(extra_lines)}")

        # CER
        exp_text = "\n".join(exp_lines)
        got_text = "\n".join(got_lines)
        edit_dist = Levenshtein.distance(exp_text, got_text)
        cer = (edit_dist / max(1, len(exp_text))) * 100.0
        print(f"Character Error Rate (CER): {cer:.2f}% (edit distance: {edit_dist} / {len(exp_text)} chars)")

        print("\n--- ALIGNED LINE-BY-LINE COMPARISON ---")
        for status, e, g in aligned_pairs:
            mark = "✓" if status == "EXACT" else "✗"
            print(f"  {mark} GOT: {repr(g)}")
            if status != "EXACT":
                print(f"    EXP: {repr(e)}")
        if missing_lines:
            print("\n--- MISSING LINES ---")
            for m in missing_lines:
                print(f"  - {repr(m)}")
        if extra_lines:
            print("\n--- EXTRA LINES ---")
            for x in extra_lines:
                print(f"  + {repr(x)}")

        print("\n--- LINE CONFIDENCE & ACCURACY REPORT ---")
        review_dict = {ln: (txt, conf) for ln, txt, conf in review}
        for j, g in enumerate(got_lines):
            line_num = j + 1
            conf = review_dict.get(line_num, (None, 1.0))[1]
            is_correct = got_correct_map.get(j, False)
            status = "CORRECT" if is_correct else "WRONG  "
            print(f"  Line {line_num:2d} | Conf: {conf:4.2f} | Status: {status} | {repr(g[:50])}")

        _print_extra_sections_for_report(extra_main_sections, other_sections)

        return {
            "exact": exact_count,
            "total_exp": total_exp,
            "total_got": total_got,
            "missing": len(missing_lines),
            "extra": len(extra_lines),
            "cer": cer,
            "code": main_code,
            "full_code": code,
            "extra_main_sections": extra_main_sections,
            "other_sections": other_sections,
            "review": review,
            "got_lines": got_lines,
            "got_correct_map": got_correct_map,
        }

    else:
        print(f"Recognized {len(got_lines)} lines (no expected.txt found)")
        for i, g in enumerate(got_lines, 1):
            print(f"  Line {i:2d}: {repr(g)}")
        if extra_main_sections or other_sections:
            print("\n--- OTHER SECTIONS (not scored) ---")
            for idx, sec in enumerate(extra_main_sections, 2):
                print(f"  [Section {idx}]")
                for ln in sec.splitlines():
                    print(f"    {repr(ln)}")
            for idx, sec in enumerate(other_sections, 1):
                print(f"  [Other screen {idx}]")
                for ln in sec.splitlines():
                    print(f"    {repr(ln)}")
        return {
            "code": main_code,
            "full_code": code,
            "extra_main_sections": extra_main_sections,
            "other_sections": other_sections,
            "got_lines": got_lines,
        }


def _print_extra_sections_for_report(extra_main_sections, other_sections):
    if extra_main_sections or other_sections:
        print("\n--- OTHER SECTIONS (listed separately, not scored) ---")
        for idx, sec in enumerate(extra_main_sections, 2):
            print(f"  [Section {idx}]")
            for ln in sec.splitlines():
                print(f"    {repr(ln)}")
        for idx, sec in enumerate(other_sections, 1):
            print(f"  [Other screen {idx}]")
            for ln in sec.splitlines():
                print(f"    {repr(ln)}")


if __name__ == "__main__":
    sess = sys.argv[1] if len(sys.argv) > 1 else "session1"
    evaluate_session(sess)
