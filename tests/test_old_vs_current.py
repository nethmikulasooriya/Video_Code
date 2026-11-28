"""
test_old_vs_current.py
======================
Runs session1 with:
  1. The engine as it was BEFORE Milestone 4b (at git commit 5ef4923)
  2. The current engine
Against tests/real/session1/expected.txt using difflib.SequenceMatcher.
"""

import os
import sys
import subprocess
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
from test_real import load_session_frames

def evaluate_code(exp_lines, got_lines):
    matcher = difflib.SequenceMatcher(None, exp_lines, got_lines, autojunk=False)
    opcodes = matcher.get_opcodes()
    exact_count = 0
    missing_lines = []
    extra_lines = []
    aligned = []

    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            for di, sj in zip(range(i1, i2), range(j1, j2)):
                exact_count += 1
                aligned.append(("EXACT", exp_lines[di], got_lines[sj]))
        elif tag == "replace":
            max_len = max(i2 - i1, j2 - j1)
            for k in range(max_len):
                e = exp_lines[i1 + k] if (i1 + k) < i2 else None
                g = got_lines[j1 + k] if (j1 + k) < j2 else None
                if e is not None and g is not None:
                    is_eq = (e == g)
                    if is_eq:
                        exact_count += 1
                    aligned.append(("EXACT" if is_eq else "DIFF", e, g))
                elif e is not None:
                    missing_lines.append(e)
                elif g is not None:
                    extra_lines.append(g)
        elif tag == "delete":
            for di in range(i1, i2):
                missing_lines.append(exp_lines[di])
        elif tag == "insert":
            for sj in range(j1, j2):
                extra_lines.append(got_lines[sj])

    exp_text = "\n".join(exp_lines)
    got_text = "\n".join(got_lines)
    edit_dist = Levenshtein.distance(exp_text, got_text)
    cer = (edit_dist / max(1, len(exp_text))) * 100.0

    return {
        "exact": exact_count,
        "total_exp": len(exp_lines),
        "total_got": len(got_lines),
        "missing": len(missing_lines),
        "extra": len(extra_lines),
        "cer": cer,
        "aligned": aligned,
        "missing_list": missing_lines,
        "extra_list": extra_lines,
    }

def run_comparison():
    session_dir = os.path.join(ROOT, "tests", "real", "session1")
    expected_file = os.path.join(session_dir, "expected.txt")
    with open(expected_file, "r", encoding="utf-8") as f:
        expected = f.read()
    exp_lines = [l.rstrip() for l in expected.splitlines() if l.strip()]

    frames = load_session_frames(session_dir)

    # 1. Run with Old Engine (5ef4923)
    # Extract old videocode_core.py code from git
    old_code_content = subprocess.check_output(
        ["git", "show", "5ef4923:videocode_core.py"], text=True, encoding="utf-8"
    )
    import types
    old_mod = types.ModuleType("videocode_core_old")
    old_mod.__file__ = os.path.join(ROOT, "videocode_core_old.py")
    exec(old_code_content, old_mod.__dict__)

    print("Running Old Engine (5ef4923)...")
    old_res_code, old_review, old_stats = old_mod.extract_code_from_frames(frames, progress=lambda msg: None)
    old_got_lines = [l.rstrip() for l in old_res_code.splitlines() if l.strip()]
    old_eval = evaluate_code(exp_lines, old_got_lines)

    # 2. Run with Current Engine
    print("Running Current Engine...")
    curr_res_code, curr_review, curr_stats = videocode_core.extract_code_from_frames(frames, progress=lambda msg: None)
    curr_got_lines = [l.rstrip() for l in curr_res_code.splitlines() if l.strip()]
    curr_eval = evaluate_code(exp_lines, curr_got_lines)

    print("\n" + "="*75)
    print("  BEFORE / AFTER COMPARISON (Session 1 vs Corrected expected.txt)")
    print("="*75)
    print(f"{'Metric':<30} | {'Old Engine (5ef4923)':<20} | {'Current Engine':<20}")
    print("-" * 75)
    print(f"{'Expected Lines':<30} | {old_eval['total_exp']:<20} | {curr_eval['total_exp']:<20}")
    print(f"{'Recognized Lines':<30} | {old_eval['total_got']:<20} | {curr_eval['total_got']:<20}")
    print(f"{'Exact Aligned Matches':<30} | {old_eval['exact']}/{old_eval['total_exp']} ({old_eval['exact']*100/old_eval['total_exp']:.1f}%)"
          f"     | {curr_eval['exact']}/{curr_eval['total_exp']} ({curr_eval['exact']*100/curr_eval['total_exp']:.1f}%)")
    print(f"{'Missing Lines':<30} | {old_eval['missing']:<20} | {curr_eval['missing']:<20}")
    print(f"{'Extra Lines':<30} | {old_eval['extra']:<20} | {curr_eval['extra']:<20}")
    print(f"{'Character Error Rate (CER)':<30} | {old_eval['cer']:.2f}%{'':<14} | {curr_eval['cer']:.2f}%")
    print("=" * 75)

    return old_eval, curr_eval

if __name__ == "__main__":
    run_comparison()
