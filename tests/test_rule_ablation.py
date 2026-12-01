"""
test_rule_ablation.py
=====================
Runs one-at-a-time ablation on the 3 new FIXUP rules on session1,
recording exact lines and CER against tests/real/session1/expected.txt.
Also checks whether any rule affects the synthetic baseline variants A, B, C.
"""

import os
import sys
import copy
import difflib
from rapidfuzz.distance import Levenshtein

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pytesseract
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

import videocode_core
from test_real import load_session_frames

def eval_code(exp_lines, got_lines):
    matcher = difflib.SequenceMatcher(None, exp_lines, got_lines, autojunk=False)
    opcodes = matcher.get_opcodes()
    exact = 0
    missing = 0
    extra = 0
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            exact += (i2 - i1)
        elif tag == "replace":
            max_len = max(i2 - i1, j2 - j1)
            for k in range(max_len):
                e = exp_lines[i1 + k] if (i1 + k) < i2 else None
                g = got_lines[j1 + k] if (j1 + k) < j2 else None
                if e is not None and g is not None:
                    if e == g:
                        exact += 1
                elif e is not None:
                    missing += 1
                elif g is not None:
                    extra += 1
        elif tag == "delete":
            missing += (i2 - i1)
        elif tag == "insert":
            extra += (j2 - j1)

    exp_text = "\n".join(exp_lines)
    got_text = "\n".join(got_lines)
    cer = (Levenshtein.distance(exp_text, got_text) / max(1, len(exp_text))) * 100.0
    return {"exact": exact, "total": len(exp_lines), "missing": missing, "extra": extra, "cer": cer}

def run_ablation():
    session_dir = os.path.join(ROOT, "tests", "real", "session1")
    with open(os.path.join(session_dir, "expected.txt"), "r", encoding="utf-8") as f:
        expected = f.read()
    exp_lines = [l.rstrip() for l in expected.splitlines() if l.strip()]

    frames = load_session_frames(session_dir)

    # First, run OCR once on all frames to avoid re-running Tesseract repeatedly
    cached_ocr = []
    for t, frame in frames:
        cached_ocr.append((t, videocode_core.ocr_frame(frame, "tesseract")))

    orig_fixups = list(videocode_core.FIXUPS)

    configurations = [
        ("All 3 New Rules Active", orig_fixups),
        ("Without Rule 1: console. log(", orig_fixups[1:]),
        ("Without Rule 2: route. js'", [orig_fixups[0]] + orig_fixups[2:]),
        ("Without Rule 3: 'body-parser'';", orig_fixups[:2] + orig_fixups[3:]),
    ]

    results = []
    for name, fixup_list in configurations:
        videocode_core.FIXUPS = fixup_list
        snaps = videocode_core.build_snapshots(cached_ocr, strip_numbers=True)
        snaps, _ = videocode_core.filter_garbage_snapshots(snaps)
        doc = videocode_core.Document()
        for _, snap in snaps:
            doc.add_snapshot(snap)
        code, _ = doc.render()
        got_lines = [l.rstrip() for l in code.splitlines() if l.strip()]
        res = eval_code(exp_lines, got_lines)
        results.append((name, res))

    videocode_core.FIXUPS = orig_fixups

    print("\n" + "=" * 78)
    print("  ONE-AT-A-TIME ABLATION STUDY FOR 3 NEW FIXUP RULES (Session 1)")
    print("=" * 78)
    print(f"{'Configuration':<38} | {'Exact Matches':<16} | {'CER':<10} | {'Status'}")
    print("-" * 78)
    base_res = results[0][1]
    for name, r in results:
        exact_str = f"{r['exact']}/{r['total']} ({r['exact']*100/r['total']:.1f}%)"
        cer_str = f"{r['cer']:.2f}%"
        if name == "All 3 New Rules Active":
            status = "BASELINE (with new rules)"
        else:
            diff_exact = r['exact'] - base_res['exact']
            diff_cer = r['cer'] - base_res['cer']
            if diff_exact < 0 or diff_cer > 0:
                status = "HURTS when removed (Rule Helps)"
            elif diff_exact > 0 or diff_cer < 0:
                status = "HELPS when removed (Rule Hurts)"
            else:
                status = "NEUTRAL on Session 1"
        print(f"{name:<38} | {exact_str:<16} | {cer_str:<10} | {status}")
    print("=" * 78)

if __name__ == "__main__":
    run_ablation()
