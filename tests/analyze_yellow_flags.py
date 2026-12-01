"""
analyze_yellow_flags.py
=======================
Feature analysis of session1 lines for improving the yellow review flag.
Computes:
  - confidence
  - number of sightings
  - number of different readings across sightings
  - whether a FIXUP changed it
  - suspicious characters (@, ®, |, “, ”)
  - unbalanced brackets or quotes
Reports per-feature performance and proposes candidate composite flag rules.
"""

import os
import sys
import re
import difflib
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pytesseract
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

import videocode_core
from test_real import load_session_frames

SUSPICIOUS_CHARS = set("@®|“”")

def check_unbalanced(text):
    # Brackets
    if text.count("(") != text.count(")"):
        return True
    if text.count("[") != text.count("]"):
        return True
    if text.count("{") != text.count("}"):
        return True
    # Quotes (simple parity check after removing escaped quotes)
    clean = text.replace('\\"', '').replace("\\'", "")
    if clean.count('"') % 2 != 0:
        return True
    # Single quotes might be apostrophes in comments, but in code lines usually paired
    # Ignore if line starts with comment
    if not text.strip().startswith(("#", "//", "/*")):
        if clean.count("'") % 2 != 0:
            return True
    return False

def analyze():
    session_dir = os.path.join(ROOT, "tests", "real", "session1")
    with open(os.path.join(session_dir, "expected.txt"), "r", encoding="utf-8") as f:
        expected = f.read()
    exp_lines = [l.rstrip() for l in expected.splitlines() if l.strip()]

    frames = load_session_frames(session_dir)

    frames_items = []
    for t, frame in frames:
        frames_items.append((t, videocode_core.ocr_frame(frame, "tesseract")))
    snaps = videocode_core.build_snapshots(frames_items, strip_numbers=True)
    snaps, removed = videocode_core.filter_garbage_snapshots(snaps)

    doc = videocode_core.Document()
    for _, snap in snaps:
        doc.add_snapshot(snap)

    # Collect per-line information
    line_details = []
    for n, ln in enumerate(doc.lines, 1):
        recent = [t for t, _ in ln["obs"][-3:]]
        full_candidates = [
            t for t in recent
            if not any(doc._is_partial_of(t, other) for other in recent if other != t)
        ]
        pool = full_candidates if full_candidates else recent
        raw_text = Counter(pool).most_common(1)[0][0] if len(set(pool)) < len(pool) else pool[-1]
        conf = min(c for t, c in ln["obs"][-3:] if t == raw_text)
        fixed_text = videocode_core.apply_fixups(raw_text)

        all_obs_texts = [t for t, _ in ln["obs"]]
        sightings = len(all_obs_texts)
        distinct_readings = len(set(all_obs_texts))
        fixup_changed = (raw_text != fixed_text)
        has_suspicious = any(c in SUSPICIOUS_CHARS for c in fixed_text)
        unbalanced = check_unbalanced(fixed_text)

        line_details.append({
            "line_idx": n - 1,
            "raw_text": raw_text,
            "text": fixed_text,
            "conf": conf,
            "sightings": sightings,
            "distinct_readings": distinct_readings,
            "fixup_changed": fixup_changed,
            "has_suspicious": has_suspicious,
            "unbalanced": unbalanced,
        })

    got_lines = [ld["text"].rstrip() for ld in line_details if ld["text"].strip()]

    # Align with expected
    matcher = difflib.SequenceMatcher(None, exp_lines, got_lines, autojunk=False)
    opcodes = matcher.get_opcodes()

    got_correct = {}
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            for di, sj in zip(range(i1, i2), range(j1, j2)):
                got_correct[sj] = True
        elif tag == "replace":
            max_len = max(i2 - i1, j2 - j1)
            for k in range(max_len):
                e = exp_lines[i1 + k] if (i1 + k) < i2 else None
                g = got_lines[j1 + k] if (j1 + k) < j2 else None
                if e is not None and g is not None:
                    got_correct[j1 + k] = (e == g)
                elif g is not None:
                    got_correct[j1 + k] = False
        elif tag == "insert":
            for sj in range(j1, j2):
                got_correct[sj] = False

    for j, ld in enumerate(line_details):
        ld["is_correct"] = got_correct.get(j, False)
        ld["is_wrong"] = not ld["is_correct"]

    total_lines = len(line_details)
    total_wrong = sum(1 for ld in line_details if ld["is_wrong"])
    total_correct = sum(1 for ld in line_details if ld["is_correct"])

    print("\n" + "=" * 90)
    print(f"  FEATURE ANALYSIS FOR ALL {total_lines} LINES IN SESSION 1")
    print(f"  Total Lines: {total_lines} | Correct: {total_correct} ({total_correct*100/total_lines:.1f}%) | Wrong: {total_wrong} ({total_wrong*100/total_lines:.1f}%)")
    print("=" * 90)
    header = f"{'Ln':<3} | {'Conf':<5} | {'Sight':<5} | {'Dist':<4} | {'Fixup':<5} | {'Susp':<4} | {'Unbal':<5} | {'Status':<7} | {'Recognized Line Text'}"
    print(header)
    print("-" * 90)

    for ld in line_details:
        status = "CORRECT" if ld["is_correct"] else "WRONG"
        susp_str = "YES" if ld["has_suspicious"] else "no"
        unbal_str = "YES" if ld["unbalanced"] else "no"
        fixup_str = "YES" if ld["fixup_changed"] else "no"
        print(f"{ld['line_idx']+1:<3} | {ld['conf']:<5.2f} | {ld['sightings']:<5} | {ld['distinct_readings']:<4} | {fixup_str:<5} | {susp_str:<4} | {unbal_str:<5} | {status:<7} | {repr(ld['text'][:42])}")

    print("=" * 90)

    # Evaluate Individual Features
    features = [
        ("Current app default: conf < 0.85", lambda ld: ld["conf"] < 0.85),
        ("Lower confidence: conf < 0.70", lambda ld: ld["conf"] < 0.70),
        ("Very low confidence: conf < 0.50", lambda ld: ld["conf"] < 0.50),
        ("Low sightings: sightings <= 2", lambda ld: ld["sightings"] <= 2),
        ("High variance: distinct_readings > 1", lambda ld: ld["distinct_readings"] > 1),
        ("High variance: distinct_readings >= 3", lambda ld: ld["distinct_readings"] >= 3),
        ("FIXUP changed line", lambda ld: ld["fixup_changed"]),
        ("Suspicious characters (@, ®, |, “, ”)", lambda ld: ld["has_suspicious"]),
        ("Unbalanced brackets or quotes", lambda ld: ld["unbalanced"]),
    ]

    print("\n" + "=" * 95)
    print("  INDIVIDUAL FEATURE PERFORMANCE")
    print("=" * 95)
    print(f"{'Feature':<45} | {'Flagged':<9} | {'Wrong (TP)':<10} | {'Correct (FP)':<12} | {'Precision':<10} | {'Recall'}")
    print("-" * 95)

    for fname, ffn in features:
        flagged = [ld for ld in line_details if ffn(ld)]
        n_flagged = len(flagged)
        n_wrong = sum(1 for ld in flagged if ld["is_wrong"])
        n_correct = sum(1 for ld in flagged if ld["is_correct"])
        prec = (n_wrong / n_flagged * 100) if n_flagged > 0 else 0.0
        rec = (n_wrong / total_wrong * 100) if total_wrong > 0 else 0.0
        print(f"{fname:<45} | {n_flagged:<2}/{total_lines:<5} | {n_wrong:<2}/{total_wrong:<7} | {n_correct:<2}/{total_correct:<9} | {prec:<9.1f}% | {rec:.1f}%")

    # Composite Rules Evaluation
    composite_rules = [
        ("Rule A: Suspicious OR Unbalanced OR conf < 0.50",
         lambda ld: ld["has_suspicious"] or ld["unbalanced"] or (ld["conf"] < 0.50)),

        ("Rule B: Suspicious OR Unbalanced OR (distinct >= 2 and conf < 0.70)",
         lambda ld: ld["has_suspicious"] or ld["unbalanced"] or (ld["distinct_readings"] >= 2 and ld["conf"] < 0.70)),

        ("Rule C: Suspicious OR Unbalanced OR (sightings <= 2 and conf < 0.70)",
         lambda ld: ld["has_suspicious"] or ld["unbalanced"] or (ld["sightings"] <= 2 and ld["conf"] < 0.70)),

        ("Rule D: (Suspicious OR Unbalanced) AND (conf < 0.90)",
         lambda ld: (ld["has_suspicious"] or ld["unbalanced"]) and (ld["conf"] < 0.90)),

        ("Rule E (Recommended Composite):\n    Suspicious OR Unbalanced OR (sightings <= 2 and conf < 0.50)",
         lambda ld: ld["has_suspicious"] or ld["unbalanced"] or (ld["sightings"] <= 2 and ld["conf"] < 0.50)),
    ]

    print("\n" + "=" * 95)
    print("  COMPOSITE RULE CANDIDATES")
    print("=" * 95)
    print(f"{'Composite Rule':<45} | {'Flagged':<9} | {'Wrong (TP)':<10} | {'Correct (FP)':<12} | {'Precision':<10} | {'Recall'}")
    print("-" * 95)

    for rname, rfn in composite_rules:
        flagged = [ld for ld in line_details if rfn(ld)]
        n_flagged = len(flagged)
        n_wrong = sum(1 for ld in flagged if ld["is_wrong"])
        n_correct = sum(1 for ld in flagged if ld["is_correct"])
        prec = (n_wrong / n_flagged * 100) if n_flagged > 0 else 0.0
        rec = (n_wrong / total_wrong * 100) if total_wrong > 0 else 0.0
        display_name = rname.split("\n")[0]
        print(f"{display_name:<45} | {n_flagged:<2}/{total_lines:<5} | {n_wrong:<2}/{total_wrong:<7} | {n_correct:<2}/{total_correct:<9} | {prec:<9.1f}% | {rec:.1f}%")

    print("=" * 95)

if __name__ == "__main__":
    analyze()
