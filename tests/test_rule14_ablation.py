r"""
test_rule14_ablation.py  (Milestone 4f Step 4)
===============================================
Measure the effect of removing ':' from Rule 14 on:
  1. tests/real/session1  (real data against corrected expected.txt)
  2. A/B/C synthetic baselines

Rule 14 (index 13, 0-based):
    CURRENT : r"\s+(?=[)\]};:])"   -> removes spaces before ) ] } ; :
    NARROWED: r"\s+(?=[)\]};])"    -> removes spaces before ) ] } ;  (no colon)

Usage:
    .venv\Scripts\python tests\test_rule14_ablation.py
"""
import os
import sys
import re
import glob
import difflib
import copy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import videocode_core as vc

REAL_DIR   = os.path.join(ROOT, "tests", "real", "session1")
FIXTURES   = os.path.join(ROOT, "tests", "fixtures")
EXPECTED   = os.path.join(REAL_DIR, "expected.txt")

RULE14_CURRENT  = (re.compile(r"\s+(?=[)\]};:])"), "")
RULE14_NARROWED = (re.compile(r"\s+(?=[)\]};])"),  "")


def cer(ref_lines, hyp_lines):
    ref = " ".join(ref_lines)
    hyp = " ".join(hyp_lines)
    if not ref:
        return 0.0
    edits = sum(1 for a, b in zip(ref, hyp) if a != b) + abs(len(ref) - len(hyp))
    return edits / max(len(ref), 1)


def aligned_diff(ref_lines, hyp_lines):
    """Return (exact_matches, matcher) using SequenceMatcher."""
    ref_s = [l.strip() for l in ref_lines if l.strip()]
    hyp_s = [l.strip() for l in hyp_lines if l.strip()]
    exact = sum(1 for a, b in zip(ref_s, hyp_s) if a == b)
    return exact, len(ref_s), len(hyp_s)


def patch_rule14(fixups, new_rule):
    """Return a copy of fixups with rule 14 (index 13) replaced."""
    patched = list(fixups)
    if len(patched) > 13:
        patched[13] = new_rule
    return patched


def run_on_session1(label, fixups):
    pngs = sorted(glob.glob(os.path.join(REAL_DIR, "*.png")))
    if not pngs:
        print(f"  {label}: no PNGs in {REAL_DIR}")
        return None, None

    frames = []
    import cv2
    for i, p in enumerate(pngs):
        f = cv2.imread(p)
        if f is not None:
            frames.append((float(i), f))

    # Temporarily patch FIXUPS
    orig = list(vc.FIXUPS)
    vc.FIXUPS[:] = fixups
    try:
        code, _, stats = vc.extract_code_from_frames(
            frames, progress=lambda m: None
        )
    finally:
        vc.FIXUPS[:] = orig

    hyp_lines = [l for l in code.splitlines() if l.strip()]
    with open(EXPECTED, encoding="utf-8") as f:
        ref_lines = [l.rstrip() for l in f if l.strip()]

    exact, n_ref, n_hyp = aligned_diff(ref_lines, hyp_lines)
    c = cer(ref_lines, hyp_lines)
    return exact, n_ref, n_hyp, c, hyp_lines, ref_lines


def run_baseline_check(label, fixups):
    """Check whether A/B/C synthetic ground-truth still matches."""
    results = {}
    for variant in ("a", "b", "c"):
        video  = os.path.join(FIXTURES, f"variant_{variant}.mp4")
        gt_file = os.path.join(FIXTURES, f"ground_truth_{variant}.txt")
        if not os.path.exists(video) or not os.path.exists(gt_file):
            results[variant] = "MISSING"
            continue
        with open(gt_file, encoding="utf-8") as f:
            gt_text = f.read().strip()
        gt_lines = [l for l in gt_text.splitlines() if l.strip()]

        orig = list(vc.FIXUPS)
        vc.FIXUPS[:] = fixups
        try:
            code, _, stats = vc.extract_code(
                video, start=0, end=99999, region=None,
                samples_per_sec=2.0, min_stable=2,
                progress=lambda m: None,
            )
        finally:
            vc.FIXUPS[:] = orig

        hyp_lines = [l for l in code.splitlines() if l.strip()]
        if hyp_lines == gt_lines:
            results[variant] = "PASS"
        else:
            # count differences
            diffs = [(a, b) for a, b in zip(hyp_lines, gt_lines) if a != b]
            results[variant] = f"FAIL ({len(diffs)} diffs)"
    return results


def main():
    print("Milestone 4f — Rule 14 Ablation: effect of removing ':' from FIXUPS[13]")
    print("=" * 70)
    print(f"\nRule 14 CURRENT : {repr(RULE14_CURRENT[0].pattern)}")
    print(f"Rule 14 NARROWED: {repr(RULE14_NARROWED[0].pattern)}")

    orig_fixups = list(vc.FIXUPS)
    patched_fixups = patch_rule14(orig_fixups, RULE14_NARROWED)

    print("\n--- session1 real data ---")
    if os.path.exists(EXPECTED):
        r1 = run_on_session1("CURRENT", orig_fixups)
        r2 = run_on_session1("NARROWED", patched_fixups)

        if r1 and r2:
            exact1, nref1, nhyp1, c1, hyp1, ref1 = r1
            exact2, nref2, nhyp2, c2, hyp2, ref2 = r2

            print(f"\n  {'Version':<12} {'Exact':>7} {'/ Ref':>7} {'CER':>8}")
            print(f"  {'-'*12} {'-'*7} {'-'*7} {'-'*8}")
            print(f"  {'CURRENT':<12} {exact1:>7} {nref1:>7} {c1:>8.4f}")
            print(f"  {'NARROWED':<12} {exact2:>7} {nref2:>7} {c2:>8.4f}")

            # Find lines changed between current and narrowed
            changed = [(i+1, h1, h2) for i, (h1, h2) in enumerate(zip(hyp1, hyp2)) if h1 != h2]
            print(f"\n  Lines changed between CURRENT and NARROWED: {len(changed)}")
            for lineno, before, after in changed[:10]:
                print(f"    Line {lineno:3d}  CURRENT:  {repr(before)}")
                print(f"           NARROWED: {repr(after)}")
    else:
        print(f"  expected.txt not found at {EXPECTED}")

    print("\n--- A/B/C synthetic baselines ---")
    print("  Running with CURRENT fixups ...")
    base_current = run_baseline_check("CURRENT", orig_fixups)
    print("  Running with NARROWED fixups ...")
    base_narrowed = run_baseline_check("NARROWED", patched_fixups)

    print(f"\n  {'Variant':<10} {'CURRENT':<15} {'NARROWED':<15}")
    print(f"  {'-'*10} {'-'*15} {'-'*15}")
    for v in ("a", "b", "c"):
        print(f"  {v:<10} {base_current.get(v,'?'):<15} {base_narrowed.get(v,'?'):<15}")

    print("\n--- Recommendation ---")
    if os.path.exists(EXPECTED):
        r1 = run_on_session1("CURRENT", orig_fixups)
        r2 = run_on_session1("NARROWED", patched_fixups)
        if r1 and r2:
            _, _, _, c1, _, _ = r1
            _, _, _, c2, _, _ = r2
            if c2 < c1 - 0.001:
                print("  NARROWED is better on session1 (lower CER).")
                if all(base_narrowed[v] == "PASS" for v in ("a","b","c")):
                    print("  A/B/C baselines unaffected. RECOMMEND narrowing rule 14 (remove ':').")
                else:
                    print("  BUT A/B/C baselines change — do not apply without review.")
            elif c2 > c1 + 0.001:
                print("  NARROWED is worse on session1 — keep ':' in rule 14.")
            else:
                print("  No significant difference on session1 — keep ':' (safer).")

    print("\nDone.")


if __name__ == "__main__":
    main()
