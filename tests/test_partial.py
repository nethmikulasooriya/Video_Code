"""
test_partial.py
===============
Unit tests for horizontal scrolling / partial line handling in Document:
- Tails of long lines (>= 20 chars, partial_ratio >= 92 against full line) treated as partial.
- Unrelated lines (< 80 partial_ratio) not treated as partial.
- Short lines like "}" or ");" (len < 20) MUST NOT be treated as partial.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from rapidfuzz import fuzz
from videocode_core import Document


def test_partial_lines():
    print("=" * 60)
    print("  Testing Partial Line / Horizontal Scrolling Logic")
    print("=" * 60)

    doc = Document()

    full_line = '<span className="text-[40px] font-bold text-center w-[100px] h-[40px] mx-[10px] flex justify-center items-center">'
    tail_line = '40px] font-bold text-center w-[100px] h-[40px] mx-[10px] flex justify-center items-center">'
    unrelated_line = '<div className="w-full h-screen flex justify-center items-center flex-col">'
    short_brace = "}"
    short_paren = ");"
    short_ret = "return None"

    # 1. Verification of partial ratios
    tail_ratio = fuzz.partial_ratio(tail_line.strip(), full_line.strip())
    unrelated_ratio = fuzz.partial_ratio(unrelated_line.strip(), full_line.strip())
    print(f"  Tail vs Full ratio:      {tail_ratio:.1f} (expected >= 92)")
    print(f"  Unrelated vs Full ratio: {unrelated_ratio:.1f} (expected < 80)")
    assert tail_ratio >= 92, f"Expected tail_ratio >= 92, got {tail_ratio}"
    assert unrelated_ratio < 80, f"Expected unrelated_ratio < 80, got {unrelated_ratio}"

    # 2. Document method _is_partial_of
    assert doc._is_partial_of(tail_line, full_line) is True
    assert doc._is_partial_of(unrelated_line, full_line) is False

    # Short lines (< 20 chars) must NEVER be treated as partial:
    for short in [short_brace, short_paren, short_ret, "  }", "    );"]:
        assert doc._is_partial_of(short, full_line) is False, f"Short line {repr(short)} was incorrectly treated as partial!"
        print(f"  ✓ Short line {repr(short)} NOT treated as partial")

    # 3. Document end-to-end: Snapshot with full line, then snapshot with tail
    doc2 = Document()
    snap1 = [(full_line, 0.95), (short_brace, 0.95)]
    doc2.add_snapshot(snap1)
    assert len(doc2.lines) == 2

    # Now add snapshot with tail_line (scrolled right) and short_brace
    snap2 = [(tail_line, 0.90), (short_brace, 0.95)]
    doc2.add_snapshot(snap2)

    # Tail should NOT create a 3rd line!
    rendered, _ = doc2.render()
    lines = [l for l in rendered.splitlines() if l.strip()]
    print(f"  Rendered lines count: {len(lines)}")
    assert len(lines) == 2, f"Expected 2 lines, got {len(lines)}: {lines}"
    assert lines[0] == full_line, f"Expected full line preserved, got: {lines[0]}"
    assert lines[1] == short_brace

    print("\n  ALL PARTIAL LINE TESTS PASSED ✓")
    return True


if __name__ == "__main__":
    ok = test_partial_lines()
    sys.exit(0 if ok else 1)
