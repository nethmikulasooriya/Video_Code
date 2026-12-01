"""
test_closer_indent.py
======================
Unit tests for Milestone 4f: fix_closer_indentation.
Tests:
  (a) text-level unit tests with nested braces, }), },  and ]
  (b) lines that must NOT change (opener scrolled away, comment lines, etc.)
  (c) synthetic JS/JSON-like video: closers must be indented after OCR fix
"""
import sys
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from videocode_core import fix_closer_indentation, extract_code, extract_code_from_frames


def check(label, got, expected):
    if got == expected:
        print(f"  ✓ {label}")
    else:
        print(f"  ✗ {label}")
        for i, (g, e) in enumerate(zip(got, expected)):
            if g != e:
                print(f"    Line {i}: got    {repr(g)}")
                print(f"    Line {i}: expect {repr(e)}")
        if len(got) != len(expected):
            print(f"    Length mismatch: got {len(got)}, expected {len(expected)}")
        raise AssertionError(f"FAIL: {label}")


def test_basic_nested_braces():
    lines = [
        "const obj = {",
        "    status: {",
        "        code: 200",
        "},",             # should become "    },"
        "    name: 'test'",
        "}",             # should stay "}"
    ]
    result = fix_closer_indentation(lines)
    expected = [
        "const obj = {",
        "    status: {",
        "        code: 200",
        "    },",         # fixed to match opener indent
        "    name: 'test'",
        "}",             # outermost brace: opener at 0 → stays at 0
    ]
    check("Basic nested braces: }. and }", result, expected)


def test_combined_closer_paren_brace():
    lines = [
        "mongoose.connect(url, {",
        "    useNewUrlParser: true",
        "})",             # first closer is }, opener { was at indent 0
    ]
    result = fix_closer_indentation(lines)
    expected = [
        "mongoose.connect(url, {",
        "    useNewUrlParser: true",
        "})",             # outer { was at indent 0 → stays at 0
    ]
    check("Combined })", result, expected)


def test_array_closer():
    lines = [
        "const arr = [",
        "    'a',",
        "    'b'",
        "]",             # opener [ at indent 0 → ] stays at 0
    ]
    result = fix_closer_indentation(lines)
    check("Array closer ]", result, lines)  # unchanged


def test_nested_indented_closer():
    lines = [
        "function foo() {",
        "    if (x) {",
        "        doSomething();",
        "}",             # should become "    }" (matches "if (x) {" at indent 4)
        "}",             # outermost: matches "function foo() {" at indent 0
    ]
    result = fix_closer_indentation(lines)
    expected = [
        "function foo() {",
        "    if (x) {",
        "        doSomething();",
        "    }",         # fixed: matches if block at indent 4
        "}",             # fixed: matches function at indent 0
    ]
    check("Nested indented closers", result, expected)


def test_orphan_closer_unchanged():
    """Opener scrolled away: leave the closer unchanged."""
    lines = [
        "    code: 200",
        "}",             # orphan – opener not in this slice, leave unchanged
    ]
    result = fix_closer_indentation(lines)
    check("Orphan closer (opener scrolled away) is unchanged", result, lines)


def test_comment_lines_skipped():
    """Comment lines are not modified."""
    lines = [
        "function bar() {",
        "    // { nested inside comment, ignored",
        "    return 1;",
        "}",
    ]
    result = fix_closer_indentation(lines)
    check("Comment lines not modified", result, lines)


def test_paren_closer():
    lines = [
        "app.use(",
        "    express.json()",
        ")",              # opener ( at indent 0 → ) stays at 0
    ]
    result = fix_closer_indentation(lines)
    check("Paren closer )", result, lines)


def test_brace_comma():
    """Real session1 pattern: status: { ... }."""
    lines = [
        "const result = {",
        "    status: {",
        "        value: 42",
        "    },",         # already correct indent 4
        "    ok: true",
        "}",
    ]
    result = fix_closer_indentation(lines)
    check("Already-correct indentation unchanged", result, lines)


def test_deep_nesting():
    lines = [
        "a({",           # indent 0, {
        "    b([",       # indent 4, [
        "        c,",
        "]",             # first closer is ]: opener [ at indent 4 → "    ]"
        "})",            # first closer is }: opener { at indent 0 → "})"
    ]
    result = fix_closer_indentation(lines)
    expected = [
        "a({",
        "    b([",
        "        c,",
        "    ]",
        "})",
    ]
    check("Deep nesting: ] then })", result, expected)


# ---------------------------------------------------------------------------
# Safety tests (Milestone 4f review item 4)
# ---------------------------------------------------------------------------

def test_misread_opener_paren_instead_of_brace():
    """Safety 1: opener bracket type mismatch (e.g. 'try(' instead of 'try {').
    The closer '}' must NOT be indented under '('."""
    lines = [
        "    try(",
        "        doSomething();",
        "}",
    ]
    result = fix_closer_indentation(lines)
    # The '}' must NOT match 'try(' because '(' != '{', and opener is not '{'.
    check("Misread opener try( instead of try { leaves closer unchanged", result, lines)


def test_closer_indent_not_greater_than_previous():
    """Safety 2: closer cannot have greater indentation than the preceding line."""
    lines = [
        "        class Foo {",
        "    def bar():",
        "}",
    ]
    # Opener is at indent 8, but line directly above closer is at indent 4.
    # 8 > 4 -> closer must NOT jump to 8!
    result = fix_closer_indentation(lines)
    check("Closer indent <= previous line indent prevents runaway indent", result, lines)


# ---------------------------------------------------------------------------
# (c) Synthetic JS/JSON braces video test (Milestone 4f Step 3b & review item 2)
# ---------------------------------------------------------------------------

def test_braces_video():
    """
    Run extract_code on variant_braces.mp4 and verify inner closer is indented.
    (Note: after fixing Rule 14 in Milestone 4h so it no longer strips leading
    indentation, OCR already preserves '    }' at indent 4 on this synthetic video;
    the unit tests above verify fix_closer_indentation on column-0 closers directly.)
    """
    fixtures = os.path.join(os.path.dirname(__file__), "fixtures")
    video_path = os.path.join(fixtures, "variant_braces.mp4")
    if not os.path.exists(video_path):
        print("  SKIP test_braces_video: variant_braces.mp4 not found")
        return

    text_on, _, _ = extract_code(
        video_path, start=0, end=99999, region=None,
        samples_per_sec=2.0, min_stable=2,
        progress=lambda msg: None,
    )
    lines_on = [ln for ln in text_on.splitlines() if ln.strip()]
    indented_closers_on = [ln for ln in lines_on if ln == "    }"]

    if not indented_closers_on:
        raise AssertionError(f"Expected closer indented to '    }}' with fix ON! Got: {lines_on}")
    print("  ✓ Braces video: inner closer correctly indented to '    }'")


def run_all():
    print("=" * 60)
    print("  Testing fix_closer_indentation (Milestone 4f)")
    print("=" * 60)
    test_basic_nested_braces()
    test_combined_closer_paren_brace()
    test_array_closer()
    test_nested_indented_closer()
    test_orphan_closer_unchanged()
    test_comment_lines_skipped()
    test_paren_closer()
    test_brace_comma()
    test_deep_nesting()
    test_misread_opener_paren_instead_of_brace()
    test_closer_indent_not_greater_than_previous()
    test_braces_video()
    print("\nALL CLOSER INDENTATION UNIT TESTS PASSED ✓")


if __name__ == "__main__":
    run_all()
    sys.exit(0)
