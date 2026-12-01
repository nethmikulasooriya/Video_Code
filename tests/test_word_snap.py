"""
test_word_snap.py
=================
Unit tests for Milestone 4g Part 2: post-merge word snapping and changes.txt logging.
"""

import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from videocode_core import (
    snap_words,
    snap_words_in_sections,
    format_word_changes,
)


def test_positive_cases():
    # 1. "nul1" -> "null" (with null on another line / keyword)
    src = (
        "if (req.user == null) {\n"
        "    return\n"
        "}\n"
        "if (orderInfo.name == nul1) {\n"
        "}\n"
    )
    out, changes = snap_words(src)
    assert "nul1" not in out and out.count("null") == 2, f"Expected nul1 -> null, got:\n{out}"
    assert len(changes) == 1 and changes[0]["old"] == "nul1" and changes[0]["new"] == "null" and changes[0]["count"] == 1
    print("  ✓ 'nul1' -> 'null' (null on another line)")

    # Also test "nul1" -> "null" solely via language keyword (even if null isn't elsewhere)
    src_kw = "if (orderInfo.name == nul1) {\n}"
    out_kw, ch_kw = snap_words(src_kw)
    assert "== null)" in out_kw and len(ch_kw) == 1
    print("  ✓ 'nul1' -> 'null' (keyword fallback)")

    # 2. "orderiInfo" -> "orderInfo" (orderInfo twice elsewhere)
    src2 = (
        "const orderInfo = req.body\n"
        "if (orderInfo.name == null) {\n"
        "    orderiInfo.name = req.user.firstName\n"
        "}\n"
    )
    out2, ch2 = snap_words(src2)
    assert "orderiInfo" not in out2 and out2.count("orderInfo") == 3, f"Expected orderiInfo -> orderInfo, got:\n{out2}"
    assert len(ch2) == 1 and ch2[0]["old"] == "orderiInfo" and ch2[0]["new"] == "orderInfo"
    print("  ✓ 'orderiInfo' -> 'orderInfo' (orderInfo twice elsewhere)")

    # 3. Look-alike swaps: 0<->O, 0<->o, 5<->S, 8<->B, 6<->b, 9<->g, l<->I
    src3 = (
        "const Server = 1\n"
        "const Server2 = Server\n"
        "const x = 5erver\n"
        "const Status = 1\n"
        "const y = Status\n"
        "const z = 5tatus\n"
    )
    out3, ch3 = snap_words(src3)
    assert "5tatus" not in out3 and out3.count("Status") == 3, f"Expected 5tatus -> Status, got:\n{out3}"
    print("  ✓ Look-alike swap 5<->S ('5tatus' -> 'Status')")


def test_negative_cases():
    # user / users
    s_user = "const user = req.user\n// current users name\n"
    out, ch = snap_words(s_user)
    assert out == s_user and ch == [], f"user/users must NOT change: {ch}"
    print("  ✓ UNCHANGED: user / users")

    # value / values
    s_val = "const values = [1, 2]\nconst x = values.length\nconst value = 10\n"
    out, ch = snap_words(s_val)
    assert out == s_val and ch == [], f"value/values must NOT change: {ch}"
    print("  ✓ UNCHANGED: value / values")

    # item1 / item2
    s_item = "const item1 = 1\nconst y = item1\nconst item2 = 2\n"
    out, ch = snap_words(s_item)
    assert out == s_item and ch == [], f"item1/item2 must NOT change: {ch}"
    print("  ✓ UNCHANGED: item1 / item2")

    # color / colour
    s_color = "const colour = 'red'\nconst bg = colour\nconst color = 'blue'\n"
    out, ch = snap_words(s_color)
    assert out == s_color and ch == [], f"color/colour must NOT change: {ch}"
    print("  ✓ UNCHANGED: color / colour")

    # userId / userID
    s_uid = "const userId = 1\nconst a = userId\nconst userID = 2\n"
    out, ch = snap_words(s_uid)
    assert out == s_uid and ch == [], f"userId/userID must NOT change: {ch}"
    print("  ✓ UNCHANGED: userId / userID")

    # result / resul
    s_res = "const result = 1\nconst a = result\nconst resul = 2\n"
    out, ch = snap_words(s_res)
    assert out == s_res and ch == [], f"result/resul must NOT change: {ch}"
    print("  ✓ UNCHANGED: result / resul")

    # CSS measurement sizes like 450px / 40px and 10px / 100px
    s_css = "const a = '40px 40px'\nconst b = '450px'\nconst c = '100px 100px 100px'\nconst d = '10px'\n"
    out, ch = snap_words(s_css)
    assert out == s_css and ch == [], f"CSS sizes must NOT change: {ch}"
    print("  ✓ UNCHANGED: CSS measurements (450px/40px, 10px/100px)")


def test_cross_section_and_logging():
    sec1 = "const orderInfo = req.body\nconst x = orderInfo.id\n"
    sec2 = "orderiInfo.name = 'abc'\n"
    out_secs, changes = snap_words_in_sections([sec1, sec2])
    assert out_secs[1] == "orderInfo.name = 'abc'\n", f"Cross-section snap failed: {out_secs}"
    assert len(changes) == 1
    log_txt = format_word_changes(changes)
    assert "orderiInfo" in log_txt and "orderInfo" in log_txt and "count: 1" in log_txt
    print("  ✓ Cross-section snapping and format_word_changes verified")


def test_app_status_mentions_changes():
    import tkinter as tk
    from app import VideoCodeApp

    root = tk.Tk()
    root.withdraw()
    try:
        app = VideoCodeApp(root)
        fake_stats = {
            "removed": [{"text": "noise", "conf": 0.1, "rule": "garbage"}],
            "changes": [{"old": "nul1", "new": "null", "count": 1, "target_count": 1, "is_keyword": True}],
        }
        app._display_results("if (x == null) {\n}", [], r"D:\VideoCode\sessions\fake_sess", stats=fake_stats)
        status = app.lbl_status.cget("text")
        assert "see changes.txt" in status, f"Expected 'see changes.txt' in status, got: {status}"
        assert "see removed.txt" in status, f"Expected 'see removed.txt' in status, got: {status}"
        print(f"  ✓ App status line mentions changes.txt: {status}")
    finally:
        root.destroy()


def run_all():
    print("=" * 60)
    print("  Testing Milestone 4g Part 2: Word Snapping")
    print("=" * 60)
    test_positive_cases()
    test_negative_cases()
    test_cross_section_and_logging()
    test_app_status_mentions_changes()
    print("\nALL WORD SNAPPING UNIT TESTS PASSED ✓")


if __name__ == "__main__":
    run_all()
    sys.exit(0)
