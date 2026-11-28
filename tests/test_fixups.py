"""
test_fixups.py
==============
Unit tests for all FIXUPS rules in videocode_core.py, verifying both
positive replacements and negative test cases that must remain untouched.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from videocode_core import apply_fixups


def test_fixups_all():
    print("=" * 60)
    print("  Testing All FIXUPS Rules (Positive & Negative)")
    print("=" * 60)

    # 1. Cases that MUST change:
    must_change = [
        # Curly double quotes
        ('console.log(“hello”);', 'console.log("hello");'),
        ('const x = „val‟;', 'const x = "val";'),
        # Curly single quotes
        ("import express from ‘express’;", "import express from 'express';"),
        ("const str = ‚world‛;", "const str = 'world';"),
        # Stray space before dot
        ("app .use(bodyParser.json())", "app.use(bodyParser.json())"),
        ("bodyParser . json()", "bodyParser.json()"),
        ("res) .then(()=>{", "res).then(()=>{"),
        ("console .log('msg')", "console.log('msg')"),
        ("console . log('msg')", "console.log('msg')"),
        # MongoDB query operators
        ("sregex: 'abc'", "$regex: 'abc'"),
        ("foptions: 'i'", "$options: 'i'"),
        ("5exists: true", "$exists: true"),
        ("§group: 'author'", "$group: 'author'"),
        ("felemMatch: { a: 1 }", "$elemMatch: { a: 1}"),
        # Tailwind color swatch icons
        ('<button className="Mbg-blue-600 text-white">', '<button className="bg-blue-600 text-white">'),
        ('<div className="Mlbg-blue-600 Mtext-white">', '<div className="bg-blue-600 text-white">'),
        ('<span className="Mborder-gray-200">', '<span className="border-gray-200">'),
        # useState(@) -> useState(0)
        ("const [count, setCount] = useState(@)", "const [count, setCount] = useState(0)"),
        ("useState(@)", "useState(0)"),
        # CSS / percent @ -> 0
        ("width: 1@px;", "width: 10px;"),
        ("margin: 2@rem;", "margin: 20rem;"),
        ("font-size: 1@em;", "font-size: 10em;"),
        ("height: 5@vh;", "height: 50vh;"),
        ("width: 8@vw;", "width: 80vw;"),
        ("opacity: 5@%;", "opacity: 50%;"),
        ("padding: 1@px 2@rem;", "padding: 10px 20rem;"),
    ]

    for orig, expected in must_change:
        res = apply_fixups(orig)
        assert res == expected, f"\n  FAIL: {orig}\n  Expected: {expected}\n  Got:      {res}"
        print(f"  ✓ {repr(orig)} -> {repr(res)}")

    # 2. Cases that must NOT change:
    must_not_change = [
        "mongodb+srv://admin:123@cluster...",
        "user1@example.com",
        "john.doe@company.org",
        "@decorator",
        "result = a @ b",  # Matrix multiplication in Python
        "email = 'test@example.com'",
        "const Mtext = 5",
        "Material-UI text-sm",
        "items.map(M => M.id)",
        "const my_regex = 1",
        "let regex: string = 'test'",
    ]

    for text in must_not_change:
        res = apply_fixups(text)
        assert res == text, f"\n  FAIL (should not change): {repr(text)}\n  Got: {repr(res)}"
        print(f"  ✓ UNCHANGED: {repr(res)}")

    print("\n  ALL FIXUP TESTS PASSED ✓")
    return True


if __name__ == "__main__":
    ok = test_fixups_all()
    sys.exit(0 if ok else 1)
