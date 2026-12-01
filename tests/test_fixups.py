"""
test_fixups.py
==============
Unit tests for all FIXUPS rules and valid code punctuation in videocode_core.py,
verifying positive replacements, negative cases that must remain untouched,
and ensuring valid code punctuation is never dropped as garbage.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from videocode_core import (
    apply_fixups,
    is_garbage_line,
    filter_garbage_snapshots,
    Document,
)


def test_fixups_all():
    print("=" * 65)
    print("  Testing All FIXUPS Rules & Code Punctuation Whitelist")
    print("=" * 65)

    # 1. Cases that MUST change:
    must_change = [
        # New Milestone 4b additions:
        ("console. log(", "console.log("),
        ("const x = obj. method()", "const x = obj.method()"),
        ("route. js'", "route.js'"),
        ("require('./student. js')", "require('./student.js')"),
        ("'body-parser'';", "'body-parser';"),
        ("const mod = 'express'';", "const mod = 'express';"),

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

        # Milestone 4h Step 1: spaces before closing brackets/semicolons (excluding leading indent)
        ("print(area(10) )", "print(area(10))"),
        ("import x from 'mongoose' ;", "import x from 'mongoose';"),
    ]

    for orig, expected in must_change:
        res = apply_fixups(orig)
        assert res == expected, f"\n  FAIL: {orig}\n  Expected: {expected}\n  Got:      {res}"
        print(f"  ✓ {repr(orig)} -> {repr(res)}")

    # 2. Cases that must NOT change:
    must_not_change = [
        # Explicit test cases required by user:
        "// Done. Then we call it",
        'const msg = "Hello. World"',
        "name = ''",
        "f('')",
        "if (a == '') {",

        # Preserving intentional space before comma in real code:
        'app.use("/students" , studentRouter)',

        # Milestone 4h Step 1: preserve leading indentation on closing bracket lines
        "    },",
        "        })",
        "    ]",

        # Email / URL / Other @ usages:
        "mongodb+srv://admin:123@cluster...",
        "user1@example.com",
        "john.doe@company.org",
        "@decorator",
        "result = a @ b",  # Matrix multiplication in Python
        "email = 'test@example.com'",

        # Identifier edge cases:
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

    # 3. Punctuation Whitelist Verification in is_garbage_line:
    print("\n--- Verifying Code Punctuation Whitelist in is_garbage_line ---")
    valid_punct_lines = [
        ("+", 0.96),
        (">", 0.96),
        ("-", 0.90),
        ("<", 0.90),
        ("/", 0.90),
        ("=>", 0.90),
        ("/>", 0.90),
        ("</>", 0.90),
        ("*/", 0.90),
        ("/*", 0.90),
        ("{/*", 0.90),
        ("*/}", 0.90),
        ("==", 0.85),
        ("!=", 0.85),
        ("::", 0.85),
        ("};", 0.95),
        ("});", 0.95),
    ]

    for punct, conf in valid_punct_lines:
        is_garbage, reason = is_garbage_line(punct, conf, count=1, is_last_snap=False)
        assert not is_garbage, f"Valid code punctuation {repr(punct)} (conf {conf}) was incorrectly flagged as garbage! Reason: {reason}"
        print(f"  ✓ Valid punctuation preserved: {repr(punct)} (conf {conf})")

    # 4. Verify that real OCR garbage IS properly caught:
    print("\n--- Verifying Real Noise Detection in is_garbage_line ---")
    garbage_cases = [
        ("Kl/* id user passed or failet « /j]", 0.00, 1, False),
        ("« /j]", 0.10, 1, False),
        ("~ - _ . ~", 0.15, 1, False),
    ]
    for text, conf, cnt, is_last in garbage_cases:
        is_garbage, reason = is_garbage_line(text, conf, cnt, is_last)
        assert is_garbage, f"Garbage {repr(text)} should have been caught!"
        print(f"  ✓ Noise correctly caught: {repr(text)} -> {reason}")

    # 5. Milestone 4h Step 4: partial_ratio >= 80 protects blurry lines & session9 PNG 16
    print("\n--- Verifying Garbage Filter partial_ratio >= 80 Protection ---")
    snaps = [
        (1.0, [
            ("    if(orderInfo.name == null){", 0.90),
            ("        orderInfo.name = req.user.firstName +\" \"+r", 0.55),
            ("    //add current users name", 0.90),
        ]),
        (2.0, [
            ("    if(orderInfo.name == null)", 0.15),
            ("    |   orderinfo.name = req.user. FirstName fe", 0.00),
            ("    }", 0.93),
            ("    //add current users name", 0.90),
        ]),
    ]
    filt, removed = filter_garbage_snapshots(snaps)
    kept_texts = [t for t, _ in filt[1][1]]
    assert any("orderinfo.name" in t for t in kept_texts), (
        f"Expected orderinfo.name (conf 0.00) to be protected by partial_ratio >= 80, got {kept_texts}"
    )
    doc = Document()
    for _, s in filt:
        doc.add_snapshot(s)
    rendered, _ = doc.render()
    assert "orderInfo.name" in rendered or "orderinfo.name" in rendered, f"orderInfo.name missing:\n{rendered}"
    assert "\n    }\n" in rendered, f"Clean '    }}' was pushed out:\n{rendered}"
    print("  ✓ session9 PNG 16 pattern: 'orderinfo.name' (conf 0.00) kept and does not push out clean '    }'")

    print("\n  ALL FIXUP & PUNCTUATION TESTS PASSED ✓")
    return True


if __name__ == "__main__":
    ok = test_fixups_all()
    sys.exit(0 if ok else 1)
