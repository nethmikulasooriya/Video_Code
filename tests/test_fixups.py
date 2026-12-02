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
    fix_dot_spacing,
    should_flag_yellow,
    build_snapshots,
    is_garbage_line,
    filter_garbage_snapshots,
    extract_code,
    extract_code_from_frames,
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

        # Milestone 4j Step 2c: OCR '{' for '[' in array indexing
        ("products{i]", "products[i]"),
        ("orderInfo.products{i].quantity", "orderInfo.products[i].quantity"),
        ("labelledTotal += (item.labelledPrice * orderInfo.products{i].quantity)", "labelledTotal += (item.labelledPrice * orderInfo.products[i].quantity)"),

        # Milestone 4k Step 4: dot spacing
        ("const userSchema = mongoose. Schema ({", "const userSchema = mongoose.Schema({"),
        ("labelledTotal += (item. labelledPrice * x)", "labelledTotal += (item.labelledPrice * x)"),
        ("x = 1. Next", "x = 1.Next"),  # documented side effect on float-like number followed by identifier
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

        # Milestone 4j Step 2c negative cases (must NOT replace '{' with '['):
        "const a = {b: 1}",
        "if(a){b[0]}",
        "`hello ${name}`",
        "const {a, b} = props",
        "foo{bar}",

        # Milestone 4k Step 4 negative cases (comments & strings untouched by apply_fixups/fix_dot_spacing):
        "# end. Next",
        "print('a. b')",
        "return a + b // total. Sum",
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

    # 6. Milestone 4j Step 2b: build_snapshots word-gap spacing (< 0.5 * cw joins without space)
    print("\n--- Verifying Milestone 4j Word-Gap Joining in build_snapshots ---")
    # Build synthetic OCR rows with cw ~= 10.0 from adjacent 'const' + 'total' + '= 0;' gaps (x1->x2 width ~9px, gap 10px)
    sample_items = [
        (0.0, [
            # Standard 1-char-wide gaps to establish cw ~ 10.0
            {"text": "let", "x1": 100, "x2": 130, "yc": 28, "h": 16, "conf": 0.95},
            {"text": "a", "x1": 140, "x2": 150, "yc": 28, "h": 16, "conf": 0.95},
            {"text": "=", "x1": 160, "x2": 170, "yc": 28, "h": 16, "conf": 0.95},
            {"text": "1;", "x1": 180, "x2": 200, "yc": 28, "h": 16, "conf": 0.95},
            {"text": "let", "x1": 100, "x2": 130, "yc": 53, "h": 16, "conf": 0.95},
            {"text": "b", "x1": 140, "x2": 150, "yc": 53, "h": 16, "conf": 0.95},
            {"text": "=", "x1": 160, "x2": 170, "yc": 53, "h": 16, "conf": 0.95},
            {"text": "2;", "x1": 180, "x2": 200, "yc": 53, "h": 16, "conf": 0.95},
            # Tight split box (gap = 2px < 0.5 * cw) vs normal space (gap = 10px >= 0.5 * cw)
            {"text": "const", "x1": 100, "x2": 150, "yc": 78, "h": 16, "conf": 0.95},
            {"text": "x", "x1": 160, "x2": 170, "yc": 78, "h": 16, "conf": 0.95},
            {"text": "=", "x1": 180, "x2": 190, "yc": 78, "h": 16, "conf": 0.95},
            {"text": "new", "x1": 200, "x2": 230, "yc": 78, "h": 16, "conf": 0.95},
            {"text": "mongoose.", "x1": 240, "x2": 330, "yc": 78, "h": 16, "conf": 0.95},
            {"text": "Schema({", "x1": 332, "x2": 412, "yc": 78, "h": 16, "conf": 0.95},
        ]),
    ]
    snaps_built = build_snapshots(sample_items, strip_numbers=False)
    line_texts = [t for t, _ in snaps_built[0][1]]
    assert any("const x = new mongoose.Schema({" in lt for lt in line_texts), (
        f"Expected gap < 0.5*cw to join 'mongoose.' and 'Schema({{' with no space, got {line_texts}"
    )
    print("  ✓ Word boxes with gap < 0.5*cw joined without space; >= 0.5*cw kept spaced")

    print("\n  ALL FIXUP & PUNCTUATION TESTS PASSED ✓")
    return True


def test_last_line_low_conf_highlight_box_headless():
    """Milestone 4j Part 2a headless test: last typed line with highlight boxes & low confidence survives and is highlighted yellow."""
    import tkinter as tk
    from unittest.mock import patch
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import videocode_core as vc
    from app import VideoCodeApp

    print("\n--- Headless Test: Last Typed Line With Low Conf & Highlight Boxes ---")
    try:
        font = ImageFont.truetype("consola.ttf", 18)
    except Exception:
        font = ImageFont.load_default()

    def make_code_frame(lines_spec, highlight_last_parens=False):
        img = Image.new("RGB", (900, 260), (30, 30, 30))
        draw = ImageDraw.Draw(img)
        y = 30
        for idx, line in enumerate(lines_spec):
            if highlight_last_parens and idx == len(lines_spec) - 1:
                # Draw VS Code-style matching-bracket outline boxes around '(' and ')'
                for ch_idx, ch in enumerate(line):
                    if ch in ("(", ")"):
                        x_box = 40 + ch_idx * 10
                        draw.rectangle([x_box - 1, y - 1, x_box + 10, y + 20], outline=(140, 140, 140), width=1)
            draw.text((40, y), line, font=font, fill=(212, 212, 212))
            y += 28
        return np.array(img)[:, :, ::-1].copy()

    base_lines = [
        "function calc(items) {",
        "    let total = 0;",
        "    for (const item of items) {",
        "        total += item.price;",
        "    }",
    ]
    last_line_text = "    labelledTotal += (item.labelledPrice * item.qty);"

    f1 = make_code_frame(base_lines)
    f2 = make_code_frame(base_lines)
    f3 = make_code_frame(base_lines + [last_line_text], highlight_last_parens=True)

    real_ocr_frame = vc.ocr_frame

    def ocr_with_low_conf_last_line(frame, engine="tesseract", scale=2):
        items = real_ocr_frame(frame, engine=engine, scale=scale)
        # Force the last typed line (bottom-most row when present) to simulate highlight-box low OCR conf (< 0.35)
        if items:
            max_y = max(b["yc"] for b in items)
            row_texts = [b["text"] for b in items if abs(b["yc"] - max_y) <= 12]
            if any("labelledTotal" in t or "labelledPrice" in t for t in row_texts):
                for b in items:
                    if abs(b["yc"] - max_y) <= 12:
                        b["conf"] = 0.28
        return items

    with patch.object(vc, "ocr_frame", side_effect=ocr_with_low_conf_last_line):
        code, review, stats = extract_code_from_frames(
            [(1.0, f1), (2.0, f2), (3.0, f3)],
            strip_numbers=True,
        )

    assert "labelledTotal" in code, f"Last typed low-conf line vanished!\ncode:\n{code}\nremoved:\n{stats['removed']}"
    assert any("labelledTotal" in txt and conf < 0.85 for _, txt, conf in review), (
        f"Expected last typed low-conf line in review list for yellow highlight, got: {review}"
    )

    # Also verify headless UI highlights it yellow in Text widget
    root = tk.Tk()
    root.withdraw()
    try:
        gui = VideoCodeApp(root)
        gui._display_results(code, review, "sessions/fake_4j", stats)
        root.update()
        yellow_ranges = gui.text_area.tag_ranges("low_conf")
        assert len(yellow_ranges) >= 2, f"Expected yellow low_conf highlight tag, got {yellow_ranges}"
        highlighted = "\n".join(
            gui.text_area.get(yellow_ranges[k], yellow_ranges[k + 1])
            for k in range(0, len(yellow_ranges), 2)
        )
        assert "labelledTotal" in highlighted, f"Expected labelledTotal to be highlighted yellow, got {repr(highlighted)}"
        print(f"  ✓ Last typed line survived (conf < 0.35 with highlight boxes) and tagged yellow: {repr(highlighted)}")
    finally:
        root.destroy()
    return True


def test_dot_spacing_unit():
    """Milestone 4k Item 4 unit tests directly against fix_dot_spacing."""
    print("\n--- Testing fix_dot_spacing (Milestone 4k Item 4) ---")
    pos = [
        ("const userSchema = mongoose. Schema ({", "const userSchema = mongoose.Schema({"),
        ("labelledTotal += (item. labelledPrice * x)", "labelledTotal += (item.labelledPrice * x)"),
        ("x = 1. Next", "x = 1.Next"),
    ]
    for src, exp in pos:
        got = fix_dot_spacing(src)
        assert got == exp, f"FAIL fix_dot_spacing({src!r}): expected {exp!r}, got {got!r}"
        print(f"  ✓ {src!r} -> {got!r}")

    neg = [
        "// Done. Then we call it",
        "# end. Next",
        'const msg = "Hello. World"',
        "print('a. b')",
        "return a + b  // total. Sum",
    ]
    for src in neg:
        got = fix_dot_spacing(src)
        assert got == src, f"FAIL fix_dot_spacing negative({src!r}): got {got!r}"
        print(f"  ✓ UNCHANGED: {got!r}")
    return True


def test_confidence_aware_replace():
    """Milestone 4k Item 3: protect conf >= 0.7 lines against conf < 0.35 garbage replace."""
    print("\n--- Testing Confidence-Aware Replace (Milestone 4k Item 3) ---")
    doc = Document()
    doc.add_snapshot([
        ("    email: {", 0.94),
        ("        type: String,", 0.92),
        ("        required: true,", 0.91),
        ("        unique: true,", 0.90),
        ("    },", 0.95),
    ])
    doc.add_snapshot([
        ("    email: {", 0.94),
        ("        unayuc » tiac", 0.20),
        ("        unique: true,", 0.90),
        ("    },", 0.95),
    ])
    rendered, _ = doc.render()
    assert "type: String," in rendered, f"High-conf line was overwritten by low-conf garbage!\n{rendered}"
    assert "required: true," in rendered, f"High-conf line lost in low-conf 2-for-1 replace!\n{rendered}"
    assert "unayuc" not in rendered, f"Low-conf garbage leaked into output!\n{rendered}"
    assert any("unayuc" in rec["text"] and rec["rule"].startswith("low_conf_replace:") for rec in doc.removed_records), (
        f"Expected rejected reading logged to removed_records, got: {doc.removed_records}"
    )

    # Normal edit with good confidence MUST still replace as usual:
    doc2 = Document()
    doc2.add_snapshot([("    radius = r", 0.95)])
    doc2.add_snapshot([("    radius = r * 2", 0.92)])
    rendered2, _ = doc2.render()
    assert "radius = r * 2" in rendered2
    print("  ✓ Confidence-aware replace protected clean lines & logged rejected garbage; normal edit still works")
    return True


def test_clipped_top_edge_scrolling_video():
    """Milestone 4k Item 2: synthetic scrolling video with half-visible top-edge line produces no garbage."""
    print("\n--- Synthetic Scrolling Video Test: Half-Visible Top Edge Line ---")
    import tempfile
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.truetype("consola.ttf", 24)
    except Exception:
        font = ImageFont.load_default()

    lines = [
        "function buildProfile(user) {",
        "    const email = user.email;",
        "    const firstName = user.first;",
        "    const lastName = user.last;",
        "    const role = user.role;",
        "    const active = true;",
        "    const verified = true;",
        "    return firstName + lastName;",
        "}",
    ]
    W, H = 900, 260

    def draw_scrolled_frame(scroll_y):
        img = Image.new("RGB", (W, H), (250, 250, 250))
        draw = ImageDraw.Draw(img)
        y = 18 - scroll_y
        for line in lines:
            draw.text((30, y), line, font=font, fill=(20, 20, 20))
            y += 34
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    # Phase 1 (0..2s): lines 0..5 fully visible
    # Phase 2 (2..4s): scrolled so line 2 ("const firstName = ...") is half-clipped at the top edge (y = -14 px),
    # bringing lines 3..7 cleanly into view
    tmp_dir = tempfile.mkdtemp(prefix="vc_clip_test_")
    video_path = os.path.join(tmp_dir, "scroll_clip.mp4")
    fps = 10.0
    writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    try:
        f_top = draw_scrolled_frame(0)
        f_clipped = draw_scrolled_frame(100)  # line 2 top at 18 + 68 - 100 = -14 px (half-visible at y=0..10!)
        for _ in range(20):
            writer.write(f_top)
        for _ in range(20):
            writer.write(f_clipped)
        writer.release()

        code, review, stats = extract_code(video_path, 0, 5, progress=lambda m: None)
    finally:
        try:
            os.remove(video_path)
            os.rmdir(tmp_dir)
        except OSError:
            pass

    got_lines = [l.strip() for l in code.splitlines() if l.strip()]
    for exp_line in [l.strip() for l in lines[:7]]:
        assert exp_line in got_lines, f"Expected scrolled line {exp_line!r} preserved:\n{code}"
    # Every line emitted must come cleanly from the real code lines (no clipped partial garbage)
    expected_set = {l.strip() for l in lines}
    bad = [g for g in got_lines if g not in expected_set]
    assert not bad, f"Unexpected clipped/garbage line(s) in synthetic scrolling video output: {bad}\nFULL CODE:\n{code}"
    print(f"  ✓ Synthetic scrolling video with half-visible top line produced 0 garbage lines ({len(got_lines)} clean lines)")
    return True


def test_yellow_flag_rules():
    """Milestone 4l Item 3 unit tests for should_flag_yellow and legacy switch."""
    import app as app_mod

    print("\n--- Testing Milestone 4l Yellow Flag Rule & Legacy Constant ---")
    assert hasattr(app_mod, "USE_LEGACY_LOW_CONF_RULE")
    assert hasattr(app_mod, "LOW_CONF_THRESHOLD")
    assert app_mod.USE_LEGACY_LOW_CONF_RULE is False
    assert app_mod.LOW_CONF_THRESHOLD == 0.85

    # New rule R2: conf < 0.50 OR (sightings <= 2 and conf < 0.75) OR suspicious char OR odd quotes
    assert should_flag_yellow("const x = 1;", conf=0.49, sightings=5, legacy=False) is True
    assert should_flag_yellow("const x = 1;", conf=0.70, sightings=2, legacy=False) is True
    assert should_flag_yellow("const x = 1;", conf=0.70, sightings=5, legacy=False) is False
    assert should_flag_yellow("const x = 1;", conf=0.70, sightings=5, low_conf=0.85, legacy=True) is True
    assert should_flag_yellow("console.log(|'hi')", conf=0.90, sightings=5, legacy=False) is True
    assert should_flag_yellow("cluster@.net", conf=0.90, sightings=5, legacy=False) is True
    assert should_flag_yellow("const x = 'unclosed", conf=0.92, sightings=4, legacy=False) is True
    assert should_flag_yellow("    })", conf=0.92, sightings=4, legacy=False) is False
    print("  ✓ Yellow-flag signals, false-alarm reduction (multi-sighting conf 0.70), and legacy constant verified")
    return True


if __name__ == "__main__":
    ok = (
        test_fixups_all()
        and test_last_line_low_conf_highlight_box_headless()
        and test_dot_spacing_unit()
        and test_confidence_aware_replace()
        and test_clipped_top_edge_scrolling_video()
        and test_yellow_flag_rules()
    )
    sys.exit(0 if ok else 1)
