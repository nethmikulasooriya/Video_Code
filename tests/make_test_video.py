"""
make_test_video.py
==================
Generates synthetic tutorial videos with known ground-truth Python code.
Run once to create the test fixtures:

    .venv\\Scripts\\python tests\\make_test_video.py [a|b|c|d|all]

Output files (all inside tests/fixtures/):
    variant_a.mp4   - 1280x720,  7-line Python snippet
    variant_b.mp4   - 854x480,   same snippet downscaled
    variant_c.mp4   - 1280x720,  22-line program (17 non-blank) in a 12-line scrolling window
    variant_d.mp4   - 1280x720,  stress test: 18px font, short variable names, digits 0 & 8, mixed-case
    ground_truth_a.txt
    ground_truth_b.txt  (identical to a)
    ground_truth_c.txt
    ground_truth_d.txt
"""

import os
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
os.makedirs(FIXTURES, exist_ok=True)

FONT_PATH = r"C:\Windows\Fonts\consola.ttf"
if not os.path.exists(FONT_PATH):
    for name in ["cour.ttf", "lucon.ttf", "DejaVuSansMono.ttf"]:
        p = os.path.join(r"C:\Windows\Fonts", name)
        if os.path.exists(p):
            FONT_PATH = p
            break
    else:
        sys.exit("ERROR: No monospace font found in C:\\Windows\\Fonts")

# ---------------------------------------------------------------------------
# Colour palette (VS Code Dark+)
# ---------------------------------------------------------------------------
BG    = (30,  30,  30)   # #1E1E1E – editor background
FG    = (212, 212, 212)  # #D4D4D4 – default text

# ---------------------------------------------------------------------------
# Ground-truth code
# ---------------------------------------------------------------------------
# Variant A/B: 7 non-blank lines
CODE_AB_LINES = [
    "class Circle:",
    "    def __init__(self, radius):",
    "        self.radius = radius",
    "    def area(self):",
    "        return 3.14159 * self.radius ** 2",
    "    def __str__(self):",
    '        return f"Circle(r={self.radius})"',
]

# Variant C: 22 total lines, 17 non-blank (5 blank separators between sections).
CODE_C_LINES = [
    "import math",
    "",
    "class Shape:",
    "    def area(self):",
    "        return None",
    "",
    "class Circle(Shape):",
    "    def __init__(self, radius):",
    "        self.radius = radius",
    "    def area(self):",
    "        return math.pi * self.radius ** 2",
    "",
    "class Rectangle(Shape):",
    "    def __init__(self, width, height):",
    "        self.width = width",
    "        self.height = height",
    "    def area(self):",
    "        return self.width * self.height",
    "",
    "def print_area(shape):",
    '    print(f"Area: {shape.area():.2f}")',
    "",
]

# Variant D (Stress test):
# 18px font, short variable names (x = 10, i, n, self.r = r), digits 0 and 8, mixed-case names (Circle)
CODE_D_LINES = [
    "class Circle:",
    "    def __init__(self, r):",
    "        self.r = r",
    "        x = 10",
    "        n = 80",
    "    def calc(self, i):",
    "        return self.r * i + 0",
    "    def __str__(self):",
    '        return f"Circle(r={self.r})"',
]

# Milestone 4f: JS/JSON-like video with nested braces and correct closer indentation
CODE_BRACES_LINES = [
    "const config = {",
    "    server: {",
    "        host: 'localhost',",
    "        port: 3000",
    "    },",
    "    db: {",
    "        name: 'mydb'",
    "    }",
    "}",
]

# Milestone 4d: Alternating code files test
CODE_SECTIONS_A_LINES = [
    "class AccountManager:",
    "    def __init__(self, name):",
    "        self.name = name",
    "        self.balance = 200",
    "        self.config = {}",
    "    def get_balance(self):",
    "        return self.balance",
]

CODE_SECTIONS_B_LINES = [
    "class ReportGenerator:",
    "    def __init__(self, title):",
    "        self.title = title",
    "        self.count = 50",
    "        self.items = {}",
    "    def get_count(self):",
    "        return self.count",
]

# ---------------------------------------------------------------------------
# Video parameters
# ---------------------------------------------------------------------------
FPS          = 10   # frames per second
FONT_SIZE_PX = 20   # 20 px default for A, B, C
PAD_LEFT     = 50   # left margin (column-zero x)
PAD_TOP      = 40   # top margin
LINE_H       = 26   # pixel height per code line (matches 20 px font)
CURSOR_W     = 2    # cursor width in pixels
BLINK_HZ     = 1    # cursor toggles every BLINK_HZ * FPS frames


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_font(size=FONT_SIZE_PX):
    return ImageFont.truetype(FONT_PATH, size)


def _add_noise(frame, amount=2):
    """Very mild salt-and-pepper noise."""
    noise = np.random.randint(-amount, amount + 1, frame.shape, dtype=np.int16)
    return np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _make_blank(w, h):
    """BGR numpy array filled with the editor background colour."""
    return np.full((h, w, 3), BG, dtype=np.uint8)


def _render_lines(frame, lines, font, caret_col=None, caret_row=None, cursor_on=True, line_h=LINE_H, popup=None):
    """
    Draw `lines` (list of str) onto `frame`.
    If popup is provided: dict with 'x', 'y', 'lines', 'w', 'h'.
    Returns a new numpy BGR array.
    """
    h, w = frame.shape[:2]
    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)

    for row_idx, line in enumerate(lines):
        y = PAD_TOP + row_idx * line_h
        if y + line_h > h:
            break
        if line:
            draw.text((PAD_LEFT, y), line, font=font, fill=tuple(reversed(FG)))

    # Blinking cursor
    if cursor_on and caret_row is not None and caret_col is not None:
        cur_line = lines[caret_row] if caret_row < len(lines) else ""
        text_so_far = cur_line[:caret_col]
        bbox = draw.textbbox((0, 0), text_so_far, font=font)
        cx = PAD_LEFT + bbox[2]
        cy = PAD_TOP + caret_row * line_h
        draw.rectangle([cx, cy, cx + CURSOR_W, cy + line_h - 2],
                       fill=tuple(reversed(FG)))

    # Optional Popup / Tooltip (Milestone 4e)
    if popup:
        px = popup.get("x", PAD_LEFT + 250)
        py = popup.get("y", PAD_TOP + 2 * line_h)
        pw = popup.get("w", 340)
        ph = popup.get("h", 75)
        pop_lines = popup.get("lines", [])
        # Tooltip background and border
        draw.rectangle([px, py, px + pw, py + ph], fill=(45, 45, 48), outline=(90, 90, 95), width=1)
        pop_y = py + 6
        for pl in pop_lines:
            draw.text((px + 10, pop_y), pl, font=font, fill=(180, 210, 240))
            pop_y += line_h - 4

    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def _write_video(path, frames, fps, w, h):
    w = w if w % 2 == 0 else w + 1
    h = h if h % 2 == 0 else h + 1
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(path, fourcc, fps, (w, h))
    for f in frames:
        out.write(cv2.resize(f, (w, h)))
    out.release()
    print(f"  wrote {len(frames)} frames -> {path}")


# ---------------------------------------------------------------------------
# Video A/B builder
# ---------------------------------------------------------------------------

def build_video_ab(w=1280, h=720):
    font = load_font(FONT_SIZE_PX)
    frames = []
    typed = [""]
    cursor_row = 0

    def hold(n_frames):
        for i in range(n_frames):
            on = ((len(frames) + i) // BLINK_HZ) % 2 == 0
            blank = _make_blank(w, h)
            rendered = _render_lines(blank, typed, font,
                                     caret_row=cursor_row,
                                     caret_col=len(typed[cursor_row]),
                                     cursor_on=on, line_h=LINE_H)
            frames.append(_add_noise(rendered))

    for line_idx, line in enumerate(CODE_AB_LINES):
        typed[cursor_row] = ""
        for ch in line:
            typed[cursor_row] += ch
            hold(1)
        hold(FPS * 2)
        if line_idx < len(CODE_AB_LINES) - 1:
            typed.append("")
            cursor_row += 1

    hold(FPS)
    typed[4] = "        return 3.14159 * self.radius ** 3"
    hold(FPS * 2)
    typed[4] = "        return 3.14159 * self.radius ** 2"
    hold(FPS * 2)

    del typed[6]
    del typed[5]
    cursor_row = min(cursor_row, len(typed) - 1)
    hold(FPS * 2)
    typed.insert(5, "    def __str__(self):")
    typed.insert(6, '        return f"Circle(r={self.radius})"')
    cursor_row = 6
    hold(FPS * 3)

    return frames


# ---------------------------------------------------------------------------
# Video C builder (12-line scrolling window over 22-line program)
# ---------------------------------------------------------------------------

def build_video_c(w=1280, h=720, window_lines=12):
    font = load_font(FONT_SIZE_PX)
    frames = []
    all_lines = list(CODE_C_LINES)
    visible_start = 0

    def current_window():
        return all_lines[visible_start: visible_start + window_lines]

    def hold(n_frames, caret_row_in_window, caret_col):
        for i in range(n_frames):
            on = ((len(frames) + i) // BLINK_HZ) % 2 == 0
            blank = _make_blank(w, h)
            rendered = _render_lines(blank, current_window(), font,
                                     caret_row=caret_row_in_window,
                                     caret_col=caret_col,
                                     cursor_on=on, line_h=LINE_H)
            frames.append(_add_noise(rendered))

    def cur_row_in_win(line_idx):
        nonlocal visible_start
        row = line_idx - visible_start
        if row >= window_lines:
            visible_start = line_idx - window_lines + 1
            row = window_lines - 1
        return row

    for line_idx, line in enumerate(all_lines):
        if not line:
            row = cur_row_in_win(line_idx)
            hold(FPS // 2, row, 0)
            continue

        for char_count in range(1, len(line) + 1):
            row = cur_row_in_win(line_idx)
            hold(1, row, char_count)

        row = cur_row_in_win(line_idx)
        hold(FPS * 2, row, len(line))

    hold(FPS * 3, cur_row_in_win(len(all_lines) - 1), 0)
    return frames


# ---------------------------------------------------------------------------
# Video D builder (Stress test: 18px font, short variable names, digits 0 & 8)
# ---------------------------------------------------------------------------

def build_video_d(w=1280, h=720):
    font_size = 18
    line_h = 24
    font = load_font(font_size)
    frames = []
    typed = [""]
    cursor_row = 0

    def hold(n_frames):
        for i in range(n_frames):
            on = ((len(frames) + i) // BLINK_HZ) % 2 == 0
            blank = _make_blank(w, h)
            rendered = _render_lines(blank, typed, font,
                                     caret_row=cursor_row,
                                     caret_col=len(typed[cursor_row]),
                                     cursor_on=on, line_h=line_h)
            frames.append(_add_noise(rendered))

    for line_idx, line in enumerate(CODE_D_LINES):
        typed[cursor_row] = ""
        for ch in line:
            typed[cursor_row] += ch
            hold(1)
        hold(FPS * 2)
        if line_idx < len(CODE_D_LINES) - 1:
            typed.append("")
            cursor_row += 1

    hold(FPS * 3)
    return frames


# ---------------------------------------------------------------------------
# Video Sections builder (Milestone 4d: two alternating files with shared boilerplate)
# ---------------------------------------------------------------------------

def build_video_sections(w=1280, h=720):
    font = load_font(FONT_SIZE_PX)
    frames = []

    def hold(typed, cursor_row, n_frames):
        for i in range(n_frames):
            on = ((len(frames) + i) // BLINK_HZ) % 2 == 0
            blank = _make_blank(w, h)
            c_row = cursor_row if 0 <= cursor_row < len(typed) else len(typed) - 1
            rendered = _render_lines(blank, typed, font,
                                     caret_row=c_row,
                                     caret_col=len(typed[c_row]),
                                     cursor_on=on, line_h=LINE_H)
            frames.append(_add_noise(rendered))

    # Phase 1: Type File A (initial version with balance = 100)
    file_a_v1 = [
        "class AccountManager:",
        "    def __init__(self, name):",
        "        self.name = name",
        "        self.balance = 100",
        "        self.config = {}",
        "    def get_balance(self):",
        "        return self.balance",
    ]
    typed = [""]
    for line_idx, line in enumerate(file_a_v1):
        typed[line_idx] = ""
        for ch in line:
            typed[line_idx] += ch
            hold(typed, line_idx, 1)
        hold(typed, line_idx, FPS)
        if line_idx < len(file_a_v1) - 1:
            typed.append("")
    # Hold settled File A for 2.5 seconds (stable moment)
    hold(typed, len(typed) - 1, int(FPS * 2.5))

    # Phase 2: Switch to File B (blank screen transition)
    typed = [""]
    hold(typed, 0, FPS // 2)

    # Type File B
    for line_idx, line in enumerate(CODE_SECTIONS_B_LINES):
        typed[line_idx] = ""
        for ch in line:
            typed[line_idx] += ch
            hold(typed, line_idx, 1)
        hold(typed, line_idx, FPS)
        if line_idx < len(CODE_SECTIONS_B_LINES) - 1:
            typed.append("")
    # Hold settled File B for 2.5 seconds (stable moment)
    hold(typed, len(typed) - 1, int(FPS * 2.5))

    # Phase 3: Switch back to File A and edit line 4 (balance = 200)
    typed = list(file_a_v1)
    hold(typed, 3, FPS)
    typed[3] = "        self.balance = "
    hold(typed, 3, FPS)
    typed[3] = "        self.balance = 200"
    # Hold settled File A (updated) for 4.5 seconds with cursor on the last line
    hold(typed, len(typed) - 1, int(FPS * 4.5))

    return frames


# ---------------------------------------------------------------------------
# Video Popup / Tooltip builder (Milestone 4e)
# ---------------------------------------------------------------------------

def build_video_popup(w=1280, h=720):
    """
    Milestone 4e: ONE file typed over time, with a popup/tooltip of non-file text
    appearing next to the code for a few seconds and the cursor moving.
    """
    font = load_font(FONT_SIZE_PX)
    frames = []
    typed = [""]
    cursor_row = 0

    def hold(n_frames, popup=None):
        for i in range(n_frames):
            on = ((len(frames) + i) // BLINK_HZ) % 2 == 0
            blank = _make_blank(w, h)
            rendered = _render_lines(blank, typed, font,
                                     caret_row=cursor_row,
                                     caret_col=len(typed[cursor_row]),
                                     cursor_on=on, line_h=LINE_H,
                                     popup=popup)
            frames.append(_add_noise(rendered))

    # Type lines 0 to 2
    for line_idx in range(3):
        line = CODE_AB_LINES[line_idx]
        typed[cursor_row] = ""
        for ch in line:
            typed[cursor_row] += ch
            hold(1)
        hold(FPS)
        typed.append("")
        cursor_row += 1

    # Line 3: "    def area(self):"
    line_3 = CODE_AB_LINES[3]
    typed[cursor_row] = ""
    for ch in line_3:
        typed[cursor_row] += ch
        hold(1)
    hold(FPS)

    # Tooltip popup appears next to code for 3.5 seconds while cursor moves back and forth
    popup_info = {
        "x": PAD_LEFT + 280,
        "y": PAD_TOP + 2 * LINE_H,
        "w": 340,
        "h": 75,
        "lines": [
            "radius: float | int",
            "Documentation: circle radius",
            "Press Tab to insert",
        ],
    }

    orig_line3 = typed[cursor_row]
    for col_pos in range(len(orig_line3), 4, -1):
        typed[cursor_row] = orig_line3[:col_pos]
        hold(1, popup=popup_info)
    for col_pos in range(4, len(orig_line3) + 1):
        typed[cursor_row] = orig_line3[:col_pos]
        hold(2, popup=popup_info)

    # Popup closes! Continue typing lines 4 to 6
    for line_idx in range(4, len(CODE_AB_LINES)):
        typed.append("")
        cursor_row += 1
        line = CODE_AB_LINES[line_idx]
        typed[cursor_row] = ""
        for ch in line:
            typed[cursor_row] += ch
            hold(1)
        hold(FPS)

    # Hold final settled code for 3.5 seconds
    hold(int(FPS * 3.5))

    return frames


# ---------------------------------------------------------------------------
# Video Braces builder (Milestone 4f: nested JS object with indented closers)
# ---------------------------------------------------------------------------

def build_video_braces(w=1280, h=720):
    """
    One JS-like config object typed over time.
    Closing brackets (}  },  }) are INTENTIONALLY indented in the source.
    The OCR will read them at x≈0 (column 0); fix_closer_indentation must
    restore their correct indentation.
    """
    font = load_font(FONT_SIZE_PX)
    frames = []
    typed = [""]
    cursor_row = 0

    def hold(n_frames):
        for i in range(n_frames):
            on = ((len(frames) + i) // BLINK_HZ) % 2 == 0
            blank = _make_blank(w, h)
            rendered = _render_lines(blank, typed, font,
                                     caret_row=cursor_row,
                                     caret_col=len(typed[cursor_row]),
                                     cursor_on=on, line_h=LINE_H)
            frames.append(_add_noise(rendered))

    for line_idx, line in enumerate(CODE_BRACES_LINES):
        typed[cursor_row] = ""
        for ch in line:
            typed[cursor_row] += ch
            hold(1)
        hold(FPS * 2)
        if line_idx < len(CODE_BRACES_LINES) - 1:
            typed.append("")
            cursor_row += 1

    hold(FPS * 3)
    return frames


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    target = sys.argv[1].lower() if len(sys.argv) > 1 else "all"

    if target in ("all", "a", "b"):
        if target in ("all", "a") or not os.path.exists(os.path.join(FIXTURES, "variant_a.mp4")):
            print("Building variant A (1280x720) ...")
            frames_a = build_video_ab(1280, 720)
            _write_video(os.path.join(FIXTURES, "variant_a.mp4"), frames_a, FPS, 1280, 720)
        else:
            frames_a = None

        if target in ("all", "b") or not os.path.exists(os.path.join(FIXTURES, "variant_b.mp4")):
            print("Building variant B (854x480, downscaled from A) ...")
            if frames_a is None:
                frames_a = build_video_ab(1280, 720)
            frames_b = [cv2.resize(f, (854, 480)) for f in frames_a]
            _write_video(os.path.join(FIXTURES, "variant_b.mp4"), frames_b, FPS, 854, 480)

    if target in ("all", "c"):
        print("Building variant C (1280x720, scrolling 12-line window over 22-line program) ...")
        frames_c = build_video_c(1280, 720, window_lines=12)
        _write_video(os.path.join(FIXTURES, "variant_c.mp4"), frames_c, FPS, 1280, 720)

    if target in ("all", "d"):
        print("Building variant D (1280x720, stress test: 18px font, short vars, digits 0 & 8) ...")
        frames_d = build_video_d(1280, 720)
        _write_video(os.path.join(FIXTURES, "variant_d.mp4"), frames_d, FPS, 1280, 720)

    if target in ("all", "sections", "e"):
        print("Building variant sections (1280x720, alternating code files) ...")
        frames_sec = build_video_sections(1280, 720)
        _write_video(os.path.join(FIXTURES, "variant_sections.mp4"), frames_sec, FPS, 1280, 720)

    if target in ("all", "popup", "p"):
        print("Building variant popup (1280x720, code with temporary tooltip popup) ...")
        frames_pop = build_video_popup(1280, 720)
        _write_video(os.path.join(FIXTURES, "variant_popup.mp4"), frames_pop, FPS, 1280, 720)

    if target in ("all", "braces", "f"):
        print("Building variant braces (1280x720, nested JS object with indented closers) ...")
        frames_br = build_video_braces(1280, 720)
        _write_video(os.path.join(FIXTURES, "variant_braces.mp4"), frames_br, FPS, 1280, 720)

    # Write ground truth files
    gt_ab = "\n".join(CODE_AB_LINES)
    gt_c  = "\n".join(CODE_C_LINES)
    gt_d  = "\n".join(CODE_D_LINES)
    gt_sec_a = "\n".join(CODE_SECTIONS_A_LINES)
    gt_sec_b = "\n".join(CODE_SECTIONS_B_LINES)

    for name, text in [("ground_truth_a.txt", gt_ab),
                       ("ground_truth_b.txt", gt_ab),
                       ("ground_truth_c.txt", gt_c),
                       ("ground_truth_d.txt", gt_d),
                       ("ground_truth_sections_a.txt", gt_sec_a),
                       ("ground_truth_sections_b.txt", gt_sec_b),
                       ("ground_truth_braces.txt", "\n".join(CODE_BRACES_LINES))]:
        p = os.path.join(FIXTURES, name)
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"  wrote {p}")

    print("All requested fixtures updated in tests/fixtures/")


if __name__ == "__main__":
    main()
