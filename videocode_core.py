import re
import statistics
from collections import Counter
from difflib import SequenceMatcher

import cv2
import numpy as np
from rapidfuzz import fuzz

# Default image upscale factor before passing to Tesseract.
# Milestone 4l confirmed 2.0 across all 6 keyed sessions (2.5 and 3.0 each worsened CER on 4/6 sessions).
DEFAULT_UPSCALE = 2.0

# Milestone 4l yellow-flag rule switch: keep old (conf < low_conf) rule behind this constant.
USE_LEGACY_YELLOW_FLAG = False
_SUSPICIOUS_FLAG_CHARS = ("@", "\u00ae", "|", "\u201c", "\u201d")

# Document grouping thresholds for detecting multiple screens/sections (Milestone 4e)
# Lines with rapidfuzz ratio >= SECTION_FUZZY_RATIO are considered matching lines between snapshots.
SECTION_FUZZY_RATIO = 88
# Symmetric overlap threshold with previous snapshot: matching lines / smaller line count >= 0.30 stays in section.
SECTION_PREV_OVERLAP_THRESHOLD = 0.30
# Overlap threshold when comparing snapshot with earlier sections (share of snapshot lines).
SECTION_OVERLAP_THRESHOLD = 0.30
# Post-merge threshold: merge sections sharing their first line or at least 50% of their lines.
SECTION_MERGE_LINE_SHARE = 0.50


# ---------------------------------------------------------------- helpers
def to_seconds(t):
    """'2:15' -> 135.0, '1:02:03' -> 3723.0, 90 -> 90.0"""
    if isinstance(t, (int, float)):
        return float(t)
    total = 0.0
    for part in str(t).split(":"):
        total = total * 60 + float(part)
    return total


def video_info(video):
    cap = cv2.VideoCapture(video)
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS) or 30.0,
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    info["duration"] = info["frames"] / info["fps"]
    cap.release()
    return info


def get_frame(video, t, region=None):
    """One frame at time t (seconds). Used for choosing the code box."""
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_MSEC, to_seconds(t) * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError("Could not read a frame at that time")
    if region:
        x1, y1, x2, y2 = region
        frame = frame[y1:y2, x1:x2]
    return frame


# ------------------------------------------------ step 1-3: find stable frames
def _thumb(img, width=640):
    h, w = img.shape[:2]
    width = min(width, w)
    small = cv2.resize(img, (width, max(1, int(h * width / w))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def _changed(a, b, pixel_thresh=40):
    """
    True if something text-sized changed between two thumbnails.
    A blinking cursor is a thin 1-2 px bar, so it is ignored; a typed character is a blob.
    """
    if a is None or b is None or a.shape != b.shape:
        return True
    mask = (cv2.absdiff(a, b) > pixel_thresh).astype(np.uint8)
    if mask.sum() < 8:
        return False
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(mask)
    return any(st[i, cv2.CC_STAT_WIDTH] >= 7 and st[i, cv2.CC_STAT_HEIGHT] >= 7 for i in range(1, n))


def _sharpness(img):
    return cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


class StabilityDetector:
    """
    Online detector that filters raw frames down to stable moments.
    Same logic and thresholds as stable_frames():
    - min_stable consecutive samples required before settling
    - change detection ignores thin cursor-like changes
    - keeps the sharpest frame from the recent samples
    - skips duplicates of the last saved state
    """

    def __init__(self, min_stable=2):
        self.min_stable = min_stable
        self.stats = {"sampled": 0, "stable_moments": 0}
        self.prev_thumb = None
        self.last_saved_thumb = None
        self.run = []
        self.run_len = 0

    def _flush(self, force=False):
        if self.run_len >= (1 if force else self.min_stable) and self.run:
            best = max(self.run[-3:], key=lambda r: r[0])  # sharpest of the last few
            th = _thumb(best[2])
            if _changed(th, self.last_saved_thumb):
                self.last_saved_thumb = th
                self.stats["stable_moments"] += 1
                return (best[1], best[2])
        return None

    def feed(self, time_seconds, frame):
        """
        Feed one sampled frame at time_seconds.
        Returns (out, stats) if a settled stable moment was completed, else None.
        out is (time_seconds, frame).
        """
        self.stats["sampled"] += 1
        th = _thumb(frame)
        out = None
        if _changed(self.prev_thumb, th):
            out = self._flush()
            self.run, self.run_len = [], 0
        self.run.append((_sharpness(frame), time_seconds, frame))
        self.run = self.run[-3:]
        self.run_len += 1
        self.prev_thumb = th
        if out:
            return out, self.stats
        return None

    def finish(self):
        """
        Final flush at the end of stream.
        Returns (out, stats) if a remaining stable moment was completed, else None.
        """
        out = self._flush(force=True)
        if out:
            return out, self.stats
        return None


def stable_frames(video, start, end, region=None, samples_per_sec=2.0, min_stable=2):
    """
    Walk through the video and yield (time, frame), stats for each moment where the
    code stayed unchanged for at least `min_stable` samples (the screen 'settled').
    Duplicates of the previous saved state are skipped.
    """
    start, end = to_seconds(start), to_seconds(end)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_f, end_f = int(start * fps), min(int(end * fps), total - 1)
    step = max(1, int(round(fps / samples_per_sec)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    detector = StabilityDetector(min_stable=min_stable)

    idx = start_f
    while idx <= end_f:
        if (idx - start_f) % step == 0:
            ok, frame = cap.read()
            if not ok:
                break
            if region:
                x1, y1, x2, y2 = region
                frame = frame[y1:y2, x1:x2]
            res = detector.feed(idx / fps, frame)
            if res:
                yield res
        else:
            if not cap.grab():
                break
        idx += 1
    cap.release()
    res = detector.finish()
    if res:
        yield res


# ------------------------------------------------------------ step 4: OCR
_engine = None


def get_engine():
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _engine = RapidOCR()
    return _engine


def _ocr_rapid(frame, scale=DEFAULT_UPSCALE):
    big = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    result, _ = get_engine()(big)
    items = []
    for box, text, score in (result or []):
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        items.append({
            "x1": min(xs) / scale, "x2": max(xs) / scale,
            "yc": (min(ys) + max(ys)) / 2 / scale, "h": (max(ys) - min(ys)) / scale,
            "text": text.rstrip(), "conf": float(score),
        })
    return items


def _prep_for_tesseract(frame, scale):
    """Dark theme -> light text becomes dark text on white, which Tesseract reads best."""
    dark = frame.mean() < 127
    gray = frame.max(axis=2) if dark else frame.min(axis=2)  # keeps coloured syntax visible
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    if dark:
        gray = cv2.bitwise_not(gray)
    return cv2.copyMakeBorder(gray, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)


def _ocr_tesseract(frame, scale=DEFAULT_UPSCALE):
    import pytesseract
    img = _prep_for_tesseract(frame, scale)
    d = pytesseract.image_to_data(
        img, config="--oem 1 --psm 6 -c preserve_interword_spaces=1",
        output_type=pytesseract.Output.DICT)
    items = []
    for i, text in enumerate(d["text"]):
        if not text.strip() or float(d["conf"][i]) < 0:
            continue
        x, y, w, h = d["left"][i] - 20, d["top"][i] - 20, d["width"][i], d["height"][i]
        items.append({
            "x1": x / scale, "x2": (x + w) / scale, "yc": (y + h / 2) / scale, "h": h / scale,
            "text": text, "conf": float(d["conf"][i]) / 100,
            "row": (d["block_num"][i], d["par_num"][i], d["line_num"][i]),
        })
    return items


def ocr_frame(frame, engine="tesseract", scale=DEFAULT_UPSCALE):
    """Returns word/line boxes in original pixels: x1, x2, yc, h, text, conf."""
    items = _ocr_tesseract(frame, scale) if engine == "tesseract" else _ocr_rapid(frame, scale)
    fh = float(frame.shape[0]) if hasattr(frame, "shape") and len(frame.shape) >= 2 else 0.0
    if fh > 0.0:
        for it in items:
            it.setdefault("frame_h", fh)
    return items


# ----------------------------------------------- step 5: boxes -> code lines
def group_lines(items):
    """Group boxes that share a row into rows (top to bottom)."""
    if not items:
        return []
    if all("row" in i for i in items):
        rows = {}
        for it in items:
            rows.setdefault(it["row"], []).append(it)
        rows = sorted(rows.values(), key=lambda r: statistics.mean(i["yc"] for i in r))
        return [sorted(r, key=lambda i: i["x1"]) for r in rows]
    med_h = statistics.median(i["h"] for i in items)
    items = sorted(items, key=lambda i: i["yc"])
    rows = [[items[0]]]
    for it in items[1:]:
        row_y = statistics.mean(i["yc"] for i in rows[-1])
        if abs(it["yc"] - row_y) < 0.6 * med_h:
            rows[-1].append(it)
        else:
            rows.append([it])
    return [sorted(r, key=lambda i: i["x1"]) for r in rows]


def drop_line_numbers(rows):
    """Remove an editor's line-number gutter if present (pure-digit boxes at the far left)."""
    nums = [r[0] for r in rows if len(r) > 1 and re.fullmatch(r"\d{1,4}", r[0]["text"].strip())]
    if len(rows) >= 3 and len(nums) >= 0.5 * len(rows):
        rows = [r[1:] if (len(r) > 1 and re.fullmatch(r"\d{1,4}", r[0]["text"].strip())) else r for r in rows]
    # numbers glued to the text: "12 def foo():"
    glued = sum(1 for r in rows if r and re.match(r"^\d{1,4}\s+\S", r[0]["text"]))
    if len(rows) >= 3 and glued >= 0.6 * len(rows):
        for r in rows:
            if r:
                r[0] = dict(r[0], text=re.sub(r"^\d{1,4}\s+", "", r[0]["text"]))
    return [r for r in rows if r]


def snap_indent(value, all_values):
    """Indentation is measured in pixels, so it is noisy. Snap to the tutorial's unit (4 or 2)."""
    for unit in (4, 2):
        ok = sum(1 for v in all_values if abs(v - unit * round(v / unit)) <= 0.6)
        if ok >= 0.9 * len(all_values):
            return unit * round(value / unit)
    return round(value)


def indent_from_px(x, base, cw):
    return int(round(max(0.0, (x - base) / cw)))


def _is_clipped_row(row, med_row_h):
    """True when a row near the top/bottom scroll boundary touches the crop edge (<= 2 px)
    or is vertically clipped (< 0.7 * median row height)."""
    if not row:
        return True
    y1 = min(b["yc"] - b["h"] / 2.0 for b in row)
    y2 = max(b["yc"] + b["h"] / 2.0 for b in row)
    rh = max(b["h"] for b in row)
    fh = max((b.get("frame_h") or 0.0) for b in row)
    touches_edge = (y1 <= 2.0) or (fh > 0.0 and y2 >= fh - 2.0)
    short_h = (med_row_h > 0.0 and rh < 0.7 * med_row_h)
    near_edge = (
        (med_row_h > 0.0 and (y1 <= 1.5 * med_row_h or (fh > 0.0 and y2 >= fh - 1.5 * med_row_h)))
        or (med_row_h == 0.0 and touches_edge)
    )
    return near_edge and (touches_edge or short_h)


def build_snapshots(frames_items, strip_numbers=True):
    """frames_items: list of (time, items). Returns list of (time, [(line, conf), ...])."""
    all_rows = []
    for t, items in frames_items:
        rows = group_lines(items)
        if strip_numbers:
            rows = drop_line_numbers(rows)
        all_rows.append((t, rows))

    # Ignore clipped rows near the top/bottom scroll edges before geometry estimation
    row_heights = [max(b["h"] for b in r) for _, rows in all_rows for r in rows if r]
    med_row_h = statistics.median(row_heights) if row_heights else 0.0
    all_rows = [(t, [r for r in rows if not _is_clipped_row(r, med_row_h)]) for t, rows in all_rows]

    # Character width: in monospace code, two words separated by ONE space start (len+1) chars apart.
    gaps = [(b2["x1"] - b1["x1"]) / (len(b1["text"]) + 1)
            for _, rows in all_rows for r in rows for b1, b2 in zip(r, r[1:]) if len(b1["text"]) >= 2]
    widths = [(b["x2"] - b["x1"]) / max(len(b["text"]), 1)
              for _, rows in all_rows for r in rows for b in r if len(b["text"]) >= 6]
    cw = statistics.median(gaps) if len(gaps) >= 5 else (statistics.median(widths) * 1.08 if widths else 8.0)
    lefts = [min(b["x1"] for r in rows for b in r) for _, rows in all_rows if rows]
    base = statistics.median(lefts) if lefts else 0.0

    raw_indents = [max(0.0, (r[0]["x1"] - base) / cw) for _, rows in all_rows for r in rows]
    snapshots = []
    for t, rows in all_rows:
        lines = []
        for r in rows:
            indent = snap_indent(max(0.0, (r[0]["x1"] - base) / cw), raw_indents) if raw_indents else 0
            text = " " * indent + r[0]["text"]
            prev = r[0]
            for cur in r[1:]:
                if (cur["x1"] - prev["x2"]) < 0.5 * cw:
                    text += cur["text"]
                else:
                    col = indent_from_px(cur["x1"], base, cw)  # code is monospace: x position = column
                    text += " " * max(1, col - len(text)) + cur["text"]
                prev = cur
            lines.append((text, min(b["conf"] for b in r)))
        snapshots.append((t, lines))
    return snapshots


FIXUPS = [  # (pattern, replacement) - small, editable list of typical OCR slips in Python code. Order matters.
    (r"(?<=[\w)\]])\. +(?=[A-Za-z_$][\w$]*\()", "."),                             # "console. log(" -> "console.log("
    (r"(?<=\w)\. +(?=(?:js|jsx|ts|tsx|json|css|html|py)\b['\"])", "."),           # "route. js'" -> "route.js'"
    (r"(?<=\w)''(?=\s*[;,)]|$)", "'"),                                             # "'body-parser'';" -> "'body-parser';"
    (r"[\u201c\u201d\u201e\u201f]", '"'),
    (r"[\u2018\u2019\u201a\u201b]", "'"),
    (r"(?<=[\w)\]]) +\. ?(?=[A-Za-z_$])", "."),
    (r"(?<![\w$])[fFsS5\u00a7](regex|options|elemMatch|exists|nin|gte|lte|inc|push|pull|project|lookup|unwind|expr|group)\b(?=\s*:)", r"$\1"),
    (r"(?<![\w-])M[il]?(?= ?(?:bg|text|border)-)", ""),
    (r"\(@\)", "(0)"),
    (r"(?<=\d)@(?=(?:px|rem|em|vh|vw)\b|%)", "0"),
    (r"(?<=\S)  +(?=\S)", " "),       # stray double spaces inside a line
    (r"^(\s*)(Class|Def|Import|From|Return|Print|If|Else|Elif|For|While|Try|Except|With)\b",
     lambda m: m.group(1) + m.group(2).lower()),
    (r"\bdef\s+_*\s*(init|str|repr|len|call|enter|exit)_*\s*\(", lambda m: f"def __{m.group(1)}__("),
    (r"\b_*name_*\s*==\s*[\"']_*main_*[\"']", '__name__ == "__main__"'),
    (r"\b(print|len|range|int|str|float|input|open|sum|max|min|sorted)\s+\(", lambda m: m.group(1) + "("),
    (r"\b(def\s+\w+|class\s+\w+)\s+\(", lambda m: m.group(1) + "("),
    (r"\s*\|$", ""),                    # the blinking text cursor read as a pipe
    (r"(?<=\S)[ \t]+(?=[)\]};])", ""),   # remove spaces before closing brackets/semicolons (never leading indent)
    (r"(?<=\w)\{(?=[\w.$]+\])", "["),    # OCR misread '[' as '{' in array indexing like products{i]
]


_DOT_STR_RE = re.compile(r"""("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|`(?:[^`\\]|\\.)*`)""")
_DOT_SPACE_RE = re.compile(r"(?<=[A-Za-z0-9_$)\]])\. +(?=[A-Za-z_$])")
_DOT_PAREN_RE = re.compile(r"(\.[A-Za-z_$][\w$]*) +\(")


def fix_dot_spacing(line):
    """Remove spurious OCR spaces after dots and before '(' on dotted calls, skipping comments and strings."""
    s = line.lstrip()
    if s.startswith(("//", "#", "*", "/*")):
        return line
    m = re.search(r"(?<!:)//", line)
    head, tail = (line[:m.start()], line[m.start():]) if m else (line, "")
    parts = _DOT_STR_RE.split(head)
    for i in range(0, len(parts), 2):
        parts[i] = _DOT_PAREN_RE.sub(r"\1(", _DOT_SPACE_RE.sub(".", parts[i]))
    return "".join(parts) + tail


def apply_fixups(line):
    for pat, rep in FIXUPS:
        line = re.sub(pat, rep, line)
    return fix_dot_spacing(line)


# ------------------------------------------------- Milestone 4f: closer indentation
# OPENER / CLOSER character pairs
_OPENERS = {"(": ")", "[": "]", "{": "}"}
_CLOSERS = {")": "(", "]": "[", "}": "{"}

# Pattern for the first non-whitespace char of a line being a closer
_CLOSER_RE = re.compile(r"^(\s*)([}\])])")


def _is_in_string_or_comment(line):
    """
    Very lightweight heuristic: returns True if the entire line looks like a
    comment or is entirely inside a string.  We only use this to skip lines
    when building the bracket stack so we do not accidentally consume a
    bracket that is inside a string literal.
    """
    s = line.strip()
    return s.startswith(("//", "#", "/*", "*", "\"\"\"", "'''"))


def fix_closer_indentation(lines):
    """
    Post-process a list of code lines (after apply_fixups) so that every line
    whose first non-whitespace character is a closing bracket/paren/brace is
    indented to match the indentation of the line that opened it.

    Safety rules (Milestone 4f):
      • Apply new indentation only if:
        1. The opener's bracket type matches (e.g. '}' matches '{', ')' matches '(').
           If misread (e.g. 'try(' instead of 'try {'), leave unchanged.
        2. The opener's indentation is <= the indentation of the previous non-empty line.
      • If opener not found (scrolled away), leave unchanged.
      • For combined lines like "})" or "}," the first closer is matched against the stack.
    """
    result = []
    # stack entries: (opener_char, indent_spaces)
    stack = []

    def _scan_brackets(chars, line_indent):
        in_str = None
        for ch in chars:
            if in_str:
                if ch == in_str:
                    in_str = None
                continue
            if ch in ('"', "'"):
                in_str = ch
                continue
            if ch in _OPENERS:
                stack.append((ch, line_indent))
            elif ch in _CLOSERS:
                opener_ch = _CLOSERS[ch]
                if stack and stack[-1][0] == opener_ch:
                    stack.pop()

    for line in lines:
        if _is_in_string_or_comment(line):
            result.append(line)
            continue

        m = _CLOSER_RE.match(line)
        if m:
            current_ws = m.group(1)
            first_closer = m.group(2)
            opener_char = _CLOSERS.get(first_closer)
            # Safety: apply new indentation only if:
            # 1. Opener's bracket type matches (top of stack is opener_char)
            # 2. opener_indent <= indentation of previous non-empty line
            if stack and stack[-1][0] == opener_char:
                opener_indent = stack[-1][1]
                prev_lines = [l for l in result if l.strip()]
                prev_indent = (len(prev_lines[-1]) - len(prev_lines[-1].lstrip())) if prev_lines else opener_indent
                if opener_indent <= prev_indent:
                    line = (" " * opener_indent) + line[len(current_ws):]
                stack.pop()

            # Process remainder of line for any further brackets
            rest = line[len(current_ws) + 1:]
            cur_indent = len(line) - len(line.lstrip())
            _scan_brackets(rest, cur_indent)
        else:
            cur_indent = len(line) - len(line.lstrip())
            _scan_brackets(line, cur_indent)

        result.append(line)

    return result


# ----------------------------------------------- step 6: merge snapshots
def _norm(s):
    return re.sub(r"\s+", " ", s.strip())


# Whitelist of valid standalone code punctuation/operator tokens and short keywords
VALID_CODE_PUNCTUATION = {
    "+", "-", "*", "/", "%", "++", "--", "+=", "-=", "*=", "/=", "%=",
    "=", "==", "!=", "===", "!==", "<", ">", "<=", ">=", "=>", "->",
    "&", "|", "^", "~", "&&", "||", "!", "?", "...",
    ":", "::", ";", ",", ".",
    "{", "}", "(", ")", "[", "]",
    "};", "});", ");", "})", "];", "],", "},", "),", "]{", "};",
    "/*", "*/", "/**", "*", "//", "#", "<!--", "-->", "{/*", "*/}",
    "/>", "</>", "</", ">",
    "def", "if", "else", "try", "None", "pass", "return", "continue", "break",
}


def is_garbage_line(text, conf, count, is_last_snap, in_final_two=False):
    """
    Checks if a line is likely an ephemeral OCR artifact or console garbage.
    Returns (is_garbage: bool, reason: str).
    """
    s = text.strip()
    if not s:
        return True, "empty line"

    # Whitelist check: Never remove valid code punctuation or short keywords
    clean_punct = re.sub(r"\s+", "", s)
    if s in VALID_CODE_PUNCTUATION or clean_punct in VALID_CODE_PUNCTUATION:
        return False, ""

    # Filter 1: Ephemeral low-confidence lines (seen only in 1 snapshot, conf < 0.35)
    # Milestone 4j: never drop ephemeral low-confidence lines from the last two stable snapshots
    # (bypass Filter 1 so they can stay flagged yellow unless caught by symbol-soup/short-noise filters).
    if count == 1 and conf < 0.35:
        if not (in_final_two or (is_last_snap and conf >= 0.70)):
            return True, "garbage_filter: ephemeral low-confidence line (conf < 0.35, seen in 1 frame)"

    # Filter 2: Symbol soup / punctuation-heavy noise (< 40% alphanumeric characters)
    non_space = [c for c in s if not c.isspace()]
    if non_space:
        alnum = sum(1 for c in non_space if c.isalnum())
        if not s.startswith(("#", "//", "/*", "*")) and (alnum / len(non_space)) < 0.40:
            return True, "garbage_filter: symbol soup (< 40% alphanumeric characters)"

    # Filter 3: Short non-code noise seen only once without code operators
    if count == 1 and len(s) <= 5 and not any(k in s for k in ("=", ":", "(", ")", "{", "}")):
        return True, "garbage_filter: short non-code noise (<= 5 chars without code operators)"

    return False, ""


def _matches_other_snapshot_partial(text, snap_idx, snaps, threshold=80, min_len=8, min_len_ratio=0.5):
    """
    True if `text` fuzzy-matches (partial_ratio >= threshold) a non-trivial line in
    another snapshot, guarding against short-string/popup mismatches.
    """
    s = text.strip()
    if len(s) < min_len:
        return False
    for j, (_, olines) in enumerate(snaps):
        if j == snap_idx:
            continue
        for ot, _ in olines:
            os_ = ot.strip()
            if len(os_) < min_len:
                continue
            if min(len(s), len(os_)) / max(len(s), len(os_)) >= min_len_ratio:
                if fuzz.partial_ratio(s, os_) >= threshold:
                    return True
    return False


def filter_garbage_snapshots(snaps):
    """
    Cluster lines across snapshots using fuzzy ratio to determine true snapshot
    frequency and remove ephemeral blur artifacts before Document merge.
    Never drops a line that fuzzy-matches (partial_ratio >= 80) a line in another
    snapshot.
    Returns (filtered_snapshots, removed_records).
    """
    key_snaps = {}
    for i, (_, lines) in enumerate(snaps):
        for t, _ in lines:
            n = _norm(t)
            matched_key = None
            for k in key_snaps:
                if fuzz.ratio(n, k) >= 88:
                    matched_key = k
                    break
            if matched_key is None:
                matched_key = n
                key_snaps[matched_key] = set()
            key_snaps[matched_key].add(i)

    filtered = []
    removed_records = []
    seen_removed = set()
    num_snaps = len(snaps)
    for i, (t, lines) in enumerate(snaps):
        is_last = (i == num_snaps - 1)
        in_final_two = (i >= max(0, num_snaps - 2))
        new_lines = []
        for text, conf in lines:
            if not text.strip():
                continue
            n = _norm(text)
            cnt = 1
            for k, snap_indices in key_snaps.items():
                if fuzz.ratio(n, k) >= 88:
                    cnt = len(snap_indices)
                    break
            is_garbage, reason = is_garbage_line(text, conf, cnt, is_last, in_final_two=in_final_two)
            if is_garbage and _matches_other_snapshot_partial(text, i, snaps):
                is_garbage = False
            if is_garbage:
                dedup_key = (text.strip(), reason)
                if dedup_key not in seen_removed:
                    seen_removed.add(dedup_key)
                    removed_records.append({"text": text, "conf": conf, "rule": reason})
            else:
                new_lines.append((text, conf))
        filtered.append((t, new_lines))
    return filtered, removed_records


def should_flag_yellow(text, conf, sightings, low_conf=0.85, legacy=None):
    """Returns True when a rendered line should be highlighted yellow for manual review (Milestone 4l)."""
    use_legacy = USE_LEGACY_YELLOW_FLAG if legacy is None else legacy
    if use_legacy:
        return conf < low_conf
    odd_quotes = (
        (text.count('"') % 2 == 1)
        or (text.count("'") % 2 == 1)
        or (text.count("`") % 2 == 1)
    )
    has_suspicious = any(ch in text for ch in _SUSPICIOUS_FLAG_CHARS)
    return (conf < 0.50) or (sightings <= 2 and conf < 0.75) or has_suspicious or odd_quotes


class Document:
    """Keeps the best-known version of every line of code seen so far."""

    def __init__(self, fuzzy=88):
        self.lines = []  # each: {"key": str, "obs": [(text, conf)]}
        self.fuzzy = fuzzy
        self.removed_records = []
        self.seen_removed = set()

    def _key_for(self, text, conf=1.0):
        n = _norm(text)
        for ln in self.lines:
            if fuzz.ratio(n, ln["key"]) >= self.fuzzy:
                return ln["key"]
        if conf < 0.35 and len(n) >= 8:
            for ln in self.lines:
                k = ln["key"]
                if len(k) >= 8 and min(len(n), len(k)) / max(len(n), len(k)) >= 0.5:
                    if fuzz.partial_ratio(n, k) >= 80:
                        return k
        return n

    def _is_partial_of(self, shorter_text, longer_text):
        """
        True if shorter_text is at least 20 chars, significantly shorter than longer_text
        (cut off by sideways scrolling by at least 5 chars), and rapidfuzz partial_ratio >= 92.
        """
        s = shorter_text.strip()
        l = longer_text.strip()
        return len(s) >= 20 and (len(l) - len(s) >= 5) and fuzz.partial_ratio(s, l) >= 92

    def _find_full_line(self, text, snap_keys=None):
        """If text is a partial piece of an existing line, return that line entry, else None."""
        s = text.strip()
        is_comment = s.startswith(("//", "#", "/*", "*"))
        for ln in self.lines:
            if snap_keys and ln["key"] in snap_keys:
                continue
            for obs_text, _ in ln["obs"]:
                obs_comment = obs_text.strip().startswith(("//", "#", "/*", "*"))
                if is_comment != obs_comment:
                    continue
                if self._is_partial_of(text, obs_text):
                    return ln
        return None

    def add_snapshot(self, snap, snap_idx=None, num_snaps=None):
        if not snap:
            return
        is_last_snap = (snap_idx is not None and num_snaps is not None and snap_idx == num_snaps - 1)
        in_final_two = (snap_idx is not None and num_snaps is not None and snap_idx >= max(0, num_snaps - 2))
        keys = [self._key_for(t, c) for t, c in snap]
        snap_keys = set(keys)
        doc_keys = [ln["key"] for ln in self.lines]
        ops = SequenceMatcher(None, doc_keys, keys, autojunk=False).get_opcodes()
        equal_ops = [o for o in ops if o[0] == "equal"]

        if not self.lines:
            self.lines = [
                {"key": k, "obs": [s], "in_final_two": in_final_two}
                for k, s in zip(keys, snap)
            ]
            return
        if not equal_ops:  # nothing in common: a new file / new section
            self.lines += [{"key": "---", "obs": [("", 1.0)]}]
            self.lines += [
                {"key": k, "obs": [s], "in_final_two": in_final_two}
                for k, s in zip(keys, snap)
            ]
            return

        first_i, last_i = equal_ops[0][1], equal_ops[-1][2]
        new_doc = []
        for tag, i1, i2, j1, j2 in ops:
            if tag == "equal":
                for di, sj in zip(range(i1, i2), range(j1, j2)):
                    ln = self.lines[di]
                    ln["obs"].append(snap[sj])
                    if in_final_two:
                        ln["in_final_two"] = True
                    new_doc.append(ln)
            elif tag == "insert":
                for j in range(j1, j2):
                    candidate = snap[j][0]
                    conf = snap[j][1]
                    full_ln = None if in_final_two else self._find_full_line(candidate, snap_keys)
                    if full_ln is not None:
                        # Treat as a piece of that line: do not add it, keep the longer one
                        rule = "partial_line: truncated piece of longer line seen during sideways scrolling"
                        dedup_key = (candidate.strip(), rule)
                        if dedup_key not in self.seen_removed:
                            self.seen_removed.add(dedup_key)
                            self.removed_records.append({"text": candidate, "conf": conf, "rule": rule})
                    else:
                        new_doc.append({
                            "key": keys[j], "obs": [snap[j]],
                            "in_final_two": in_final_two,
                        })
            elif tag == "replace":
                old_slice = self.lines[i1:i2]
                new_len = j2 - j1
                any_low_conf_rejected = False
                for idx_off in range(new_len):
                    j = j1 + idx_off
                    candidate = snap[j][0]
                    conf = snap[j][1]
                    old_ln = old_slice[idx_off] if idx_off < len(old_slice) else None
                    if old_ln is not None and conf < 0.35:
                        old_text, old_conf = max(old_ln["obs"], key=lambda x: x[1])
                        if old_conf >= 0.7 and fuzz.ratio(_norm(candidate), _norm(old_text)) < 70:
                            rule = (
                                "low_conf_replace: low-confidence (conf < 0.35) reading rejected "
                                "to protect existing line (conf >= 0.7)"
                            )
                            dedup_key = (candidate.strip(), rule)
                            if dedup_key not in self.seen_removed:
                                self.seen_removed.add(dedup_key)
                                self.removed_records.append({"text": candidate, "conf": conf, "rule": rule})
                            if old_ln not in new_doc:
                                new_doc.append(old_ln)
                            any_low_conf_rejected = True
                            continue
                    full_ln = None if in_final_two else self._find_full_line(candidate, snap_keys)
                    if full_ln is not None:
                        # Treat as a piece of that line: do not add it, keep the longer one
                        rule = "partial_line: truncated piece of longer line seen during sideways scrolling"
                        dedup_key = (candidate.strip(), rule)
                        if dedup_key not in self.seen_removed:
                            self.seen_removed.add(dedup_key)
                            self.removed_records.append({"text": candidate, "conf": conf, "rule": rule})
                        if full_ln not in new_doc:
                            new_doc.append(full_ln)
                    else:
                        new_doc.append({
                            "key": keys[j], "obs": [snap[j]],
                            "in_final_two": in_final_two,
                        })
                if any_low_conf_rejected and len(old_slice) > new_len:
                    for old_ln in old_slice[new_len:]:
                        _, old_conf = max(old_ln["obs"], key=lambda x: x[1])
                        if old_conf >= 0.7 and old_ln not in new_doc:
                            new_doc.append(old_ln)
            elif tag == "delete":
                inside = i1 >= first_i and i2 <= last_i
                for ln in self.lines[i1:i2]:
                    if not inside or (is_last_snap and ln.get("in_final_two")):
                        # outside the visible overlap (scrolled away) or seen in the last two snapshots
                        new_doc.append(ln)
                # inside the visible overlap: the instructor deleted it
        self.lines = new_doc

    def render(self, low_conf=0.85, legacy_flag=None):
        out, review = [], []
        for n, ln in enumerate(self.lines, 1):
            recent = [t for t, _ in ln["obs"][-3:]]
            # Sideways scrolling: if any candidate is a partial piece of a longer full line, drop it
            full_candidates = [
                t for t in recent
                if not any(self._is_partial_of(t, other) for other in recent if other != t)
            ]
            pool = full_candidates if full_candidates else recent
            text = Counter(pool).most_common(1)[0][0] if len(set(pool)) < len(pool) else pool[-1]
            conf = min(c for t, c in ln["obs"][-3:] if t == text)
            text = apply_fixups(text)
            out.append(text)
            if ln["key"] != "---" and should_flag_yellow(
                text, conf, len(ln["obs"]), low_conf=low_conf, legacy=legacy_flag
            ):
                review.append((len(out), text.strip(), round(conf, 2)))

        # Milestone 4f: fix indentation of lines that start with a closing bracket
        out = fix_closer_indentation(out)

        # Recompute review line numbers after potential indentation changes
        # (the text content is unchanged so we just re-match by text)
        final_lines = out
        new_review = []
        for old_lineno, text, conf in review:
            # find the line in the output (1-based); texts may have shifted whitespace
            stripped = text.strip()
            for i, fl in enumerate(final_lines, 1):
                if fl.strip() == stripped:
                    new_review.append((i, text, conf))
                    break
            else:
                new_review.append((old_lineno, text, conf))

        return "\n".join(out), new_review


# ------------------------------------------------- Milestone 4g: word snapping
WORD_SNAP_KEYWORDS = {
    "null", "true", "false", "undefined", "return", "const", "function",
    "export", "import", "from", "default", "async", "await", "class",
    "extends", "super", "this", "typeof", "instanceof", "switch", "case",
    "break", "continue", "while", "else", "catch", "finally", "throw",
    "yield", "delete", "void", "static", "public", "private", "protected",
    "interface", "implements", "package", "elif", "except", "raise",
    "with", "lambda", "pass", "assert", "global", "nonlocal",
    "None", "True", "False", "print", "self",
}

_LOOKALIKE_PAIRS = {
    ("1", "l"), ("l", "1"),
    ("1", "I"), ("I", "1"),
    ("l", "I"), ("I", "l"),
    ("0", "O"), ("O", "0"),
    ("0", "o"), ("o", "0"),
    ("5", "S"), ("S", "5"),
    ("8", "B"), ("B", "8"),
    ("6", "b"), ("b", "6"),
    ("9", "g"), ("g", "9"),
}

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_TRAILING_DIGITS_RE = re.compile(r"^(.*?)(\d+)$")
WORD_SNAP_MIN_LEN = 4
WORD_SNAP_INS_DEL_MIN_LEN = 7


def _differ_only_trailing_digits(a, b):
    ma = _TRAILING_DIGITS_RE.match(a)
    mb = _TRAILING_DIGITS_RE.match(b)
    return bool(ma and mb and ma.group(1) == mb.group(1))


def _is_valid_word_snap(src, dst):
    """
    Return True if `src` -> `dst` satisfies all word-snapping constraints:
      - both tokens have length >= WORD_SNAP_MIN_LEN (4)
      - tokens do not differ only by trailing digits (e.g. item1 / item2)
      - exactly one edit between src and dst:
          * a look-alike character swap (1<->l, 1<->I, l<->I, 0<->O, 0<->o,
            5<->S, 8<->B, 6<->b, 9<->g), OR
          * an insertion or deletion strictly INSIDE the word (not at index 0
            or the last index), for non-digit-starting identifier tokens of
            min length >= WORD_SNAP_INS_DEL_MIN_LEN (7) without digit ins/del
            (keeps user/users, value/values, result/resul, color/colour,
            450px/40px, 10px/100px untouched while fixing e.g. orderiInfo -> orderInfo).
    """
    if src == dst:
        return False
    if len(src) < WORD_SNAP_MIN_LEN or len(dst) < WORD_SNAP_MIN_LEN:
        return False
    if _differ_only_trailing_digits(src, dst):
        return False

    if len(src) == len(dst):
        diffs = [(ca, cb) for ca, cb in zip(src, dst) if ca != cb]
        return len(diffs) == 1 and diffs[0] in _LOOKALIKE_PAIRS

    if abs(len(src) - len(dst)) == 1:
        if min(len(src), len(dst)) < WORD_SNAP_INS_DEL_MIN_LEN:
            return False
        if src[0].isdigit() or dst[0].isdigit():
            return False
        shorter, longer = (src, dst) if len(src) < len(dst) else (dst, src)
        for i in range(len(longer)):
            if longer[:i] + longer[i + 1:] == shorter:
                # Must be strictly inside (not at start or end) and not a digit
                if 0 < i < len(longer) - 1 and not longer[i].isdigit():
                    return True
        return False

    return False


def snap_words_in_sections(section_texts, keywords=WORD_SNAP_KEYWORDS):
    """
    After document merge, snap tokens that occur once in the session toward a
    matching token occurring >= 2 times in the session or a language keyword.

    section_texts: list of str (one string per rendered Document section).
    Returns (new_section_texts, changes_list), where changes_list is a list of
    dicts: {"old": str, "new": str, "count": int, "target_count": int, "is_keyword": bool}.
    """
    counts = Counter()
    for text in section_texts:
        counts.update(_TOKEN_RE.findall(text))

    frequent = {tok for tok, cnt in counts.items() if cnt >= 2 and len(tok) >= WORD_SNAP_MIN_LEN}
    kw_set = {k for k in keywords if len(k) >= WORD_SNAP_MIN_LEN}
    candidates = frequent | kw_set

    replacements = {}
    change_meta = {}
    for tok, cnt in counts.items():
        if cnt != 1 or len(tok) < WORD_SNAP_MIN_LEN or tok in kw_set:
            continue
        matches = [cand for cand in candidates if _is_valid_word_snap(tok, cand)]
        if not matches:
            continue
        # Prefer unique match; if multiple, pick highest session frequency (tie-break: keyword, then name)
        if len(matches) == 1:
            chosen = matches[0]
        else:
            matches.sort(key=lambda c: (counts.get(c, 0), c in kw_set, c), reverse=True)
            # Only snap if the top candidate clearly wins (strictly higher session count than runner-up)
            if counts.get(matches[0], 0) == counts.get(matches[1], 0):
                continue
            chosen = matches[0]
        replacements[tok] = chosen
        change_meta[tok] = {
            "old": tok,
            "new": chosen,
            "count": 1,
            "target_count": counts.get(chosen, 0),
            "is_keyword": chosen in kw_set,
        }

    if not replacements:
        return list(section_texts), []

    new_texts = []
    seen_changes = {}
    for text in section_texts:
        def _sub(m):
            t = m.group(0)
            if t in replacements:
                if t not in seen_changes:
                    seen_changes[t] = dict(change_meta[t])
                return replacements[t]
            return t

        new_texts.append(_TOKEN_RE.sub(_sub, text))

    return new_texts, list(seen_changes.values())


def snap_words(text, keywords=WORD_SNAP_KEYWORDS):
    """Convenience wrapper for single-text word snapping: returns (new_text, changes)."""
    texts, changes = snap_words_in_sections([text], keywords=keywords)
    return texts[0], changes


def format_word_changes(changes_list):
    """
    Format word snapping changes for changes.txt containing old, new, and count.
    """
    out = [
        f"# VideoCode: Word Snapping Changes Log ({len(changes_list)} word(s) snapped)",
        "# Format: old -> new (count: N, source)",
        "",
    ]
    for item in changes_list:
        src = "keyword" if item.get("is_keyword") else f"seen {item.get('target_count', 0)}x"
        out.append(f"{item['old']} -> {item['new']} (count: {item['count']}, {src})")
    return "\n".join(out) + "\n"


def format_removed_lines(removed_list):
    """
    Format removed lines for removed.txt containing text, confidence, and rule.
    """
    out = [
        f"# VideoCode: Removed Lines Log ({len(removed_list)} lines removed as noise)",
        "# Format: [Confidence] [Rule] Text",
        "",
    ]
    for item in removed_list:
        out.append(f"[{item['conf']:.2f}] [{item['rule']}] {item['text']}")
    return "\n".join(out) + "\n"


def is_noise_for_comparison(text, conf):
    """
    Checks if a line is considered noise by the garbage filter (Milestone 4e).
    Noise lines are ignored when calculating section overlap.
    """
    s = text.strip()
    if not s:
        return True
    is_garb, _ = is_garbage_line(text, conf, count=1, is_last_snap=False)
    return is_garb


def get_clean_lines(snap):
    """
    Returns list of normalized line strings for comparison,
    ignoring lines that the garbage filter treats as noise.
    """
    clean = []
    for text, conf in snap:
        if not is_noise_for_comparison(text, conf):
            norm_t = _norm(text)
            if norm_t:
                clean.append(norm_t)
    return clean


def count_matching_lines(lines_a, lines_b, fuzzy_ratio=SECTION_FUZZY_RATIO):
    """
    Counts how many lines in lines_a match a line in lines_b with rapidfuzz ratio >= fuzzy_ratio.
    Uses 1-to-1 matching to avoid overcounting duplicates.
    """
    matched_b = set()
    matches = 0
    for a in lines_a:
        for j, b in enumerate(lines_b):
            if j not in matched_b and fuzz.ratio(a, b) >= fuzzy_ratio:
                matched_b.add(j)
                matches += 1
                break
    return matches


def symmetric_match_score(lines_a, lines_b, fuzzy_ratio=SECTION_FUZZY_RATIO):
    """
    Symmetric match score: matching lines / the smaller line count.
    """
    smaller = min(len(lines_a), len(lines_b))
    if smaller == 0:
        return 0.0
    return count_matching_lines(lines_a, lines_b, fuzzy_ratio) / smaller


def first_lines_match(line_a, line_b, fuzzy_ratio=SECTION_FUZZY_RATIO):
    """
    Checks if two sections share their first line (Milestone 4e).
    Accounts for quotes normalization, fuzzy match, partial ratio, and prefix/word match
    (e.g., when a tooltip or autocomplete popup is glued to the code line on the right).
    """
    na = _norm(re.sub(r"['\"]", '"', line_a))
    nb = _norm(re.sub(r"['\"]", '"', line_b))
    if not na or not nb:
        return False
    if na == nb:
        return True
    if fuzz.ratio(na, nb) >= fuzzy_ratio:
        return True
    if fuzz.partial_ratio(na, nb) >= fuzzy_ratio:
        return True

    # Common prefix or first 2 words check (handling tooltip glued on right)
    words_a = na.split()
    words_b = nb.split()
    if len(words_a) >= 2 and len(words_b) >= 2:
        prefix_words_a = " ".join(words_a[:2])
        prefix_words_b = " ".join(words_b[:2])
        if prefix_words_a == prefix_words_b and len(prefix_words_a) >= 10:
            return True

    # Common prefix check: if lines share at least 14 chars starting from char 0
    common_len = 0
    for ca, cb in zip(na, nb):
        if ca == cb:
            common_len += 1
        else:
            break
    if common_len >= 14:
        return True

    return False


def group_snapshots_into_documents(snaps):
    """
    Groups snapshots into separate Document objects (Milestone 4e):
      1. Compares each snapshot first with the PREVIOUS snapshot, using a symmetric
         match (matching lines / smaller line count). If >= SECTION_PREV_OVERLAP_THRESHOLD (30%),
         it stays in the same section.
      2. Only otherwise compares it with EARLIER sections and joins the best one if >= SECTION_OVERLAP_THRESHOLD (30%),
         else starts a new section.
      3. Ignores noise lines (lines the garbage filter treats as noise) when comparing.
      4. At the end, merges two sections if they share their first line or at least 50% of their lines.
    """
    if not snaps:
        return [Document()]

    section_groups = []  # list of dicts: {"snaps": [(t, snap), ...]}
    prev_clean = []
    curr_group = None

    for t, snap in snaps:
        clean = get_clean_lines(snap)
        if not clean:
            # If snapshot has only noise/blank lines, keep with current section if present
            if curr_group is not None:
                curr_group["snaps"].append((t, snap))
            continue

        assigned = False

        # Step 1: Compare with previous snapshot using symmetric match
        if prev_clean and curr_group is not None:
            prev_score = symmetric_match_score(clean, prev_clean, SECTION_FUZZY_RATIO)
            if prev_score >= SECTION_PREV_OVERLAP_THRESHOLD:
                curr_group["snaps"].append((t, snap))
                prev_clean = clean
                assigned = True

        if not assigned:
            # Step 2: Otherwise compare with earlier sections
            best_group = None
            best_share = 0.0

            for grp in section_groups:
                grp_lines = []
                seen_grp = set()
                for _, s in grp["snaps"]:
                    for cl in get_clean_lines(s):
                        if cl not in seen_grp:
                            seen_grp.add(cl)
                            grp_lines.append(cl)

                if not grp_lines:
                    continue

                matches = count_matching_lines(clean, grp_lines, SECTION_FUZZY_RATIO)
                share = matches / len(clean)
                if share > best_share:
                    best_share = share
                    best_group = grp

            if best_group is not None and best_share >= SECTION_OVERLAP_THRESHOLD:
                best_group["snaps"].append((t, snap))
                curr_group = best_group
                prev_clean = clean
            else:
                new_grp = {"snaps": [(t, snap)]}
                section_groups.append(new_grp)
                curr_group = new_grp
                prev_clean = clean

    if not section_groups:
        return [Document()]

    # Render initial sections to evaluate post-merge conditions
    for grp in section_groups:
        doc = Document()
        num_grp_snaps = len(grp["snaps"])
        for idx, (t, snap) in enumerate(grp["snaps"]):
            doc.add_snapshot(snap, snap_idx=idx, num_snaps=num_grp_snaps)
        grp["doc"] = doc
        code, review = doc.render()
        grp["code"] = code
        grp["review"] = review
        grp["lines"] = [l.strip() for l in code.splitlines() if l.strip()]

    # Step 4: Post-merge
    # At the end, merge two sections if they share their first line or at least 50% of their lines.
    merged = True
    while merged:
        merged = False
        n = len(section_groups)
        for i in range(n):
            for j in range(i + 1, n):
                grp_a = section_groups[i]
                grp_b = section_groups[j]
                lines_a = grp_a["lines"]
                lines_b = grp_b["lines"]

                if not lines_a or not lines_b:
                    continue

                fl_match = first_lines_match(lines_a[0], lines_b[0], SECTION_FUZZY_RATIO)
                line_share = symmetric_match_score(lines_a, lines_b, SECTION_FUZZY_RATIO)
                share_match = (line_share >= SECTION_MERGE_LINE_SHARE)

                if fl_match or share_match:
                    all_snaps = grp_a["snaps"] + grp_b["snaps"]
                    all_snaps.sort(key=lambda item: item[0])

                    new_doc = Document()
                    num_merged_snaps = len(all_snaps)
                    for idx, (t, snap) in enumerate(all_snaps):
                        new_doc.add_snapshot(snap, snap_idx=idx, num_snaps=num_merged_snaps)
                    code, review = new_doc.render()
                    grp_a["snaps"] = all_snaps
                    grp_a["doc"] = new_doc
                    grp_a["code"] = code
                    grp_a["review"] = review
                    grp_a["lines"] = [l.strip() for l in code.splitlines() if l.strip()]

                    section_groups.pop(j)
                    merged = True
                    break
            if merged:
                break

    return [grp["doc"] for grp in section_groups]


def format_sections_output(sections_data):
    """
    Formats multiple sections into a single combined output string and combined review list.
    sections_data: list of dicts with keys 'code', 'review', 'lines' (list of non-blank lines).

    Rules:
      - If 1 section total: returns exact code as today (no header).
      - If several sections:
          - Main sections (>= 3 non-blank lines) come first.
          - Separated by '===== Section 2 =====', '===== Section 3 =====', etc.
          - Sections with < 3 lines go last under '===== Other screens (probably not code) ====='.
    """
    if not sections_data:
        return "", []
    if len(sections_data) == 1:
        return sections_data[0]["code"], sections_data[0]["review"]

    main_sections = [s for s in sections_data if len(s["lines"]) >= 3]
    other_sections = [s for s in sections_data if len(s["lines"]) < 3]

    combined_lines = []
    combined_review = []

    def append_section_text(sec_text, sec_review):
        start_idx = len(combined_lines) + 1
        sec_split = sec_text.splitlines()
        combined_lines.extend(sec_split)
        for r_line, r_text, r_conf in sec_review:
            combined_review.append((start_idx + r_line - 1, r_text, r_conf))

    if main_sections:
        # First main section has no header
        append_section_text(main_sections[0]["code"], main_sections[0]["review"])

        # Subsequent main sections are separated by '===== Section N ====='
        for i, s in enumerate(main_sections[1:], start=2):
            combined_lines.append("")
            combined_lines.append(f"===== Section {i} =====")
            combined_lines.append("")
            append_section_text(s["code"], s["review"])

    if other_sections:
        if combined_lines:
            combined_lines.append("")
        combined_lines.append("===== Other screens (probably not code) =====")
        combined_lines.append("")
        for j, s in enumerate(other_sections):
            if j > 0:
                combined_lines.append("")
            append_section_text(s["code"], s["review"])

    return "\n".join(combined_lines), combined_review


# ------------------------------------------------------------ main entry
def extract_code_from_frames(frames, strip_numbers=True, engine="tesseract", scale=DEFAULT_UPSCALE, low_conf=0.85, legacy_flag=None, progress=print):
    """
    Run OCR and document merging on an iterable of (time_seconds, frame) pairs.
    Groups snapshots into separate documents by line overlap (Milestone 4d).
    Returns (code_text, review_lines, stats).
    """
    frames_items = []
    for t, frame in frames:
        frames_items.append((t, ocr_frame(frame, engine, scale=scale)))
        progress(f"  stable moment at {t:6.1f}s  ({len(frames_items)} read so far)")
    snaps = build_snapshots(frames_items, strip_numbers)
    snaps, garbage_removed = filter_garbage_snapshots(snaps)

    documents = group_snapshots_into_documents(snaps)

    sections_data = []
    for doc in documents:
        sec_code, sec_review = doc.render(low_conf=low_conf, legacy_flag=legacy_flag)
        non_blank = [l for l in sec_code.splitlines() if l.strip()]
        sections_data.append({
            "code": sec_code,
            "review": sec_review,
            "lines": non_blank,
            "doc": doc,
        })

    # Milestone 4g: word snapping across all rendered sections in the session
    snapped_codes, word_changes = snap_words_in_sections([s["code"] for s in sections_data])
    if word_changes:
        for s, new_code in zip(sections_data, snapped_codes):
            s["code"] = new_code
            code_lines = new_code.splitlines()
            s["lines"] = [l for l in code_lines if l.strip()]
            s["review"] = [
                (ln, code_lines[ln - 1].strip() if 1 <= ln <= len(code_lines) else txt, conf)
                for ln, txt, conf in s["review"]
            ]

    code, review = format_sections_output(sections_data)
    all_removed = garbage_removed + [r for doc in documents for r in doc.removed_records]

    stats = {
        "stable_moments": len(frames_items),
        "removed": all_removed,
        "changes": word_changes,
        "sections": [s["code"] for s in sections_data],
        "section_count": len(sections_data),
    }
    return code, review, stats


def extract_code_sections(frames, **kwargs):
    """Convenience helper returning the list of recognized code sections."""
    code, review, stats = extract_code_from_frames(frames, **kwargs)
    return stats.get("sections", [code])


def extract_code(video, start, end, region=None, samples_per_sec=2.0, min_stable=2,
                 strip_numbers=True, engine="tesseract", progress=print):
    def gen_frames():
        nonlocal last
        for (t, frame), stats in stable_frames(video, start, end, region, samples_per_sec, min_stable):
            last = stats
            yield (t, frame)

    last = {}
    code, review, info = extract_code_from_frames(
        gen_frames(), strip_numbers=strip_numbers, engine=engine, progress=progress
    )
    return code, review, {
        "sampled": last.get("sampled", 0),
        "stable_moments": info.get("stable_moments", 0),
        "removed": info.get("removed", []),
        "changes": info.get("changes", []),
        "sections": info.get("sections", []),
        "section_count": info.get("section_count", 0),
    }
