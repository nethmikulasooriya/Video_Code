"""
reprocess.py
============
Reprocesses saved stable frames from a past session without re-watching the video.

Usage:
    python reprocess.py sessions/<timestamp>
    python reprocess.py sessions/demo

Loads saved PNG frames from the session directory, runs extract_code_from_frames,
prints the reconstructed code and low-confidence review lines, and updates code.txt.
"""

import os
import sys
import re
import json
import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import pytesseract
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

from videocode_core import extract_code_from_frames


def reprocess_session(session_dir):
    session_dir = os.path.abspath(session_dir)
    if not os.path.isdir(session_dir):
        print(f"Error: Directory not found: {session_dir}")
        sys.exit(1)

    print(f"Reprocessing session: {session_dir}")

    # Check for session.json
    json_path = os.path.join(session_dir, "session.json")
    frame_entries = []

    if os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            frame_entries = meta.get("frames", [])
            print(f"  Loaded session metadata ({len(frame_entries)} frames recorded)")
        except Exception as e:
            print(f"  Note: Failed to parse session.json ({e}), scanning directory...")

    loaded_frames = []

    if frame_entries:
        for entry in frame_entries:
            file_name = entry.get("file")
            t = float(entry.get("time", 0.0))
            file_path = os.path.join(session_dir, file_name)
            if os.path.exists(file_path):
                img = cv2.imread(file_path)
                if img is not None:
                    loaded_frames.append((t, img))
    else:
        # Fallback: scan for *.png
        png_files = sorted([f for f in os.listdir(session_dir) if f.lower().endswith(".png")])
        for f in png_files:
            file_path = os.path.join(session_dir, f)
            # Try extracting time from filename like frame_001_003.50s.png
            m = re.search(r"(\d+(?:\.\d+)?)s\.png$", f, re.IGNORECASE)
            t = float(m.group(1)) if m else float(len(loaded_frames))
            img = cv2.imread(file_path)
            if img is not None:
                loaded_frames.append((t, img))

    if not loaded_frames:
        print(f"Error: No PNG images found in {session_dir}")
        sys.exit(1)

    print(f"  Processing {len(loaded_frames)} frames through OCR & Document merging...")
    code, review, stats = extract_code_from_frames(
        loaded_frames,
        progress=lambda msg: print(f"    {msg}")
    )

    # Save reconstructed code to code.txt
    code_path = os.path.join(session_dir, "code.txt")
    with open(code_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(code)

    # Save removed.txt if any lines were removed as noise
    removed_list = stats.get("removed", []) if isinstance(stats, dict) else []
    if removed_list:
        from videocode_core import format_removed_lines
        removed_path = os.path.join(session_dir, "removed.txt")
        with open(removed_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(format_removed_lines(removed_list))
        print(f"\n{len(removed_list)} lines removed as noise (see removed.txt)")

    # Save changes.txt if any words were snapped
    changes_list = stats.get("changes", []) if isinstance(stats, dict) else []
    if changes_list:
        from videocode_core import format_word_changes
        changes_path = os.path.join(session_dir, "changes.txt")
        with open(changes_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(format_word_changes(changes_list))
        print(f"\n{len(changes_list)} word(s) snapped (see changes.txt)")

    print("\n" + "=" * 60)
    print("  RECONSTRUCTED CODE")
    print("=" * 60)
    print(code)
    print("=" * 60)

    if review:
        print(f"\nUncertain lines ({len(review)}):")
        for line_num, text, conf in review:
            print(f"  Line {line_num:2d} [{conf:.2f}]: {text}")
    else:
        print("\nAll lines recognized with high confidence.")

    print(f"\nCode saved to: {code_path}")
    return code, review, stats


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python reprocess.py sessions/<timestamp>")
        sys.exit(1)
    reprocess_session(sys.argv[1])
