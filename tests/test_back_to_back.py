"""
test_back_to_back.py
====================
Headless automated test verifying:
  1. Two back-to-back fake recordings in the same app run:
     - Recording 1 recognized code appears in text area.
     - Recording 2 appends under existing text with header '===== Recording 2 (HH:MM) ====='.
     - Status line counts ONLY the newest recording's lines.
  2. Save As with selection saves only selected lines; without selection saves full text.
  3. Clear button empties the text box, resets buttons to DISABLED, and updates status line.
  4. Subsequent recording after Clear preserves recording counter N (Recording 3).

Usage:
    .venv\\Scripts\\python tests\\test_back_to_back.py
"""

import os
import re
import sys
import tempfile
import time
import tkinter as tk
from tkinter import filedialog
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

from app import VideoCodeApp


def test_back_to_back_recordings():
    print("=" * 60)
    print("  Running Headless Back-to-Back Recording Tests")
    print("=" * 60)

    video_path = os.path.join(ROOT, "tests", "fixtures", "variant_a.mp4")
    assert os.path.exists(video_path), f"Missing fixture: {video_path}"

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step_frames = int(round(fps / 2.0))

    frame_state = {"current_frame_idx": 0, "simulated_time": 0.0}

    def grab_from_video(region):
        if frame_state["current_frame_idx"] >= total_frames:
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_state["current_frame_idx"])
        ok, frame = cap.read()
        if not ok:
            return None
        frame_state["current_frame_idx"] += step_frames
        frame_state["simulated_time"] += 0.5
        return frame

    def virtual_time():
        return frame_state["simulated_time"]

    root = tk.Tk()
    root.withdraw()

    app = VideoCodeApp(root, grab_fn=grab_from_video, time_fn=virtual_time)
    app.selected_region = (0, 0, 1280, 720)

    # Initial state check
    assert app.btn_clear.cget("state") == tk.DISABLED
    assert app.btn_copy.cget("state") == tk.DISABLED
    assert app.btn_save.cget("state") == tk.DISABLED
    print("  ✓ Initial button states verified (Clear, Copy, Save As are DISABLED).")

    # -----------------------------------------------------------------------
    # Recording 1
    # -----------------------------------------------------------------------
    print("\n--- Running Recording 1 ---")
    frame_state["current_frame_idx"] = 0
    frame_state["simulated_time"] = 0.0

    app.on_start()
    assert app.state == VideoCodeApp.STATE_RECORDING

    while app.recorder.is_recording and frame_state["current_frame_idx"] < total_frames:
        root.update()
        time.sleep(0.01)

    app.on_stop()
    timeout = time.time() + 60.0
    while app.state != VideoCodeApp.STATE_DONE and time.time() < timeout:
        root.update()
        time.sleep(0.05)

    assert app.state == VideoCodeApp.STATE_DONE
    assert app.recording_count == 1

    text1 = app.text_area.get("1.0", tk.END).strip()
    assert "class Circle:" in text1
    assert "def __init__(self, radius):" in text1

    status1 = app.lbl_status.cget("text")
    assert "7 lines recognized" in status1, f"Expected '7 lines recognized', got: '{status1}'"
    assert app.btn_clear.cget("state") == tk.NORMAL
    assert app.btn_copy.cget("state") == tk.NORMAL
    assert app.btn_save.cget("state") == tk.NORMAL
    print(f"  ✓ Recording 1 complete: {status1}")

    # -----------------------------------------------------------------------
    # Recording 2 (Back-to-back without clearing)
    # -----------------------------------------------------------------------
    print("\n--- Running Recording 2 (Back-to-Back) ---")
    frame_state["current_frame_idx"] = 0
    frame_state["simulated_time"] = 0.0

    app.on_start()
    assert app.state == VideoCodeApp.STATE_RECORDING

    while app.recorder.is_recording and frame_state["current_frame_idx"] < total_frames:
        root.update()
        time.sleep(0.01)

    app.on_stop()
    timeout = time.time() + 60.0
    while app.state != VideoCodeApp.STATE_DONE and time.time() < timeout:
        root.update()
        time.sleep(0.05)

    assert app.state == VideoCodeApp.STATE_DONE
    assert app.recording_count == 2

    text2 = app.text_area.get("1.0", tk.END).strip()
    # Verify header line for Recording 2 exists
    header_pattern = r"===== Recording 2 \(\d{2}:\d{2}\) ====="
    assert re.search(header_pattern, text2), f"Header for Recording 2 missing in:\n{text2}"

    # Verify both recordings are present
    parts = re.split(header_pattern, text2)
    assert len(parts) == 2, "Expected text to be split by Recording 2 header into 2 parts"
    assert "class Circle:" in parts[0]
    assert "class Circle:" in parts[1]

    # Verify status line counts ONLY Recording 2's lines (7 lines, not 14)
    status2 = app.lbl_status.cget("text")
    assert "7 lines recognized" in status2, f"Status must count only newest recording lines: '{status2}'"
    print(f"  ✓ Recording 2 appended under existing text with header.")
    print(f"  ✓ Status reflects newest recording only: {status2}")

    # -----------------------------------------------------------------------
    # Save As: Selected Text vs Whole Box
    # -----------------------------------------------------------------------
    print("\n--- Testing Save As (Selection vs Full) ---")
    tmp_dir = tempfile.mkdtemp()
    sel_file = os.path.join(tmp_dir, "saved_sel.py")
    all_file = os.path.join(tmp_dir, "saved_all.py")

    # A. Save selected text only
    app.text_area.tag_remove("sel", "1.0", tk.END)
    app.text_area.tag_add("sel", "1.0", "1.end")  # Selects 'class Circle:'

    orig_ask = filedialog.asksaveasfilename
    try:
        filedialog.asksaveasfilename = lambda **kwargs: sel_file
        app.on_save_as()
        assert os.path.exists(sel_file), "Selected file was not created"
        with open(sel_file, "r", encoding="utf-8") as f:
            content_sel = f.read()
        assert content_sel == "class Circle:", f"Expected 'class Circle:', got: {repr(content_sel)}"
        status_save_sel = app.lbl_status.cget("text")
        assert "Saved 1 line" in status_save_sel, f"Expected 'Saved 1 line', got: '{status_save_sel}'"
        print(f"  ✓ Save As with selection: {status_save_sel}")

        # B. Save whole box (no selection)
        app.text_area.tag_remove("sel", "1.0", tk.END)
        filedialog.asksaveasfilename = lambda **kwargs: all_file
        app.on_save_as()
        assert os.path.exists(all_file), "Full file was not created"
        with open(all_file, "r", encoding="utf-8") as f:
            content_all = f.read()
        assert content_all == text2, "Saved full file content does not match text area"
        status_save_all = app.lbl_status.cget("text")
        assert "Saved" in status_save_all and "lines" in status_save_all
        print(f"  ✓ Save As without selection: {status_save_all}")

    finally:
        filedialog.asksaveasfilename = orig_ask

    # -----------------------------------------------------------------------
    # Clear Button
    # -----------------------------------------------------------------------
    print("\n--- Testing Clear Button ---")
    app.on_clear()
    assert app.text_area.get("1.0", tk.END).strip() == "", "Text area must be empty after Clear"
    assert app.btn_clear.cget("state") == tk.DISABLED, "Clear button must be DISABLED after Clear"
    assert app.btn_copy.cget("state") == tk.DISABLED, "Copy button must be DISABLED after Clear"
    assert app.btn_save.cget("state") == tk.DISABLED, "Save As button must be DISABLED after Clear"
    assert app.lbl_status.cget("text") == "Editor cleared."
    print("  ✓ Clear button successfully emptied text box and disabled action buttons.")

    # -----------------------------------------------------------------------
    # Recording 3 (After Clear: N counts recordings in this app run)
    # -----------------------------------------------------------------------
    print("\n--- Running Recording 3 (After Clear) ---")
    frame_state["current_frame_idx"] = 0
    frame_state["simulated_time"] = 0.0

    app.on_start()
    while app.recorder.is_recording and frame_state["current_frame_idx"] < total_frames:
        root.update()
        time.sleep(0.01)

    app.on_stop()
    timeout = time.time() + 60.0
    while app.state != VideoCodeApp.STATE_DONE and time.time() < timeout:
        root.update()
        time.sleep(0.05)

    assert app.recording_count == 3, f"Expected recording_count 3, got {app.recording_count}"
    text3 = app.text_area.get("1.0", tk.END).strip()
    assert "class Circle:" in text3
    print("  ✓ Recording 3 complete, recording count correctly preserved as 3.")

    # Cleanup
    try:
        os.remove(sel_file)
        os.remove(all_file)
        os.rmdir(tmp_dir)
    except Exception:
        pass

    cap.release()
    root.destroy()

    print("\n" + "=" * 60)
    print("  ALL BACK-TO-BACK TESTS PASSED ✓")
    print("=" * 60)
    return True


if __name__ == "__main__":
    ok = test_back_to_back_recordings()
    sys.exit(0 if ok else 1)
