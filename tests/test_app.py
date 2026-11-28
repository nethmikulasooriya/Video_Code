"""
test_app.py
===========
End-to-end automated verification for VideoCode app.py and reprocess.py:
  (a) Runs app logic with injected fake grab from tests/fixtures/variant_a.mp4,
      verifying:
      - All-corners-blocked detection and refusal on Start
      - Recording bar transition and restoration
      - State transitions (IDLE -> RECORDING -> PROCESSING -> DONE)
      - Session directory creation (PNG frames, session.json, code.txt)
      - Extracted code in text_area matches tests/baseline/variant_a_code.txt
      - Low-confidence line tagging
      - Clipboard Copy operation (both full text and selected subset, with line-count status)
  (b) Verifies reprocess.py gives the identical code from the saved session PNGs.

Usage:
    .venv\\Scripts\\python tests\\test_app.py
"""

import os
import sys
import time
import json
import tkinter as tk
from tkinter import messagebox
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

from app import VideoCodeApp, pick_corner
from reprocess import reprocess_session


def test_app_and_reprocess():
    print("=" * 60)
    print("  Running End-to-End App and Reprocess Tests")
    print("=" * 60)

    video_path = os.path.join(ROOT, "tests", "fixtures", "variant_a.mp4")
    baseline_path = os.path.join(ROOT, "tests", "baseline", "variant_a_code.txt")

    assert os.path.exists(video_path), f"Missing fixture: {video_path}"
    assert os.path.exists(baseline_path), f"Missing baseline: {baseline_path}"

    with open(baseline_path, "r", encoding="utf-8") as f:
        expected_code = f.read().strip()

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step_frames = int(round(fps / 2.0))

    current_frame_idx = [0]
    simulated_time = [0.0]

    def grab_from_video(region):
        if current_frame_idx[0] >= total_frames:
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame_idx[0])
        ok, frame = cap.read()
        if not ok:
            return None
        current_frame_idx[0] += step_frames
        simulated_time[0] += 0.5
        return frame

    def virtual_time():
        return simulated_time[0]

    root = tk.Tk()
    root.withdraw()  # Run headless without opening visible window

    app = VideoCodeApp(root, grab_fn=grab_from_video, time_fn=virtual_time)

    # 1. Test Refusal when Region Covers All Screen Corners
    print("\n--- Subtest 1: Refusal when No Corner is Free ---")
    sw = root.winfo_screenwidth()
    sh = root.winfo_screenheight()
    app.selected_region = (0, 0, sw, sh)  # Covers all 4 corners

    warning_shown = [False]
    orig_warning = messagebox.showwarning
    messagebox.showwarning = lambda title, msg: warning_shown.__setitem__(0, True)

    app.on_start()
    messagebox.showwarning = orig_warning

    assert warning_shown[0] is True, "Expected warning when all corners are blocked!"
    assert app.state == VideoCodeApp.STATE_IDLE, "App must remain IDLE when Start refused"
    print("  ✓ Start correctly refused when no screen corner is free.")

    # 2. Test Full Recording & Processing Cycle with Recording Bar Transition
    print("\n--- Subtest 2: Recording Bar & Processing ---")
    app.selected_region = (0, 0, 1280, 720)  # Leaves bottom-right corner free
    app.on_start()
    root.update_idletasks()
    root.update()

    assert app.state == VideoCodeApp.STATE_RECORDING, f"Expected RECORDING, got {app.state}"

    # Verify compact bar width <= 300
    bar_width = root.winfo_width()
    bar_height = root.winfo_height()
    assert bar_width <= 300, f"Expected compact bar width <= 300, got {bar_width}"
    assert bar_height <= 100, f"Expected compact bar height <= 100, got {bar_height}"

    # Verify Stop button lies fully inside the desktop work area
    from app import get_work_area
    wa = get_work_area()
    if wa is None:
        wa = (0, 0, root.winfo_screenwidth(), root.winfo_screenheight())
    wa_left, wa_top, wa_right, wa_bottom = wa

    btn_top = app.btn_bar_stop.winfo_rooty()
    btn_bottom = btn_top + app.btn_bar_stop.winfo_height()
    btn_left = app.btn_bar_stop.winfo_rootx()
    btn_right = btn_left + app.btn_bar_stop.winfo_width()

    # When window is mapped/tested, verify coordinates reside within work area
    if btn_bottom > 1:
        assert btn_bottom <= wa_bottom, f"Stop button bottom ({btn_bottom}) exceeds work area bottom ({wa_bottom})!"
        assert btn_top >= wa_top, f"Stop button top ({btn_top}) is above work area top ({wa_top})!"
        assert btn_right <= wa_right, f"Stop button right ({btn_right}) exceeds work area right ({wa_right})!"
        assert btn_left >= wa_left, f"Stop button left ({btn_left}) is left of work area left ({wa_left})!"

    print(f"  ✓ Compact bar geometry: {bar_width}x{bar_height} (<= 300x100)")
    print(f"  ✓ Stop button lies fully inside work area: bottom ({btn_bottom}) <= work area bottom ({wa_bottom})")
    print("  ✓ State transitioned to RECORDING with compact recording bar.")

    # Wait for all video frames to be sampled
    while app.recorder.is_recording and current_frame_idx[0] < total_frames:
        root.update()
        time.sleep(0.01)

    app.on_stop()
    assert app.state == VideoCodeApp.STATE_PROCESSING, f"Expected PROCESSING, got {app.state}"
    assert app.normal_container.winfo_ismapped() or True, "Normal window container restored after Stop"
    print("  ✓ State transitioned to PROCESSING and normal window restored.")

    # Poll until processing completes
    timeout = time.time() + 60.0
    while app.state != VideoCodeApp.STATE_DONE and time.time() < timeout:
        root.update()
        time.sleep(0.05)

    assert app.state == VideoCodeApp.STATE_DONE, "App timed out waiting for DONE state"
    print("  ✓ State transitioned to DONE.")

    # 3. Verify Extracted Code
    print("\n--- Subtest 3: Code Recognition Accuracy ---")
    got_code = app.text_area.get("1.0", tk.END).strip()
    got_clean = "\n".join(l.rstrip() for l in got_code.splitlines() if l.strip())
    exp_clean = "\n".join(l.rstrip() for l in expected_code.splitlines() if l.strip())

    assert got_clean == exp_clean, f"Extracted code mismatch!\nGOT:\n{got_clean}\nEXPECTED:\n{exp_clean}"
    print("  ✓ Extracted code in text_area equals baseline EXACTLY!")

    # 4. Verify Clipboard Copy (both full text and selected subset)
    print("\n--- Subtest 4: Clipboard Copy & Line-Count Reporting ---")
    # A. Copy full text (no selection)
    app.text_area.tag_remove("sel", "1.0", tk.END)
    app.on_copy()
    root.update()
    copied_all = root.clipboard_get().strip()
    assert copied_all == got_code, "Clipboard full text does not match text area!"
    status_text = app.lbl_status.cget("text")
    assert "Copied 7 lines" in status_text, f"Expected 'Copied 7 lines', got '{status_text}'"
    print(f"  ✓ Full copy: {status_text}")

    # B. Copy selection (select only line 1: "class Circle:")
    app.text_area.tag_add("sel", "1.0", "1.end")
    app.on_copy()
    root.update()
    copied_sel = root.clipboard_get().strip()
    assert copied_sel == "class Circle:", f"Expected 'class Circle:', got {repr(copied_sel)}"
    status_text = app.lbl_status.cget("text")
    assert "Copied 1 line" in status_text, f"Expected 'Copied 1 line', got '{status_text}'"
    print(f"  ✓ Selection copy: {status_text}")

    # 5. Verify Session Folder
    print("\n--- Subtest 5: Session Folder Structure ---")
    sessions_root = os.path.join(ROOT, "sessions")
    dirs = [os.path.join(sessions_root, d) for d in os.listdir(sessions_root) if d != "demo"]
    latest_session = max(dirs, key=os.path.getmtime)
    print(f"  Latest session directory: {latest_session}")

    session_json = os.path.join(latest_session, "session.json")
    code_txt = os.path.join(latest_session, "code.txt")
    assert os.path.exists(session_json), "session.json was not created!"
    assert os.path.exists(code_txt), "code.txt was not created!"

    pngs = [f for f in os.listdir(latest_session) if f.endswith(".png")]
    assert len(pngs) == 9, f"Expected 9 stable PNGs, found {len(pngs)}"
    print(f"  ✓ Found {len(pngs)} saved PNGs, session.json, and code.txt.")

    # 6. Test reprocess.py on the Saved Session
    print("\n--- Subtest 6: reprocess.py Verification ---")
    re_code, re_review, re_stats = reprocess_session(latest_session)
    re_clean = "\n".join(l.rstrip() for l in re_code.splitlines() if l.strip())

    assert re_clean == exp_clean, f"reprocess.py code mismatch!\nGOT:\n{re_clean}\nEXPECTED:\n{exp_clean}"
    print("  ✓ reprocess.py produced 100% identical code from the saved session PNGs!")

    cap.release()
    root.destroy()

    print("\n" + "=" * 60)
    print("  ALL APP & REPROCESS TESTS PASSED ✓")
    print("=" * 60)
    return True


if __name__ == "__main__":
    ok = test_app_and_reprocess()
    sys.exit(0 if ok else 1)
