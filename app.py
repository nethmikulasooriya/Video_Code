"""
app.py
======
VideoCode: A local Windows desktop app that captures programming code
from tutorial videos and reconstructs it as editable, high-accuracy text.

Usability Features (Milestone 4c):
  - Starts as a small window (560x420) in bottom-right corner, not maximized.
  - Hides app window during area selection so video is fully visible.
  - Switches to a compact (260x70) recording bar in the farthest free screen corner on Start.
  - minsize(1, 1) called before geometry switch, restored to (450, 320) on normal window.
  - Uses Windows desktop work area (screen minus taskbar) and frame margin.
  - Readable recording bar with system colors, "REC 00:05" timer, red text on light Stop button.
  - Selection-aware Copy button with line-count status line.
  - Safe thread communication via queue.Queue.
"""

import datetime
import json
import os
import queue
import shutil
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter.scrolledtext import ScrolledText
import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import pytesseract
from recorder import ScreenRecorder, select_region
from videocode_core import extract_code_from_frames

# Milestone 4l yellow-flag setting: keep legacy (conf < LOW_CONF_THRESHOLD) behind a constant.
LOW_CONF_THRESHOLD = 0.85
USE_LEGACY_LOW_CONF_RULE = False


# ---------------------------------------------------------------------------
# Windows Work Area Detection
# ---------------------------------------------------------------------------
def get_work_area():
    """
    Returns (left, top, right, bottom) of the Windows desktop work area
    (screen minus taskbar). Falls back to None if unavailable.
    """
    try:
        import ctypes
        from ctypes import wintypes

        class RECT(ctypes.Structure):
            _fields_ = [
                ("left", wintypes.LONG),
                ("top", wintypes.LONG),
                ("right", wintypes.LONG),
                ("bottom", wintypes.LONG),
            ]

        rect = RECT()
        SPI_GETWORKAREA = 0x0030
        if ctypes.windll.user32.SystemParametersInfoW(SPI_GETWORKAREA, 0, ctypes.byref(rect), 0):
            return (rect.left, rect.top, rect.right, rect.bottom)
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Corner Selection for Recording Bar
# ---------------------------------------------------------------------------
def pick_corner(region, screen_w_or_work_area, screen_h=None, bar_w=260, bar_h=70, margin=16, frame_extra_h=40):
    """
    Select the screen corner for the recording bar that does not overlap `region`.
    Uses the desktop work area (excluding taskbar) and accounts for the window title
    bar and borders so the bar never sits off-screen or behind the taskbar.

    Returns (x, y) coordinates of the free corner farthest from the region center,
    or None if no corner is free.

    region: (rx1, ry1, rx2, ry2) in screen pixels.
    """
    if isinstance(screen_w_or_work_area, (tuple, list)):
        wa_left, wa_top, wa_right, wa_bottom = screen_w_or_work_area
    else:
        wa_left, wa_top = 0, 0
        wa_right = screen_w_or_work_area
        wa_bottom = screen_h if screen_h is not None else 1080

    rx1, ry1, rx2, ry2 = region
    rx1, rx2 = min(rx1, rx2), max(rx1, rx2)
    ry1, ry2 = min(ry1, ry2), max(ry1, ry2)

    rcx = (rx1 + rx2) / 2.0
    rcy = (ry1 + ry2) / 2.0

    effective_h = bar_h + frame_extra_h

    candidates = [
        ("top_left", wa_left + margin, wa_top + margin),
        ("top_right", max(wa_left + margin, wa_right - bar_w - margin), wa_top + margin),
        ("bottom_left", wa_left + margin, max(wa_top + margin, wa_bottom - effective_h - margin)),
        ("bottom_right", max(wa_left + margin, wa_right - bar_w - margin), max(wa_top + margin, wa_bottom - effective_h - margin)),
    ]

    free_corners = []
    for name, cx, cy in candidates:
        bx1 = cx
        by1 = cy
        bx2 = cx + bar_w
        by2 = cy + effective_h

        # Check overlap with region
        overlaps = not (bx2 <= rx1 or bx1 >= rx2 or by2 <= ry1 or by1 >= ry2)
        if not overlaps:
            bcx = (bx1 + bx2) / 2.0
            bcy = (by1 + by2) / 2.0
            dist_sq = (rcx - bcx) ** 2 + (rcy - bcy) ** 2
            free_corners.append((dist_sq, (cx, cy)))

    if not free_corners:
        return None

    # Choose the free corner with maximum distance from the region center
    free_corners.sort(key=lambda item: item[0], reverse=True)
    return free_corners[0][1]


# ---------------------------------------------------------------------------
# Tesseract Initialization
# ---------------------------------------------------------------------------
def init_tesseract():
    """
    Look for Tesseract at standard installation path or in PATH.
    Returns True if found, False otherwise.
    """
    default_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.exists(default_path):
        pytesseract.pytesseract.tesseract_cmd = default_path
        return True

    env_path = shutil.which("tesseract")
    if env_path:
        pytesseract.pytesseract.tesseract_cmd = env_path
        return True

    return False


# ---------------------------------------------------------------------------
# Application UI
# ---------------------------------------------------------------------------
class VideoCodeApp:
    STATE_IDLE = "IDLE"
    STATE_RECORDING = "RECORDING"
    STATE_PROCESSING = "PROCESSING"
    STATE_DONE = "DONE"

    def __init__(self, root, grab_fn=None, time_fn=None):
        self.root = root
        self.root.title("VideoCode")

        # 1. Start as small window in bottom-right corner, not maximized
        work_area = get_work_area()
        if work_area:
            wa_left, wa_top, wa_right, wa_bottom = work_area
        else:
            wa_left, wa_top = 0, 0
            wa_right = self.root.winfo_screenwidth()
            wa_bottom = self.root.winfo_screenheight()

        win_w, win_h = 560, 420
        init_x = max(wa_left, wa_right - win_w - 30)
        init_y = max(wa_top, wa_bottom - win_h - 40)
        self.normal_geometry = f"{win_w}x{win_h}+{init_x}+{init_y}"
        self.root.geometry(self.normal_geometry)
        self.root.minsize(450, 320)
        self.root.attributes("-topmost", True)

        # For testing / injection
        self.grab_fn = grab_fn
        self.time_fn = time_fn

        self.selected_region = None
        self.recorder = None
        self.state = self.STATE_IDLE
        self.record_start_time = 0.0
        self.recording_count = 0

        # Thread communication queue
        self.msg_queue = queue.Queue()

        self._build_ui()

        # Check Tesseract installation
        self.tesseract_available = init_tesseract()
        if not self.tesseract_available:
            self._set_status("Tesseract OCR not found. Please install Tesseract.")
            messagebox.showerror(
                "Tesseract OCR Missing",
                "Tesseract OCR was not found on your system.\n\n"
                "Please install Tesseract from:\n"
                "https://github.com/UB-Mannheim/tesseract/wiki\n\n"
                "After installing, restart VideoCode.",
            )
            self.btn_start.config(state=tk.DISABLED)
        else:
            self._set_status("Ready. Click 'Select Area' to mark the code region.")

        # Start periodic queue polling
        self.root.after(100, self._poll_queue)

    def _build_ui(self):
        # Container for Normal Mode
        self.normal_container = tk.Frame(self.root)
        self.normal_container.pack(fill=tk.BOTH, expand=True)

        # 1. Top Button Bar
        btn_frame = tk.Frame(self.normal_container, padx=10, pady=8, bg="#F0F0F0")
        btn_frame.pack(fill=tk.X)

        self.btn_select = tk.Button(
            btn_frame,
            text="Select Area",
            command=self.on_select_area,
            width=12,
            font=("Segoe UI", 9, "bold"),
            bg="#E1E1E1",
            relief=tk.RAISED,
        )
        self.btn_select.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_start = tk.Button(
            btn_frame,
            text="Start",
            command=self.on_start,
            width=10,
            font=("Segoe UI", 9, "bold"),
            bg="#D4EDDA",
            fg="#155724",
            state=tk.DISABLED,
            relief=tk.RAISED,
        )
        self.btn_start.pack(side=tk.LEFT, padx=6)

        self.btn_stop = tk.Button(
            btn_frame,
            text="Stop",
            command=self.on_stop,
            width=10,
            font=("Segoe UI", 9, "bold"),
            bg="#F8D7DA",
            fg="#721C24",
            state=tk.DISABLED,
            relief=tk.RAISED,
        )
        self.btn_stop.pack(side=tk.LEFT, padx=6)

        self.btn_save = tk.Button(
            btn_frame,
            text="Save As...",
            command=self.on_save_as,
            width=10,
            font=("Segoe UI", 9),
            state=tk.DISABLED,
        )
        self.btn_save.pack(side=tk.RIGHT, padx=(6, 0))

        self.btn_copy = tk.Button(
            btn_frame,
            text="Copy",
            command=self.on_copy,
            width=10,
            font=("Segoe UI", 9),
            state=tk.DISABLED,
        )
        self.btn_copy.pack(side=tk.RIGHT, padx=6)

        self.btn_clear = tk.Button(
            btn_frame,
            text="Clear",
            command=self.on_clear,
            width=10,
            font=("Segoe UI", 9),
            state=tk.DISABLED,
        )
        self.btn_clear.pack(side=tk.RIGHT, padx=6)

        # 2. Status Line
        status_frame = tk.Frame(self.normal_container, padx=10, pady=4, bg="#E9ECEF")
        status_frame.pack(fill=tk.X)

        self.lbl_status = tk.Label(
            status_frame,
            text="Initializing...",
            anchor="w",
            font=("Segoe UI", 9),
            bg="#E9ECEF",
            fg="#333333",
        )
        self.lbl_status.pack(fill=tk.X)

        # 3. Main Text Area (Monospace, Scrolled)
        text_frame = tk.Frame(self.normal_container, padx=10, pady=6)
        text_frame.pack(fill=tk.BOTH, expand=True)

        self.text_area = ScrolledText(
            text_frame,
            wrap=tk.NONE,
            font=("Consolas", 11),
            undo=True,
            bg="#FFFFFF",
            fg="#1E1E1E",
            insertbackground="#000000",
            relief=tk.SOLID,
            borderwidth=1,
        )
        self.text_area.pack(fill=tk.BOTH, expand=True)

        # Tag for low-confidence lines
        self.text_area.tag_config(
            "low_conf",
            background="#FFF3CD",
            foreground="#664D03",
        )

        # Ctrl+C handler
        self.text_area.bind("<Control-c>", self.on_copy)
        self.text_area.bind("<Control-C>", self.on_copy)

        # 4. Container for Compact Recording Bar Mode (about 260x70)
        # Normal clean system colors: light gray background and red stop button on light bg
        self.bar_container = tk.Frame(
            self.root,
            bg="#F8F9FA",
            padx=14,
            pady=10,
            highlightthickness=1,
            highlightbackground="#CED4DA",
        )
        # Not packed initially

        bar_inner = tk.Frame(self.bar_container, bg="#F8F9FA")
        bar_inner.pack(fill=tk.BOTH, expand=True)

        self.lbl_bar_timer = tk.Label(
            bar_inner,
            text="REC  00:00",
            font=("Segoe UI", 12, "bold"),
            bg="#F8F9FA",
            fg="#D90429",
        )
        self.lbl_bar_timer.pack(side=tk.LEFT, padx=(4, 12))

        self.btn_bar_stop = tk.Button(
            bar_inner,
            text="■  Stop",
            command=self.on_stop,
            font=("Segoe UI", 10, "bold"),
            bg="#FFFFFF",
            fg="#D90429",
            activebackground="#F8D7DA",
            activeforeground="#721C24",
            relief=tk.RAISED,
            bd=1,
            padx=12,
            pady=4,
            cursor="hand2",
        )
        self.btn_bar_stop.pack(side=tk.RIGHT, padx=(0, 4))

    def _set_status(self, text):
        self.lbl_status.config(text=text)

    def _set_state(self, new_state):
        self.state = new_state
        has_text = bool(self.text_area.get("1.0", tk.END).strip())

        if new_state == self.STATE_IDLE:
            self.btn_select.config(state=tk.NORMAL)
            self.btn_start.config(
                state=tk.NORMAL if (self.selected_region and self.tesseract_available) else tk.DISABLED
            )
            self.btn_stop.config(state=tk.DISABLED)
            self.btn_copy.config(state=tk.NORMAL if has_text else tk.DISABLED)
            self.btn_save.config(state=tk.NORMAL if has_text else tk.DISABLED)
            self.btn_clear.config(state=tk.NORMAL if has_text else tk.DISABLED)

        elif new_state == self.STATE_RECORDING:
            self.btn_select.config(state=tk.DISABLED)
            self.btn_start.config(state=tk.DISABLED)
            self.btn_stop.config(state=tk.NORMAL)
            self.btn_copy.config(state=tk.DISABLED)
            self.btn_save.config(state=tk.DISABLED)
            self.btn_clear.config(state=tk.DISABLED)

        elif new_state == self.STATE_PROCESSING:
            self.btn_select.config(state=tk.DISABLED)
            self.btn_start.config(state=tk.DISABLED)
            self.btn_stop.config(state=tk.DISABLED)
            self.btn_copy.config(state=tk.DISABLED)
            self.btn_save.config(state=tk.DISABLED)
            self.btn_clear.config(state=tk.DISABLED)

        elif new_state == self.STATE_DONE:
            self.btn_select.config(state=tk.NORMAL)
            self.btn_start.config(
                state=tk.NORMAL if (self.selected_region and self.tesseract_available) else tk.DISABLED
            )
            self.btn_stop.config(state=tk.DISABLED)
            self.btn_copy.config(state=tk.NORMAL if has_text else tk.DISABLED)
            self.btn_save.config(state=tk.NORMAL if has_text else tk.DISABLED)
            self.btn_clear.config(state=tk.NORMAL if has_text else tk.DISABLED)

    # -----------------------------------------------------------------------
    # Actions
    # -----------------------------------------------------------------------
    def on_select_area(self):
        # Hide the main window so the user has full view of the screen
        self.root.withdraw()
        self.root.update()

        try:
            region = select_region(parent=self.root)
        finally:
            self.root.deiconify()
            self.root.lift()
            self.root.focus_force()

        if region:
            self.selected_region = region
            x1, y1, x2, y2 = region
            w, h = x2 - x1, y2 - y1
            self._set_status(f"Selected area: {w}x{h} at ({x1}, {y1}). Click 'Start' to begin recording.")
            if self.tesseract_available:
                self.btn_start.config(state=tk.NORMAL)
        else:
            if not self.selected_region:
                self._set_status("Area selection cancelled.")

    def on_start(self):
        if not self.selected_region:
            messagebox.showinfo("Select Area", "Please click 'Select Area' first to choose the code region.")
            return

        work_area = get_work_area()
        if work_area is None:
            sw = self.root.winfo_screenwidth()
            sh = self.root.winfo_screenheight()
            work_area = (0, 0, sw, sh)

        bar_w, bar_h = 260, 70

        # Choose the free screen corner farthest from the selected region within work area
        corner = pick_corner(self.selected_region, work_area, bar_w=bar_w, bar_h=bar_h, margin=16, frame_extra_h=40)
        if corner is None:
            messagebox.showwarning(
                "No Free Screen Corner",
                "The selected region covers all four corners of the screen.\n\n"
                "Please select an area leaving at least one corner free for the recording bar.",
            )
            return

        bx, by = corner

        # Save current window geometry before switching to the recording bar
        self.normal_geometry = self.root.geometry()

        # Switch to compact recording bar:
        # Step 2: Reset minsize to (1, 1) BEFORE setting geometry so minsize(450, 320) does not clamp the bar!
        self.root.minsize(1, 1)

        self.normal_container.pack_forget()
        self.bar_container.pack(fill=tk.BOTH, expand=True)

        self.root.geometry(f"{bar_w}x{bar_h}+{bx}+{by}")
        self.root.resizable(False, False)
        self.root.update_idletasks()

        # Start recording
        self._set_state(self.STATE_RECORDING)
        self.record_start_time = time.monotonic()

        self.recorder = ScreenRecorder(
            sample_interval=0.5,
            grab_fn=self.grab_fn,
            time_fn=self.time_fn,
        )
        self.recorder.start(self.selected_region)
        self._update_timer()

    def _update_timer(self):
        if self.state == self.STATE_RECORDING:
            elapsed = int(time.monotonic() - self.record_start_time)
            mins, secs = divmod(elapsed, 60)
            timer_text = f"REC  {mins:02d}:{secs:02d}"
            self.lbl_bar_timer.config(text=timer_text)
            self.root.after(200, self._update_timer)

    def on_stop(self):
        # Restore normal window and normal minsize
        self.bar_container.pack_forget()
        self.normal_container.pack(fill=tk.BOTH, expand=True)

        self.root.minsize(450, 320)
        self.root.resizable(True, True)
        self.root.geometry(self.normal_geometry)
        self.root.update_idletasks()
        self.root.lift()
        self.root.focus_force()

        self._set_state(self.STATE_PROCESSING)
        self._set_status("Stopping recording and saving session...")

        # Worker thread stops recorder, saves session PNGs, then extracts code
        worker = threading.Thread(target=self._process_recording_worker, daemon=True)
        worker.start()

    def _process_recording_worker(self):
        try:
            # 1. Stop recorder and get kept stable frames
            stable_frames, stats = self.recorder.stop()

            # 2. Check for black frame warning
            if stats.get("black_frame_warning"):
                self.msg_queue.put(
                    (
                        "warning",
                        "Captured frames were almost completely black!\n\n"
                        "Your video player or browser may be blocking screen capture (DRM / protected content).\n"
                        "Tip: In browser settings, try disabling 'Use hardware acceleration when available'.",
                    )
                )

            # 3. Check for empty capture
            if not stable_frames:
                self.msg_queue.put(("empty", stats))
                return

            # 4. FIRST save session to sessions/<timestamp>/ before OCR
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            session_dir = os.path.join(ROOT, "sessions", timestamp)
            os.makedirs(session_dir, exist_ok=True)

            self.msg_queue.put(("status", f"Saving {len(stable_frames)} stable frames to sessions/{timestamp}..."))

            frame_records = []
            for idx, (t, frame) in enumerate(stable_frames, 1):
                filename = f"frame_{idx:03d}_{t:06.2f}s.png"
                filepath = os.path.join(session_dir, filename)
                cv2.imwrite(filepath, frame)
                frame_records.append({"index": idx, "time": t, "file": filename})

            # Save session.json
            session_meta = {
                "timestamp": timestamp,
                "region": self.selected_region,
                "stats": stats,
                "frames": frame_records,
            }
            with open(os.path.join(session_dir, "session.json"), "w", encoding="utf-8") as f:
                json.dump(session_meta, f, indent=2)

            # 5. Run extract_code_from_frames in worker thread
            self.msg_queue.put(("status", "Recognizing code (running OCR & alignment)..."))

            def progress_callback(msg):
                self.msg_queue.put(("progress", msg))

            code, review, extract_stats = extract_code_from_frames(
                stable_frames,
                low_conf=LOW_CONF_THRESHOLD,
                legacy_flag=USE_LEGACY_LOW_CONF_RULE,
                progress=progress_callback,
            )

            # 6. Save code.txt inside the session folder
            code_file = os.path.join(session_dir, "code.txt")
            with open(code_file, "w", encoding="utf-8", newline="\n") as f:
                f.write(code)

            # Save removed.txt inside the session folder if any lines were removed as noise
            removed_list = extract_stats.get("removed", [])
            if removed_list:
                from videocode_core import format_removed_lines
                removed_file = os.path.join(session_dir, "removed.txt")
                with open(removed_file, "w", encoding="utf-8", newline="\n") as f:
                    f.write(format_removed_lines(removed_list))

            # Save changes.txt inside the session folder if any words were snapped
            changes_list = extract_stats.get("changes", [])
            if changes_list:
                from videocode_core import format_word_changes
                changes_file = os.path.join(session_dir, "changes.txt")
                with open(changes_file, "w", encoding="utf-8", newline="\n") as f:
                    f.write(format_word_changes(changes_list))

            # 7. Notify main thread
            self.msg_queue.put(("done", (code, review, extract_stats, session_dir)))

        except Exception as e:
            self.msg_queue.put(("error", str(e)))

    # -----------------------------------------------------------------------
    # Queue Polling (Main Thread)
    # -----------------------------------------------------------------------
    def _poll_queue(self):
        try:
            while True:
                msg_type, payload = self.msg_queue.get_nowait()

                if msg_type == "status":
                    self._set_status(payload)

                elif msg_type == "progress":
                    self._set_status(f"Processing: {payload.strip()}")

                elif msg_type == "warning":
                    messagebox.showwarning("Screen Capture Notice", payload)

                elif msg_type == "empty":
                    self._set_status("No stable frames detected.")
                    self._set_state(self.STATE_DONE)
                    messagebox.showinfo(
                        "No Code Detected",
                        "No settled code moments were detected during recording.\n\n"
                        "Make sure the tutorial was playing and code was actively shown "
                        "inside the selected rectangle with brief pauses.",
                    )

                elif msg_type == "done":
                    code, review, stats, session_dir = payload
                    self._display_results(code, review, session_dir, stats)
                    self._set_state(self.STATE_DONE)

                elif msg_type == "error":
                    self._set_status("Error during processing.")
                    self._set_state(self.STATE_DONE)
                    messagebox.showerror(
                        "Processing Error",
                        f"An error occurred while recognizing code:\n{payload}\n\n"
                        "Your recorded frames have been safely preserved in the sessions folder.",
                    )

        except queue.Empty:
            pass

        self.root.after(100, self._poll_queue)

    def _display_results(self, code, review, session_dir, stats=None):
        self.recording_count += 1
        existing_text = self.text_area.get("1.0", tk.END).strip()
        time_str = datetime.datetime.now().strftime("%H:%M")

        if existing_text:
            header = f"===== Recording {self.recording_count} ({time_str}) ====="
            self.text_area.insert(tk.END, f"\n\n{header}\n\n")
            insert_pos = self.text_area.index(f"{tk.END}-1c")
            start_line = int(insert_pos.split(".")[0])
            self.text_area.insert(tk.END, code)
        else:
            self.text_area.delete("1.0", tk.END)
            start_line = 1
            self.text_area.insert("1.0", code)

        self.text_area.see(tk.END)

        # Highlight low-confidence lines in soft yellow
        for line_num, text, conf in review:
            actual_line = start_line + line_num - 1
            self.text_area.tag_add("low_conf", f"{actual_line}.0", f"{actual_line}.end")

        lines = code.splitlines()
        total_lines = len([l for l in lines if l.strip()])
        uncertain_count = len(review)
        removed_list = stats.get("removed", []) if isinstance(stats, dict) else []
        removed_count = len(removed_list)
        changes_list = stats.get("changes", []) if isinstance(stats, dict) else []
        changes_count = len(changes_list)

        sess_name = os.path.basename(session_dir)
        extras = []
        if removed_count > 0:
            extras.append(f"{removed_count} lines removed as noise (see removed.txt).")
        if changes_count > 0:
            word_label = "word" if changes_count == 1 else "words"
            extras.append(f"{changes_count} {word_label} snapped (see changes.txt).")

        extra_str = (" " + " ".join(extras)) if extras else ""
        status_text = (
            f"Done. {total_lines} lines recognized ({uncertain_count} uncertain highlighted)."
            f"{extra_str} Saved in sessions/{sess_name}"
        )
        self._set_status(status_text)

    # -----------------------------------------------------------------------
    # Clipboard and File Export
    # -----------------------------------------------------------------------
    def on_clear(self):
        self.text_area.delete("1.0", tk.END)
        self.btn_copy.config(state=tk.DISABLED)
        self.btn_save.config(state=tk.DISABLED)
        self.btn_clear.config(state=tk.DISABLED)
        self._set_status("Editor cleared.")

    def on_copy(self, event=None):
        text_to_copy = ""
        try:
            # Check if text is currently selected
            text_to_copy = self.text_area.get(tk.SEL_FIRST, tk.SEL_LAST)
        except tk.TclError:
            # No selection: copy all text
            text_to_copy = self.text_area.get("1.0", tk.END).rstrip("\n")

        if not text_to_copy:
            return "break" if event else None

        self.root.clipboard_clear()
        self.root.clipboard_append(text_to_copy)

        lines_count = len(text_to_copy.splitlines()) or 1
        line_word = "line" if lines_count == 1 else "lines"
        self._set_status(f"Copied {lines_count} {line_word} to clipboard.")
        return "break" if event else None

    def on_save_as(self):
        code = ""
        try:
            # Check if text is currently selected
            code = self.text_area.get(tk.SEL_FIRST, tk.SEL_LAST)
        except tk.TclError:
            # No selection: save all text
            code = self.text_area.get("1.0", tk.END).rstrip("\n")

        if not code:
            return

        file_types = [
            ("Python Script", "*.py"),
            ("Java Source File", "*.java"),
            ("JavaScript File", "*.js"),
            ("C++ Source File", "*.cpp"),
            ("Plain Text", "*.txt"),
            ("All Files", "*.*"),
        ]

        save_path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Save Recognized Code",
            defaultextension=".py",
            filetypes=file_types,
        )

        if save_path:
            try:
                with open(save_path, "w", encoding="utf-8", newline="\n") as f:
                    f.write(code)
                filename = os.path.basename(save_path)
                lines_count = len(code.splitlines()) or 1
                line_word = "line" if lines_count == 1 else "lines"
                self._set_status(f"Saved {lines_count} {line_word} to: {filename}")
            except Exception as e:
                messagebox.showerror("Save Error", f"Could not save file:\n{e}")


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------
def main():
    root = tk.Tk()
    app = VideoCodeApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
