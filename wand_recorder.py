"""
Wand Gesture Recorder
=====================
GUI-based webcam recording tool for wand gesture dataset collection.

Usage:
    python wand_recorder.py [--output_dir OUTPUT_DIR] [--camera_id CAMERA_ID] [--class_images CLASS_IMAGES]

Preparation:
    Place reference images in class_images/ folder:
        class_images/expelliarmus.png
        class_images/lumos.png
        ...

Flow:
    1. Settings panel: performer ID, distance, hand, amplitude, gesture class checkboxes
    2. Recording screen: webcam preview with reference image overlay
       → click → 3-2-1 countdown → 3s recording (90 frames @30fps)
    3. Auto-save 90 frames as PNG into per-sample folders
"""

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
import time
import os
import shutil
import argparse
import itertools

# ──────────────────────────────────────────────
# Gesture class definitions
# ──────────────────────────────────────────────
GESTURE_CLASSES = {
    "Easy": [
        "expelliarmus",
        "lumos",
        "protego",
        "reducto",
        "engorgio",
    ],
    "Moderate": [
        "expecto_patronum",
        "avada_kedavra",
        "incendio",
        "wingardium_leviosa",
        "crucio",
    ],
    "Hard": [
        "melofors",
        "imperio",
        "salvio_hexia",
        "homorphus",
        "arania_exumai",
    ],
}

ALL_GESTURES = []
for diff in ["Easy", "Moderate", "Hard"]:
    ALL_GESTURES.extend(GESTURE_CLASSES[diff])

GESTURE_ID_MAP = {name: idx for idx, name in enumerate(ALL_GESTURES)}

# ──────────────────────────────────────────────
# Recording parameters
# ──────────────────────────────────────────────
TARGET_FPS = 30
RECORD_DURATION = 3.0  # seconds
TARGET_FRAMES = int(TARGET_FPS * RECORD_DURATION)  # 90 frames
REF_IMG_HEIGHT = 120  # reference overlay image height in pixels


def mouse_callback(event, x, y, flags, param):
    """OpenCV mouse callback to trigger countdown."""
    if event == cv2.EVENT_LBUTTONDOWN:
        param["clicked"] = True


class WandRecorderApp:
    def __init__(self, output_dir="recordings", camera_id=0, class_images_dir="class_images"):
        self.output_dir = output_dir
        self.camera_id = camera_id
        self.class_images_dir = class_images_dir
        os.makedirs(self.output_dir, exist_ok=True)

        # Pre-load reference images
        self.ref_images = {}
        self._load_reference_images()

        self.root = tk.Tk()
        self.root.title("Wand Gesture Recorder")
        self.root.resizable(False, False)

        # State
        self.task_queue = []  # list of (gesture, distance, hand, amplitude) combos
        self.current_task_idx = 0
        self.cap = None

        self._build_settings_panel()

    def _load_reference_images(self):
        """Load and resize reference images from class_images/ folder."""
        for gesture in ALL_GESTURES:
            path = os.path.join(self.class_images_dir, f"{gesture}.png")
            if os.path.exists(path):
                img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                if img is not None:
                    h, w = img.shape[:2]
                    scale = REF_IMG_HEIGHT / h
                    new_w = int(w * scale)
                    img = cv2.resize(img, (new_w, REF_IMG_HEIGHT), interpolation=cv2.INTER_AREA)
                    self.ref_images[gesture] = img

        loaded = len(self.ref_images)
        total = len(ALL_GESTURES)
        if loaded > 0:
            print(f"[Info] Loaded {loaded}/{total} reference images from {self.class_images_dir}/")
        else:
            print(f"[Warning] No reference images found in {self.class_images_dir}/")
            print(f"         Expected files like: {self.class_images_dir}/expelliarmus.png")

    def _overlay_ref_image(self, display, gesture_name):
        """Overlay reference image on top-right corner of the display frame."""
        if gesture_name not in self.ref_images:
            return

        ref = self.ref_images[gesture_name]
        ref_h, ref_w = ref.shape[:2]
        disp_h, disp_w = display.shape[:2]

        margin = 10
        x_offset = disp_w - ref_w - margin
        y_offset = margin

        if x_offset < 0 or y_offset < 0:
            return

        if ref.shape[2] == 4:
            alpha = ref[:, :, 3] / 255.0
            for c in range(3):
                display[y_offset:y_offset+ref_h, x_offset:x_offset+ref_w, c] = \
                    alpha * ref[:, :, c] + (1 - alpha) * display[y_offset:y_offset+ref_h, x_offset:x_offset+ref_w, c]
        else:
            roi = display[y_offset:y_offset+ref_h, x_offset:x_offset+ref_w]
            blended = cv2.addWeighted(ref[:, :, :3], 0.85, roi, 0.15, 0)
            display[y_offset:y_offset+ref_h, x_offset:x_offset+ref_w] = blended

        cv2.rectangle(display,
                      (x_offset - 1, y_offset - 1),
                      (x_offset + ref_w, y_offset + ref_h),
                      (255, 255, 255), 1)

    # ──────────────────────────────────────────
    # Settings Panel (compact horizontal layout)
    # ──────────────────────────────────────────
    def _build_settings_panel(self):
        self.settings_frame = ttk.Frame(self.root, padding=15)
        self.settings_frame.pack(fill="both", expand=True)

        # --- Title ---
        ttk.Label(self.settings_frame, text="Wand Gesture Recorder",
                  font=("Arial", 16, "bold")).pack(pady=(0, 10))

        # === Top config row: Performer ID ===
        top_row = ttk.Frame(self.settings_frame)
        top_row.pack(fill="x", pady=(0, 8))
        ttk.Label(top_row, text="Performer ID:").pack(side="left")
        self.performer_var = tk.StringVar(value="perf_01")
        ttk.Entry(top_row, textvariable=self.performer_var, width=12).pack(side="left", padx=(5, 0))

        # === Condition checkboxes: Distance / Hand / Amplitude (horizontal) ===
        cond_frame = ttk.LabelFrame(self.settings_frame, text="Conditions (check all that apply)", padding=8)
        cond_frame.pack(fill="x", pady=4)

        # Three columns side by side
        cols = ttk.Frame(cond_frame)
        cols.pack(fill="x")

        # --- Distance ---
        dist_col = ttk.Frame(cols)
        dist_col.pack(side="left", padx=(0, 20))
        ttk.Label(dist_col, text="Distance", font=("Arial", 10, "bold")).pack(anchor="w")
        self.dist_vars = {}
        for d in ["0.9m", "1.2m"]:
            var = tk.BooleanVar(value=True)
            self.dist_vars[d] = var
            ttk.Checkbutton(dist_col, text=d, variable=var).pack(anchor="w")

        # --- Hand ---
        hand_col = ttk.Frame(cols)
        hand_col.pack(side="left", padx=(0, 20))
        ttk.Label(hand_col, text="Hand", font=("Arial", 10, "bold")).pack(anchor="w")
        self.hand_vars = {}
        for h in ["right", "left"]:
            var = tk.BooleanVar(value=(h == "right"))
            self.hand_vars[h] = var
            ttk.Checkbutton(hand_col, text=h.capitalize(), variable=var).pack(anchor="w")

        # --- Amplitude ---
        amp_col = ttk.Frame(cols)
        amp_col.pack(side="left")
        ttk.Label(amp_col, text="Amplitude", font=("Arial", 10, "bold")).pack(anchor="w")
        self.amp_vars = {}
        for a in ["small", "medium", "large"]:
            var = tk.BooleanVar(value=(a == "medium"))
            self.amp_vars[a] = var
            ttk.Checkbutton(amp_col, text=a.capitalize(), variable=var).pack(anchor="w")

        # === Gesture class checkboxes (3 columns: Easy / Moderate / Hard) ===
        gesture_frame = ttk.LabelFrame(self.settings_frame, text="Gestures", padding=8)
        gesture_frame.pack(fill="x", pady=4)

        gesture_cols = ttk.Frame(gesture_frame)
        gesture_cols.pack(fill="x")

        self.gesture_vars = {}
        for difficulty, gestures in GESTURE_CLASSES.items():
            col = ttk.Frame(gesture_cols)
            col.pack(side="left", anchor="n", padx=(0, 15))
            ttk.Label(col, text=difficulty, font=("Arial", 10, "bold")).pack(anchor="w")

            for gesture in gestures:
                var = tk.BooleanVar(value=False)
                self.gesture_vars[gesture] = var
                display_name = gesture.replace("_", " ").title()
                has_ref = " *" if gesture in self.ref_images else ""
                ttk.Checkbutton(col, text=f"{display_name}{has_ref}",
                                variable=var).pack(anchor="w")

        # --- Select All / Deselect All + ref status ---
        bottom_row = ttk.Frame(self.settings_frame)
        bottom_row.pack(fill="x", pady=4)
        ttk.Button(bottom_row, text="Select All", command=self._select_all).pack(side="left", padx=2)
        ttk.Button(bottom_row, text="Deselect All", command=self._deselect_all).pack(side="left", padx=2)

        ref_count = len(self.ref_images)
        ref_text = f"  (* = ref image loaded, {ref_count}/{len(ALL_GESTURES)})"
        ttk.Label(bottom_row, text=ref_text,
                  foreground="green" if ref_count > 0 else "gray").pack(side="left", padx=10)

        # --- Task count label (updates dynamically) ---
        self.task_count_var = tk.StringVar(value="")
        ttk.Label(self.settings_frame, textvariable=self.task_count_var,
                  foreground="blue").pack(anchor="w", pady=(4, 0))

        # Bind updates
        for var in list(self.gesture_vars.values()) + list(self.dist_vars.values()) + \
                   list(self.hand_vars.values()) + list(self.amp_vars.values()):
            var.trace_add("write", self._update_task_count)
        self._update_task_count()

        # --- Start Button ---
        ttk.Button(self.settings_frame, text="▶  Start Recording Session",
                   command=self._start_session).pack(pady=10)

    def _update_task_count(self, *args):
        """Update the estimated task count label."""
        gestures = [g for g, v in self.gesture_vars.items() if v.get()]
        dists = [d for d, v in self.dist_vars.items() if v.get()]
        hands = [h for h, v in self.hand_vars.items() if v.get()]
        amps = [a for a, v in self.amp_vars.items() if v.get()]
        total = len(gestures) * max(len(dists), 1) * max(len(hands), 1) * max(len(amps), 1)
        if total > 0:
            est_min = total * 10 // 60
            est_sec = total * 10 % 60
            self.task_count_var.set(f"Total tasks: {total} clips (~{est_min}m {est_sec}s)")
        else:
            self.task_count_var.set("")

    def _select_all(self):
        for var in self.gesture_vars.values():
            var.set(True)

    def _deselect_all(self):
        for var in self.gesture_vars.values():
            var.set(False)

    # ──────────────────────────────────────────
    # Recording Session
    # ──────────────────────────────────────────
    def _start_session(self):
        gestures = [g for g, v in self.gesture_vars.items() if v.get()]
        dists = [d for d, v in self.dist_vars.items() if v.get()]
        hands = [h for h, v in self.hand_vars.items() if v.get()]
        amps = [a for a, v in self.amp_vars.items() if v.get()]

        if not gestures:
            messagebox.showwarning("No Selection", "Select at least one gesture.")
            return
        if not dists:
            messagebox.showwarning("No Selection", "Select at least one distance.")
            return
        if not hands:
            messagebox.showwarning("No Selection", "Select at least one hand.")
            return
        if not amps:
            messagebox.showwarning("No Selection", "Select at least one amplitude.")
            return

        self.performer = self.performer_var.get().strip()
        if not self.performer:
            messagebox.showwarning("Missing Info", "Enter a performer ID.")
            return

        # Build task queue: distance (outermost) > gesture > hand > amplitude (innermost)
        # Distance is outermost because it requires physically moving position
        self.task_queue = [
            (g, d, h, a)
            for d in dists
            for g in gestures
            for h in hands
            for a in amps
        ]
        self.current_task_idx = 0

        self.settings_frame.pack_forget()
        self._open_camera()

    def _open_camera(self):
        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            messagebox.showerror("Camera Error", f"Cannot open camera {self.camera_id}")
            self.settings_frame.pack(fill="both", expand=True)
            return

        self.cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
        self.cam_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.cam_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self._run_recording_loop()

    def _get_sample_folder_name(self, gesture_name, distance, hand, amplitude):
        """Generate unique folder name for this sample."""
        dist_str = distance.replace(".", "").replace("m", "")
        base = f"{gesture_name}_{self.performer}_dist{dist_str}_{hand}_{amplitude}"

        idx = 1
        while True:
            folder_name = f"{base}_{idx:03d}"
            folder_path = os.path.join(self.output_dir, folder_name)
            if not os.path.exists(folder_path):
                return folder_name
            idx += 1

    def _needs_click(self, prev_task_idx, next_task_idx):
        """Check if transitioning between tasks requires a click (distance changed)."""
        if prev_task_idx < 0:
            return True  # first task always needs click
        prev_dist = self.task_queue[prev_task_idx][1]
        next_dist = self.task_queue[next_task_idx][1]
        return prev_dist != next_dist

    def _run_recording_loop(self):
        """Main OpenCV loop with auto-advance and fullscreen."""
        state = "wait_click"  # wait_click | rest | countdown | recording | saved
        countdown_start = None
        record_start = None
        rest_start = None
        recorded_frames = []
        saved_folder = None
        click_state = {"clicked": False}
        prev_task_idx = -1

        REST_DURATION = 2.0  # seconds between tasks (same distance)

        # Fullscreen window
        cv2.namedWindow("Wand Gesture Recorder", cv2.WINDOW_NORMAL)
        cv2.setWindowProperty("Wand Gesture Recorder", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.setMouseCallback("Wand Gesture Recorder", mouse_callback, click_state)

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            display = frame.copy()
            h, w = display.shape[:2]

            # Current task info
            gesture, distance, hand, amplitude = self.task_queue[self.current_task_idx]
            gesture_display = gesture.replace("_", " ").title()
            progress = f"[{self.current_task_idx + 1}/{len(self.task_queue)}]"

            # --- Reference image overlay (top-right, not during recording/saved) ---
            if state in ("wait_click", "rest", "countdown"):
                self._overlay_ref_image(display, gesture)

            # --- Header (top-left with dark background) ---
            header = f"{progress} {gesture_display}"
            conditions = f"{self.performer} | {distance} | {hand} | {amplitude}"

            (hw, hh), _ = cv2.getTextSize(header, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            (cw, ch), _ = cv2.getTextSize(conditions, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            box_w = max(hw, cw) + 30
            cv2.rectangle(display, (0, 0), (box_w, 85), (0, 0, 0), -1)
            cv2.rectangle(display, (0, 0), (box_w, 85), (80, 80, 80), 1)
            cv2.putText(display, header, (15, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(display, conditions, (15, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)

            if state == "wait_click":
                # Show distance change notice if applicable
                if prev_task_idx >= 0:
                    new_dist = self.task_queue[self.current_task_idx][1]
                    notice = f"Distance changed to {new_dist} - adjust position"
                    text_size = cv2.getTextSize(notice, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
                    tx = (w - text_size[0]) // 2
                    cv2.rectangle(display, (tx - 15, h // 2 - 40), (tx + text_size[0] + 15, h // 2 + 10), (0, 0, 0), -1)
                    cv2.putText(display, notice, (tx, h // 2 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2, cv2.LINE_AA)

                msg = "Click to start  |  's': skip  |  'q': quit"
                text_size = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0]
                tx = (w - text_size[0]) // 2
                cv2.rectangle(display, (tx - 10, h - 50), (tx + text_size[0] + 10, h - 10), (0, 0, 0), -1)
                cv2.putText(display, msg, (tx, h - 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)

                if click_state["clicked"]:
                    click_state["clicked"] = False
                    state = "countdown"
                    countdown_start = time.time()

            elif state == "rest":
                elapsed = time.time() - rest_start
                remain = REST_DURATION - elapsed

                # Show next task info
                next_text = f"Next: {gesture_display} ({hand}, {amplitude})"
                text_size = cv2.getTextSize(next_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
                tx = (w - text_size[0]) // 2
                ty = h // 2
                cv2.putText(display, next_text, (tx, ty),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

                rest_text = f"Starting in {remain:.1f}s..."
                text_size2 = cv2.getTextSize(rest_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
                tx2 = (w - text_size2[0]) // 2
                cv2.putText(display, rest_text, (tx2, ty + 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1, cv2.LINE_AA)

                if remain <= 0:
                    state = "countdown"
                    countdown_start = time.time()

            elif state == "countdown":
                elapsed = time.time() - countdown_start
                remain = 3.0 - elapsed
                if remain <= 0:
                    state = "recording"
                    record_start = time.time()
                    recorded_frames = []
                else:
                    count_num = int(remain) + 1
                    count_str = str(count_num)
                    text_size = cv2.getTextSize(count_str, cv2.FONT_HERSHEY_SIMPLEX, 5.0, 8)[0]
                    tx = (w - text_size[0]) // 2
                    ty = (h + text_size[1]) // 2
                    cv2.putText(display, count_str, (tx, ty),
                                cv2.FONT_HERSHEY_SIMPLEX, 5.0, (0, 255, 255), 8, cv2.LINE_AA)

            elif state == "recording":
                elapsed = time.time() - record_start
                if len(recorded_frames) < TARGET_FRAMES:
                    recorded_frames.append(frame.copy())

                cv2.rectangle(display, (0, 0), (w - 1, h - 1), (0, 0, 255), 6)

                remain = max(0, RECORD_DURATION - elapsed)
                rec_text = f"REC  {len(recorded_frames)}/{TARGET_FRAMES}  ({remain:.1f}s)"
                cv2.putText(display, rec_text, (20, h - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
                if int(elapsed * 4) % 2 == 0:
                    cv2.circle(display, (w - 40, 40), 12, (0, 0, 255), -1)

                if len(recorded_frames) >= TARGET_FRAMES:
                    saved_folder = self._save_frames(
                        gesture, distance, hand, amplitude,
                        recorded_frames[:TARGET_FRAMES]
                    )
                    state = "saved"
                    save_time = time.time()

            elif state == "saved":
                # Brief save confirmation (auto-advance after 1s)
                elapsed_since_save = time.time() - save_time

                overlay = display.copy()
                cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
                display = cv2.addWeighted(overlay, 0.4, display, 0.6, 0)

                msg1 = f"Saved: {saved_folder}"
                cv2.putText(display, msg1, (20, h // 2 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)

                msg2 = "'r': retake  |  'q': quit"
                text_size = cv2.getTextSize(msg2, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
                tx = (w - text_size[0]) // 2
                cv2.putText(display, msg2, (tx, h // 2 + 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

                # Auto-advance after 1 second
                if elapsed_since_save >= 1.0:
                    prev_task_idx = self.current_task_idx
                    self.current_task_idx += 1
                    if self.current_task_idx >= len(self.task_queue):
                        break

                    # Check if distance changed
                    if self._needs_click(prev_task_idx, self.current_task_idx):
                        state = "wait_click"
                    else:
                        state = "rest"
                        rest_start = time.time()

            cv2.imshow("Wand Gesture Recorder", display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            if key == ord('r') and state == "saved":
                if saved_folder:
                    folder_path = os.path.join(self.output_dir, saved_folder)
                    if os.path.exists(folder_path):
                        shutil.rmtree(folder_path)
                        print(f"[Retake] Deleted {saved_folder}")
                state = "wait_click"  # retake always waits for click
            if key == ord('s') and state in ("wait_click", "rest"):
                prev_task_idx = self.current_task_idx
                self.current_task_idx += 1
                if self.current_task_idx >= len(self.task_queue):
                    break
                if self._needs_click(prev_task_idx, self.current_task_idx):
                    state = "wait_click"
                else:
                    state = "rest"
                    rest_start = time.time()

        self.cap.release()
        cv2.destroyAllWindows()
        self._show_completion()

    def _save_frames(self, gesture_name, distance, hand, amplitude, frames):
        """Save exactly 90 frames as PNG files."""
        folder_name = self._get_sample_folder_name(gesture_name, distance, hand, amplitude)
        folder_path = os.path.join(self.output_dir, folder_name)
        os.makedirs(folder_path, exist_ok=True)

        for i, frame in enumerate(frames, start=1):
            filename = f"frame_{i:03d}.png"
            filepath = os.path.join(folder_path, filename)
            cv2.imwrite(filepath, frame)

        print(f"[Saved] {folder_name} ({len(frames)} frames)")
        return folder_name

    def _show_completion(self):
        """Return to settings or quit."""
        if os.path.exists(self.output_dir):
            samples = [d for d in os.listdir(self.output_dir)
                       if os.path.isdir(os.path.join(self.output_dir, d))]
            count = len(samples)
        else:
            count = 0

        result = messagebox.askyesno(
            "Session Complete",
            f"Recording session finished.\n"
            f"Total samples in output: {count}\n\n"
            f"Start another session?"
        )

        if result:
            self.settings_frame.pack(fill="both", expand=True)
        else:
            self.root.quit()
            self.root.destroy()

    def run(self):
        self.root.mainloop()


def main():
    parser = argparse.ArgumentParser(description="Wand Gesture Recorder")
    parser.add_argument("--output_dir", type=str, default="raw_data",
                        help="Output directory for recorded samples")
    parser.add_argument("--camera_id", type=int, default=0,
                        help="Camera device ID (default: 0)")
    parser.add_argument("--class_images", type=str, default="class_images",
                        help="Directory containing reference images (e.g., class_images/lumos.png)")
    args = parser.parse_args()

    app = WandRecorderApp(
        output_dir=args.output_dir,
        camera_id=args.camera_id,
        class_images_dir=args.class_images,
    )
    app.run()


if __name__ == "__main__":
    main()