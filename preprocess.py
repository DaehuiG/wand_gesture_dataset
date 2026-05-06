"""
Wand Gesture Dataset Preprocessor
==================================
Validates raw recordings, resizes frames, converts frames to JPG, and generates metadata CSV.

Usage:
    python preprocess_jpg_one_based.py --input_dir recordings --output_dir dataset --short_side 224

Input structure:
    recordings/
    ├── expelliarmus_perf_01_dist09_right_medium_001/
    │   ├── frame_001.jpg/png/jpeg ~ frame_090.jpg/png/jpeg
    └── ...

Output structure:
    dataset/
    ├── frames/
    │   ├── expelliarmus_perf_01_dist09_right_medium_001/
    │   │   ├── frame_001.jpg ~ frame_090.jpg  (resized, JPEG quality=95)
    │   └── ...
    ├── invalid/
    │   └── ...  (samples that failed validation, still resized/converted when readable)
    └── metadata.csv
"""

import cv2
import os
import csv
import argparse
import shutil
from pathlib import Path

# ──────────────────────────────────────────────
# Gesture class definitions (must match recorder)
# ──────────────────────────────────────────────
ALL_GESTURES = [
    "expelliarmus", "lumos", "protego", "reducto", "engorgio",
    "expecto_patronum", "avada_kedavra", "incendio", "wingardium_leviosa", "crucio",
    "melofors", "imperio", "salvio_hexia", "homorphus", "arania_exumai",
]
GESTURE_ID_MAP = {name: idx for idx, name in enumerate(ALL_GESTURES)}

TARGET_FRAMES = 90
VALID_EXTS = (".png", ".jpg", ".jpeg")
OUTPUT_EXT = ".jpg"
JPEG_QUALITY = 95

# Sample data uses frame_001 ~ frame_090, not frame_000 ~ frame_089.
FRAME_START_INDEX = 1


def parse_folder_name(folder_name):
    """
    Parse sample folder name into metadata fields.

    Expected format:
        {gesture}_{performer}_{dist}_{hand}_{amplitude}_{idx}

    Examples:
        expelliarmus_perf_01_dist09_right_medium_001
        expecto_patronum_perf_01_dist12_left_small_002

    Returns dict or None if parsing fails.
    """
    matched_gesture = None
    remainder = None

    for gesture in sorted(ALL_GESTURES, key=len, reverse=True):
        if folder_name.startswith(gesture + "_"):
            matched_gesture = gesture
            remainder = folder_name[len(gesture) + 1:]
            break

    if not matched_gesture or not remainder:
        return None

    parts = remainder.split("_")

    dist_idx = None
    for i, part in enumerate(parts):
        if part.startswith("dist"):
            dist_idx = i
            break

    if dist_idx is None or dist_idx < 1:
        return None

    performer = "_".join(parts[:dist_idx])

    after_dist = parts[dist_idx:]
    if len(after_dist) < 4:
        return None

    dist_str = after_dist[0]
    hand = after_dist[1]
    amplitude = after_dist[2]
    sample_idx = after_dist[3]

    dist_num = dist_str.replace("dist", "")
    if len(dist_num) >= 2:
        distance = f"{dist_num[0]}.{dist_num[1:]}m"
    else:
        distance = f"{dist_num}m"

    return {
        "gesture_name": matched_gesture,
        "gesture_id": GESTURE_ID_MAP.get(matched_gesture, -1),
        "performer": performer,
        "distance": distance,
        "hand": hand,
        "amplitude": amplitude,
        "sample_idx": sample_idx,
    }


def get_frame_files(sample_dir):
    """
    Return sorted frame files with valid image extensions.

    Expected filename pattern:
        frame_001.jpg/png/jpeg ~ frame_090.jpg/png/jpeg
    """
    files = []

    for f in os.listdir(sample_dir):
        path = Path(f)
        if not path.is_file() and not os.path.isfile(os.path.join(sample_dir, f)):
            continue
        if not f.startswith("frame_"):
            continue
        if path.suffix.lower() not in VALID_EXTS:
            continue
        files.append(f)

    def sort_key(filename):
        stem = Path(filename).stem
        try:
            return int(stem.replace("frame_", ""))
        except ValueError:
            return 10**9

    return sorted(files, key=sort_key)


def validate_sample(sample_dir):
    """
    Validate a sample directory.

    Returns:
        (is_valid, frame_count, issues, frame_files)
    """
    issues = []
    frame_files = get_frame_files(sample_dir)
    frame_count = len(frame_files)

    if frame_count != TARGET_FRAMES:
        issues.append(f"expected {TARGET_FRAMES} frames, got {frame_count}")

    expected_stems = [
        f"frame_{i:03d}"
        for i in range(FRAME_START_INDEX, FRAME_START_INDEX + frame_count)
    ]
    actual_stems = [Path(f).stem for f in frame_files]

    if actual_stems != expected_stems:
        issues.append(
            f"frame numbering not continuous or not {FRAME_START_INDEX:03d}-based"
        )

    if frame_count > 0:
        first_frame = cv2.imread(os.path.join(sample_dir, frame_files[0]), cv2.IMREAD_COLOR)
        if first_frame is None:
            issues.append("first frame unreadable")

        last_frame = cv2.imread(os.path.join(sample_dir, frame_files[-1]), cv2.IMREAD_COLOR)
        if last_frame is None:
            issues.append("last frame unreadable")

    is_valid = len(issues) == 0
    return is_valid, frame_count, issues, frame_files


def resize_frame(frame, short_side):
    """
    Resize frame so that the shorter side equals short_side,
    maintaining aspect ratio.
    """
    h, w = frame.shape[:2]

    if h <= w:
        new_h = short_side
        new_w = int(w * (short_side / h))
    else:
        new_w = short_side
        new_h = int(h * (short_side / w))

    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized


def clear_and_make_dir(path):
    """
    Recreate output directory to avoid mixing old png/jpg files.
    """
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)


def process_sample(sample_name, input_dir, output_frames_dir, output_invalid_dir, short_side):
    """
    Validate, resize, convert to JPG, and copy one sample.

    Returns metadata dict for this sample.
    """
    src_dir = os.path.join(input_dir, sample_name)

    meta = parse_folder_name(sample_name)
    if meta is None:
        meta = {
            "gesture_name": "unknown",
            "gesture_id": -1,
            "performer": "unknown",
            "distance": "unknown",
            "hand": "unknown",
            "amplitude": "unknown",
            "sample_idx": "000",
        }
        parse_ok = False
    else:
        parse_ok = True

    is_valid, frame_count, issues, frame_files = validate_sample(src_dir)

    meta["sample_id"] = sample_name
    meta["frame_count"] = frame_count
    meta["is_valid"] = is_valid and parse_ok
    meta["invalid_reason"] = "; ".join(issues) if issues else ("name parse failed" if not parse_ok else "")

    if meta["is_valid"]:
        dst_dir = os.path.join(output_frames_dir, sample_name)
    else:
        dst_dir = os.path.join(output_invalid_dir, sample_name)

    clear_and_make_dir(dst_dir)

    meta["original_resolution"] = ""
    meta["output_resolution"] = ""
    meta["output_ext"] = OUTPUT_EXT
    meta["frame_start_index"] = FRAME_START_INDEX

    for out_idx, input_frame_name in enumerate(frame_files, start=FRAME_START_INDEX):
        frame_path = os.path.join(src_dir, input_frame_name)
        frame = cv2.imread(frame_path, cv2.IMREAD_COLOR)

        if frame is None:
            continue

        if meta["original_resolution"] == "":
            orig_h, orig_w = frame.shape[:2]
            meta["original_resolution"] = f"{orig_w}x{orig_h}"

        resized = resize_frame(frame, short_side)

        if meta["output_resolution"] == "":
            res_h, res_w = resized.shape[:2]
            meta["output_resolution"] = f"{res_w}x{res_h}"

        output_frame_name = f"frame_{out_idx:03d}{OUTPUT_EXT}"
        output_path = os.path.join(dst_dir, output_frame_name)

        ok = cv2.imwrite(
            output_path,
            resized,
            [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
        )

        if not ok:
            print(f"[Warning] Failed to write: {output_path}")

    return meta


def main():
    global TARGET_FRAMES, FRAME_START_INDEX

    parser = argparse.ArgumentParser(description="Wand Gesture Dataset Preprocessor")
    parser.add_argument("--input_dir", type=str, default="raw_data",
                        help="Input directory containing raw recordings")
    parser.add_argument("--output_dir", type=str, default="dataset",
                        help="Output directory for processed dataset")
    parser.add_argument("--short_side", type=int, default=224,
                        help="Resize shorter side to this value (default: 224)")
    parser.add_argument("--target_frames", type=int, default=TARGET_FRAMES,
                        help="Expected number of frames per sample (default: 90)")
    parser.add_argument("--frame_start_index", type=int, default=FRAME_START_INDEX,
                        help="Expected first frame index (default: 1, meaning frame_001)")
    args = parser.parse_args()

    TARGET_FRAMES = args.target_frames
    FRAME_START_INDEX = args.frame_start_index

    input_dir = args.input_dir
    output_dir = args.output_dir
    short_side = args.short_side

    output_frames_dir = os.path.join(output_dir, "frames")
    output_invalid_dir = os.path.join(output_dir, "invalid")
    os.makedirs(output_frames_dir, exist_ok=True)
    os.makedirs(output_invalid_dir, exist_ok=True)

    if not os.path.exists(input_dir):
        print(f"[Error] Input directory not found: {input_dir}")
        return

    sample_dirs = sorted([
        d for d in os.listdir(input_dir)
        if os.path.isdir(os.path.join(input_dir, d))
    ])

    if not sample_dirs:
        print(f"[Error] No sample directories found in {input_dir}")
        return

    print(f"[Info] Found {len(sample_dirs)} samples in {input_dir}")
    print(f"[Info] Expected frames: {TARGET_FRAMES}")
    print(f"[Info] Expected frame names: frame_{FRAME_START_INDEX:03d}{OUTPUT_EXT} ~ frame_{FRAME_START_INDEX + TARGET_FRAMES - 1:03d}{OUTPUT_EXT}")
    print(f"[Info] Accepting input extensions: {', '.join(VALID_EXTS)}")
    print(f"[Info] Converting output to: {OUTPUT_EXT} quality={JPEG_QUALITY}")
    print(f"[Info] Resizing short side to {short_side}px")
    print(f"[Info] Output: {output_dir}")
    print()

    all_metadata = []
    valid_count = 0
    invalid_count = 0

    for i, sample_name in enumerate(sample_dirs):
        meta = process_sample(
            sample_name, input_dir,
            output_frames_dir, output_invalid_dir,
            short_side
        )
        all_metadata.append(meta)

        status = "OK" if meta["is_valid"] else f"INVALID ({meta['invalid_reason']})"
        print(f"  [{i+1}/{len(sample_dirs)}] {sample_name}: {status}")

        if meta["is_valid"]:
            valid_count += 1
        else:
            invalid_count += 1

    csv_path = os.path.join(output_dir, "metadata.csv")
    fieldnames = [
        "sample_id", "gesture_id", "gesture_name",
        "performer", "distance", "hand", "amplitude", "sample_idx",
        "frame_count", "original_resolution", "output_resolution",
        "output_ext", "frame_start_index",
        "is_valid", "invalid_reason",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_metadata)

    print()
    print("=" * 50)
    print(f"  Total:   {len(sample_dirs)}")
    print(f"  Valid:   {valid_count}")
    print(f"  Invalid: {invalid_count}")
    print(f"  Metadata: {csv_path}")
    print("=" * 50)

    class_counts = {}
    for meta in all_metadata:
        if meta["is_valid"]:
            name = meta["gesture_name"]
            class_counts[name] = class_counts.get(name, 0) + 1

    if class_counts:
        print("\n  Per-class valid sample counts:")
        for gesture in ALL_GESTURES:
            count = class_counts.get(gesture, 0)
            bar = "█" * count
            print(f"    {gesture:25s} {count:3d}  {bar}")


if __name__ == "__main__":
    main()
