"""
Check augmented wand gesture samples.

Usage:
    python check_augmented.py ^
        --root_dir dataset/frames ^
        --metadata_csv dataset/metadata.csv ^
        --out_dir aug_check ^
        --sample_index 0

This script saves:
    aug_check/original_sample_xxx.jpg
    aug_check/augmented_sample_xxx_run_01.jpg
    aug_check/augmented_sample_xxx_run_02.jpg
    ...
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from transforms import (
    WandGestureDataset,
    get_train_transforms,
    get_val_transforms,
)


IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1, 1)
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1, 1)


def tensor_to_rgb_frames(video_tensor, normalized=True):
    """
    Convert video tensor to RGB uint8 frames.

    Input:
        video_tensor: (C, T, H, W)

    Output:
        frames: list of RGB uint8 images, each (H, W, 3)
    """
    x = video_tensor.detach().cpu()

    if normalized:
        x = x * IMAGENET_STD + IMAGENET_MEAN

    x = x.clamp(0, 1)

    # (C, T, H, W) -> (T, H, W, C)
    x = x.permute(1, 2, 3, 0).numpy()

    frames = (x * 255).astype(np.uint8)
    return list(frames)


def make_contact_sheet(frames, frame_indices=None, cols=5, pad=8):
    """
    Make a grid image from selected video frames.

    Args:
        frames: list of RGB images
        frame_indices: 1-based frame numbers to visualize
        cols: number of columns
        pad: padding between frames

    Returns:
        RGB contact sheet image
    """
    if frame_indices is None:
        frame_indices = [1, 10, 20, 30, 40, 50, 60, 70, 80, 90]

    selected = []
    for idx in frame_indices:
        zero_based = idx - 1
        zero_based = max(0, min(zero_based, len(frames) - 1))
        selected.append((idx, frames[zero_based]))

    h, w = selected[0][1].shape[:2]
    rows = int(np.ceil(len(selected) / cols))

    sheet_h = rows * h + (rows + 1) * pad
    sheet_w = cols * w + (cols + 1) * pad

    sheet = np.full((sheet_h, sheet_w, 3), 255, dtype=np.uint8)

    for k, (frame_no, img) in enumerate(selected):
        row = k // cols
        col = k % cols

        y = pad + row * (h + pad)
        x = pad + col * (w + pad)

        sheet[y:y + h, x:x + w] = img

        # Draw frame number label
        label = f"{frame_no:03d}"
        cv2.putText(
            sheet,
            label,
            (x + 8, y + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            sheet,
            label,
            (x + 8, y + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    return sheet


def save_rgb_image(path, rgb_img):
    """
    Save RGB image using OpenCV.
    OpenCV expects BGR, so convert RGB -> BGR.
    """
    bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, default="dataset/frames")
    parser.add_argument("--metadata_csv", type=str, default="dataset/metadata.csv")
    parser.add_argument("--out_dir", type=str, default="aug_check")
    parser.add_argument("--sample_index", type=int, default=0)
    parser.add_argument("--input_size", type=int, default=224)
    parser.add_argument("--num_aug_runs", type=int, default=5)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Validation transform = resize + tensor + normalize only
    original_dataset = WandGestureDataset(
        root_dir=args.root_dir,
        metadata_csv=args.metadata_csv,
        transform=get_val_transforms(input_size=args.input_size),
    )

    # Training transform = augmentation + tensor + normalize
    augmented_dataset = WandGestureDataset(
        root_dir=args.root_dir,
        metadata_csv=args.metadata_csv,
        transform=get_train_transforms(input_size=args.input_size),
    )

    if len(original_dataset) == 0:
        raise RuntimeError("No valid samples found. Check metadata.csv and dataset/frames.")

    idx = args.sample_index
    if idx < 0 or idx >= len(original_dataset):
        raise IndexError(f"sample_index {idx} out of range. Dataset size = {len(original_dataset)}")

    sample_info = original_dataset.samples[idx]
    sample_id = sample_info["sample_id"]
    gesture_name = sample_info["gesture_name"]
    label = sample_info["gesture_id"]

    print(f"[Info] Dataset size: {len(original_dataset)}")
    print(f"[Info] Sample index: {idx}")
    print(f"[Info] Sample ID: {sample_id}")
    print(f"[Info] Gesture: {gesture_name}")
    print(f"[Info] Label: {label}")

    # Save original/validation version
    original_video, original_label = original_dataset[idx]
    print(f"[Info] Original tensor shape: {tuple(original_video.shape)}")

    original_frames = tensor_to_rgb_frames(original_video, normalized=True)
    original_sheet = make_contact_sheet(original_frames)
    original_path = out_dir / f"original_{sample_id}.jpg"
    save_rgb_image(original_path, original_sheet)
    print(f"[Saved] {original_path}")

    # Save multiple augmented versions of the same sample
    # Each call samples new random augmentation parameters.
    for run_idx in range(1, args.num_aug_runs + 1):
        aug_video, aug_label = augmented_dataset[idx]
        print(f"[Info] Augmented run {run_idx} tensor shape: {tuple(aug_video.shape)}")

        aug_frames = tensor_to_rgb_frames(aug_video, normalized=True)
        aug_sheet = make_contact_sheet(aug_frames)
        aug_path = out_dir / f"augmented_{sample_id}_run_{run_idx:02d}.jpg"
        save_rgb_image(aug_path, aug_sheet)
        print(f"[Saved] {aug_path}")

    print()
    print("[Done] Open the images in:")
    print(f"       {out_dir.resolve()}")


if __name__ == "__main__":
    main()