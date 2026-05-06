"""
Wand Gesture Dataset - Augmentation Transforms
================================================
PyTorch-compatible transforms for wand gesture video sequences.

Usage:
    from transforms import WandGestureDataset, get_train_transforms, get_val_transforms

    train_dataset = WandGestureDataset(
        root_dir="dataset/frames",
        metadata_csv="dataset/metadata.csv",
        transform=get_train_transforms(input_size=224),
    )

    val_dataset = WandGestureDataset(
        root_dir="dataset/frames",
        metadata_csv="dataset/metadata.csv",
        transform=get_val_transforms(input_size=224),
    )

Dataset frame naming convention:
    frame_001.jpg ~ frame_090.jpg
    frame_001.png ~ frame_090.png is also accepted.

CRITICAL:
    - Horizontal flip is FORBIDDEN (Reducto ↔ Engorgio differ only by direction)
    - Vertical flip is FORBIDDEN (breaks gesture semantics)
    - Large rotation (>15°) is FORBIDDEN (distorts trajectory shape)
    - All spatial transforms must be applied CONSISTENTLY across all 90 frames
"""

import os
import cv2
import csv
import random
import numpy as np
import torch
from torch.utils.data import Dataset


# ──────────────────────────────────────────────
# Gesture class definitions
# ──────────────────────────────────────────────
ALL_GESTURES = [
    "expelliarmus", "lumos", "protego", "reducto", "engorgio",
    "expecto_patronum", "avada_kedavra", "incendio", "wingardium_leviosa", "crucio",
    "melofors", "imperio", "salvio_hexia", "homorphus", "arania_exumai",
]
GESTURE_ID_MAP = {name: idx for idx, name in enumerate(ALL_GESTURES)}
NUM_CLASSES = len(ALL_GESTURES)

TARGET_FRAMES = 90
FRAME_START_INDEX = 1
VALID_EXTS = (".jpg", ".jpeg", ".png")


# ══════════════════════════════════════════════
# Video-level Transforms
# ══════════════════════════════════════════════
# Each transform takes a list of numpy frames (H, W, C) in BGR
# and returns a list of numpy frames.
# Spatial transforms sample parameters ONCE and apply to ALL frames.

class VideoRandomCrop:
    """Random crop applied consistently across all frames."""

    def __init__(self, crop_ratio_range=(0.9, 1.0)):
        self.crop_ratio_range = crop_ratio_range

    def __call__(self, frames):
        h, w = frames[0].shape[:2]
        ratio = random.uniform(*self.crop_ratio_range)
        crop_h, crop_w = int(h * ratio), int(w * ratio)

        crop_h = max(1, min(crop_h, h))
        crop_w = max(1, min(crop_w, w))

        top = random.randint(0, h - crop_h)
        left = random.randint(0, w - crop_w)

        return [f[top:top + crop_h, left:left + crop_w] for f in frames]


class VideoResize:
    """Resize all frames to target size."""

    def __init__(self, size):
        """
        Args:
            size: (height, width) tuple
        """
        self.size = size

    def __call__(self, frames):
        return [
            cv2.resize(
                f,
                (self.size[1], self.size[0]),
                interpolation=cv2.INTER_AREA,
            )
            for f in frames
        ]


class VideoRandomRotation:
    """
    Small random rotation applied consistently across all frames.
    Keep angle small to preserve gesture trajectory shape.
    """

    def __init__(self, max_angle=7):
        self.max_angle = max_angle

    def __call__(self, frames):
        angle = random.uniform(-self.max_angle, self.max_angle)
        h, w = frames[0].shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

        return [
            cv2.warpAffine(
                f,
                matrix,
                (w, h),
                borderMode=cv2.BORDER_REFLECT_101,
            )
            for f in frames
        ]


class VideoRandomTranslation:
    """Random translation to simulate different start positions."""

    def __init__(self, max_shift_ratio=0.05):
        self.max_shift_ratio = max_shift_ratio

    def __call__(self, frames):
        h, w = frames[0].shape[:2]
        tx = random.uniform(-self.max_shift_ratio, self.max_shift_ratio) * w
        ty = random.uniform(-self.max_shift_ratio, self.max_shift_ratio) * h
        matrix = np.float32([[1, 0, tx], [0, 1, ty]])

        return [
            cv2.warpAffine(
                f,
                matrix,
                (w, h),
                borderMode=cv2.BORDER_REFLECT_101,
            )
            for f in frames
        ]


class VideoRandomScale:
    """Random scale to simulate mild size variation."""

    def __init__(self, scale_range=(0.95, 1.05)):
        self.scale_range = scale_range

    def __call__(self, frames):
        scale = random.uniform(*self.scale_range)
        h, w = frames[0].shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, 0, scale)

        return [
            cv2.warpAffine(
                f,
                matrix,
                (w, h),
                borderMode=cv2.BORDER_REFLECT_101,
            )
            for f in frames
        ]


class VideoColorJitter:
    """
    Random brightness, contrast, saturation adjustments.
    Parameters are sampled once and applied consistently across all frames.
    """

    def __init__(self, brightness=0.15, contrast=0.15, saturation=0.15):
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation

    def __call__(self, frames):
        b_factor = random.uniform(1 - self.brightness, 1 + self.brightness)
        c_factor = random.uniform(1 - self.contrast, 1 + self.contrast)
        s_factor = random.uniform(1 - self.saturation, 1 + self.saturation)

        result = []
        for frame in frames:
            adjusted = cv2.convertScaleAbs(
                frame,
                alpha=c_factor,
                beta=(b_factor - 1) * 128,
            )

            hsv = cv2.cvtColor(adjusted, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * s_factor, 0, 255)
            adjusted = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

            result.append(adjusted)

        return result


class VideoGaussianNoise:
    """Add gaussian noise to simulate camera noise."""

    def __init__(self, std_range=(0, 5)):
        self.std_range = std_range

    def __call__(self, frames):
        std = random.uniform(*self.std_range)
        if std <= 0:
            return frames

        result = []
        for frame in frames:
            noise = np.random.normal(0, std, frame.shape).astype(np.float32)
            noisy = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            result.append(noisy)

        return result


class VideoGaussianBlur:
    """Random gaussian blur to simulate mild focus variation."""

    def __init__(self, kernel_range=(3, 3), p=0.15):
        self.kernel_range = kernel_range
        self.p = p

    def __call__(self, frames):
        if random.random() > self.p:
            return frames

        k_min, k_max = self.kernel_range
        if k_min % 2 == 0:
            k_min += 1
        if k_max % 2 == 0:
            k_max -= 1
        if k_max < k_min:
            k_max = k_min

        kernel_size = random.choice(range(k_min, k_max + 1, 2))
        return [cv2.GaussianBlur(f, (kernel_size, kernel_size), 0) for f in frames]


class VideoRandomErasing:
    """
    Random rectangular erasing to simulate occlusion.

    Note:
        Disabled in the default train pipeline because it can erase the wand/hand
        trajectory itself. Use this only for robustness experiments.
    """

    def __init__(self, p=0.2, area_range=(0.02, 0.1)):
        self.p = p
        self.area_range = area_range

    def __call__(self, frames):
        if random.random() > self.p:
            return frames

        h, w = frames[0].shape[:2]
        area = random.uniform(*self.area_range) * h * w
        aspect = random.uniform(0.3, 3.0)

        erase_h = int(np.sqrt(area * aspect))
        erase_w = int(np.sqrt(area / aspect))
        erase_h = max(1, min(erase_h, h))
        erase_w = max(1, min(erase_w, w))

        top = random.randint(0, h - erase_h)
        left = random.randint(0, w - erase_w)

        result = []
        for frame in frames:
            frame_copy = frame.copy()
            frame_copy[top:top + erase_h, left:left + erase_w] = np.random.randint(
                0,
                256,
                (erase_h, erase_w, 3),
                dtype=np.uint8,
            )
            result.append(frame_copy)

        return result


class VideoTemporalShift:
    """
    Random temporal offset to simulate timing variation.
    Pads with repeated first/last frame if needed.
    """

    def __init__(self, max_shift=2):
        self.max_shift = max_shift

    def __call__(self, frames):
        shift = random.randint(-self.max_shift, self.max_shift)
        if shift == 0:
            return frames

        n = len(frames)

        if shift > 0:
            padded = [frames[0]] * shift + frames
            return padded[:n]

        trimmed = frames[abs(shift):]
        padded = trimmed + [frames[-1]] * abs(shift)
        return padded[:n]


class VideoTemporalSubsample:
    """
    Subsample/supersample frames to simulate speed variation.
    Always outputs exactly target_frames frames.
    """

    def __init__(self, target_frames=TARGET_FRAMES, speed_range=(0.9, 1.1)):
        self.target_frames = target_frames
        self.speed_range = speed_range

    def __call__(self, frames):
        speed = random.uniform(*self.speed_range)
        n = len(frames)

        sampled_length = max(1, int(round(n / speed)))
        indices = np.linspace(0, n - 1, sampled_length)

        target_indices = np.linspace(0, sampled_length - 1, self.target_frames)
        final_indices = np.clip(
            indices[np.round(target_indices).astype(int)],
            0,
            n - 1,
        ).astype(int)

        return [frames[i] for i in final_indices]


class VideoToTensor:
    """
    Convert list of BGR numpy frames to a float tensor.

    Output shape:
        (C, T, H, W)

    Value range:
        [0, 1]
    """

    def __call__(self, frames):
        # Stack: (T, H, W, C)
        video = np.stack(frames, axis=0)

        # BGR -> RGB
        video = video[:, :, :, ::-1].copy()

        # (T, H, W, C) -> (C, T, H, W)
        video = video.transpose(3, 0, 1, 2)

        return torch.from_numpy(video).float() / 255.0


class VideoNormalize:
    """
    Normalize tensor with ImageNet mean/std.

    Input shape:
        (C, T, H, W)
    """

    def __init__(self, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1, 1)

    def __call__(self, tensor):
        return (tensor - self.mean) / self.std


class VideoCompose:
    """Compose multiple video transforms."""

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, frames):
        for transform in self.transforms:
            frames = transform(frames)
        return frames


# ══════════════════════════════════════════════
# Pre-built Transform Pipelines
# ══════════════════════════════════════════════

def get_train_transforms(input_size=224):
    """
    Training augmentation pipeline.

    Conservative baseline:
        - NO horizontal/vertical flip
        - Small rotation only
        - Mild crop/translation/scale
        - Mild color/noise/blur
        - No random erasing by default
        - Consistent spatial transforms across all frames
    """
    return VideoCompose([
        VideoRandomCrop(crop_ratio_range=(0.9, 1.0)),
        VideoRandomRotation(max_angle=7),
        VideoRandomTranslation(max_shift_ratio=0.05),
        VideoRandomScale(scale_range=(0.95, 1.05)),
        VideoResize((input_size, input_size)),
        VideoColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        VideoGaussianNoise(std_range=(0, 5)),
        VideoGaussianBlur(kernel_range=(3, 3), p=0.15),
        VideoTemporalShift(max_shift=2),
        VideoTemporalSubsample(target_frames=TARGET_FRAMES, speed_range=(0.9, 1.1)),
        VideoToTensor(),
        VideoNormalize(),
    ])


def get_train_transforms_strong(input_size=224):
    """
    Stronger augmentation pipeline for robustness experiments.

    Use after the baseline is working.
    """
    return VideoCompose([
        VideoRandomCrop(crop_ratio_range=(0.85, 1.0)),
        VideoRandomRotation(max_angle=10),
        VideoRandomTranslation(max_shift_ratio=0.08),
        VideoRandomScale(scale_range=(0.9, 1.1)),
        VideoResize((input_size, input_size)),
        VideoColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        VideoGaussianNoise(std_range=(0, 8)),
        VideoGaussianBlur(kernel_range=(3, 5), p=0.2),
        VideoRandomErasing(p=0.2, area_range=(0.02, 0.1)),
        VideoTemporalShift(max_shift=3),
        VideoTemporalSubsample(target_frames=TARGET_FRAMES, speed_range=(0.85, 1.15)),
        VideoToTensor(),
        VideoNormalize(),
    ])


def get_val_transforms(input_size=224):
    """Validation/test transforms: resize + tensor conversion + normalize only."""
    return VideoCompose([
        VideoResize((input_size, input_size)),
        VideoToTensor(),
        VideoNormalize(),
    ])


# ══════════════════════════════════════════════
# PyTorch Dataset
# ══════════════════════════════════════════════

class WandGestureDataset(Dataset):
    """
    PyTorch Dataset for wand gesture video sequences.

    Each sample is a directory of 90 frames.

    Expected frame names:
        frame_001.jpg ~ frame_090.jpg

    Accepted extensions:
        .jpg, .jpeg, .png

    Returns:
        (video_tensor, label)

    video_tensor shape:
        (C, T, H, W)

    Args:
        root_dir: path to frames/ directory
        metadata_csv: path to metadata.csv
        transform: VideoCompose transform pipeline
        valid_only: if True, only load valid samples
        target_frames: expected number of frames
        frame_start_index: usually 1 for frame_001 ~ frame_090
    """

    def __init__(
        self,
        root_dir,
        metadata_csv,
        transform=None,
        valid_only=True,
        target_frames=TARGET_FRAMES,
        frame_start_index=FRAME_START_INDEX,
    ):
        self.root_dir = root_dir
        self.transform = transform
        self.target_frames = target_frames
        self.frame_start_index = frame_start_index

        self.samples = []

        with open(metadata_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)

            for row in reader:
                if valid_only and row["is_valid"].lower() != "true":
                    continue

                sample_dir = os.path.join(root_dir, row["sample_id"])
                if not os.path.isdir(sample_dir):
                    continue

                self.samples.append({
                    "sample_id": row["sample_id"],
                    "gesture_id": int(row["gesture_id"]),
                    "gesture_name": row["gesture_name"],
                    "dir": sample_dir,
                })

    def __len__(self):
        return len(self.samples)

    def _find_frame_path(self, sample_dir, frame_index):
        """
        Find a frame file by index.

        Example:
            frame_index=1 -> frame_001.jpg / frame_001.jpeg / frame_001.png
        """
        for ext in VALID_EXTS:
            candidate = os.path.join(sample_dir, f"frame_{frame_index:03d}{ext}")
            if os.path.exists(candidate):
                return candidate

        return None

    def __getitem__(self, idx):
        sample = self.samples[idx]

        frames = []
        start = self.frame_start_index
        end = self.frame_start_index + self.target_frames

        for frame_index in range(start, end):
            frame_path = self._find_frame_path(sample["dir"], frame_index)

            frame = cv2.imread(frame_path, cv2.IMREAD_COLOR) if frame_path else None

            if frame is None:
                # Fallback: repeat last good frame.
                # If the first frame is missing, use a black dummy frame.
                frame = frames[-1].copy() if frames else np.zeros((224, 224, 3), dtype=np.uint8)

            frames.append(frame)

        if self.transform:
            video = self.transform(frames)
        else:
            video = VideoCompose([VideoToTensor()])(frames)

        label = sample["gesture_id"]
        return video, label

    def get_class_counts(self):
        """Return dict of {gesture_name: count} for class balance analysis."""
        counts = {}

        for sample in self.samples:
            name = sample["gesture_name"]
            counts[name] = counts.get(name, 0) + 1

        return counts

    def get_class_weights(self):
        """Return inverse-frequency class weights as a tensor for loss weighting."""
        counts = self.get_class_counts()
        total = sum(counts.values())

        weights = []
        for gesture in ALL_GESTURES:
            count = counts.get(gesture, 1)
            weights.append(total / (NUM_CLASSES * count))

        return torch.tensor(weights, dtype=torch.float32)
