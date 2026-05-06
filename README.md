# Wand Gesture Dataset

GUI-based webcam recording, preprocessing, and augmentation pipeline for a wand gesture classification dataset.

This project provides:

- A webcam-based recording tool
- A preprocessing script for validating and resizing frame sequences
- A PyTorch-compatible dataset and augmentation pipeline
- A script for visually checking augmented samples

---

## 1. Project Structure

```text
wand_gesture_dataset/
  wand_recorder.py        # GUI-based webcam recorder
  preprocess.py           # validation + resizing + metadata generation
  transforms.py           # PyTorch Dataset + augmentation pipeline
  check_augment.py        # visualization script for augmented samples
  class_images/           # reference gesture images used by recorder
  README.md
  .gitignore
```

The actual dataset is not included in this GitHub repository.

```text
raw_data/                 # raw recorded samples
dataset/                  # processed dataset
aug_check/                # augmentation preview images
```

These folders are ignored by Git and should be shared separately.

---

## 2. Requirements

Recommended Python version:

```text
Python 3.10+
```

Install basic dependencies:

```bash
pip install opencv-python numpy
```

Install PyTorch if you want to use the dataset loader and augmentation pipeline:

```bash
pip install torch
```

Or install all required packages at once:

```bash
pip install opencv-python numpy torch
```

If GPU acceleration is needed, install PyTorch according to your CUDA version from the official PyTorch installation guide:

```text
https://pytorch.org/get-started/locally/
```

---

## 3. Gesture Classes

The dataset contains 15 wand gesture classes.

```text
expelliarmus
lumos
protego
reducto
engorgio
expecto_patronum
avada_kedavra
incendio
wingardium_leviosa
crucio
melofors
imperio
salvio_hexia
homorphus
arania_exumai
```

The class ID is assigned according to the order above.

---

## 4. Recording Data

Run the recorder:

```bash
python wand_recorder.py --output_dir raw_data
```

Optional camera selection:

```bash
python wand_recorder.py --output_dir raw_data --camera_id 0
```

The recorder uses reference images from:

```text
class_images/
```

Expected reference image examples:

```text
class_images/expelliarmus.png
class_images/lumos.png
class_images/wingardium_leviosa.png
```

---

## 5. Raw Data Format

Each recorded sample is saved as a folder containing 90 frames.

Expected folder naming format:

```text
{gesture}_{performer}_{dist}_{hand}_{amplitude}_{idx}
```

Example:

```text
lumos_perf_01_dist09_right_medium_001
wingardium_leviosa_perf_01_dist12_left_large_002
```

Frame naming convention:

```text
frame_001.png
frame_002.png
...
frame_090.png
```

The recorder may save frames as PNG. This is acceptable because the preprocessing script can convert PNG frames into JPG for the processed dataset.

---

## 6. Preprocessing

Run preprocessing:

```bash
python preprocess.py --input_dir raw_data --output_dir dataset --short_side 224
```

The preprocessing script:

- Validates sample folder names
- Checks that each sample has exactly 90 frames
- Checks that frame numbering is continuous
- Resizes frames while preserving aspect ratio
- Converts output frames to JPG
- Generates `metadata.csv`

Processed output structure:

```text
dataset/
  frames/
    lumos_perf_01_dist09_right_medium_001/
      frame_001.jpg
      frame_002.jpg
      ...
      frame_090.jpg
  invalid/
    ...
  metadata.csv
```

The processed dataset uses:

```text
frame_001.jpg ~ frame_090.jpg
```

---

## 7. Metadata

The preprocessing script generates:

```text
dataset/metadata.csv
```

The metadata contains fields such as:

```text
sample_id
gesture_id
gesture_name
performer
distance
hand
amplitude
sample_idx
frame_count
original_resolution
output_resolution
is_valid
invalid_reason
```

Only samples with:

```text
is_valid = True
```

should be used for training and validation.

---

## 8. Using the Dataset in PyTorch

Example:

```python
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
```

Each sample returns:

```python
video_tensor, label
```

The video tensor shape is:

```text
(C, T, H, W)
```

Example:

```text
(3, 90, 224, 224)
```

After batching with `DataLoader`, the shape becomes:

```text
(B, 3, 90, 224, 224)
```

---

## 9. Augmentation Policy

The training transform applies video-level augmentation consistently across all 90 frames.

Important rules:

- Horizontal flip is forbidden
- Vertical flip is forbidden
- Large rotation is forbidden
- Spatial transforms must be applied consistently across the entire frame sequence

Reason:

Some gestures are distinguished by direction and trajectory shape. Flipping or applying inconsistent frame-wise transforms can change the semantic meaning of a gesture.

The default training pipeline includes:

- Random crop
- Small rotation
- Small translation
- Small scale variation
- Color jitter
- Gaussian noise
- Optional blur
- Temporal shift
- Temporal speed variation
- Tensor conversion
- Normalization

Validation/test transforms only apply:

- Resize
- Tensor conversion
- Normalization

---

## 10. Checking Augmentation Results

To visually inspect augmented samples:

```bash
python check_augment.py --root_dir dataset/frames --metadata_csv dataset/metadata.csv --out_dir aug_check --sample_index 0
```

This generates contact sheet images in:

```text
aug_check/
```

Example outputs:

```text
original_lumos_perf_01_dist09_right_medium_001.jpg
augmented_lumos_perf_01_dist09_right_medium_001_run_01.jpg
augmented_lumos_perf_01_dist09_right_medium_001_run_02.jpg
...
```

Use this script to confirm that augmentations are not breaking gesture semantics.

---

## 11. Data Sharing

The GitHub repository should contain only code and lightweight reference files.

Do not commit:

```text
raw_data/
dataset/
aug_check/
__pycache__/
*.pyc
```

The collected dataset may contain personal visual information such as faces or background details. Therefore, it should not be publicly uploaded without proper anonymization and consent.

Recommended sharing method:

```text
Private Google Drive folder
```

Suggested shared folder structure:

```text
wand_gesture_dataset_shared/
  README.md
  metadata.csv
  raw_data.zip
  processed_dataset.zip
```

If the dataset is large, split it into multiple parts:

```text
raw_data_part01.zip
raw_data_part02.zip
processed_dataset_part01.zip
processed_dataset_part02.zip
```

Recommended sharing permissions:

```text
Access: restricted
Allowed users: team members only
Permission: viewer or editor, depending on role
```

---

## 12. Privacy Notice

This dataset may contain personally identifiable visual information.

Rules:

- Do not publicly redistribute the dataset
- Do not upload raw data to public repositories
- Do not upload face-containing data to public dataset hubs
- Use the data only for the course/team project
- Remove or anonymize personal information before any public release

---

## 13. Git Ignore Example

Recommended `.gitignore`:

```gitignore
dataset/
raw_data/
aug_check/

__pycache__/
*.pyc

*.mp4
*.avi
*.mov
```

Reference images in `class_images/` may be committed if they are required to run the recorder.

---

## 14. Typical Workflow

```bash
# 1. Record data
python wand_recorder.py --output_dir raw_data

# 2. Preprocess data
python preprocess.py --input_dir raw_data --output_dir dataset --short_side 224

# 3. Check augmentation
python check_augment.py --root_dir dataset/frames --metadata_csv dataset/metadata.csv --out_dir aug_check --sample_index 0

# 4. Train model using transforms.py
```

---

## 15. Notes

- Raw recorder output can be PNG.
- Processed training frames are saved as JPG.
- Frame indices start from 001 and end at 090.
- Each sample must contain exactly 90 frames.
- Dataset files should be shared separately from the GitHub code repository.