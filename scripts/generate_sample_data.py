#!/usr/bin/env python3
"""Generate sample dataset metadata and documentation."""

import sys
from pathlib import Path
import json
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.settings import get_settings
from src.utils.logging_config import setup_logging, get_logger

setup_logging()
logger = get_logger(__name__)


def generate_dataset_info():
    """Generate dataset information and statistics."""
    settings = get_settings()
    data_dir = settings.RAW_DATA_DIR

    if not data_dir.exists():
        logger.error(f"Data directory not found: {data_dir}")
        return

    dataset_info = {
        "name": "Sign Language Recognition Dataset",
        "version": "1.0.0",
        "description": "Custom sign language gesture dataset",
        "signs": [],
        "total_samples": 0,
        "total_frames": 0,
        "feature_dimension": settings.TOTAL_LANDMARKS,
        "sequence_length": settings.SEQUENCE_LENGTH,
    }

    # Collect info for each sign
    sign_dirs = [d for d in data_dir.iterdir() if d.is_dir()]

    for sign_dir in sorted(sign_dirs):
        sign_name = sign_dir.name
        sample_files = list(sign_dir.glob("*.npy"))

        if not sample_files:
            continue

        # Load first sample to get info
        try:
            sample = np.load(sample_files[0])
            sequence_length, feature_dim = sample.shape
        except Exception as e:
            logger.warning(f"Error loading sample from {sign_dir}: {e}")
            continue

        sign_info = {
            "name": sign_name,
            "display_name": sign_name.replace('_', ' ').title(),
            "num_samples": len(sample_files),
            "sequence_length": sequence_length,
            "feature_dimension": feature_dim,
            "total_frames": len(sample_files) * sequence_length,
            "sample_files": [f.name for f in sorted(sample_files)],
        }

        dataset_info["signs"].append(sign_info)
        dataset_info["total_samples"] += len(sample_files)
        dataset_info["total_frames"] += sign_info["total_frames"]

    # Save dataset info
    info_path = settings.DATA_DIR / "dataset_info.json"
    with open(info_path, 'w') as f:
        json.dump(dataset_info, f, indent=2)

    logger.info(f"Dataset info saved to {info_path}")

    # Print summary
    print("\n" + "="*60)
    print("Dataset Summary")
    print("="*60)
    print(f"Total Signs: {len(dataset_info['signs'])}")
    print(f"Total Samples: {dataset_info['total_samples']}")
    print(f"Total Frames: {dataset_info['total_frames']}")
    print(f"Feature Dimension: {dataset_info['feature_dimension']}")
    print(f"Sequence Length: {dataset_info['sequence_length']}")
    print("\nSigns:")
    for sign in dataset_info['signs']:
        print(f"  - {sign['display_name']}: {sign['num_samples']} samples")
    print("="*60 + "\n")

    return dataset_info


def generate_readme():
    """Generate README for dataset."""
    settings = get_settings()
    info_path = settings.DATA_DIR / "dataset_info.json"

    if not info_path.exists():
        logger.error("Please generate dataset info first")
        return

    with open(info_path, 'r') as f:
        dataset_info = json.load(f)

    readme_content = f"""# Sign Language Dataset

## Overview

This dataset contains sign language gesture sequences for training and evaluation of sign language recognition models.

## Statistics

- **Total Signs**: {len(dataset_info['signs'])}
- **Total Samples**: {dataset_info['total_samples']}
- **Total Frames**: {dataset_info['total_frames']}
- **Feature Dimension**: {dataset_info['feature_dimension']}
- **Sequence Length**: {dataset_info['sequence_length']}

## Signs

"""

    for sign in dataset_info['signs']:
        readme_content += f"- **{sign['display_name']}**: {sign['num_samples']} samples\n"

    readme_content += """

## Data Format

Each sample is stored as a NumPy array (`.npy` file) with shape:
- `(sequence_length, feature_dimension)`
- `({}, {})`

### Features

The feature vector contains normalized landmark coordinates:
- **Left Hand**: 21 landmarks × 3 coordinates (x, y, z) = 63 features
- **Right Hand**: 21 landmarks × 3 coordinates = 63 features
- **Pose**: 33 landmarks × 3 coordinates = 99 features
- **Face**: 468 landmarks × 3 coordinates = 1404 features
- **Total**: 1629 features

### Directory Structure

```
data/
├── raw/
│   ├── hello/
│   │   ├── sample_000.npy
│   │   ├── sample_001.npy
│   │   └── ...
│   ├── goodbye/
│   │   └── ...
│   └── ...
├── processed/
│   └── sign_language_dataset.pkl
└── models/
    └── sign_language_model.h5
```

## Usage

### Loading Data

```python
import numpy as np

# Load a single sample
sample = np.load('data/raw/hello/sample_000.npy')
print(sample.shape)  # (30, 1629)

# First frame
frame_0 = sample[0]  # 1629 features

# Left hand landmarks (first 63 features)
left_hand = frame_0[:63]

# Right hand landmarks (next 63 features)
right_hand = frame_0[63:126]

# Pose landmarks (next 99 features)
pose = frame_0[126:225]

# Face landmarks (remaining 1404 features)
face = frame_0[225:]
```

### Loading Full Dataset

```python
from src.training.data_loader import SignLanguageDataset

dataset = SignLanguageDataset()
dataset.load_from_directory()

X_train, y_train = dataset.get_train_data()
X_val, y_val = dataset.get_val_data()
X_test, y_test = dataset.get_test_data()
```

## Collection Process

Data was collected using:

```bash
python scripts/collect_data.py --all --samples 30 --frames 30
```

### Collection Guidelines

- **Environment**: Good lighting, plain background
- **Camera**: Positioned at chest level
- **Signing**: Clear, deliberate movements
- **Variation**: Slight variations in speed and position
- **Quality**: Manual review of all samples

## Data Augmentation

During training, the following augmentations are applied:

- Rotation: ±10 degrees
- Scaling: ±10%
- Translation: ±5%
- Noise: Gaussian noise (σ=0.01)
- Time warping: ±20%
- Horizontal flip: 30% probability

## License

This dataset is provided for research and educational purposes.

## Citation

If you use this dataset, please cite:

```bibtex
@dataset{{sign_language_dataset,
  title={{Sign Language Recognition Dataset}},
  author={{Your Name}},
  year={{2024}},
  version={{1.0.0}}
}}
```

## Contact

For questions or issues, please contact: your.email@example.com
""".format(
        dataset_info['sequence_length'],
        dataset_info['feature_dimension']
    )

    readme_path = settings.DATA_DIR / "README.md"
    with open(readme_path, 'w') as f:
        f.write(readme_content)

    logger.info(f"Dataset README saved to {readme_path}")


def main():
    """Main function."""
    logger.info("Generating dataset documentation...")

    # Generate dataset info
    dataset_info = generate_dataset_info()

    if dataset_info and dataset_info['total_samples'] > 0:
        # Generate README
        generate_readme()

        logger.info("\nDataset documentation generated successfully!")
    else:
        logger.warning("No dataset found. Please collect data first using collect_data.py")


if __name__ == "__main__":
    main()
