# FFC-Stacking

A pipeline that fuses tabular process variables and image features for molten iron temperature prediction using:
- CNN feature extractor (ResNet50 with GlobalAveragePooling2D)
- PCA + Fuzzy C-Means clustering
- Per-cluster Stacking Regressors

## Setup

```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Data
- Images named `temperature_distribution_{ID}.png` in a directory.
- Labels file (.xlsx or .csv) containing target column (default `molten_iron_temp`) and other numeric features.

## Run

```bash
python FFC-Stacking.py \
  --data_dir <path_to_images_dir> \
  --labels_file <path_to_labels.xlsx_or_csv> \
  --output_dir outputs \
  --test_size 0.2 \
  --random_state 42 \
  --n_clusters 3 \
  --pca_components 0.99 \
  --error_threshold 10
```

Outputs include `predictions.csv` in `--output_dir` and on-screen plots and metrics.

## Notes
- The script downloads ResNet50 ImageNet weights on first run.
- Missing images are replaced with zero vectors (2048-dim).
- Customize model sets per cluster in `train_models()`.

## License
MIT
