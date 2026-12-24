# Chest X-ray classification with handcrafted features

[Open the notebook](chest_xray_classification.ipynb)

This notebook trains one three-class classifier from grayscale radiographs. Choose the filter, contrast transform, descriptors, feature reduction and classifier in the configuration cell. The default is a reference implementation, not a claim about the best configuration.

## Run locally

Use Python 3.11 or 3.12 in a virtual environment. From the repository root:

```bash
python -m pip install -r requirements.txt
python -m jupyter lab chest_xray_classification.ipynb
```

Set the data directory in the notebook or define the environment variable CXR_DATA_DIR. The default layout is:

```text
data/chest_xray/
├── NORMAL/
├── BACTERIAL PNEUMONIA/
└── VIRAL PNEUMONIA/
```

Supply your own labeled images. Use one folder per class. Underscores are accepted in place of spaces. The loader expects conventional image files, not DICOM. For patient-level splitting, supply a verified patient key function. To reproduce an existing split, point MANIFEST at the original dataset_manifest.csv with sha, y and split columns. The notebook checks the image hashes and labels.

The default run needs only a CPU. HOG produces 26,244 values per image at 224 pixels. For a quick check, select only GLCM and LBP. To use XGBoost install xgboost separately. For the optional CNN comparison install a compatible PyTorch, torchvision and timm environment. Pretrained weights may require internet access.

Inspect validation performance before setting EVALUATE_TEST to True. Run only the final evaluation cell after freezing the configuration. A saved model, if requested, goes into artifacts/. To reload it, run the class definitions first and use only a trusted file with compatible package versions.

## Scope

This public example does not run the original factorial search, repeated-seed experiments or ablation grid. There are no bundled radiographs, learned weights or benchmark results. The classifier predicts dataset labels for research and teaching. It does not establish the cause of pneumonia.

Before publishing, clear notebook outputs and keep images, manifests and model files out of version control.
