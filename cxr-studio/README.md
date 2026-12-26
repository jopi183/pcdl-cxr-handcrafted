# CXR Studio

An English-language Streamlit laboratory for three-class chest radiograph classification. Explore image processing, inspect texture and gradient features, and run saved conventional classifiers locally on a CPU. Joshua Pinem.

## Quick start

Extract the entire ZIP into a writable local folder. Use 64-bit Python 3.12. Allow 4 GB of free disk space for installation and model expansion. Internet access is needed for the initial package installation. No Kaggle account, training data, GPU or external prediction API is required.

**Windows.** Double-click `setup.bat` once. When installation finishes, open `run.bat`. Keep the terminal open. If your browser does not open, use the local address printed there. Press Ctrl+C to stop. If scripts are unavailable, use Python 3.12 from the repository root.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**Linux and macOS**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The application listens on 127.0.0.1. Keep this local configuration. Use only de-identified images. The app does not write uploads to a dataset or send them to an inference service. Close the tab and stop the server after use. The application cannot verify the modality, pathology or acquisition quality of an upload. Do not use it to diagnose disease.

## Working with the app

1. Open a single JPG, PNG, BMP, WebP or TIFF in the sidebar. Maximum 15 MB, 24 megapixels, minimum 16 pixels per side. Use an 8-bit image for meaningful intensity comparisons. DICOM is unsupported. The full distribution includes an optional unlabeled local example. Remove your upload to return to it.
2. Choose **Image laboratory**. P08 shows Gaussian smoothing and percentile stretching. Drag the divider under Pixel changes. The difference map rescales brightness to show small changes. The histogram uses unscaled pixel values. Original refers to the grayscale thumbnail, not the full-resolution upload.
3. Explore **Custom**, **All presets** and **Feature maps**. Show GLCM, LBP or HOG independently or together. GLCM summarizes 12 offsets. The displayed LBP radius changes the map only. HOG pads the input to 224 by 224. Preview settings never enter a trained classifier.
4. Open **Classification** and choose **Run classification** or **Compare all**. The latter runs all installed classifiers. Switch the dropdown after comparison for each score breakdown. Timing excludes model loading. SVM margins and uncalibrated probability estimates have different meanings. Do not average them or treat them as disease risks.
5. **Model comparison** displays fixed study results, including the independent CNN benchmarks, class confusion, feature selection and CPU cost. Five training seeds share one split except for the single deterministic KNN result. Each saved model is one fitted pipeline. It cannot reproduce an across-seed mean with a single upload.

## Models

| Model | Features | Input | Retained | Source |
| --- | --- | ---: | ---: | --- |
| LR | LBP and HOG | 26,298 | 13,149 | A2 |
| SVM | GLCM, LBP and HOG | 26,370 | 13,185 | SVM |
| KNN | HOG | 26,244 | 26,244 | KNN |

All use P08, a 3 by 3 Gaussian filter with sigma 0.8 and stretching at percentiles 1 and 99. The original fitted block scalers and normalization precede Extra Trees selection for LR and SVM. Each model includes its own classifier. The full package expands optional losslessly compressed models on first use. SHA-256 checks verify their bytes against the original notebook exports. Never load untrusted joblib files or change the trusted checksum list to bypass an error.

## GitHub distribution

The small repository ships LR and the results. It intentionally excludes the private sample and large model files. The .gitignore is a safeguard. Inspect staged files before pushing. Publication requires the appropriate rights to code, models and data. No license grant is assumed.

To add both optional classifiers, copy SVM.pack and KNN.pack from the full package's models directory into this repository's models directory and restart. Alternatively, in the activated virtual environment run the following with the full package on disk.

```bash
python scripts/install_models.py "/path/to/full/cxr-studio/models"
```

To distribute optional weights through GitHub Releases, attach the two original .pack files to a release after checking redistribution rights. Supply the actual HTTPS asset base URL to the installer. Replace OWNER, REPO and TAG below. No files have been published or linked to a live release.

```bash
python scripts/install_models.py https://github.com/OWNER/REPO/releases/download/TAG
```

To initialize a repository, create an empty remote first, then run these commands from the small package. Replace the URL before executing.

```bash
git init
git add .
git status --short
git commit -m "Add CXR Studio and verified LR pipeline"
git branch -M main
git remote add origin https://github.com/OWNER/REPO.git
git push -u origin main
```

## Maintenance and verification

Run `python -m unittest discover -s tests -v` in the project root. Tests compare all presets and each installed classifier with the original inference functions in core/reference.py. They use a deterministic synthetic input and, when available, the local example. Interface tests exercise Streamlit navigation. The app disables automatic file watching. Restart after code changes.

The plugin registries are in plugins/preprocessing.py and plugins/features.py. Preserve P01 through P12 ordering. Custom processing transforms must accept a grayscale uint8 array and return one with the same shape. Feature views use the study's fixed descriptor definitions. New feature families require an explicit vector implementation and display handler. Retrain before changing any deployed feature contract.

If installation fails, check Python 3.12 and use a fresh virtual environment. For a missing model, restore its original pack. If an expanded file fails verification, move the damaged joblib file outside models and restart with the verified pack. Check free space and write permission. If the port is occupied, append `--server.port 8502` to the Streamlit command.

## Study

Joshua Pinem, *Effects of Image Preprocessing and Handcrafted Features on Three-Class Pneumonia Classification from Chest X-Rays*. Study results are included as aggregate CSVs. Dataset reference: Kermany, Zhang and Goldbaum, Mendeley Data v2, https://doi.org/10.17632/rscbjbr9sj.2. The private example has no supplied ground truth or verified link to the study cohort.
