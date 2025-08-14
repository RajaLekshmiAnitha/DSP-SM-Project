# DSP-SM Parkinson Voice Classification

Python package and command-line utilities for classifying sustained-vowel speech
samples for Parkinson disease analysis. The project implements LPC-based feature
extraction, sequence preprocessing, HMM and GMM baselines, tabular MLP workflows,
an optional RNN baseline, and single-file prediction utilities.

## Project Contents

- `src/dsp_sm/`: package source code for audio loading, preprocessing, feature
  extraction, model wrappers, training helpers, evaluation, and inference.
- `scripts/`: command-line workflows for dataset download, audits, feature
  extraction, model training, and experiment summaries.
- `tests/`: unit tests for package behavior and training utilities.
- `report/`: project report PDF.

## Python Environment

Use Python 3.11 for the supported environment.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,hmm,combined]"
```

TensorFlow is optional for the RNN baseline:

```bash
python -m pip install -e ".[neural]"
```

## Dataset

The dataset download script fetches the public Figshare voice files and verifies
their checksums.

```bash
python scripts/download_dataset.py --target-dir data/raw/PD_DATASET
python scripts/audit_dataset.py --dataset-root data/raw/PD_DATASET
```

Raw and processed data folders are ignored by Git.

## Feature Extraction

```bash
python scripts/preprocess_audio.py --dataset-root data/raw/PD_DATASET
python scripts/extract_lpc_features.py
python scripts/audit_lpc_features.py
python scripts/extract_combined_features.py
python scripts/summarize_combined_features.py
```

## Training

```bash
python scripts/train_hmm_baseline.py
python scripts/train_gmm_baseline.py
python scripts/train_mlp_baseline.py --feature-set combined --hidden-layers 8
python scripts/train_rnn_baseline.py
```

Generated metrics are written under `reports/results/`, and model artifacts are written under ignored local `models/` paths.

## Prediction

After placing a trained model artifact in `models/`, classify one WAV file with:

```bash
dsp-sm predict path/to/sample.wav --model-path models/mlp_combined_8.joblib
```

To print the package version:

```bash
dsp-sm version
```

## Tests

```bash
PYTHONPATH=src python -m pytest
```

